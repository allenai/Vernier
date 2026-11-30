"""Probabilistic variant of :class:`MSEncoder`: one low-rank noise draw per ensemble member,
injected through per-block AdaLN, plus member dropout. Either source of spread can be switched
off (``fgn.noise_enabled: false``: member dropout only; ``fgn.dropout.p: 0``: noise only)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .ms_encoder import MSEncoder, MSEncoderState, check_fixed_options
from .member_dropout import MemberContext


def is_fgn_noise_key(key: str) -> bool:
    """Only the latent projections and per-block noise heads, for warm starts."""
    parts = key.split(".")
    return parts[0] in {"surface_fusion", "latent_projection", "latent_mlp"} or "spatial_modulation" in parts


class FGNAdaLNModulation(nn.Module):
    """FGN conditioning -> additional AdaLN deltas for one block.

    The condition may be global ``(B,D)`` (global noise) or spatial
    ``(B,N,D)`` (weather-conditioned noise). The projection is pointwise in both
    cases. A small nonzero initialization is intentional: zero initialization
    would make all ensemble members equal behind MSEncoder's initially closed
    AdaLN-Zero residual gates.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 6 * dim, bias=True)
        nn.init.normal_(self.linear.weight, std=1e-3)
        nn.init.zeros_(self.linear.bias)

    def forward(self, condition: Tensor) -> tuple[Tensor, ...]:
        if condition.ndim not in (2, 3):
            raise ValueError(f"FGN AdaLN condition must have shape (B,D) or (B,N,D), got {tuple(condition.shape)}")
        return self.linear(F.silu(condition)).chunk(6, dim=-1)


# ``fgn`` options with a single supported value (None: accepted, no effect); see check_fixed_options.
_FIXED_FGN_OPTIONS: dict[str, tuple | None] = {
    "deterministic": (False,),
    "pert": ("backbone",),
    "branch_depth": (None,),
    "injection": ("spatial_adaln",),
    "surface_norm": (None,),
    "target_inputs": (["xt"],),
    "global_adaln_inputs": ([], None),
    "surface_inputs": None,
}


class FGNMSEncoder(MSEncoder):
    """MSEncoder with one low-rank draw ``z ~ N(0, I_rank)`` per ensemble member.

    MSEncoder owns the complete deterministic architecture. This subclass maps ``z`` to a
    condition of the primary stream, and every block adds the AdaLN deltas its
    :class:`FGNAdaLNModulation` head (``blocks.N.spatial_modulation``) predicts from it. Two
    noise paths, selected by ``fgn.mode`` / ``fgn.surface_source``:

    - global (``mode: fgn``, ``surface_source: null``): ``latent_mlp(z)``, one ``(D,)`` vector
      per member shared by every token.
    - weather (``mode: spatial``, ``surface_source: hrrr``): ``surface_fusion`` of the initial
      HRRR-forecast patch embedding, lifted bicubically to the primary token grid and multiplied
      elementwise by ``latent_projection(z)``: a ``(N, D)`` field per member.

    ``fgn.dropout`` configures member dropout in the feed-forwards (:mod:`.member_dropout`).
    The forward returns member-major ``(K, B, ...)`` ensembles.

    ``fgn.noise_enabled: false`` builds no noise path: no latent projections, no per-block
    heads (the state dict has the plain :class:`MSEncoder` keys), no ``fgn_rank``, and the
    members differ through member dropout alone. ``rank`` / ``mode`` / ``surface_source`` are
    then not read.
    """

    def __init__(self, *args, fgn: Mapping[str, Any], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        fgn = dict(fgn)
        dropout = fgn.pop("dropout", None)
        rank = int(fgn.pop("rank", 32))
        mode = str(fgn.pop("mode", "spatial"))
        surface_source = fgn.pop("surface_source", None)
        pyramid = fgn.pop("pyramid", None)
        noise = fgn.pop("noise_enabled", None)
        if noise is not None and not isinstance(noise, bool):
            raise ValueError(f"fgn.noise_enabled must be true, false or null, got {noise!r}")
        check_fixed_options("fgn", fgn, _FIXED_FGN_OPTIONS)
        if pyramid is not None and bool(pyramid.get("enabled", False)):
            raise ValueError("fgn.pyramid.enabled=true is not supported")
        self.configure_dropout(dropout)
        if self.dropout_config.p > 0 and float(kwargs.get("attn_drop", 0.0)) != 0:
            raise ValueError("Member dropout requires attn_drop=0 so all masks follow its policy")
        self.fgn_ensemble = True
        self.fgn_noise_enabled = True if noise is None else noise
        if not self.fgn_noise_enabled:
            return
        if rank < 1:
            raise ValueError(f"fgn.rank must be positive, got {rank}")
        if (mode, surface_source) not in (("spatial", "hrrr"), ("fgn", None)):
            raise ValueError(
                "fgn supports mode=spatial with surface_source=hrrr (weather-conditioned noise) or mode=fgn "
                f"with surface_source=null (global noise), got mode={mode!r}, surface_source={surface_source!r}"
            )
        primary = self.stream_infos[0]
        if self._output_stream_indices[0] != 0 or self._node_input_names[self.stream_names[0]] != ["xt"]:
            raise ValueError("FGN conditions the primary stream: it must be the dedicated xt output stream")
        self.fgn_rank = rank
        self.fgn_mode = mode
        self.fgn_surface_source = surface_source
        self._fgn_hrrr_surface: tuple[str, int, int, int, bool] | None = None
        if mode == "spatial":
            node, frames, height, width, concat = self._resolve_hrrr_surface()
            self._fgn_hrrr_surface = (node, frames, height, width, concat)
            fused_dim = self.node_infos[node].dim * (frames if concat else 1)
            # W_h may learn an offset; W_z is bias-free.
            self.surface_fusion = nn.Linear(fused_dim, primary.dim)
            self.latent_projection = nn.Linear(rank, primary.dim, bias=False)
        else:
            # No surface path: a shared MLP maps z to one global D-vector.
            self.latent_mlp = nn.Sequential(
                nn.Linear(rank, primary.dim),
                nn.SiLU(),
                nn.Linear(primary.dim, primary.dim),
            )
        for block in self.blocks:
            block.spatial_modulation = FGNAdaLNModulation(primary.dim)

    def _resolve_hrrr_surface(self) -> tuple[str, int, int, int, bool]:
        """The dedicated HRRR-forecast patchifier the weather noise path fuses, and its frame mapping.

        Only the ``hrrr`` forecast input (t2m/td/u10/v10), never ``hrrr_cond`` (the aux stream) or a
        channel view of it. The initial patch embedding must not be dropped, so every member and
        ensemble sees the same forecast. Equal frame counts pair
        frame by frame; a single primary frame concatenates all HRRR frames of a coarse cell.
        """
        if "hrrr" not in self.input_configs:
            raise ValueError("fgn.surface_source=hrrr requires the hrrr (forecast) model input")
        weather = self.input_configs["hrrr"]
        if weather.source_stream not in (None, "hrrr") or (
            weather.source_channels is not None and list(weather.source_channels) != list(range(weather.channels))
        ):
            raise ValueError("fgn.surface_source=hrrr requires the complete hrrr input, without channel views")
        if self.input_dropout.get("hrrr", 0):
            raise ValueError("fgn.surface_source=hrrr requires initial hrrr embeddings without input_dropout")
        nodes = [name for name in self.node_order if "hrrr" in self._node_input_names[name]]
        if len(nodes) != 1 or self._node_input_names[nodes[0]] != ["hrrr"]:
            raise ValueError("fgn.surface_source=hrrr requires one dedicated hrrr patchifier")
        frames, height, width = (int(v) for v in self.node_infos[nodes[0]].grid_shape)
        primary_frames = int(self.stream_infos[0].grid_shape[0])
        if frames != primary_frames and primary_frames != 1:
            raise ValueError(
                f"fgn.surface_source=hrrr needs as many hrrr token frames as primary frames ({primary_frames}) "
                f"or a single primary frame; hrrr has {frames}"
            )
        return nodes[0], frames, height, width, frames != primary_frames

    def _weather_surface(self, state: MSEncoderState) -> Tensor:
        """The fused W_h field at every primary token, (B, T*H*W, D), before it multiplies the noise.

        W_h is applied to the initial HRRR-forecast tokens on their coarse grid (5x5 for an
        18x18 primary grid), then lifted bicubically (align_corners=False) to the primary token grid.
        The coarse cells tile the crop exactly, so each primary token gets the forecast at its own
        centre. W_h is affine and the bicubic weights sum to one (borders
        replicate), so fusing first equals lifting the embeddings first, at a fraction of the cost.
        """
        assert self._fgn_hrrr_surface is not None
        primary = self.stream_infos[0]
        node, frames, height, width, concat = self._fgn_hrrr_surface
        tokens = state.node_outputs[node]  # (B, frames*height*width, C), T,H,W order
        batch = tokens.shape[0]
        grid = tokens.reshape(batch, frames, height, width, tokens.shape[-1])
        if concat:
            # One primary frame: each coarse cell carries all of its HRRR frames, frame-major.
            grid = grid.permute(0, 2, 3, 1, 4).reshape(batch, 1, height, width, -1)
        fused = self.surface_fusion(grid)
        steps, dim = fused.shape[1], fused.shape[-1]
        out_h, out_w = (int(v) for v in primary.grid_shape[1:])
        if (height, width) != (out_h, out_w):
            lifted = fused.permute(0, 1, 4, 2, 3).reshape(batch * steps, dim, height, width)
            with torch.autocast(device_type=lifted.device.type, enabled=False):
                lifted = F.interpolate(lifted.float(), size=(out_h, out_w), mode="bicubic", align_corners=False)
            fused = lifted.to(fused.dtype).reshape(batch, steps, dim, out_h, out_w).permute(0, 1, 3, 4, 2)
        return fused.reshape(batch, steps * out_h * out_w, dim)

    @staticmethod
    def _repeat_batch(x: Tensor, members: int) -> Tensor:
        return x.repeat(members, *([1] * (x.ndim - 1)))

    def _member_latents(self, state: MSEncoderState, members: int, z: Tensor | None) -> Tensor:
        """The ``(K, B, rank)`` member latents: ``z`` when given, a fresh standard-normal draw otherwise."""
        B = state.batch_size
        reference = state.stream_tokens[0]
        if z is None:
            return torch.randn(members, B, self.fgn_rank, device=reference.device, dtype=reference.dtype)
        if z.shape != (members, B, self.fgn_rank):
            raise ValueError(f"z must have shape {(members, B, self.fgn_rank)}, got {tuple(z.shape)}")
        return z.to(device=reference.device, dtype=reference.dtype)

    def _noise_condition(self, state: MSEncoderState, z: Tensor) -> Tensor:
        """The primary stream's condition for the ``(K, B, rank)`` latents: member-major
        ``(K*B, D)`` (global) or ``(K*B, N, D)`` (weather)."""
        members, B = z.shape[:2]
        if self.fgn_mode == "spatial":
            delta = self._weather_surface(state).unsqueeze(0) * self.latent_projection(z).unsqueeze(2)  # (K,B,N,D)
            return delta.reshape(members * B, delta.shape[2], delta.shape[3])
        q = self.latent_mlp(z)
        return q.reshape(members * B, q.shape[-1])

    def _repeat_state(self, state: MSEncoderState, members: int) -> MSEncoderState:
        """Pure member-major batching, with no dependency on a noise module."""
        if members == 1:
            return state
        token_masks = None
        if state.token_masks is not None:
            token_masks = tuple(
                None if mask is None else self._repeat_batch(mask, members) for mask in state.token_masks
            )
        return replace(
            state,
            stream_tokens=[self._repeat_batch(tok, members) for tok in state.stream_tokens],
            cond=self._repeat_batch(state.cond, members),
            token_masks=token_masks,
            batch_size=members * state.batch_size,
            decoder_skips=None
            if state.decoder_skips is None
            else {name: self._repeat_batch(value, members) for name, value in state.decoder_skips.items()},
        )

    def forward(
        self,
        xt: Tensor,
        t: Tensor,
        metadata: dict[str, Any] | None = None,
        token_masks: tuple[Tensor | None, ...] | None = None,
        *,
        dropout_context: MemberContext | None = None,
        **data_inputs: Any,
    ) -> Tensor | list[Tensor]:
        """Return ``(K, B, ...)`` ensembles of ``num_members`` members (``z``: their ``(K, B, rank)`` latents)."""
        num_members = int(data_inputs.pop("num_members", 1))
        z = data_inputs.pop("z", None)
        if z is not None and not torch.is_tensor(z):
            raise TypeError(f"z must be a Tensor or None, got {type(z).__name__}")
        if z is not None and not self.fgn_noise_enabled:
            raise ValueError("explicit z requires fgn.noise_enabled=true")
        if num_members < 1:
            raise ValueError(f"num_members must be positive, got {num_members}")
        state = self.encode_tokens(xt, t, metadata, token_masks, **data_inputs)
        context = dropout_context or MemberContext(num_members, state.batch_size)
        if (context.members, context.batch) != (num_members, state.batch_size):
            raise ValueError("dropout context must match the requested (K,B) layout")
        condition = None
        if self.fgn_noise_enabled:
            condition = self._noise_condition(state, self._member_latents(state, num_members, z))
        ensemble_state = replace(
            self._repeat_state(state, num_members),
            spatial_condition=condition,
            dropout_context=context,
        )
        outputs = self.decode_tokens(self.run_backbone(ensemble_state), ensemble_state)

        def unpack(x: Tensor) -> Tensor:
            return x.reshape(num_members, state.batch_size, *x.shape[1:])

        return [unpack(x) for x in outputs] if isinstance(outputs, list) else unpack(outputs)
