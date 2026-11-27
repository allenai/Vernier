"""Low-rank, surface-conditioned probabilistic variant of :class:`EarthDiT`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vernier.fgn_mode import noise_enabled

from .earthdit import EarthDiT, EarthDiTBlock, EarthDiTState
from .member_dropout import MemberContext
from .noise_pyramid import NoisePyramid, PyramidConfig, PyramidContext


def is_fgn_noise_key(key: str) -> bool:
    """Only the latent projections and per-block noise heads, for warm starts."""
    return key.split(".")[0] in {
        "surface_fusion",
        "surface_fusion_static",
        "latent_projection",
        "latent_mlp",
        "global_latent_projections",
        "pixel_surface_fusion",
        "pixel_latent_projection",
        "pixel_latent_mlp",
        "noise_pyramid",
    } or any(
        part
        in {
            "spatial_modulation",
            "extra_spatial_modulations",
            "global_modulations",
            "noise_modulation",
        }
        for part in key.split(".")
    )


def resolve_branch_depth(value: Any, num_blocks: int, perturbation: str) -> int:
    """Number of trailing noisy backbone blocks, not the split-point index."""
    if value is None:
        return 0 if perturbation == "pix" else num_blocks
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("fgn.branch_depth must be an integer or null")
    if perturbation == "pix":
        if value != 0:
            raise ValueError("pert=pix requires fgn.branch_depth=null or 0; its whole backbone is shared")
    elif not 1 <= value <= num_blocks:
        raise ValueError(f"fgn.branch_depth must be between 1 and num_blocks={num_blocks}")
    return value


class FGNAdaLNModulation(nn.Module):
    """FGN conditioning -> additional AdaLN deltas for one block.

    The condition may be global ``(B,D)`` (vanilla FGN mode) or spatial
    ``(B,N,D)`` (surface-conditioned mode). The projection is pointwise in both
    cases. A small nonzero initialization is intentional: zero initialization
    would make all ensemble members equal behind EarthDiT's initially closed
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


# Public spatial name plus the backward-compatible name from the first
# surface-only implementation. Global FGN uses the neutral class name above.
SpAdaLNModulation = FGNAdaLNModulation
SpatialAdaLNModulation = FGNAdaLNModulation


class FGNEarthDiT(EarthDiT):
    """EarthDiT with one low-rank draw per ensemble member.

    EarthDiT owns the complete deterministic architecture. This subclass only
    builds the requested global or surface-conditioned noise representation and
    injects it additively before the backbone or through per-block AdaLN. With
    ``pert=pix``, the trainable backbone executes once and AdaLN noise
    enters only the PixelDiT decoder. ``pert=both`` uses the same member latent
    in the backbone and a separate, initially zero pixel modulation path.
    Modulation is spatial AdaLN (SpAdaLN) only when ``mode=spatial``.
    ``branch_depth`` selects the last N noisy backbone blocks; the preceding
    blocks run once at B and remain trainable. Null preserves the full-depth
    branch. Decoder-only perturbation always shares the complete backbone.
    """

    VALID_MODES = ("spatial", "fgn")
    VALID_INJECTIONS = ("addition", "spatial_adaln")
    VALID_PERTURBATIONS = ("backbone", "pix", "both")
    # What W_s fuses in spatial mode: the static surface patch embeddings (null = static,
    # the historical default) or the initial HRRR-forecast patch embedding, lifted bicubically
    # from its coarse token grid to the primary token grid; static_hrrr adds both, each through its own
    # W_s (surface_fusion_static, bias-free, plus the HRRR surface_fusion), so each starts at its own fan-in scale.
    VALID_SURFACE_SOURCES = ("static", "hrrr", "static_hrrr")

    def __init__(self, *args, fgn: Mapping[str, Any], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fgn_deterministic = bool(fgn.get("deterministic", False))
        self.fgn_ensemble = not self.fgn_deterministic
        self.fgn_noise_enabled = noise_enabled(fgn)
        pyramid = PyramidConfig.parse(fgn.get("pyramid"))
        pyramid.validate_mode(fgn, self.fgn_noise_enabled)
        self.fgn_global_noise = pyramid.global_enabled
        self.noise_pyramid: NoisePyramid | None = None
        self.fgn_pert = str(fgn.get("pert", "backbone")) if self.fgn_noise_enabled else "backbone"
        # A disabled noise path imposes no surface/rank/injection requirements.
        self.fgn_branch_start = 0
        if self.fgn_noise_enabled:
            depth = resolve_branch_depth(fgn.get("branch_depth"), len(self.blocks), self.fgn_pert)
            self.fgn_branch_start = len(self.blocks) - depth
        self.configure_dropout(fgn.get("dropout"), tail_start=self.fgn_branch_start)
        if self.dropout_config.p > 0 and float(kwargs.get("attn_drop", 0.0)) != 0:
            raise ValueError("Member dropout requires attn_drop=0 so all masks follow its policy")
        if not self.fgn_noise_enabled:
            return
        rank = int(fgn.get("rank", 32))
        surface_inputs = list(fgn.get("surface_inputs", ()))
        mode = str(fgn.get("mode", "spatial"))
        surface_norm = fgn.get("surface_norm")
        if surface_norm not in (None, "rms"):
            raise ValueError("fgn.surface_norm must be null or 'rms'")
        if surface_norm is not None and mode != "spatial":
            raise ValueError("fgn.surface_norm requires mode=spatial")
        surface_source = "static" if fgn.get("surface_source") is None else str(fgn.get("surface_source"))
        if surface_source not in self.VALID_SURFACE_SOURCES:
            raise ValueError(
                f"fgn.surface_source must be null or one of {self.VALID_SURFACE_SOURCES}, got {surface_source!r}"
            )
        if surface_source in ("hrrr", "static_hrrr"):
            if mode != "spatial":
                raise ValueError(f"fgn.surface_source={surface_source} requires mode=spatial (SpAdaLN)")
            if str(fgn.get("pert", "backbone")) != "backbone":
                raise ValueError(f"fgn.surface_source={surface_source} supports only pert=backbone")
        injection = str(fgn.get("injection", "addition"))
        perturbation = str(fgn.get("pert", "backbone"))
        if rank < 1:
            raise ValueError(f"fgn.rank must be positive, got {rank}")
        if mode not in self.VALID_MODES:
            raise ValueError(f"fgn.mode must be one of {self.VALID_MODES}, got {mode!r}")
        if injection not in self.VALID_INJECTIONS:
            raise ValueError(f"fgn.injection must be one of {self.VALID_INJECTIONS}, got {injection!r}")
        if perturbation not in self.VALID_PERTURBATIONS:
            raise ValueError(f"fgn.pert must be one of {self.VALID_PERTURBATIONS}, got {perturbation!r}")
        if perturbation in ("pix", "both"):
            if self.pixel_decoder is None:
                raise ValueError(f"pert={perturbation} requires model.pixel_decoder")
            if len(self.output_defs) != 1 or self._output_stream_indices != [0]:
                raise ValueError(f"pert={perturbation} requires exactly one output on the primary stream")
            if injection != "spatial_adaln":
                raise ValueError(f"pert={perturbation} requires fgn.injection=spatial_adaln")
            if perturbation == "pix" and fgn.get("global_adaln_inputs"):
                raise ValueError("pert=pix requires empty fgn.global_adaln_inputs; the backbone must be unperturbed")
        if injection == "spatial_adaln" and self.conditionals_attention != "joint":
            raise ValueError("fgn.injection=spatial_adaln currently requires conditionals_attention='joint'")

        primary = self.stream_infos[0]
        target_inputs = list(fgn.get("target_inputs", ["xt"]))
        if not target_inputs or target_inputs[0] != "xt" or len(set(target_inputs)) != len(target_inputs):
            raise ValueError("fgn.target_inputs must start with xt and contain distinct fine output inputs")
        target_indices = []
        for name in target_inputs:
            target_matches = [i for i, node in enumerate(self.stream_names) if self._node_input_names[node] == [name]]
            if len(target_matches) != 1 or target_matches[0] not in self._output_stream_indices:
                raise ValueError(f"FGN target input {name!r} must have one dedicated output stream")
            idx = target_matches[0]
            info = self.stream_infos[idx]
            if info.dim != primary.dim or info.grid_shape != primary.grid_shape:
                raise ValueError("FGN target streams must share the primary token grid and dimension")
            target_indices.append(idx)
        if len(target_indices) > 1 and (
            perturbation != "backbone" or self.conditionals_attention != "joint" or self.noise_isolation
        ):
            raise ValueError("Multiple FGN targets require joint backbone perturbation without noise_isolation")
        self.fgn_target_inputs = tuple(target_inputs)
        self._fgn_target_indices = tuple(target_indices)
        self.fgn_rank = rank
        self.fgn_mode = mode
        self.fgn_surface_norm = surface_norm
        self.fgn_surface_source = surface_source
        self._fgn_hrrr_surface: tuple[str, int, int, int, bool] | None = None
        # static_hrrr: the static surface nodes that surface_fusion_static fuses.
        self._fgn_static_surface_nodes: tuple[str, ...] = ()
        self.fgn_injection = injection
        self.fgn_pert = perturbation
        self.fgn_branch_depth = resolve_branch_depth(fgn.get("branch_depth"), len(self.blocks), perturbation)
        self.fgn_branch_start = len(self.blocks) - self.fgn_branch_depth
        noise_dim = self.pixel_decoder.embed_dim if perturbation == "pix" and self.pixel_decoder else primary.dim
        if mode == "spatial" and surface_source in ("hrrr", "static_hrrr"):
            # hrrr: fgn.surface_inputs (the static fields) are unused, as in mode=fgn.
            # static_hrrr: + W_static over the static surface embeddings (see _spatial_surface).
            static_nodes, static_dims = (
                self._resolve_static_surface(surface_inputs, primary) if surface_source == "static_hrrr" else ([], [])
            )
            node, frames, height, width, concat = self._resolve_hrrr_surface()
            self._fgn_hrrr_surface = (node, frames, height, width, concat)
            self._fgn_static_surface_nodes = tuple(static_nodes)
            self.fgn_surface_inputs: tuple[str, ...] = (*(surface_inputs if static_nodes else ()), "hrrr")
            self._fgn_surface_nodes: tuple[str, ...] = (*static_nodes, node)
            fused_dim = self.node_infos[node].dim * (frames if concat else 1)
            self.surface_fusion = nn.Linear(fused_dim, noise_dim)  # W_hrrr, initialised at its own fan-in
            if static_nodes:
                # W_static: a separate layer, so it starts at its own fan-in scale as in a static-only SpAdaLN
                # (one joint layer over [static | hrrr] would start the hrrr columns ~sqrt(1152/128)x smaller).
                # The one bias stays on W_hrrr.
                self.surface_fusion_static = nn.Linear(sum(static_dims), noise_dim, bias=False)
            self.latent_projection = nn.Linear(rank, noise_dim, bias=False)
        elif mode == "spatial":
            surface_nodes, surface_dims = self._resolve_static_surface(surface_inputs, primary)
            self.fgn_surface_inputs = tuple(surface_inputs)
            self._fgn_surface_nodes = tuple(surface_nodes)
            # W_s may learn an offset; W_z is bias-free exactly as in the
            # surface-conditioned formulation.
            self.surface_fusion = nn.Linear(sum(surface_dims), noise_dim)
            self.latent_projection = nn.Linear(rank, noise_dim, bias=False)
        else:
            # Vanilla FGN has no surface path: a shared MLP maps z directly to
            # one global D-vector, then addition broadcasts it across tokens or
            # AdaLN supplies it to every block.
            self.fgn_surface_inputs = ()
            self._fgn_surface_nodes = ()
            self.latent_mlp = nn.Sequential(
                nn.Linear(rank, noise_dim),
                nn.SiLU(),
                nn.Linear(noise_dim, noise_dim),
            )
        if perturbation == "pix":
            assert self.pixel_decoder is not None
            for pixel_block in self.pixel_decoder.blocks:
                pixel_block.noise_modulation = FGNAdaLNModulation(noise_dim)
        elif injection == "spatial_adaln":
            for block in self.blocks[self.fgn_branch_start :]:
                if not isinstance(block, EarthDiTBlock):
                    raise TypeError("FGN AdaLN injection requires EarthDiTBlock transformer blocks")
                block.spatial_modulation = FGNAdaLNModulation(primary.dim)

            # Added after the historical wind heads so their initialization and
            # state-dict keys stay unchanged. Only the per-block heads differ:
            # every fine stream consumes the SAME surface-conditioned latent.
            if len(self._fgn_target_indices) > 1:
                for block in self.blocks[self.fgn_branch_start :]:
                    block.extra_spatial_modulations = nn.ModuleDict(
                        {str(idx): FGNAdaLNModulation(primary.dim) for idx in self._fgn_target_indices[1:]}
                    )

        # Reuse the SAME member latent for weather-stream AdaLN. Resolve semantic
        # input names after stream toggles; stream indices are not config-stable.
        global_inputs = list(fgn.get("global_adaln_inputs", ()))
        self.fgn_global_adaln_inputs = tuple(global_inputs)
        self._fgn_global_indices: dict[str, int] = {}
        if global_inputs:
            if injection != "spatial_adaln" or self.noise_isolation:
                raise ValueError("fgn.global_adaln_inputs requires joint spatial_adaln without noise_isolation")
            if len(global_inputs) != len(set(global_inputs)):
                raise ValueError("fgn.global_adaln_inputs contains duplicates")
            for name in global_inputs:
                if name not in ("hrrr", "hrrr_cond"):
                    raise ValueError("fgn.global_adaln_inputs supports only hrrr and hrrr_cond")
                stream_matches = [
                    i for i, node in enumerate(self.stream_names) if self._node_input_names[node] == [name] and i != 0
                ]
                if len(stream_matches) != 1:
                    raise ValueError(f"FGN global AdaLN input {name!r} must have one enabled dedicated stream")
                self._fgn_global_indices[name] = stream_matches[0]
            self.global_latent_projections = nn.ModuleDict(
                {
                    name: nn.Linear(rank, self.stream_infos[idx].dim, bias=False)
                    for name, idx in self._fgn_global_indices.items()
                }
            )
            for block in self.blocks[self.fgn_branch_start :]:
                block.global_modulations = nn.ModuleDict(
                    {
                        str(idx): FGNAdaLNModulation(self.stream_infos[idx].dim)
                        for idx in self._fgn_global_indices.values()
                    }
                )

        if perturbation == "both":
            # Build AFTER all historical modules: identical seeds retain every
            # backbone-only parameter. New heads start at zero; backbone noise
            # already supplies diversity, so the pixel path can learn gradually.
            assert self.pixel_decoder is not None
            pixel_dim = self.pixel_decoder.embed_dim
            if mode == "spatial":
                self.pixel_surface_fusion = nn.Linear(self.surface_fusion.in_features, pixel_dim)
                self.pixel_latent_projection = nn.Linear(rank, pixel_dim, bias=False)
            else:
                self.pixel_latent_mlp = nn.Sequential(
                    nn.Linear(rank, pixel_dim), nn.SiLU(), nn.Linear(pixel_dim, pixel_dim)
                )
            for pixel_block in self.pixel_decoder.blocks:
                modulation = FGNAdaLNModulation(pixel_dim)
                nn.init.zeros_(modulation.linear.weight)
                nn.init.zeros_(modulation.linear.bias)
                pixel_block.noise_modulation = modulation

        # Appended after historical modules; the zero projection neither changes
        # their weights nor consumes initialization RNG. [1] is exactly legacy FGN.
        if pyramid.enabled and pyramid.field_count:
            self.noise_pyramid = NoisePyramid(pyramid, rank, primary.dim)
        if not self.fgn_global_noise:
            # Retain checkpoint keys but exclude the bypassed projection from DDP.
            global_projection = self.latent_projection if mode == "spatial" else self.latent_mlp
            global_projection.requires_grad_(False)

    def _resolve_static_surface(self, surface_inputs: list[str], primary) -> tuple[list[str], list[int]]:
        """The static (conv_type='2d') surface patchifiers W_s fuses, deduplicated, and their widths."""
        if not surface_inputs:
            raise ValueError("fgn.surface_inputs must select at least one static model input in spatial mode")
        if len(surface_inputs) != len(set(surface_inputs)):
            raise ValueError(f"fgn.surface_inputs contains duplicates: {surface_inputs}")
        surface_nodes: list[str] = []
        surface_dims: list[int] = []
        for input_name in surface_inputs:
            if input_name not in self.input_configs:
                raise ValueError(
                    f"FGN surface input {input_name!r} is not enabled; available inputs: {list(self.input_configs)}"
                )
            matches = [
                name
                for name in self.node_order
                if self._node_types[name] == "patchify" and input_name in self._node_input_names[name]
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"FGN surface input {input_name!r} must feed exactly one patchify node; found {matches}"
                )
            node = matches[0]
            if not set(self._node_input_names[node]).issubset(surface_inputs):
                raise ValueError("FGN surface_inputs must include all inputs of a shared surface patchifier")
            if node in surface_nodes:
                continue  # A joint terrain/AEF embedding conditions the latent once.
            if self.node_defs[node].get("conv_type", "3d") != "2d":
                raise ValueError(f"FGN surface input {input_name!r} must use a static conv_type='2d' patchify node")
            info = self.node_infos[node]
            if info.grid_shape[0] != 1 or info.grid_shape[1:] != primary.grid_shape[1:]:
                raise ValueError(
                    f"FGN surface tokens must align with the primary spatial grid {primary.grid_shape[1:]}; "
                    f"{input_name!r} has token grid {info.grid_shape}"
                )
            surface_nodes.append(node)
            surface_dims.append(info.dim)
        return surface_nodes, surface_dims

    def _resolve_hrrr_surface(self) -> tuple[str, int, int, int, bool]:
        """The dedicated HRRR-forecast patchifier that surface_source=hrrr fuses, and its frame mapping.

        Only the ``hrrr`` forecast input (t2m/td/u10/v10), never ``hrrr_cond`` (the aux stream) or a
        channel view of it. The initial patch embedding must be unmasked and
        unfiltered, so every member and ensemble sees the same forecast. Equal frame counts pair
        frame by frame; a single primary frame concatenates all HRRR frames of a coarse cell.
        """
        if "hrrr" not in self.input_configs:
            raise ValueError("fgn.surface_source=hrrr requires the hrrr (forecast) model input")
        weather = self.input_configs["hrrr"]
        if weather.source_stream not in (None, "hrrr") or (
            weather.source_channels is not None and list(weather.source_channels) != list(range(weather.channels))
        ):
            raise ValueError("fgn.surface_source=hrrr requires the complete hrrr input, without channel views")
        if self.input_dropout.get("hrrr", 0) or self.input_pixel_mask.get("hrrr", 0) or "hrrr" in self.input_fetch:
            raise ValueError("fgn.surface_source=hrrr requires unmasked, unfiltered initial hrrr embeddings")
        nodes = [
            name
            for name in self.node_order
            if self._node_types[name] == "patchify" and "hrrr" in self._node_input_names[name]
        ]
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

    def _spatial_surface(self, state: EarthDiTState, fusion: nn.Linear) -> Tensor:
        """The fused W_s field at every primary token, (B, T*H*W, D), before it multiplies the noise.

        static: the fused static surface tokens, repeated at every model time.
        hrrr: W_s applied to the initial HRRR-forecast tokens on their coarse grid (5x5 for the
        18x18 S2 grid), then lifted bicubically (align_corners=False) to the primary token grid.
        Under hrrr_registered those coarse cells tile the crop exactly, so each primary token gets
        the forecast at its own centre. W_s is affine and the bicubic weights sum to one (borders
        replicate), so fusing first equals lifting the embeddings first, at a fraction of the cost.
        static_hrrr: the lifted HRRR field above plus surface_fusion_static (W_static) of the static
        surface tokens, the same field at every time: W_hrrr lift(h) + W_static s + b at every primary token.
        surface_norm still acts per primary token, after the lift.
        """
        primary = self.stream_infos[0]
        if self._fgn_hrrr_surface is None:
            surface = fusion(torch.cat([state.node_outputs[name] for name in self._fgn_surface_nodes], dim=-1))
            # Static surface tokens are one HxW field; primary tokens are flattened
            # in T,H,W order, so repeat the same coherent field at every model time.
            return self._normalize_surface(surface).repeat(1, primary.grid_shape[0], 1)
        node, frames, height, width, concat = self._fgn_hrrr_surface
        tokens = state.node_outputs[node]  # (B, frames*height*width, C), T,H,W order
        batch = tokens.shape[0]
        grid = tokens.reshape(batch, frames, height, width, tokens.shape[-1])
        if concat:
            # One primary frame: each coarse cell carries all of its HRRR frames, frame-major.
            grid = grid.permute(0, 2, 3, 1, 4).reshape(batch, 1, height, width, -1)
        fused = fusion(grid)
        steps, dim = fused.shape[1], fused.shape[-1]
        out_h, out_w = (int(v) for v in primary.grid_shape[1:])
        if (height, width) != (out_h, out_w):
            lifted = fused.permute(0, 1, 4, 2, 3).reshape(batch * steps, dim, height, width)
            with torch.autocast(device_type=lifted.device.type, enabled=False):
                lifted = F.interpolate(lifted.float(), size=(out_h, out_w), mode="bicubic", align_corners=False)
            fused = lifted.to(fused.dtype).reshape(batch, steps, dim, out_h, out_w).permute(0, 1, 3, 4, 2)
        fused = fused.reshape(batch, steps, out_h * out_w, dim)
        if self._fgn_static_surface_nodes:
            static = torch.cat([state.node_outputs[name] for name in self._fgn_static_surface_nodes], dim=-1)
            fused = fused + self.surface_fusion_static(static).unsqueeze(1)  # same field at every time
        return self._normalize_surface(fused.reshape(batch, steps * out_h * out_w, dim))

    @staticmethod
    def _repeat_batch(x: Tensor, members: int) -> Tensor:
        return x.repeat(members, *([1] * (x.ndim - 1)))

    def _member_latents(self, state: EarthDiTState, members: int, z: Tensor | None) -> Tensor:
        B = state.batch_size
        reference = state.stream_tokens[0]
        if self.fgn_deterministic or not self.fgn_global_noise:
            return torch.zeros(members, B, self.fgn_rank, device=reference.device, dtype=reference.dtype)
        if z is None:
            z = torch.randn(members, B, self.fgn_rank, device=reference.device, dtype=reference.dtype)
        elif z.shape != (members, B, self.fgn_rank):
            raise ValueError(f"z must have shape {(members, B, self.fgn_rank)}, got {tuple(z.shape)}")
        else:
            z = z.to(device=reference.device, dtype=reference.dtype)
        return z

    def _ensemble_state(
        self, state: EarthDiTState, members: int, z: Tensor | None, pyramid_context: PyramidContext | None = None
    ) -> EarthDiTState:
        if self.fgn_pert == "pix":
            raise ValueError("pert=pix must branch after the shared backbone, not repeat the backbone state")
        return self._inject_noise(self._repeat_state(state, members), state, members, z, pyramid_context)

    def _inject_noise(
        self,
        expanded: EarthDiTState,
        state: EarthDiTState,
        members: int,
        z: Tensor | None,
        pyramid_context: PyramidContext | None = None,
    ) -> EarthDiTState:
        """Keep the historical latent construction/injection independent of folding."""
        B = state.batch_size
        primary = self.stream_infos[0]
        z = self._member_latents(state, members, z)
        stream_tokens = list(expanded.stream_tokens)
        spatial_condition = None
        if self.fgn_mode == "spatial":
            surface = self._spatial_surface(state, self.surface_fusion)
            q = (
                self.latent_projection(z).unsqueeze(2)
                if self.fgn_global_noise
                else surface.new_zeros(members, B, 1, surface.shape[-1])
            )
            if self.noise_pyramid is not None:
                local = self.noise_pyramid(
                    state.stream_tokens[0],
                    primary.grid_shape[1:],
                    members,
                    pyramid_context,
                    deterministic=self.fgn_deterministic,
                )
                q = q + local.repeat(1, 1, primary.grid_shape[0], 1)
            delta = surface.unsqueeze(0) * q  # (K,B,N,D)
            fgn_condition = delta.reshape(members * B, delta.shape[2], delta.shape[3])
        else:
            # The global latent keeps its historical MLP. An optional local
            # pyramid supplies tokenwise noise directly, without surface fusion.
            q = (
                self.latent_mlp(z)
                if self.fgn_global_noise
                else state.stream_tokens[0].new_zeros(members, B, primary.dim)
            )
            if self.noise_pyramid is None:
                fgn_condition = q.reshape(members * B, q.shape[-1])
            else:
                local = self.noise_pyramid(
                    state.stream_tokens[0],
                    primary.grid_shape[1:],
                    members,
                    pyramid_context,
                    deterministic=self.fgn_deterministic,
                )
                q = q.unsqueeze(2) + local.repeat(1, 1, primary.grid_shape[0], 1)
                fgn_condition = q.flatten(0, 1)
        if self.fgn_injection == "addition":
            for idx in self._fgn_target_indices:
                stream_tokens[idx] = stream_tokens[idx] + (
                    fgn_condition.unsqueeze(1) if fgn_condition.ndim == 2 else fgn_condition
                )
        else:
            # The EarthDiT hook accepts global (B,D) or spatial (B,N,D)
            # conditions, sharing the exact condition across fine streams but
            # using their own per-block AdaLN heads to generate the deltas.
            spatial_condition = fgn_condition
        global_conditions = None
        if self._fgn_global_indices:
            global_conditions = {
                idx: self.global_latent_projections[name](z).flatten(0, 1)
                for name, idx in self._fgn_global_indices.items()
            }
        return replace(
            expanded,
            stream_tokens=stream_tokens,
            spatial_condition=spatial_condition,
            global_conditions=global_conditions,
        )

    def _repeat_state(self, state: EarthDiTState, members: int) -> EarthDiTState:
        """Pure member-major batching, with no dependency on a noise module."""
        if members == 1:
            return state
        if isinstance(state.block_cond, list):
            block_cond: Tensor | list[Tensor] = [self._repeat_batch(c, members) for c in state.block_cond]
        else:
            block_cond = self._repeat_batch(state.block_cond, members)
        cond_neutral = None if state.cond_neutral is None else self._repeat_batch(state.cond_neutral, members)
        token_masks = None
        if state.token_masks is not None:
            token_masks = tuple(
                None if mask is None else self._repeat_batch(mask, members) for mask in state.token_masks
            )
        primary_input = None if state.primary_input is None else self._repeat_batch(state.primary_input, members)
        return replace(
            state,
            stream_tokens=[self._repeat_batch(tok, members) for tok in state.stream_tokens],
            cond=self._repeat_batch(state.cond, members),
            block_cond=block_cond,
            cond_neutral=cond_neutral,
            token_masks=token_masks,
            batch_size=members * state.batch_size,
            primary_input=primary_input,
            decoder_skips=None
            if state.decoder_skips is None
            else {name: self._repeat_batch(value, members) for name, value in state.decoder_skips.items()},
        )

    def _normalize_surface(self, surface: Tensor) -> Tensor:
        """Normalize fused channels per patch before z; no affine or noise rescaling."""
        if self.fgn_surface_norm is None:
            return surface
        value = surface.float()
        return (value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)).to(surface.dtype)

    def _branched_backbone(
        self,
        state: EarthDiTState,
        members: int,
        latent: Tensor | None,
        pyramid_context: PyramidContext | None = None,
    ) -> tuple[EarthDiTState, list[Tensor]]:
        """Expand before independent masks, but inject FGN at its original boundary."""
        context = state.dropout_context
        noise_start = self.fgn_branch_start if self.fgn_noise_enabled and self.fgn_pert != "pix" else len(self.blocks)
        branch = noise_start
        if self.dropout_policy(context) == "independent":
            branch = min(branch, self.dropout_start)

        def run_range(current, start, end):
            tokens = self.run_backbone(current, start_block=start, end_block=end)
            if self.conditionals_attention == "cross":
                tokens = [tokens[0], *current.stream_tokens[1:]]
            return replace(current, stream_tokens=tokens)

        if branch:
            prefix = replace(state, dropout_context=None if context is None else context.prefix())
            state = run_range(prefix, 0, branch)
        ensemble_state = replace(self._repeat_state(state, members), dropout_context=context)
        if branch < noise_start:
            ensemble_state = run_range(ensemble_state, branch, noise_start)
        if self.fgn_noise_enabled and self.fgn_pert != "pix":
            ensemble_state = self._inject_noise(ensemble_state, state, members, latent, pyramid_context)
        final_tokens = self.run_backbone(ensemble_state, start_block=noise_start)
        return ensemble_state, final_tokens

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
        """Return (K,B,...) ensembles, or ordinary (B,...) in deterministic mode."""
        num_members = int(data_inputs.pop("num_members", 1))
        z = data_inputs.pop("z", None)
        pyramid_context = data_inputs.pop("pyramid_context", None)
        if pyramid_context is not None and not isinstance(pyramid_context, PyramidContext):
            raise TypeError("pyramid_context must be a PyramidContext or None")
        if pyramid_context is not None and (self.noise_pyramid is None or self.fgn_deterministic):
            raise ValueError("pyramid_context requires an enabled probabilistic spatial pyramid")
        if self.noise_pyramid is not None and z is not None and pyramid_context is None:
            raise ValueError("Explicit z with a spatial pyramid also requires pyramid_context for reproducibility")
        if self.fgn_deterministic:
            if num_members != 1 or z is not None:
                raise ValueError("Deterministic FGN takes one prediction and no latent z")
            if not self.fgn_noise_enabled:
                return super().forward(xt, t, metadata, token_masks, dropout_context=dropout_context, **data_inputs)
        if not self.fgn_noise_enabled and z is not None:
            raise ValueError("explicit z requires fgn.noise_enabled=true")
        if z is not None and not torch.is_tensor(z):
            raise TypeError(f"z must be a Tensor or None, got {type(z).__name__}")
        if num_members < 1:
            raise ValueError(f"num_members must be positive, got {num_members}")
        state = self.encode_tokens(xt, t, metadata, token_masks, **data_inputs)
        context = dropout_context or MemberContext(num_members, state.batch_size)
        if (context.members, context.batch) != (num_members, state.batch_size):
            raise ValueError("dropout context must match the requested (K,B) layout")
        state = replace(state, dropout_context=context)
        outputs: Tensor | list[Tensor]
        if self.fgn_pert == "both":
            # Draw once. The two paths have independent learned projections,
            # but share the exact same (K,B,r) latent and member-major order.
            latent = self._member_latents(state, num_members, z)
            ensemble_state, final_tokens = self._branched_backbone(state, num_members, latent)
            noise_surface = None
            if self.fgn_mode == "spatial":
                noise_surface = self.pixel_surface_fusion(
                    torch.cat([state.node_outputs[name] for name in self._fgn_surface_nodes], dim=-1)
                )
                noise_surface = self._normalize_surface(noise_surface)
                noise_condition = self.pixel_latent_projection(latent).flatten(0, 1)
            else:
                noise_condition = self.pixel_latent_mlp(latent).flatten(0, 1)
            assert self.pixel_decoder is not None and state.primary_input is not None
            outputs = self.pixel_decoder(
                state.primary_input,
                self._pixel_decoder_tokens(final_tokens[0], ensemble_state.cond),
                self.stream_infos[0].grid_shape,
                num_members=num_members,
                member_conditioning=True,
                noise_condition=noise_condition,
                noise_surface=noise_surface,
            )
        elif self.fgn_pert == "pix":
            # Without independent dropout the backbone runs once at B. Its
            # features remain trainable and independent of z in either policy.
            member_conditioning = self.dropout_policy(context) == "independent"
            if member_conditioning:
                ensemble_state, final_tokens = self._branched_backbone(state, num_members, None)
                pixel_cond = ensemble_state.cond
            else:
                final_tokens = self.run_backbone(replace(state, dropout_context=context.prefix()))
                pixel_cond = state.cond
            latent = self._member_latents(state, num_members, z)
            noise_surface = None
            if self.fgn_mode == "spatial":
                # Fuse the existing static patch embeddings once at B. The
                # decoder lifts this field before applying member noise inside
                # each pixel block's checkpoint, never in the backbone.
                noise_surface = self.surface_fusion(
                    torch.cat([state.node_outputs[name] for name in self._fgn_surface_nodes], dim=-1)
                )
                noise_surface = self._normalize_surface(noise_surface)
                noise_condition = self.latent_projection(latent).flatten(0, 1)
            else:
                noise_condition = self.latent_mlp(latent).flatten(0, 1)
            assert self.pixel_decoder is not None and state.primary_input is not None
            outputs = self.pixel_decoder(
                state.primary_input,
                self._pixel_decoder_tokens(final_tokens[0], pixel_cond),
                self.stream_infos[0].grid_shape,
                num_members=num_members,
                member_conditioning=member_conditioning,
                noise_condition=noise_condition,
                noise_surface=noise_surface,
            )
        else:
            backbone_latent = self._member_latents(state, num_members, z) if self.fgn_noise_enabled else None
            ensemble_state, final_tokens = self._branched_backbone(state, num_members, backbone_latent, pyramid_context)
            outputs = self.decode_tokens(final_tokens, ensemble_state)

        def unpack(x: Tensor) -> Tensor:
            if self.fgn_deterministic:
                return x
            return x.reshape(num_members, state.batch_size, *x.shape[1:])

        return [unpack(x) for x in outputs] if isinstance(outputs, list) else unpack(outputs)
