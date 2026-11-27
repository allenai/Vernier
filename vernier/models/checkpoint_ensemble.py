"""Multi-checkpoint ensembles for offline evaluation (``val.rescore_ensemble``).

C checkpoints of ONE architecture (two seeds, two steps, ...) generate one K-member ensemble: the members split
into C contiguous blocks of K/C and block c comes from checkpoint c. Every member keeps its GLOBAL index, so it
receives exactly the latent ``z`` and the indexed dropout / decoder-mask seeds it draws in a single-checkpoint
K-member ensemble: C copies of one checkpoint reproduce that ensemble member for member.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn

from .member_dropout import MemberContext


def member_block_size(members: int, checkpoints: int) -> int:
    """K/C members per checkpoint; K must split evenly."""
    if checkpoints < 1 or members < 1 or members % checkpoints:
        raise ValueError(
            f"a {checkpoints}-checkpoint ensemble splits its members into {checkpoints} equal blocks, "
            f"but {members} member(s) do not divide evenly (val.crps_members % len(val.rescore_ensemble) must be 0)"
        )
    return members // checkpoints


class CheckpointEnsemble(nn.Module):
    """C same-architecture FGN member generators behind the single-model interface.

    ``forward(..., num_members=K, z=(K,B,r), dropout_context=<K members>)`` runs ``models[c]`` on members
    ``c*K/C .. (c+1)*K/C - 1`` with the matching slices of ``z`` and of the context seeds, then concatenates
    the (K/C,B,...) outputs on the member axis: the (K,B,...) member-major layout of one model. Blocks run one
    after another, so peak activation memory is that of K/C members. Any attribute the module itself lacks
    (fgn_rank, input_configs, dropout_config, noise_stream_names, ...) resolves on ``models[0]``. With C=1 the
    call goes straight to the single model.
    """

    def __init__(self, models: Sequence[nn.Module]) -> None:
        super().__init__()
        if not models:
            raise ValueError("CheckpointEnsemble needs at least one model")
        self.models = nn.ModuleList(models)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            # via __dict__: also safe while __init__ / copy / unpickling has not set _modules yet
            models = self.__dict__.get("_modules", {}).get("models")
            if models is None or len(models) == 0:
                raise
            return getattr(models[0], name)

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
        if len(self.models) == 1:
            return self.models[0](xt, t, metadata, token_masks, dropout_context=dropout_context, **data_inputs)
        members = int(data_inputs.pop("num_members", 1))
        per = member_block_size(members, len(self.models))
        z = data_inputs.pop("z", None)
        pyramid_context = data_inputs.pop("pyramid_context", None)
        if z is not None and z.shape[0] != members:
            raise ValueError(f"z carries {z.shape[0]} members, expected num_members={members}")
        if pyramid_context is not None and pyramid_context.seeds.shape[0] != members:
            raise ValueError("pyramid_context must match num_members")
        outputs = []
        for c, model in enumerate(self.models):
            start = c * per
            block_inputs = dict(data_inputs, num_members=per)
            if z is not None:
                block_inputs["z"] = z[start : start + per]
            if pyramid_context is not None:
                block_inputs["pyramid_context"] = pyramid_context.member_block(start, per)
            context = None if dropout_context is None else dropout_context.member_block(start, per)
            outputs.append(model(xt, t, metadata, token_masks, dropout_context=context, **block_inputs))
        if isinstance(outputs[0], list):
            return [torch.cat(parts, dim=0) for parts in zip(*outputs, strict=True)]
        return torch.cat(outputs, dim=0)


def ensemble_shadow(shadows: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    """The members' EMA shadows keyed like :class:`CheckpointEnsemble`'s state_dict (``models.<c>.<key>``),
    so ``vernier.train.ema_weights`` swaps every member to its own EMA weights at once."""
    return {f"models.{c}.{k}": v for c, shadow in enumerate(shadows) for k, v in shadow.items()}
