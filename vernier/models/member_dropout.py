"""One FFN dropout mechanism for point predictions and member-major ensembles."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class DropoutConfig:
    p: float = 0.0
    train: str = "independent"
    eval: str = "off"
    streams: tuple[str, ...] = ("xt",)
    blocks: str = "all"

    @classmethod
    def parse(cls, value: Mapping[str, Any] | None) -> DropoutConfig:
        cfg = dict(value or {})
        unknown = set(cfg) - {"p", "train", "eval", "streams", "blocks"}
        if unknown:
            raise ValueError(f"Unknown dropout settings: {sorted(unknown)}")
        if "streams" in cfg:
            if isinstance(cfg["streams"], str):
                raise ValueError("dropout.streams must be a list of model input names")
            cfg["streams"] = tuple(cfg["streams"])
        result = cls(**cfg)
        if not 0 <= result.p < 1:
            raise ValueError("dropout.p must satisfy 0 <= p < 1")
        if result.train not in ("off", "shared", "independent") or result.eval not in ("off", "shared", "independent"):
            raise ValueError("dropout.train/eval must be off, shared or independent")
        if result.blocks not in ("all", "tail"):
            raise ValueError("dropout.blocks must be all or tail")
        if not result.streams or len(set(result.streams)) != len(result.streams):
            raise ValueError("dropout.streams must be nonempty and distinct")
        return result


@dataclass(frozen=True)
class MemberContext:
    """Per-call layout and optional stateless mask seeds; never model state.

    Seeds have shape (K,B). Separate shared seeds are essential when members
    are generated in chunks: shared masks must not depend on the chunk's first
    member. Policy can explicitly disable dropout in a frozen/co-trained mean.
    """

    members: int
    batch: int
    seeds: Tensor | None = None
    shared_seeds: Tensor | None = None
    policy: str | None = None

    def prefix(self) -> MemberContext:
        return replace(self, members=1, seeds=None if self.shared_seeds is None else self.shared_seeds[None])

    def member_block(self, start: int, count: int) -> MemberContext:
        """Members ``start .. start+count-1`` alone, keeping their GLOBAL seeds (and the shared ones), so a
        block generated on its own draws exactly the masks those members draw in the full ensemble."""
        if count < 1 or start < 0 or start + count > self.members:
            raise ValueError(f"member block [{start}, {start + count}) is outside the {self.members} members")
        return replace(self, members=count, seeds=None if self.seeds is None else self.seeds[start : start + count])


def indexed_member_context(
    indices, seed: int, members: int, device, *, member_offset: int = 0, draw: int = 0, policy: str | None = None
) -> MemberContext:
    """Build small seed tensors outside the model/compiled graph, without RNG use.

    Hash sample/member identities on CPU, but generate activation-sized masks
    on the activation device. Increasing K, reordering batches or distributing
    samples across ranks preserves each sample/member's masks.
    """
    if members < 1 or member_offset < 0:
        raise ValueError("members must be positive and member_offset nonnegative")
    ids = torch.as_tensor(indices).cpu().reshape(-1).tolist()

    def key(sample, member):
        data = f"edit-dropout:{seed}:{int(sample)}:{member}:{draw}".encode()
        return int.from_bytes(hashlib.blake2b(data, digest_size=4).digest(), "little")

    seeds = [[key(i, m + member_offset) for i in ids] for m in range(members)]
    shared = [key(i, "shared") for i in ids]
    return MemberContext(
        members,
        len(ids),
        torch.tensor(seeds, dtype=torch.int64, device=device),
        torch.tensor(shared, dtype=torch.int64, device=device),
        policy,
    )


def _mix32(x: Tensor) -> Tensor:
    # Integer avalanche hash; intermediate products fit in signed int64.
    # All arithmetic is integer so CPU/CUDA and activation dtypes agree.
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return x ^ (x >> 16)


class MemberDropout(nn.Module):
    """Inverted elementwise dropout, optionally shared over ensemble members.

    Has no parameters or buffers, and p=0 consumes no RNG. Indexed evaluation
    uses a keyed counter hash, not the training RNG or a cache of dense masks.
    """

    def __init__(self, config: DropoutConfig | None = None, *, site: str = "") -> None:
        super().__init__()
        self.config = config or DropoutConfig()
        self.salt = int.from_bytes(hashlib.blake2b(site.encode(), digest_size=4).digest(), "little")

    def policy(self, context: MemberContext | None = None) -> str:
        if context is not None and context.policy is not None:
            if context.policy not in ("off", "shared", "independent"):
                raise ValueError("dropout policy must be off, shared or independent")
            return context.policy
        return self.config.train if self.training else self.config.eval

    def forward(self, h: Tensor, context: MemberContext | None = None) -> Tensor:
        p = self.config.p
        if p == 0:
            return h
        policy = self.policy(context)
        if policy == "off":
            return h
        k, b = (context.members, context.batch) if context else (1, h.shape[0])
        if h.ndim != 3 or h.shape[0] != k * b:
            raise ValueError("MemberDropout expects member-major (K*B,N,D) activations")
        n, d = h.shape[1:]
        draws = 1 if policy == "shared" else k
        seeds = None
        if context is not None and context.seeds is not None:
            if context.seeds.shape != (k, b):
                raise ValueError("dropout seeds must have shape (K,B)")
            seeds = context.seeds
            if policy == "shared":
                if context.shared_seeds is None or context.shared_seeds.shape != (b,):
                    raise ValueError("indexed shared dropout needs one shared seed per sample")
                seeds = context.shared_seeds[None]
        if seeds is None:
            keep = torch.rand((draws, b, n, d), device=h.device, dtype=torch.float32) >= p
        else:
            counter = torch.arange(n * d, device=h.device, dtype=torch.int64).reshape(1, 1, n, d)
            keys = _mix32(seeds.to(h.device) ^ self.salt)[..., None, None]
            keep = _mix32(counter ^ keys) >= int(p * 2**32)
        return (h.reshape(k, b, n, d) * keep.to(h.dtype) / (1.0 - p)).reshape_as(h)
