"""Model dimensions and schedule configuration (standard library only)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

from ..specs import ModelSpec

# Device-side constants the scheduler must respect. Phase 4 mirrors them in
# hip/include/mk_config.h and the runtime reads them back from the built library.
ACT_REGION_BYTES = 12 * 1024  # LDS activation region (DESIGN §12)
ACT_FP16_CAPACITY = ACT_REGION_BYTES // 2
ACT_FP32_CAPACITY = ACT_REGION_BYTES // 4
LM_CANDIDATES_CAP = 64  # K_cap (DESIGN §13)


@dataclass(frozen=True)
class ModelDims:
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    qkv_bias: bool = False
    qk_norm: bool = False

    @staticmethod
    def from_spec(m: ModelSpec) -> "ModelDims":
        return ModelDims(m.n_layers, m.hidden, m.n_heads, m.n_kv_heads, m.head_dim, m.intermediate,
                         m.vocab, m.qkv_bias, m.qk_norm)

    def __post_init__(self):
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads (GQA)")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even (RoPE pairs)")
        if self.hidden > ACT_FP32_CAPACITY:
            raise ValueError(f"hidden={self.hidden} exceeds the LDS activation region "
                             f"({ACT_FP32_CAPACITY} fp32); raise MK_LDS_BYTES")
        if self.q_dim > ACT_FP16_CAPACITY:
            raise ValueError(f"q_dim={self.q_dim} exceeds the LDS activation region")

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def group_size(self) -> int:
        """Query heads per KV head."""
        return self.n_heads // self.n_kv_heads

    @property
    def qkv_rows(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    @property
    def n_fused_heads(self) -> int:
        return self.n_heads + 2 * self.n_kv_heads


@dataclass(frozen=True)
class ScheduleConfig:
    """User-facing knobs. ``None`` means "choose automatically" in :meth:`resolve`."""

    num_workers: int
    qkv_rows: Optional[int] = None  # rows per QKV block; must be an even divisor of head_dim
    o_rows: Optional[int] = None
    gu_rows: Optional[int] = None
    down_rows: Optional[int] = None
    down_chunks: Optional[int] = None  # split-K chunks of the intermediate dimension
    lm_rows: Optional[int] = None
    attn_splits: Optional[int] = None
    lm_candidates: int = 16  # K_b
    deterministic: bool = False  # no split-K atomics (O and down use one chunk)
    interleave: bool = False  # interleave stage ranks; no gain in the simulator with "nondelay"
    blocks_per_worker: float = 2.0  # target instructions per worker per stage
    row_align: int = 16

    def resolve(self, dims: ModelDims) -> "ResolvedConfig":
        W = self.num_workers
        if W < 1:
            raise ValueError("num_workers must be >= 1")
        target = max(1, int(round(self.blocks_per_worker * W)))
        align = self.row_align

        def rows_for(n: int, blocks: int, al: int = align) -> int:
            r = math.ceil(n / max(1, blocks))
            r = max(al, math.ceil(r / al) * al)
            return min(r, n)

        # QKV: even divisor of head_dim, the smallest that does not exceed the target block count.
        d = dims.head_dim
        if self.qkv_rows is not None:
            qkv_rows = self.qkv_rows
        else:
            divs = sorted(x for x in range(2, d + 1, 2) if d % x == 0)
            qkv_rows = d
            for x in divs:
                if dims.qkv_rows // x <= target:
                    qkv_rows = x
                    break
        if qkv_rows % 2 or d % qkv_rows:
            raise ValueError(f"qkv_rows={qkv_rows} must be an even divisor of head_dim={d}")

        o_chunks = 1 if self.deterministic else dims.n_kv_heads
        o_rows = self.o_rows or rows_for(dims.hidden, math.ceil(target / o_chunks))

        gu_rows = self.gu_rows or rows_for(dims.intermediate, target)

        if self.deterministic:
            down_chunks_req = 1
        else:
            down_chunks_req = self.down_chunks or max(1, min(8, dims.intermediate // 1024))
        # Chunk size: a multiple of gu_rows, so each GATE_UP block maps to exactly one chunk.
        # A chunk need not fit the LDS activation region: the kernel walks an instruction's K
        # range through that region in ACT_FP16_CAPACITY-sized pieces (DESIGN §12). In split-K
        # mode we still prefer chunks that fit, so each chunk's input is loaded only once.
        k_chunk = math.ceil(dims.intermediate / down_chunks_req)
        k_chunk = math.ceil(k_chunk / gu_rows) * gu_rows
        if not self.deterministic and self.down_chunks is None:
            while k_chunk > ACT_FP16_CAPACITY:
                down_chunks_req += 1
                k_chunk = math.ceil(math.ceil(dims.intermediate / down_chunks_req) / gu_rows) * gu_rows
        down_chunks = math.ceil(dims.intermediate / k_chunk)
        down_rows = self.down_rows or rows_for(dims.hidden, math.ceil(target / down_chunks))

        lm_rows = self.lm_rows or rows_for(dims.vocab, max(1, int(round(1.5 * target))), 64)
        attn_splits = self.attn_splits or max(1, min(64, W // dims.n_kv_heads))
        if not 1 <= self.lm_candidates <= LM_CANDIDATES_CAP:
            raise ValueError(f"lm_candidates must be in [1, {LM_CANDIDATES_CAP}]")
        return ResolvedConfig(
            num_workers=W, qkv_rows=qkv_rows, o_rows=o_rows, o_chunks=o_chunks, gu_rows=gu_rows,
            down_rows=down_rows, down_chunks=down_chunks, down_k_chunk=k_chunk, lm_rows=lm_rows,
            attn_splits=attn_splits, lm_candidates=self.lm_candidates,
            deterministic=self.deterministic, interleave=self.interleave)

    def with_workers(self, n: int) -> "ScheduleConfig":
        return replace(self, num_workers=n)


@dataclass(frozen=True)
class ResolvedConfig:
    num_workers: int
    qkv_rows: int
    o_rows: int
    o_chunks: int  # number of O-projection input chunks (= n_kv_heads, or 1 if deterministic)
    gu_rows: int
    down_rows: int
    down_chunks: int
    down_k_chunk: int
    lm_rows: int
    attn_splits: int
    lm_candidates: int
    deterministic: bool
    interleave: bool

    def n_lm_blocks(self, dims: ModelDims) -> int:
        return math.ceil(dims.vocab / self.lm_rows)
