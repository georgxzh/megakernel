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
PAGE_BYTES = 8 * 1024  # one LDS page = one weight / KV tile
MAX_INSTR_ROWS = 512  # output rows per instruction (LDS ybuf: 512 fp32, hip/include/mk_config.h)
ATTN_SCORE_CAP = 512  # group_size * keys-per-tile scores held in LDS during attention
ATTN_TK_MAX = 64  # max keys per attention tile (MK_ATTN_TK_MAX)


def attn_keys_per_tile(head_dim: int) -> int:
    return min(PAGE_BYTES // (2 * head_dim), ATTN_TK_MAX)


def lm_candidates_needed(vocab: int, lm_rows: int) -> Optional[int]:
    """Smallest K_b for which the LM-head candidates can hold the global top min(K_cap, V)
    (SAMPLE refuses smaller pools), or None if no K_b <= K_cap works."""
    nb = math.ceil(vocab / lm_rows)
    last = vocab - (nb - 1) * lm_rows
    want = min(LM_CANDIDATES_CAP, vocab)
    for kb in range(1, LM_CANDIDATES_CAP + 1):
        if (nb - 1) * min(kb, lm_rows) + min(kb, last) >= want:
            return kb
    return None
ALIGN_ELEMS = 8  # 16-byte alignment of fp16 rows / K ranges (vectorized loads)
NUM_PAGES = 6  # LDS page ring (MK_NUM_PAGES)
BLOCK_THREADS = 256  # MK_BLOCK_THREADS
MAX_GROUP = 16  # query heads per KV head (MK_MAX_GROUP)
ATTN_MAX_OUT = 4 * BLOCK_THREADS  # group_size * head_dim outputs held in registers by ATTN_PARTIAL
SAMPLE_POOL_CAP = NUM_PAGES * PAGE_BYTES // 8  # (value, index) candidates SAMPLE holds in the page ring
DEFAULT_LM_CANDIDATES = 16  # K_b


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
        for name in ("hidden", "intermediate", "head_dim"):
            if getattr(self, name) % ALIGN_ELEMS:
                raise ValueError(f"{name} must be a multiple of {ALIGN_ELEMS} (16-byte fp16 rows)")
        if self.hidden > ACT_FP16_CAPACITY:
            raise ValueError(f"hidden={self.hidden} exceeds the LDS activation region "
                             f"({ACT_FP16_CAPACITY} fp16); raise MK_ACT_BYTES")
        if self.head_dim > MAX_INSTR_ROWS:
            raise ValueError("head_dim too large for one QKV instruction")
        keys_per_tile = attn_keys_per_tile(self.head_dim)
        if self.group_size * keys_per_tile > ATTN_SCORE_CAP:
            raise ValueError(f"group_size*keys_per_tile={self.group_size * keys_per_tile} exceeds "
                             f"the attention score buffer ({ATTN_SCORE_CAP})")
        if self.group_size > MAX_GROUP:
            raise ValueError(f"group_size={self.group_size} exceeds MK_MAX_GROUP={MAX_GROUP}")
        if self.group_size * self.head_dim > ATTN_MAX_OUT:
            raise ValueError(f"group_size*head_dim={self.group_size * self.head_dim} exceeds {ATTN_MAX_OUT}")
        if self.group_size * self.head_dim * 4 + 4 * self.head_dim > ACT_REGION_BYTES:
            raise ValueError("query heads of one KV group do not fit the LDS activation region")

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
    lm_candidates: Optional[int] = None  # K_b (DESIGN §13); None = auto (>= 16, enough for top-K_cap)
    deterministic: bool = False  # no split-K atomics (O and down use one chunk)
    interleave: bool = False  # interleave stage ranks; no gain in the simulator with "nondelay"
    blocks_per_worker: float = 2.0  # target instructions per worker per stage
    row_align: int = 16
    # Alignment of every K range an instruction starts at (split-K chunks of O and down).
    # 8 for fp16 (16-byte rows); the quantization group (32) when any matrix is quantized.
    k_align: int = ALIGN_ELEMS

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
        if o_chunks > 1 and (dims.group_size * dims.head_dim) % self.k_align:
            # O-projection chunks follow KV groups; they must start on a quantization group.
            o_chunks = next((c for c in range(dims.n_kv_heads, 0, -1)
                            if dims.n_kv_heads % c == 0
                            and (dims.n_kv_heads // c * dims.group_size * dims.head_dim) % self.k_align == 0), 1)
        o_rows = min(self.o_rows or rows_for(dims.hidden, math.ceil(target / o_chunks)), MAX_INSTR_ROWS)

        # gate and up rows of one block are both held in the LDS output buffer
        gu_rows = min(self.gu_rows or rows_for(dims.intermediate, target), MAX_INSTR_ROWS // 2)

        if self.deterministic:
            down_chunks_req = 1
        else:
            down_chunks_req = self.down_chunks or max(1, min(8, dims.intermediate // 1024))
        # Chunk size: a multiple of gu_rows, so each GATE_UP block maps to exactly one chunk.
        # A chunk need not fit the LDS activation region: the kernel walks an instruction's K
        # range through that region in ACT_FP16_CAPACITY-sized pieces (DESIGN §12). In split-K
        # mode we still prefer chunks that fit, so each chunk's input is loaded only once.
        ka = self.k_align
        if ka < 1 or ka % ALIGN_ELEMS:
            raise ValueError(f"k_align={ka} must be a positive multiple of {ALIGN_ELEMS}")
        for name, v in (("hidden", dims.hidden), ("intermediate", dims.intermediate), ("q_dim", dims.q_dim)):
            if v % ka:
                raise ValueError(f"{name}={v} is not a multiple of k_align={ka} (quantization group)")
        # A K chunk is a multiple of gu_rows (one GATE_UP block per chunk) and of k_align.
        step = gu_rows * ka // math.gcd(gu_rows, ka)
        k_chunk = math.ceil(dims.intermediate / down_chunks_req)
        k_chunk = math.ceil(k_chunk / step) * step
        if not self.deterministic and self.down_chunks is None:
            while k_chunk > ACT_FP16_CAPACITY and k_chunk > step:
                down_chunks_req += 1
                k_chunk = math.ceil(math.ceil(dims.intermediate / down_chunks_req) / step) * step
        down_chunks = math.ceil(dims.intermediate / k_chunk)
        down_rows = min(self.down_rows or rows_for(dims.hidden, math.ceil(target / down_chunks)), MAX_INSTR_ROWS)

        lm_rows = min(self.lm_rows or rows_for(dims.vocab, max(1, int(round(1.5 * target))), 64), MAX_INSTR_ROWS)
        # ATTN_REDUCE keeps group_size * n_splits merge weights in the LDS score buffer.
        max_splits = min(64, ATTN_SCORE_CAP // dims.group_size)
        attn_splits = self.attn_splits or max(1, min(max_splits, W // dims.n_kv_heads))
        if not 1 <= attn_splits <= max_splits:
            raise ValueError(f"attn_splits={attn_splits} must be in [1, {max_splits}]")
        if self.lm_candidates is not None and not 1 <= self.lm_candidates <= LM_CANDIDATES_CAP:
            raise ValueError(f"lm_candidates must be in [1, {LM_CANDIDATES_CAP}]")
        for name, v in (("o_rows", o_rows), ("down_rows", down_rows), ("lm_rows", lm_rows)):
            if not 1 <= v <= MAX_INSTR_ROWS:
                raise ValueError(f"{name}={v} must be in [1, {MAX_INSTR_ROWS}]")
        if not 1 <= gu_rows <= MAX_INSTR_ROWS // 2:
            raise ValueError(f"gu_rows={gu_rows} must be in [1, {MAX_INSTR_ROWS // 2}]")
        n_lm_blocks = math.ceil(dims.vocab / lm_rows)
        need_kb = lm_candidates_needed(dims.vocab, lm_rows)
        if need_kb is None:
            raise ValueError(f"lm_rows={lm_rows}: no K_b <= {LM_CANDIDATES_CAP} gives SAMPLE enough candidates")
        lm_candidates = self.lm_candidates if self.lm_candidates is not None else max(DEFAULT_LM_CANDIDATES, need_kb)
        if lm_candidates < need_kb:
            raise ValueError(f"lm_candidates={lm_candidates} < {need_kb}: the candidates cannot hold the "
                             f"global top {min(LM_CANDIDATES_CAP, dims.vocab)}")
        if n_lm_blocks * lm_candidates > SAMPLE_POOL_CAP:
            raise ValueError(f"{n_lm_blocks} LM blocks x {lm_candidates} candidates exceed the "
                             f"SAMPLE pool ({SAMPLE_POOL_CAP}); raise lm_rows or lower lm_candidates")
        if gu_rows % ALIGN_ELEMS or k_chunk % ALIGN_ELEMS:
            raise ValueError("gu_rows and the down-proj K chunk must be multiples of 8 (16-byte alignment)")
        return ResolvedConfig(
            num_workers=W, qkv_rows=qkv_rows, o_rows=o_rows, o_chunks=o_chunks, gu_rows=gu_rows,
            down_rows=down_rows, down_chunks=down_chunks, down_k_chunk=k_chunk, lm_rows=lm_rows,
            attn_splits=attn_splits, lm_candidates=lm_candidates,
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
