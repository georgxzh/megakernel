"""Pure-Python mirrors of the device algorithms in hip/ (standard library only).

The HIP code cannot be run in this phase. These functions copy its *logic* step by step
(same orders, same tie rules, same integer arithmetic) so the algorithms can be tested now
(tests/unit/test_kernel_logic.py). Floating point is Python double unless noted; the device
uses fp32, so these mirrors check logic, not bit-exact numerics.

Mirrored:
  * Philox4x32-10 and the uniform draw            (hip/include/mk_select.h)
  * float key map, radix select, top-K selection  (mk_select.h)
  * LM_HEAD candidates and the SAMPLE pipeline     (mk_ops_head.h)
  * matvec / attention tile streams               (mk_stream.h, mk_matvec.h)
  * the LDS page ring protocol                    (mk_stream.h)
  * pair-interleaved RoPE                          (mk_ops_attn.h, loader in Phase 5)
  * split attention with online softmax + merge   (mk_ops_attn.h)
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .quant import formats as _qf
from .sched.config import (ACT_REGION_BYTES, NUM_PAGES, PAGE_BYTES, SAMPLE_POOL_CAP, LM_CANDIDATES_CAP,
                           attn_keys_per_tile)

U32 = 0xFFFFFFFF

# ---------------------------------------------------------------------------------------
# Philox4x32-10
# ---------------------------------------------------------------------------------------
_M0, _M1, _W0, _W1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85


def philox4x32_10(ctr: Sequence[int], key: Sequence[int]) -> Tuple[int, int, int, int]:
    x, y, z, w = (c & U32 for c in ctr)
    k0, k1 = key[0] & U32, key[1] & U32
    for _ in range(10):
        p0 = _M0 * x
        p1 = _M1 * z
        hi0, lo0 = p0 >> 32, p0 & U32
        hi1, lo1 = p1 >> 32, p1 & U32
        x, y, z, w = hi1 ^ y ^ k0, lo1, hi0 ^ w ^ k1, lo0
        k0 = (k0 + _W0) & U32
        k1 = (k1 + _W1) & U32
    return x, y, z, w


def uniform01(seed: int, step: int) -> float:
    r = philox4x32_10((step & U32, 0, 0, 0), (seed & U32, (seed >> 32) & U32))
    return (r[0] >> 8) * (1.0 / 16777216.0)


# ---------------------------------------------------------------------------------------
# float32 helpers and the order-preserving key
# ---------------------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & U32))[0]


def float_key(x: float) -> int:
    u = f32_bits(x)
    return (~u & U32) if (u & 0x80000000) else (u | 0x80000000)


def key_float(k: int) -> float:
    u = (k & 0x7FFFFFFF) if (k & 0x80000000) else (~k & U32)
    return bits_f32(u)


# ---------------------------------------------------------------------------------------
# Radix select and top-K (mk_select.h)
# ---------------------------------------------------------------------------------------
def find_digit_lanes(hist: Sequence[int], k: int, wave: int) -> Tuple[int, int]:
    """The wave-0 search of mk_radix_kth: lane L owns bins 255-(L*BPL+q); exclusive scan of
    per-lane sums gives the count in higher bins. Returns (digit, k - count_above)."""
    bpl = 256 // wave
    local = [sum(hist[255 - (lane * bpl + q)] for q in range(bpl)) for lane in range(wave)]
    found = []
    excl = 0
    for lane in range(wave):
        cum = excl
        for q in range(bpl):
            b = 255 - (lane * bpl + q)
            c = hist[b]
            if cum < k <= cum + c:
                found.append((b, k - cum))
            cum += c
        excl += local[lane]
    if len(found) != 1:
        raise AssertionError(f"digit search found {len(found)} bins")
    return found[0]


def radix_kth(keys: Sequence[int], K: int, wave: int = 32) -> Tuple[int, int]:
    """(threshold key T = K-th largest, number of elements == T inside the top K)."""
    if not 1 <= K <= len(keys):
        raise ValueError("need 1 <= K <= n")
    prefix = mask = 0
    k = K
    for p in range(4):
        shift = 24 - 8 * p
        hist = [0] * 256
        for key in keys:
            if key & mask == prefix:
                hist[(key >> shift) & 255] += 1
        digit, k = find_digit_lanes(hist, k, wave)
        prefix |= digit << shift
        mask |= 255 << shift
    return prefix, k


def select_topk(keys: Sequence[int], idxs: Sequence[int], K: int, wave: int = 32) -> List[Tuple[int, int]]:
    """Top K as (key, index), sorted key desc / index asc. Ties at the threshold are taken in
    element order, as the ordered compaction of mk_select_topk does."""
    thr, need = radix_kth(keys, K, wave)
    gt = [(k, i) for k, i in zip(keys, idxs) if k > thr]
    eq = [(k, i) for k, i in zip(keys, idxs) if k == thr][:need]
    sel = gt + eq
    assert len(sel) == K
    sel.sort(key=lambda t: (-t[0], t[1]))
    return sel


# ---------------------------------------------------------------------------------------
# LM_HEAD candidates and SAMPLE (mk_ops_head.h)
# ---------------------------------------------------------------------------------------
NEG_INF = float("-inf")


def lm_head_candidates(block_logits: Sequence[float], row_start: int, kb: int) -> List[Tuple[float, int]]:
    rc = len(block_logits)
    K = min(kb, rc)
    sel = select_topk([float_key(v) for v in block_logits], [row_start + i for i in range(rc)], K)
    out = [(key_float(k), i) for k, i in sel]
    return out + [(NEG_INF, -1)] * (kb - K)


@dataclass
class SampleTrace:
    thr0: int
    saturated: List[int]
    pool_size: int
    top: List[Tuple[float, int]]


def sample_topk(logits: Sequence[float], block_rows: int, kb: int, k_cap: int = LM_CANDIDATES_CAP,
                pool_cap: int = SAMPLE_POOL_CAP) -> SampleTrace:
    """Steps 1-5 of mk_op_sample: the exact global top-K_cap from block candidates."""
    V = len(logits)
    nb = math.ceil(V / block_rows)
    if nb * kb > pool_cap:
        raise ValueError("pool overflow")
    cand: List[Tuple[float, int]] = []
    for b in range(nb):
        cand += lm_head_candidates(logits[b * block_rows:(b + 1) * block_rows], b * block_rows, kb)
    pkey = [0 if i < 0 else float_key(v) for v, i in cand]
    pidx = [i for _, i in cand]
    last_rows = V - (nb - 1) * block_rows
    nvalid = (nb - 1) * min(kb, block_rows) + min(kb, last_rows)
    K = min(k_cap, V)
    if nvalid < K:  # the scheduler picks K_b so this never happens (config.lm_candidates_needed)
        raise ValueError(f"{nvalid} candidates cannot hold the top {K}")
    thr0, _ = radix_kth(pkey, K)
    sat = [b for b in range(nb) if kb < min(block_rows, V - b * block_rows) and pkey[b * kb + kb - 1] > thr0]
    if sat:
        satset = set(sat)
        nk, ni = [], []
        for pos, (k, i) in enumerate(zip(pkey, pidx)):
            if k != 0 and k >= thr0 and pos // kb not in satset:
                nk.append(k)
                ni.append(i)
        for b in sorted(sat):
            row0 = b * block_rows
            for r in range(min(block_rows, V - row0)):
                k = float_key(logits[row0 + r])
                if k != 0 and k >= thr0 and len(nk) < pool_cap:
                    nk.append(k)
                    ni.append(row0 + r)
        pkey, pidx = nk, ni
    top = [(key_float(k), i) for k, i in select_topk(pkey, pidx, K)]
    return SampleTrace(thr0, sat, len(pkey), top)


def sample_from_sorted(top: Sequence[Tuple[float, int]], temperature: float, top_k: int, top_p: float,
                       u: float, greedy: bool = False) -> int:
    """Step 6 of mk_op_sample (thread 0)."""
    K = len(top)
    if greedy or not temperature > 0.0:
        return top[0][1]
    kk = K if (top_k == 0 or top_k > K) else top_k
    z0 = top[0][0] / temperature
    e = [math.exp(top[i][0] / temperature - z0) for i in range(kk)]
    Z = sum(e)
    cut = kk
    if top_p < 1.0:
        cum = 0.0
        for i in range(kk):
            cum += e[i] / Z
            if cum >= top_p:
                cut = i + 1
                break
    mass = sum(e[:cut])
    target = u * mass
    acc = 0.0
    tok = top[cut - 1][1]
    for i in range(cut):
        acc += e[i]
        if acc > target:
            tok = top[i][1]
            break
    return tok


def kept_distribution(top: Sequence[Tuple[float, int]], temperature: float, top_k: int, top_p: float) -> Dict[int, float]:
    """The distribution sample_from_sorted draws from (for comparison with HF warpers)."""
    K = len(top)
    kk = K if (top_k == 0 or top_k > K) else top_k
    z0 = top[0][0] / temperature
    e = [math.exp(top[i][0] / temperature - z0) for i in range(kk)]
    Z = sum(e)
    cut = kk
    if top_p < 1.0:
        cum = 0.0
        for i in range(kk):
            cum += e[i] / Z
            if cum >= top_p:
                cut = i + 1
                break
    mass = sum(e[:cut])
    return {top[i][1]: e[i] / mass for i in range(cut)}


# ---------------------------------------------------------------------------------------
# Tile streams (mk_stream.h / mk_matvec.h)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelGeom:
    wave: int = 32
    block_threads: int = 256
    page_bytes: int = PAGE_BYTES
    num_pages: int = NUM_PAGES
    act_bytes: int = ACT_REGION_BYTES

    @property
    def kt(self) -> int:
        return self.wave * 8

    @property
    def rpt(self) -> int:
        return self.page_bytes // (self.kt * 2)

    @property
    def act_piece(self) -> int:
        return ((self.act_bytes // 2) // self.kt) * self.kt


@dataclass
class MvJob:
    segs: List[Tuple[int, int]]  # (row0, nrows) per segment
    k0: int
    kn: int
    geom: KernelGeom
    fmt: str = "fp16"  # "fp16", "int8" or "int4" (job.kt / job.rpt as in mk_make_job)

    @property
    def kt(self) -> int:
        return self.geom.kt if self.fmt == "fp16" else _qf.QKT

    @property
    def rpt(self) -> int:
        return self.geom.rpt if self.fmt == "fp16" else _qf.get_format(self.fmt).rows_per_tile

    @property
    def rg(self) -> List[int]:
        return [math.ceil(n / self.rpt) for _, n in self.segs]

    @property
    def npieces(self) -> int:
        return math.ceil(self.kn / self.geom.act_piece)

    @property
    def full_kt(self) -> int:
        return self.geom.act_piece // self.kt

    @property
    def last_kt(self) -> int:
        return math.ceil((self.kn - (self.npieces - 1) * self.geom.act_piece) / self.kt)

    @property
    def n_tiles(self) -> int:
        return sum(self.rg) * ((self.npieces - 1) * self.full_kt + self.last_kt)


MvTile = Tuple[int, int, int, int, int]  # (seg, row0, nrows, k_base, k_len)


def mv_tile(job: MvJob, t: int) -> MvTile:
    """mk_mv_pos + mk_job_tile (matvec branch)."""
    g = job.geom
    rg = job.rg
    rg_total = sum(rg)
    per_full = rg_total * job.full_kt
    piece = min(t // per_full, job.npieces - 1)
    rem = t - piece * per_full
    ktp = job.last_kt if piece == job.npieces - 1 else job.full_kt
    rgi = rem // ktp
    kt = rem - rgi * ktp
    seg = 0 if rgi < rg[0] else 1
    rgs = rgi - (rg[0] if seg else 0)
    kb = job.k0 + piece * g.act_piece + kt * job.kt
    row0, nrows = job.segs[seg]
    R = job.rpt
    return (seg, row0 + rgs * R, min(R, nrows - rgs * R), kb, min(job.kt, job.k0 + job.kn - kb))


def mv_consume_order(job: MvJob) -> List[MvTile]:
    """The nested loops of mk_matvec (piece -> segment -> row group -> k tile)."""
    g = job.geom
    out = []
    for piece in range(job.npieces):
        kp0 = job.k0 + piece * g.act_piece
        kpn = min(g.act_piece, job.k0 + job.kn - kp0)
        nkt = math.ceil(kpn / job.kt)
        R = job.rpt
        for seg, (row0, nrows) in enumerate(job.segs):
            for rgs in range(math.ceil(nrows / R)):
                for kt in range(nkt):
                    kb = kp0 + kt * job.kt
                    out.append((seg, row0 + rgs * R, min(R, nrows - rgs * R), kb, min(job.kt, kp0 + kpn - kb)))
    return out


# ---------------------------------------------------------------------------------------
# Quantized tiles (mk_quant.h / mk_stream.h / mk_matvec.h)
# ---------------------------------------------------------------------------------------
def _h16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _h16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def bytes01_h2(u: int) -> int:
    return (u & 0xFF) | ((u & 0xFF00) << 8) | 0x64006400


def bytes23_h2(u: int) -> int:
    return ((u >> 16) & 0xFF) | ((u >> 8) & 0xFF0000) | 0x64006400


def q_sub(h2: int, off: float) -> int:
    """mk_q_sub: packed fp16 subtract of 1024 + off (exact for these integers)."""
    o = 1024.0 + off
    lo = _h16_bits(_h16(h2) - o)
    hi = _h16_bits(_h16(h2 >> 16) - o)
    return lo | (hi << 16)


def dot2(a: int, b: int, acc: float) -> float:
    """mk_dot2 fallback semantics: two fp32 FMAs (the fdot2 instruction may round once)."""
    acc = f32(acc + _h16(a) * _h16(b))
    return f32(acc + _h16(a >> 16) * _h16(b >> 16))


def q8_dot16(q: bytes, x: Sequence[int]) -> float:
    """mk_q8_dot16: one 16-byte int8 chunk, x = 8 half2 words."""
    acc = 0.0
    for i in range(4):
        u = int.from_bytes(q[4 * i:4 * i + 4], "little") ^ 0x80808080
        acc = dot2(q_sub(bytes01_h2(u), 128.0), x[2 * i], acc)
        acc = dot2(q_sub(bytes23_h2(u), 128.0), x[2 * i + 1], acc)
    return acc


def q4_dot32(q: bytes, x: Sequence[int]) -> float:
    """mk_q4_dot32: one 16-byte int4 chunk (a whole group), x = 16 half2 words."""
    acc = 0.0
    for i in range(4):
        w = int.from_bytes(q[4 * i:4 * i + 4], "little")
        lo, hi = w & 0x0F0F0F0F, (w >> 4) & 0x0F0F0F0F
        acc = dot2(q_sub(bytes01_h2(lo), 8.0), x[2 * i], acc)
        acc = dot2(q_sub(bytes23_h2(lo), 8.0), x[2 * i + 1], acc)
        acc = dot2(q_sub(bytes01_h2(hi), 8.0), x[8 + 2 * i], acc)
        acc = dot2(q_sub(bytes23_h2(hi), 8.0), x[9 + 2 * i], acc)
    return acc


def halves_to_words(xs: Sequence[float]) -> List[int]:
    """fp16 values (already representable) -> half2 words, element 2i in the low half."""
    return [_h16_bits(xs[2 * i]) | (_h16_bits(xs[2 * i + 1]) << 16) for i in range(len(xs) // 2)]


def quant_tile_page(qm, row0: int, nrows: int, kb: int, klen: int) -> Tuple[List[bytes], List[int]]:
    """The LDS page image of one quantized tile, as mk_tile_load + mk_ring_commit build it:
    (data chunks of rpt rows x dchunks, zero outside the valid rows/columns; scales rpt x 8)."""
    fmt = qm.fmt
    R, dch = fmt.rows_per_tile, fmt.chunks_per_tile_row
    rb = qm.k * fmt.bits // 8
    ng = qm.k // _qf.QGROUP
    vch = klen * fmt.bits // 128
    chunks, scales = [], []
    for r in range(R):
        for c in range(dch):
            if r < nrows and c < vch:
                off = (row0 + r) * rb + kb * fmt.bits // 8 + 16 * c
                chunks.append(qm.data[off:off + 16])
            else:
                chunks.append(bytes(16))
    for r in range(R):
        for gi in range(_qf.GROUPS_PER_TILE):
            if r < nrows and gi < klen // _qf.QGROUP:
                scales.append(struct.unpack_from("<H", qm.scales, 2 * ((row0 + r) * ng + kb // _qf.QGROUP + gi))[0])
            else:
                scales.append(0)
    return chunks, scales


def quant_tile_rows(qm, page: Tuple[List[bytes], List[int]], act_tile: Sequence[float]) -> List[float]:
    """mk_matvec_quant_piece for one tile: per-row sums of scale * chunk dot, act_tile =
    the 256 activations of this k tile (zero padded)."""
    fmt = qm.fmt
    R, dch = fmt.rows_per_tile, fmt.chunks_per_tile_row
    epc = _qf.QKT // dch
    chunks, scales = page
    words = halves_to_words(act_tile)
    out = []
    for r in range(R):
        acc = 0.0
        for c in range(dch):
            q = chunks[r * dch + c]
            x = words[c * epc // 2:(c + 1) * epc // 2]
            part = q8_dot16(q, x) if fmt.bits == 8 else q4_dot32(q, x)
            s = _h16(scales[r * _qf.GROUPS_PER_TILE + (c >> 1 if fmt.bits == 8 else c)])
            acc += s * part
        out.append(acc)
    return out


@dataclass
class AttnJob:
    a: int
    b: int
    pend: int
    tk: int
    has_cur: bool

    @property
    def n_tiles(self) -> int:
        return 2 * math.ceil((self.pend - self.a) / self.tk) if self.pend > self.a else 0


def attn_job(pos: int, split: int, n_splits: int, head_dim: int) -> AttnJob:
    n = pos + 1
    chunk = math.ceil(n / n_splits)
    a = min(split * chunk, n)
    b = min(a + chunk, n)
    pend = min(b, pos)
    return AttnJob(a, b, pend, attn_keys_per_tile(head_dim), a <= pos < b)


def attn_tile(job: AttnJob, t: int) -> Tuple[str, int, int]:
    """(K or V, first key, keys)."""
    k0 = job.a + (t >> 1) * job.tk
    return ("V" if t & 1 else "K", k0, min(job.tk, job.pend - k0))


# ---------------------------------------------------------------------------------------
# The page ring (mk_stream.h): an executable model of issue / commit / step / wait
# ---------------------------------------------------------------------------------------
class RingViolation(AssertionError):
    pass


class RingModel:
    """Tracks page slots and register stages exactly as the device code does, and checks:
    a slot is only overwritten after its previous tile was released, every consumed tile is
    resident in its slot, and tiles are consumed in (instruction, tile) order."""

    def __init__(self, tiles_per_ins: Sequence[int], num_pages: int = NUM_PAGES, reg_stages: int = 2,
                 eager_step_commit: bool = False):
        # eager_step_commit: commit every loaded stage in each step (the device commits only the
        # tile about to be computed). The slack page of the FIFO rule is what keeps that safe.
        self.eager = eager_step_commit
        self.n = list(tiles_per_ins) + [0]  # trailing END
        self.P = num_pages
        self.R = reg_stages
        self.exec_ins = 0
        self.iss_ins = 0
        self.iss_tile = 0
        self.issued = 0
        self.cons = 0
        self.stage: List[Optional[int]] = [None] * reg_stages
        self.stage_tag: List[Optional[Tuple[int, int]]] = [None] * reg_stages
        self.slot: List[Optional[Tuple[int, Tuple[int, int]]]] = [None] * num_pages  # (seq, (ins, tile))
        self.max_in_flight = 0
        self.busy_reader: Optional[int] = None  # seq whose compute may still be running (no barrier yet)

    # --- cursor / issue ---
    def cursor(self):
        while self.iss_tile >= self.n[self.iss_ins]:
            nxt = self.iss_ins + 1
            if nxt > self.exec_ins + 1 or nxt >= len(self.n) - 1:
                return
            self.iss_ins, self.iss_tile = nxt, 0

    def room(self) -> bool:
        return self.issued + 2 <= self.cons + self.P and self.iss_tile < self.n[self.iss_ins]

    def issue(self, advance: bool = True):
        if advance:
            self.cursor()
        for st in range(self.R):
            if self.stage[st] is None and self.room():
                self.stage[st] = self.issued
                self.stage_tag[st] = (self.iss_ins, self.iss_tile)
                self.issued += 1
                self.iss_tile += 1
        self.max_in_flight = max(self.max_in_flight, sum(s is not None for s in self.stage))

    def commit(self, st: int, phase: str):
        seq = self.stage[st]
        slot = seq % self.P
        old = self.slot[slot]
        if old is not None:
            old_seq = old[0]
            # released: compute of old_seq finished, i.e. a barrier happened after it began
            if old_seq >= self.cons:
                raise RingViolation(f"slot {slot} overwritten by {seq} before tile {old_seq} was consumed")
            if phase == "step" and old_seq == self.cons - 1:
                raise RingViolation(f"slot {slot} overwritten by {seq} while tile {old_seq} may be read")
        self.slot[slot] = (seq, self.stage_tag[st])
        self.stage[st] = None
        self.stage_tag[st] = None

    # --- consumer ---
    def step(self, expect: Tuple[int, int]):
        self.issue()
        for st in range(self.R):
            if self.stage[st] is not None and (self.eager or self.stage[st] == self.cons):
                self.commit(st, "step")
        self.issue(advance=False)
        got = self.slot[self.cons % self.P]
        if got is None or got[0] != self.cons:
            raise RingViolation(f"tile {self.cons} not resident at compute time")
        if got[1] != expect:
            raise RingViolation(f"consumed {got[1]}, expected {expect}")
        self.cons += 1

    def wait(self, pending_iterations: int):
        for it in range(pending_iterations + 1):
            self.issue()
            for st in range(self.R):
                if self.stage[st] is not None:
                    self.commit(st, "wait")

    def run(self, waits: Sequence[int]):
        for i, nt in enumerate(self.n[:-1]):
            self.exec_ins = i
            if waits[i] >= 0:  # -1: the instruction has no counter to wait on
                self.wait(waits[i])
            for t in range(nt):
                self.step((i, t))


# ---------------------------------------------------------------------------------------
# RoPE with pair-interleaved rows (mk_ops_attn.h)
# ---------------------------------------------------------------------------------------
def pair_interleave_perm(d: int) -> List[int]:
    """perm[r] = original row stored at permuted row r (loader layout, DESIGN §5)."""
    return [r // 2 if r % 2 == 0 else r // 2 + d // 2 for r in range(d)]


def rope_hf(x: Sequence[float], pos: int, inv_freq: Sequence[float]) -> List[float]:
    d = len(x)
    h = d // 2
    out = [0.0] * d
    for i in range(h):
        c, s = math.cos(pos * inv_freq[i]), math.sin(pos * inv_freq[i])
        out[i] = x[i] * c - x[i + h] * s
        out[i + h] = x[i + h] * c + x[i] * s
    return out


def rope_kernel_block(y_block: Sequence[float], off: int, d: int, pos: int, inv_freq: Sequence[float],
                      dst: List[float]):
    """Epilogue of mk_op_qkv_rope for one row block [off, off+rc) in permuted order."""
    for i in range(len(y_block) // 2):
        ip = off // 2 + i
        c, s = math.cos(pos * inv_freq[ip]), math.sin(pos * inv_freq[ip])
        x1, x2 = y_block[2 * i], y_block[2 * i + 1]
        dst[ip] = x1 * c - x2 * s
        dst[ip + d // 2] = x2 * c + x1 * s


# ---------------------------------------------------------------------------------------
# Split attention with online softmax (mk_ops_attn.h)
# ---------------------------------------------------------------------------------------
def attn_partial(q: Sequence[Sequence[float]], K: Sequence[Sequence[float]], V: Sequence[Sequence[float]],
                 pos: int, split: int, n_splits: int, scale: float) -> List[Tuple[List[float], float, float]]:
    """Per query head: (o unnormalized, m, l), processing tiles then the current key."""
    d = len(q[0])
    job = attn_job(pos, split, n_splits, d)
    gs = len(q)
    m = [NEG_INF] * gs
    l = [0.0] * gs
    o = [[0.0] * d for _ in range(gs)]

    def update(keys: List[int]):
        for h in range(gs):
            sc = [scale * sum(q[h][j] * K[k][j] for j in range(d)) for k in keys]
            m_new = max(m[h], max(sc))
            p = [math.exp(s - m_new) for s in sc]
            alpha = math.exp(m[h] - m_new) if m[h] != NEG_INF else 0.0
            l[h] = l[h] * alpha + sum(p)
            m[h] = m_new
            for j in range(d):
                o[h][j] = o[h][j] * alpha + sum(p[t] * V[k][j] for t, k in enumerate(keys))

    for t in range(0, job.n_tiles, 2):
        _, k0, nk = attn_tile(job, t)
        update(list(range(k0, k0 + nk)))
    if job.has_cur:
        update([pos])
    return [(o[h], m[h], l[h]) for h in range(gs)]


def attn_reduce(parts: Sequence[Sequence[Tuple[List[float], float, float]]]) -> List[List[float]]:
    """parts[s][h] -> normalized output per head (log-sum-exp merge)."""
    gs = len(parts[0])
    d = len(parts[0][0][0])
    out = []
    for h in range(gs):
        M = max(parts[s][h][1] for s in range(len(parts)))
        w = [math.exp(parts[s][h][1] - M) if parts[s][h][1] != NEG_INF else 0.0 for s in range(len(parts))]
        L = sum(w[s] * parts[s][h][2] for s in range(len(parts)))
        out.append([sum(w[s] * parts[s][h][0][j] for s in range(len(parts))) / L for j in range(d)])
    return out
