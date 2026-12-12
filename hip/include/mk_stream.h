// megakernel: weight / KV tile streaming through the LDS page ring. UNTESTED ON GPU.
//
// DESIGN §12. Every instruction has a pure tile stream: tile(ins, t) for t = 0..n_tiles-1,
// computed only from the instruction words, read-only weights and KV rows < pos. Prefetching
// a tile therefore never needs a dependency to be met, so the ring keeps loading tiles while
// the worker waits on a counter, and runs ahead into the NEXT instruction while the current
// one computes.
//
// Data path (RDNA has no async global->LDS copy):
//     global --(16 B loads, MK_REG_STAGES tiles in flight)--> VGPRs --(ds_write)--> page slot
//
// All ring state is uniform across the workgroup (every thread computes the same values),
// so no LDS bookkeeping or atomics are needed. The page FIFO rule that makes reuse safe is:
//
//     a tile with sequence number w may be written to slot w % P only when w <= cons + P - 2,
//
// where `cons` is the number of tiles whose compute has started. Tile cons-1 may still be
// read by a slow wave (no barrier since its compute began), tile cons-2 was released by the
// barrier at the start of step cons-1. tests/unit/test_kernel_logic.py checks this rule.
#pragma once

#include "mk_quant.h"
#include "mk_sync.h"
#include "mk_util.h"

#define MK_STAGE_EMPTY 0xffffffffu

// ---------------------------------------------------------------------------------------
// Tile descriptors
// ---------------------------------------------------------------------------------------
struct MkTile {
  const char* src;        // first row in global memory
  uint32_t stride;        // bytes between consecutive rows in global memory
  uint32_t row_chunks;    // valid 16-byte chunks per row
  uint32_t nrows;         // valid rows
  uint32_t pitch_chunks;  // LDS row pitch in 16-byte chunks
  uint32_t data_chunks;   // page chunks holding data (MK_PAGE_CHUNKS for fp16 and KV tiles)
  // Quantized tiles only (sc == nullptr otherwise): fp16 scales of the tile's groups,
  // row r at sc + r * sc_stride, sc_groups valid groups per row (<= MK_QGPT). They go to
  // the page right after the data chunks, MK_QGPT per row.
  const uint16_t* sc;
  uint32_t sc_stride;     // halves between rows of the scale array
  uint32_t sc_groups;
};

#define MK_JOB_NONE 0u
#define MK_JOB_MATVEC 1u
#define MK_JOB_ATTN 2u
#define MK_JOB_BAD 3u  // unsupported / inconsistent weight format: no tiles, the op raises an error

// The tile stream of one instruction. Built by mk_make_job() both by the streamer (issue
// side) and by the op (consume side), so the two always agree on order and count.
struct MkJob {
  uint32_t kind;
  uint32_t n_tiles;
  // ---- matvec: up to two row segments of row-major matrices sharing one K range ----
  const char* w[2];              // data of each segment's matrix
  const uint16_t* sc[2];         // quantized formats: scale arrays (fp16 bits)
  uint32_t fmt;                  // MK_FMT_* (both segments share it)
  uint32_t kt, rpt;              // K elements and rows per tile (MK_KT/MK_RPT or MK_QKT/mk_q_rpt)
  uint32_t ld;                   // leading dimension (K elements) of both matrices
  uint32_t row0[2], nrows[2], yoff[2];
  uint32_t nseg;
  uint32_t k0, kn;               // K range [k0, k0 + kn)
  uint32_t rg[2];                // row groups (of MK_RPT rows) per segment
  uint32_t rg_total, npieces, full_kt, last_kt;
  // ---- attention: K/V tiles of keys [a, pend), plus the current key if has_cur ----
  const _Float16* kc;            // k_cache row 0 of (layer, kv_head)
  const _Float16* vc;
  uint32_t a, b, pend, tk, has_cur;
};

MK_DEV uint32_t mk_attn_tk(uint32_t d) { return mk_min(MK_PAGE_BYTES / (2u * d), MK_ATTN_TK_MAX); }

MK_DEV void mk_job_matvec(MkJob& j, uint32_t nseg) {
  j.kind = MK_JOB_MATVEC;
  j.nseg = nseg;
  j.rg[0] = mk_cdiv(j.nrows[0], j.rpt);
  j.rg[1] = nseg > 1 ? mk_cdiv(j.nrows[1], j.rpt) : 0u;
  j.rg_total = j.rg[0] + j.rg[1];
  j.npieces = mk_cdiv(j.kn, MK_ACT_PIECE);
  j.full_kt = MK_ACT_PIECE / j.kt;
  j.last_kt = mk_cdiv(j.kn - (j.npieces - 1u) * MK_ACT_PIECE, j.kt);
  j.n_tiles = j.rg_total * ((j.npieces - 1u) * j.full_kt + j.last_kt);
}

// Builds the job of `ins`. Reads only kernel args, instruction words and the layer table.
MK_DEV MkJob mk_make_job(const MkParams& p, const MkIns& ins) {
  MkJob j;
  j.kind = MK_JOB_NONE;
  j.n_tiles = 0;
  j.nseg = 0;
  const uint32_t op = mk_ins_op(ins);
  const uint32_t l = mk_ins_layer(ins);
  const uint32_t D = p.m.hidden, F = p.m.intermediate, d = p.m.head_dim;
  const MkMatrix* mat[2] = {nullptr, nullptr};
  j.yoff[0] = 0;
  j.yoff[1] = MK_YBUF_FLOATS / 2;
  switch (op) {
    case MK_OP_QKV_ROPE:
      mat[0] = &p.layers[l].qkv;
      j.ld = D; j.k0 = 0; j.kn = D;
      j.row0[0] = ins.w[MK_QKV_ROPE_ROW_START]; j.nrows[0] = ins.w[MK_QKV_ROPE_ROW_COUNT];
      break;
    case MK_OP_O_PROJ_RESID:
      mat[0] = &p.layers[l].o;
      j.ld = p.m.n_heads * d; j.k0 = ins.w[MK_O_PROJ_RESID_K_START]; j.kn = ins.w[MK_O_PROJ_RESID_K_COUNT];
      j.row0[0] = ins.w[MK_O_PROJ_RESID_ROW_START]; j.nrows[0] = ins.w[MK_O_PROJ_RESID_ROW_COUNT];
      break;
    case MK_OP_GATE_UP_SILU:
      mat[0] = &p.layers[l].gate; mat[1] = &p.layers[l].up;
      j.ld = D; j.k0 = 0; j.kn = D;
      j.row0[0] = j.row0[1] = ins.w[MK_GATE_UP_SILU_ROW_START];
      j.nrows[0] = j.nrows[1] = ins.w[MK_GATE_UP_SILU_ROW_COUNT];
      break;
    case MK_OP_DOWN_RESID:
      mat[0] = &p.layers[l].down;
      j.ld = F; j.k0 = ins.w[MK_DOWN_RESID_K_START]; j.kn = ins.w[MK_DOWN_RESID_K_COUNT];
      j.row0[0] = ins.w[MK_DOWN_RESID_ROW_START]; j.nrows[0] = ins.w[MK_DOWN_RESID_ROW_COUNT];
      break;
    case MK_OP_LM_HEAD:
      mat[0] = &p.lm_head;
      j.ld = D; j.k0 = 0; j.kn = D;
      j.row0[0] = ins.w[MK_LM_HEAD_ROW_START]; j.nrows[0] = ins.w[MK_LM_HEAD_ROW_COUNT];
      break;
    case MK_OP_ATTN_PARTIAL: {
      const uint32_t g = ins.w[MK_ATTN_PARTIAL_KV_HEAD], s = ins.w[MK_ATTN_PARTIAL_SPLIT];
      const uint32_t S = ins.w[MK_ATTN_PARTIAL_N_SPLITS];
      const uint32_t n = p.pos + 1u, chunk = mk_cdiv(n, S);
      j.a = mk_min(s * chunk, n);
      j.b = mk_min(j.a + chunk, n);
      j.pend = mk_min(j.b, p.pos);  // rows < pos were written by earlier launches: prefetchable
      j.has_cur = (j.a <= p.pos && p.pos < j.b) ? 1u : 0u;
      j.tk = mk_attn_tk(d);
      j.kc = reinterpret_cast<const _Float16*>(p.k_cache) + mk_kv_index(p, l, g, 0);
      j.vc = reinterpret_cast<const _Float16*>(p.v_cache) + mk_kv_index(p, l, g, 0);
      j.kind = MK_JOB_ATTN;
      j.n_tiles = j.pend > j.a ? 2u * mk_cdiv(j.pend - j.a, j.tk) : 0u;  // K tile, V tile, K, V, ...
      return j;
    }
    default:
      return j;
  }
  const uint32_t nseg = mat[1] ? 2u : 1u;
  const uint32_t fmt = mat[0]->fmt;
  const bool quant = mk_fmt_quantized(fmt);
  // Quantized K ranges start on a group (the scheduler's k_align, DESIGN §7a).
  bool ok = fmt == MK_FMT_FP16 || (quant && j.ld % MK_QGROUP == 0u && j.k0 % MK_QGROUP == 0u &&
                                   j.kn % MK_QGROUP == 0u);
  for (uint32_t s = 0; s < nseg; ++s) {
    ok = ok && mat[s]->fmt == fmt && (!quant || mat[s]->scale != nullptr);
    j.w[s] = reinterpret_cast<const char*>(mat[s]->w);
    j.sc[s] = reinterpret_cast<const uint16_t*>(mat[s]->scale);
  }
  if (!ok) {
    j.kind = MK_JOB_BAD;
    j.n_tiles = 0;
    return j;
  }
  j.fmt = fmt;
  j.kt = quant ? MK_QKT : MK_KT;
  j.rpt = quant ? mk_q_rpt(fmt) : MK_RPT;
  mk_job_matvec(j, nseg);
  return j;
}

// Matvec tile t, in the order: piece -> segment -> row group -> k tile (see mk_matvec.h).
struct MkMvPos {
  uint32_t piece, seg, rg, kt;
};
MK_DEV MkMvPos mk_mv_pos(const MkJob& j, uint32_t t) {
  MkMvPos q;
  const uint32_t per_full = j.rg_total * j.full_kt;
  q.piece = mk_min(t / per_full, j.npieces - 1u);
  const uint32_t rem = t - q.piece * per_full;
  const uint32_t ktp = (q.piece == j.npieces - 1u) ? j.last_kt : j.full_kt;
  const uint32_t rgi = rem / ktp;
  q.kt = rem - rgi * ktp;
  q.seg = rgi < j.rg[0] ? 0u : 1u;
  q.rg = rgi - (q.seg ? j.rg[0] : 0u);
  return q;
}

MK_DEV MkTile mk_job_tile(const MkParams& p, const MkJob& j, uint32_t t) {
  MkTile tl;
  if (j.kind == MK_JOB_MATVEC) {
    const MkMvPos q = mk_mv_pos(j, t);
    const uint32_t kb = j.k0 + q.piece * MK_ACT_PIECE + q.kt * j.kt;
    const uint32_t r0 = j.row0[q.seg] + q.rg * j.rpt;
    const uint32_t klen = mk_min(j.kt, j.k0 + j.kn - kb);
    tl.nrows = mk_min(j.rpt, j.nrows[q.seg] - q.rg * j.rpt);
    if (j.fmt == MK_FMT_FP16) {
      tl.src = j.w[q.seg] + (size_t(r0) * j.ld + kb) * 2u;
      tl.stride = j.ld * 2u;
      tl.row_chunks = klen / MK_CHUNK_HALVES;
      tl.pitch_chunks = MK_KT / MK_CHUNK_HALVES;
      tl.data_chunks = MK_PAGE_CHUNKS;
      tl.sc = nullptr;
      tl.sc_stride = tl.sc_groups = 0;
    } else {
      const uint32_t bits = mk_q_bits(j.fmt);
      const uint32_t row_bytes = j.ld * bits / 8u;
      tl.src = j.w[q.seg] + size_t(r0) * row_bytes + kb * bits / 8u;
      tl.stride = row_bytes;
      tl.row_chunks = klen * bits / 128u;
      tl.pitch_chunks = mk_q_dchunks(j.fmt);
      tl.data_chunks = j.rpt * tl.pitch_chunks;
      tl.sc_stride = j.ld / MK_QGROUP;
      tl.sc = j.sc[q.seg] + size_t(r0) * tl.sc_stride + kb / MK_QGROUP;
      tl.sc_groups = klen / MK_QGROUP;
    }
  } else {  // MK_JOB_ATTN
    const uint32_t d = p.m.head_dim;
    const uint32_t k0 = j.a + (t >> 1) * j.tk;
    tl.src = reinterpret_cast<const char*>(((t & 1u) ? j.vc : j.kc) + size_t(k0) * d);
    tl.stride = d * 2u;
    tl.row_chunks = d / MK_CHUNK_HALVES;
    tl.nrows = mk_min(j.tk, j.pend - k0);
    tl.pitch_chunks = d / MK_CHUNK_HALVES;
    tl.data_chunks = MK_PAGE_CHUNKS;
    tl.sc = nullptr;
    tl.sc_stride = tl.sc_groups = 0;
  }
  return tl;
}

// ---------------------------------------------------------------------------------------
// The ring
// ---------------------------------------------------------------------------------------
struct MkRegs {
  uint4 v[MK_REG_STAGES][MK_CHUNKS_PER_THREAD];
  uint32_t sc[MK_REG_STAGES][MK_QSC_PER_THREAD];  // fp16 scale bits of quantized tiles
};

struct MkRing {
  const MkIns* q;       // this worker's queue
  uint32_t qlen;        // instructions in the queue (the last one is END)
  uint32_t exec_ins;    // instruction being executed; the issue cursor may run 1 ahead
  uint32_t iss_ins;     // instruction whose tiles are being issued
  uint32_t iss_tile;    // next tile of iss_ins
  MkJob job;            // job of iss_ins
  uint32_t issued;      // sequence number of the next tile to issue
  uint32_t cons;        // tiles whose compute has started
  uint32_t stage_seq[MK_REG_STAGES];
  uint32_t stage_data[MK_REG_STAGES];  // page chunks the stage's data occupies
  uint32_t stage_nsc[MK_REG_STAGES];   // scales to store after the data (0: not quantized)
};

// Loads one instruction. The address is uniform, so readfirstlane keeps every word in SGPRs.
MK_DEV MkIns mk_load_ins(const MkIns* src) {
  MkIns ins;
  const uint32_t* w = reinterpret_cast<const uint32_t*>(src);
#pragma unroll
  for (int i = 0; i < MK_INSTR_WORDS; ++i) ins.w[i] = mk_uniform(w[i]);
  return ins;
}

MK_DEV void mk_ring_init(MkRing& r, const MkParams& p, const MkIns* q, uint32_t qlen) {
  r.q = q;
  r.qlen = qlen;
  r.exec_ins = 0;
  r.iss_ins = 0;
  r.iss_tile = 0;
  r.job = mk_make_job(p, mk_load_ins(q));
  r.issued = 0;
  r.cons = 0;
#pragma unroll
  for (int s = 0; s < MK_REG_STAGES; ++s) {
    r.stage_seq[s] = MK_STAGE_EMPTY;
    r.stage_data[s] = 0;
    r.stage_nsc[s] = 0;
  }
}

// Moves the issue cursor past exhausted instructions, at most one beyond exec_ins.
// Returns true if a tile is available to issue.
MK_DEV bool mk_ring_cursor(MkRing& r, const MkParams& p) {
  while (r.iss_tile >= r.job.n_tiles) {
    const uint32_t nxt = r.iss_ins + 1u;
    if (nxt > r.exec_ins + 1u || nxt >= r.qlen) return false;
    const MkIns ins = mk_load_ins(r.q + nxt);
    if (mk_ins_op(ins) == MK_OP_END) return false;
    r.iss_ins = nxt;
    r.iss_tile = 0;
    r.job = mk_make_job(p, ins);
  }
  return true;
}

// Page FIFO rule (see top of file) and a tile left in the cursor's current instruction.
MK_DEV bool mk_ring_room(const MkRing& r) {
  return r.issued + 2u <= r.cons + MK_NUM_PAGES && r.iss_tile < r.job.n_tiles;
}

// Global -> VGPR for one tile. Chunks outside the valid rows/columns become zero (and so do
// scales), so the compute loops never need ragged-edge checks: zero data times a zero scale
// or a zero-padded activation contributes nothing.
MK_DEV void mk_tile_load(const MkTile& t, uint4 (&v)[MK_CHUNKS_PER_THREAD], uint32_t (&sc)[MK_QSC_PER_THREAD]) {
#pragma unroll
  for (int c = 0; c < MK_CHUNKS_PER_THREAD; ++c) {
    const uint32_t chunk = threadIdx.x + uint32_t(c) * MK_BLOCK_THREADS;
    const uint32_t row = chunk / t.pitch_chunks;
    const uint32_t col = chunk - row * t.pitch_chunks;
    if (chunk < t.data_chunks && row < t.nrows && col < t.row_chunks) {
      v[c] = *reinterpret_cast<const uint4*>(t.src + size_t(row) * t.stride + col * 16u);  // weights: cached load
    } else {
      v[c] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
#pragma unroll
  for (int i = 0; i < MK_QSC_PER_THREAD; ++i) {
    const uint32_t s = threadIdx.x + uint32_t(i) * MK_BLOCK_THREADS;
    const uint32_t row = s / MK_QGPT, grp = s % MK_QGPT;
    sc[i] = (t.sc != nullptr && row < t.nrows && grp < t.sc_groups) ? uint32_t(t.sc[size_t(row) * t.sc_stride + grp])
                                                                     : 0u;
  }
}

MK_DEV void mk_ring_issue_into(MkRing& r, MkRegs& g, const MkParams& p, int st) {
  const MkTile t = mk_job_tile(p, r.job, r.iss_tile);
  mk_tile_load(t, g.v[st], g.sc[st]);
  r.stage_data[st] = t.data_chunks;
  r.stage_nsc[st] = t.sc != nullptr ? (t.data_chunks / t.pitch_chunks) * MK_QGPT : 0u;
  r.stage_seq[st] = r.issued;
  r.issued++;
  r.iss_tile++;
}

// Fill every empty register stage that the page rule allows. The cursor is advanced once per
// call (not per stage), which keeps the inlined copies of mk_make_job few; at an instruction
// boundary this may leave a stage empty until the next call.
MK_DEV void mk_ring_issue(MkRing& r, MkRegs& g, const MkParams& p, bool advance = true) {
  if (advance) mk_ring_cursor(r, p);
#pragma unroll
  for (int st = 0; st < MK_REG_STAGES; ++st) {
    if (r.stage_seq[st] == MK_STAGE_EMPTY && mk_ring_room(r)) mk_ring_issue_into(r, g, p, st);
  }
}

// VGPR -> LDS. The compiler inserts s_waitcnt vmcnt before the ds_write; loads of other
// stages stay in flight (verify in the ISA that it does not wait for vmcnt(0)).
// A quantized tile writes only its data chunks, then its scales behind them, so no two
// threads write the same bytes of the page.
MK_DEV void mk_ring_commit(MkLds& s, MkRing& r, MkRegs& g, int st) {
  uint4* page = mk_page4(s, r.stage_seq[st] % MK_NUM_PAGES);
  const uint32_t nd = r.stage_data[st], nsc = r.stage_nsc[st];
#pragma unroll
  for (int c = 0; c < MK_CHUNKS_PER_THREAD; ++c) {
    const uint32_t idx = threadIdx.x + uint32_t(c) * MK_BLOCK_THREADS;
    if (idx < nd) page[idx] = g.v[st][c];
  }
  if (nsc != 0u) {
    uint16_t* ps = reinterpret_cast<uint16_t*>(page + nd);
#pragma unroll
    for (int i = 0; i < MK_QSC_PER_THREAD; ++i) {
      const uint32_t idx = threadIdx.x + uint32_t(i) * MK_BLOCK_THREADS;
      if (idx < nsc) ps[idx] = uint16_t(g.sc[st][i]);
    }
  }
  r.stage_seq[st] = MK_STAGE_EMPTY;
}

MK_DEV void mk_ring_commit_all(MkLds& s, MkRing& r, MkRegs& g) {
#pragma unroll
  for (int st = 0; st < MK_REG_STAGES; ++st)
    if (r.stage_seq[st] != MK_STAGE_EMPTY) mk_ring_commit(s, r, g, st);
}

// One consumer step: make tile `cons` resident, barrier, run compute(page), advance.
// Software pipeline: issue -> commit the stage holding `cons` -> re-issue into the freed
// stage -> barrier -> compute. Up to MK_REG_STAGES tiles stay in flight during compute.
template <class F>
MK_DEV void mk_ring_step(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, F&& compute) {
  mk_ring_issue(r, g, p);
#pragma unroll
  for (int st = 0; st < MK_REG_STAGES; ++st)
    if (r.stage_seq[st] == r.cons) mk_ring_commit(s, r, g, st);
  mk_ring_issue(r, g, p, /*advance=*/false);
  // SYNC POINT (LDS): page `cons` is written by all threads; every wave finished reading
  // page cons-2 (which the next commit may overwrite).
  __syncthreads();
  compute(mk_page_h(s, r.cons % MK_NUM_PAGES));
  r.cons++;
}

// ---------------------------------------------------------------------------------------
// Waiting on counters while streaming tiles (DESIGN §8, §12)
// ---------------------------------------------------------------------------------------
#define MK_WAIT_PENDING 0u
#define MK_WAIT_READY 1u
#define MK_WAIT_ABORT 2u

// Waits until both counters of `ins` reach epoch*count. While waiting, the ring keeps
// loading tiles (of this instruction and the next). Returns false if the grid aborted.
// Must be called by all threads.
MK_DEV bool mk_wait_streaming(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t c0 = ins.w[MK_W_WAIT0_CTR], c1 = ins.w[MK_W_WAIT1_CTR];
  if (c0 == MK_NO_COUNTER && c1 == MK_NO_COUNTER) return true;
  const uint32_t t0 = p.epoch * ins.w[MK_W_WAIT0_COUNT];
  const uint32_t t1 = p.epoch * ins.w[MK_W_WAIT1_COUNT];
  uint64_t start = 0;
  uint32_t status = MK_WAIT_PENDING;
  for (uint32_t it = 0;; ++it) {
    mk_ring_issue(r, g, p);  // loads stay in flight while thread 0 polls
    bool busy = false;  // tiles in flight: poll once, then commit them
#pragma unroll
    for (int st = 0; st < MK_REG_STAGES; ++st) busy = busy || r.stage_seq[st] != MK_STAGE_EMPTY;
    if (threadIdx.x == 0) {
      if (it == 0) start = mk_now();
      uint32_t st = MK_WAIT_PENDING;
      const uint32_t polls = busy ? 1u : MK_SPIN_POLLS;
      for (uint32_t k = 0; k < polls; ++k) {
        // SYNC POINT (consumer): acquire loads of the counters
        uint32_t v0 = 0, v1 = 0;
        const bool ok0 = c0 == MK_NO_COUNTER || mk_counter_reached(v0 = mk_poll(p, c0), t0);
        const bool ok1 = c1 == MK_NO_COUNTER || mk_counter_reached(v1 = mk_poll(p, c1), t1);
        if (ok0 && ok1) { st = MK_WAIT_READY; break; }
        if (mk_aborted(p)) { st = MK_WAIT_ABORT; break; }
        if (mk_now() - start > p.spin_timeout_ticks) {
          const bool first = !ok0;
          mk_raise(p, MK_ERR_TIMEOUT, ins.w[MK_W_ID], first ? c0 : c1, first ? v0 : v1, first ? t0 : t1);
          st = MK_WAIT_ABORT;
          break;
        }
        __builtin_amdgcn_s_sleep(1);  // back off: fewer L2 polls
      }
      s.misc.flag[it & 1u] = st;  // double buffered: a slow wave may still read the other slot
    }
    __syncthreads();
    status = s.misc.flag[it & 1u];
    mk_ring_commit_all(s, r, g);  // tiles that arrived during the poll go to their pages
    if (status != MK_WAIT_PENDING) break;
  }
  if (status == MK_WAIT_ABORT) return false;
  // SYNC POINT (consumer): every wave acquires before reading produced data.
  mk_acquire_all();
  return true;
}
