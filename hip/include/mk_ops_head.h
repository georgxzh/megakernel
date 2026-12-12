// megakernel: LM_HEAD and SAMPLE (DESIGN §13). UNTESTED ON GPU.
#pragma once

#include "mk_matvec.h"
#include "mk_select.h"

// LM_HEAD(rows [rs, rs+rc), block b): logits = W_lm[rows] . RMSNorm(out_{L-1}) * ln_f, written
// to `logits`, plus the block's top K_b (value desc, index asc) in cand[b][0..K_b).
// Unused candidate slots (rc < K_b) hold (-inf, -1).
MK_DEV void mk_op_lm_head(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t rs = ins.w[MK_LM_HEAD_ROW_START], rc = ins.w[MK_LM_HEAD_ROW_COUNT];
  const uint32_t blk = ins.w[MK_LM_HEAD_BLOCK];
  const uint32_t Kb = p.lm_candidates;
  const uint32_t parity = p.parity;  // residual slot of this token (host alternates it)
  const MkJob j = mk_make_job(p, ins);
  if (j.kind != MK_JOB_MATVEC) {
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_FORMAT, ins.w[MK_W_ID], 0, p.lm_head.fmt, MK_FMT_FP16);
    return;
  }
  MkSrc x{mk_resid(p, parity, p.m.n_layers - 1u, MK_RESID_OUT), nullptr};
  const float inv = mk_inv_rms(s, p, x, p.m.hidden);
  mk_matvec(s, r, g, p, j, [&](uint32_t kp0, uint32_t kpn) { mk_fill_norm(s, x, p.ln_f, inv, kp0, kpn); });

  for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) p.logits[rs + i] = s.ybuf[i];
  const uint32_t K = mk_min(Kb, rc);
  MkCand* out = p.cand + size_t(blk) * Kb;
  mk_select_topk(
      s, rc, K, [&](uint32_t i) { return mk_float_key(s.ybuf[i]); }, [&](uint32_t i) { return int32_t(rs + i); },
      [&](uint32_t rank, uint32_t key, int32_t idx) { out[rank] = MkCand{mk_key_float(key), idx}; });
  for (uint32_t i = K + threadIdx.x; i < Kb; i += MK_BLOCK_THREADS) out[i] = MkCand{-INFINITY, -1};
}

// SAMPLE(n_blocks, block_rows): exact global top-K_cap of the logits from the block
// candidates (saturated blocks are rescanned from `logits`), then temperature -> top-k ->
// softmax -> top-p -> Philox draw. Writes token_ring[step+1]; sets state->finished on a stop
// token. Runs on one worker; the page ring is free (SAMPLE is followed only by END).
MK_DEV void mk_op_sample(MkLds& s, const MkRing& r, const MkParams& p, const MkIns& ins) {
  if (p.sample_mode == MK_SAMPLE_SKIP) return;  // prefill: the host placed the next prompt token
  const uint32_t nb = ins.w[MK_SAMPLE_N_BLOCKS], br = ins.w[MK_SAMPLE_BLOCK_ROWS];
  const uint32_t Kb = p.lm_candidates, V = p.m.vocab;
  const uint32_t n = nb * Kb;
  if (n > MK_POOL_CAP || r.issued != r.cons || nb == 0u || br == 0u) {
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_ARGS, ins.w[MK_W_ID], 0, n, MK_POOL_CAP);
    return;
  }
  uint32_t* pkey = reinterpret_cast<uint32_t*>(s.pages);
  int32_t* pidx = reinterpret_cast<int32_t*>(pkey + MK_POOL_CAP);

  // 1. candidate pool (produced by LM_HEAD: coherent loads). key 0 = empty slot.
  for (uint32_t i = threadIdx.x; i < n; i += MK_BLOCK_THREADS) {
    const uint64_t u = mk_ld_u64(p.cand + i);
    const int32_t idx = int32_t(uint32_t(u >> 32));
    pkey[i] = idx < 0 ? 0u : mk_float_key(__uint_as_float(uint32_t(u)));
    pidx[i] = idx;
  }
  const uint32_t last_rows = V - (nb - 1u) * br;
  const uint32_t nvalid = (nb - 1u) * mk_min(Kb, br) + mk_min(Kb, last_rows);
  const uint32_t K = mk_min(MK_K_CAP, V);
  if (nvalid < K) {  // the scheduler sizes K_b so the candidates can hold the top K_cap
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_ARGS, ins.w[MK_W_ID], 0, nvalid, K);
    return;
  }
  __syncthreads();

  // 2. threshold of the candidates. The true K-th largest logit is >= thr0.
  uint32_t need = 0;
  const uint32_t thr0 = mk_radix_kth(s, n, K, [&](uint32_t i) { return pkey[i]; }, need);

  // 3. saturated blocks: all K_b kept candidates are > thr0, so the block may hide more of the
  //    true top K. At most (K-1)/K_b blocks can be saturated. A block whose last candidate
  //    EQUALS thr0 can only hide ties at the K-th value; those are not rescanned (DESIGN §13).
  uint32_t* satlist = s.hist;  // free between radix passes
  uint32_t* satmap = reinterpret_cast<uint32_t*>(s.ybuf);  // bitmap over blocks (nb <= 16384)
  for (uint32_t i = threadIdx.x; i < MK_YBUF_FLOATS; i += MK_BLOCK_THREADS) satmap[i] = 0u;
  if (threadIdx.x == 0) s.misc.sel[3] = 0u;
  __syncthreads();
  for (uint32_t b = threadIdx.x; b < nb; b += MK_BLOCK_THREADS) {
    const uint32_t rows_b = mk_min(br, V - b * br);
    if (Kb < rows_b && pkey[b * Kb + Kb - 1u] > thr0) {
      satlist[atomicAdd(&s.misc.sel[3], 1u)] = b;
      atomicOr(&satmap[b >> 5], 1u << (b & 31u));
    }
  }
  __syncthreads();
  const uint32_t nsat = s.misc.sel[3];
  uint32_t n2 = n;
  if (nsat > 0u) {
    if (threadIdx.x == 0) {  // ascending block order keeps the pool order deterministic
      for (uint32_t a = 1; a < nsat; ++a) {
        const uint32_t v = satlist[a];
        uint32_t c = a;
        while (c > 0u && satlist[c - 1u] > v) { satlist[c] = satlist[c - 1u]; --c; }
        satlist[c] = v;
      }
    }
    __syncthreads();
    // 4a. in-place ordered compaction: keep candidates of unsaturated blocks with key >= thr0
    uint32_t cnt = 0;
    for (uint32_t c0 = 0; c0 < n; c0 += MK_BLOCK_THREADS) {
      const uint32_t i = c0 + threadIdx.x;
      uint32_t key = 0;
      int32_t idx = 0;
      bool keep = false;
      if (i < n) {
        key = pkey[i];
        idx = pidx[i];
        const uint32_t b = i / Kb;
        keep = key != 0u && key >= thr0 && !((satmap[b >> 5] >> (b & 31u)) & 1u);
      }
      uint32_t tot = 0;
      const uint32_t rk = mk_block_rank(s, keep, tot);  // barriers: all reads of this chunk are done
      if (keep) { pkey[cnt + rk] = key; pidx[cnt + rk] = idx; }  // cnt + rk <= i: never ahead of the reads
      cnt += tot;
    }
    // 4b. append every row >= thr0 of each saturated block, read back from `logits`
    for (uint32_t qd = 0; qd < nsat; ++qd) {
      const uint32_t b = satlist[qd];
      const uint32_t row0 = b * br, rows_b = mk_min(br, V - row0);
      for (uint32_t c0 = 0; c0 < rows_b; c0 += MK_BLOCK_THREADS) {
        const uint32_t i = c0 + threadIdx.x;
        const uint32_t key = i < rows_b ? mk_float_key(mk_ld_f32(p.logits + row0 + i)) : 0u;
        const bool keep = key != 0u && key >= thr0;
        uint32_t tot = 0;
        const uint32_t rk = mk_block_rank(s, keep, tot);
        // Overflow can only drop keys equal to thr0 (ties), never a key above it (DESIGN §13).
        if (keep && cnt + rk < MK_POOL_CAP) { pkey[cnt + rk] = key; pidx[cnt + rk] = int32_t(row0 + i); }
        cnt = mk_min(cnt + tot, MK_POOL_CAP);
      }
    }
    n2 = cnt;
    __syncthreads();
  }

  // 5. exact top K, sorted (value desc, index asc)
  mk_select_topk(
      s, n2, K, [&](uint32_t i) { return pkey[i]; }, [&](uint32_t i) { return pidx[i]; },
      [&](uint32_t rank, uint32_t key, int32_t idx) {
        s.misc.top_val[rank] = mk_key_float(key);
        s.misc.top_idx[rank] = idx;
      });

  // 6. draw (thread 0; K <= 64 elements). Mirrors megakernel/kernel_ref.py:sample_from_sorted.
  if (threadIdx.x == 0) {
    int32_t tok = s.misc.top_idx[0];
    const float T = p.temperature;
    if (p.sample_mode != MK_SAMPLE_GREEDY && T > 0.f) {
      const uint32_t kk = (p.top_k == 0u || p.top_k > K) ? K : p.top_k;
      float* e = s.ybuf;  // free again
      const float z0 = s.misc.top_val[0] / T;
      float Z = 0.f;
      for (uint32_t i = 0; i < kk; ++i) { e[i] = expf(s.misc.top_val[i] / T - z0); Z += e[i]; }
      uint32_t cut = kk;
      if (p.top_p < 1.0f) {  // keep the smallest prefix whose probability mass reaches top_p
        float cum = 0.f;
        for (uint32_t i = 0; i < kk; ++i) {
          cum += e[i] / Z;
          if (cum >= p.top_p) { cut = i + 1u; break; }
        }
      }
      float mass = 0.f;
      for (uint32_t i = 0; i < cut; ++i) mass += e[i];
      const float target = mk_uniform01(p.seed, p.step) * mass;
      float acc = 0.f;
      tok = s.misc.top_idx[cut - 1u];
      for (uint32_t i = 0; i < cut; ++i) {
        acc += e[i];
        if (acc > target) { tok = s.misc.top_idx[i]; break; }
      }
    }
    p.token_ring[p.step + 1u] = tok;  // read by the next launch (kernel boundary) and the host
    p.state->last_token = uint32_t(tok);
    for (uint32_t i = 0; i < p.n_stop && i < MK_MAX_STOP; ++i) {
      if (p.stop_ids[i] == tok) __hip_atomic_store(&p.state->finished, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}
