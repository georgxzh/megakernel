// megakernel: QKV_ROPE, ATTN_PARTIAL, ATTN_REDUCE. UNTESTED ON GPU.
//
// Semantics are those of megakernel/sim/semantics.py (the simulator checks the same buffer
// regions). Every op: produced inputs are read with coherent loads after the wait, weight /
// KV tiles come from the ring, outputs are plain stores, and the interpreter signals after.
#pragma once

#include "mk_matvec.h"

// ---------------------------------------------------------------------------------------
// QKV_ROPE: RMSNorm(x) -> rows [rs, rs+rc) of the fused [q; k; v] projection (+ bias)
//           -> (Qwen3) per-head q/k RMSNorm -> RoPE -> q_buf / KV cache row `pos`.
//           Optional ZERO_DUTY: zero a slice of the other parity's residual accumulators.
// ---------------------------------------------------------------------------------------
MK_DEV void mk_op_qkv_rope(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t l = mk_ins_layer(ins), flags = mk_ins_flags(ins);
  const uint32_t rs = ins.w[MK_QKV_ROPE_ROW_START], rc = ins.w[MK_QKV_ROPE_ROW_COUNT];
  const uint32_t fh = ins.w[MK_QKV_ROPE_HEAD], kind = ins.w[MK_QKV_ROPE_KIND];
  const uint32_t D = p.m.hidden, d = p.m.head_dim, H = p.m.n_heads, G = p.m.n_kv_heads;
  const uint32_t parity = p.parity;  // residual slot of this token (host alternates it)
  const MkLayer& L = p.layers[l];
  const MkJob j = mk_make_job(p, ins);
  if (j.kind != MK_JOB_MATVEC) {
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_FORMAT, ins.w[MK_W_ID], 0, L.qkv.fmt, MK_FMT_FP16);
    return;
  }

  const MkSrc x = mk_layer_input(p, l, parity, (flags & MK_FLAG_EMBED_INPUT) != 0u, ins.w[MK_W_ID]);
  const float inv = mk_inv_rms(s, p, x, D);
  mk_matvec(s, r, g, p, j, [&](uint32_t kp0, uint32_t kpn) { mk_fill_norm(s, x, L.ln1, inv, kp0, kpn); });

  // ---- epilogue on ybuf[0, rc) ----
  float* y = s.ybuf;
  const _Float16* bias = reinterpret_cast<const _Float16*>(L.b_qkv);
  if (bias) {
    for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) y[i] += (float)bias[rs + i];
  }
  __syncthreads();
  const uint32_t off = rs - fh * d;  // row offset inside the head
  if (kind == MK_QKV_KIND_V) {
    const uint32_t gv = fh - H - G;
    _Float16* dst = reinterpret_cast<_Float16*>(p.v_cache) + mk_kv_index(p, l, gv, p.pos) + off;
    for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) dst[i] = mk_f2h(y[i]);
  } else {
    // Qwen3: RMSNorm over the whole head (the scheduler guarantees rc == d here). Rows are
    // pair-interleaved: row 2i is original index i, row 2i+1 is original index i + d/2.
    const mk_half* nw = (kind == MK_QKV_KIND_Q) ? L.q_norm : L.k_norm;
    if (p.m.flags & MK_MODEL_QK_NORM) {
      float ss = 0.f;
      for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) ss += y[i] * y[i];
      ss = mk_block_sum(s, ss);
      const float hinv = rsqrtf(ss / float(rc) + p.m.rms_eps);
      const _Float16* w = reinterpret_cast<const _Float16*>(nw);
      for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) {
        const uint32_t orig = (i & 1u) ? (off + i) / 2u + d / 2u : (off + i) / 2u;
        y[i] = y[i] * hinv * (float)w[orig];
      }
      __syncthreads();
    }
    // RoPE (HF rotate_half convention): pair i rotates original indices (i, i + d/2) by
    // angle pos * inv_freq[i]. inv_freq already includes Llama-3 frequency scaling (host).
    _Float16* dst;
    if (kind == MK_QKV_KIND_Q) {
      dst = reinterpret_cast<_Float16*>(p.q_buf) + size_t(fh) * d;
    } else {
      dst = reinterpret_cast<_Float16*>(p.k_cache) + mk_kv_index(p, l, fh - H, p.pos);
    }
    for (uint32_t i = threadIdx.x; i < rc / 2u; i += MK_BLOCK_THREADS) {
      const uint32_t ip = off / 2u + i;  // pair index inside the head
      const float ang = float(p.pos) * p.inv_freq[ip];
      float sn, cs;
      sincosf(ang, &sn, &cs);  // full-precision: angles reach max_ctx radians
      const float x1 = y[2u * i], x2 = y[2u * i + 1u];
      dst[ip] = mk_f2h(x1 * cs - x2 * sn);
      dst[ip + d / 2u] = mk_f2h(x2 * cs + x1 * sn);
    }
  }

  // ---- ZERO_DUTY: resid[1-parity][l] {mid, out} elements [zs, zs+zc) of the 2D range ----
  // Nothing reads or writes parity 1-p during this token (DESIGN §7), and the next launch
  // sees these stores through the kernel boundary.
  if (flags & MK_FLAG_ZERO_DUTY) {
    const uint32_t zs = ins.w[MK_QKV_ROPE_ZERO_START], zc = ins.w[MK_QKV_ROPE_ZERO_COUNT];
    float* other = mk_resid(p, 1u - parity, l, MK_RESID_MID);  // mid and out are adjacent
    for (uint32_t e = zs + threadIdx.x; e < zs + zc; e += MK_BLOCK_THREADS) other[e] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------
// ATTN_PARTIAL(kv_head g, split s, S): all q heads of KV head g over keys
//   [s*ceil((pos+1)/S), (s+1)*ceil((pos+1)/S)) ∩ [0, pos], online softmax.
// Keys < pos arrive as ring tiles (K tile, V tile, K, V, ...); key `pos` was written by this
// launch's QKV_ROPE and is read with coherent loads.
// ---------------------------------------------------------------------------------------

// scores[h][k] = scale * q_h . K_k  for h < gs, k < nk  ->  ybuf[h*tk + k]
MK_DEV void mk_attn_scores(MkLds& s, const float* q, const _Float16* kt, uint32_t nk, uint32_t tk, uint32_t gs,
                           uint32_t d, float scale) {
  const uint32_t words = d / 2u;  // fp16 pairs per key row
  // Lane-dependent rotation of the column order: rows are d*2 bytes apart, so without it
  // every lane of a wave would hit the same LDS bank.
  const uint32_t rot = mk_lane() % words;
#pragma unroll
  for (int pi = 0; pi < MK_ATTN_PAIRS_PER_THREAD; ++pi) {
    const uint32_t idx = threadIdx.x + uint32_t(pi) * MK_BLOCK_THREADS;
    if (idx < gs * nk) {
      const uint32_t h = idx / nk, k = idx - h * nk;
      const uint32_t* kr = reinterpret_cast<const uint32_t*>(kt + size_t(k) * d);
      const float* qh = q + h * d;
      float acc = 0.f;
      for (uint32_t w = 0; w < words; ++w) {
        uint32_t c = w + rot;
        c = c >= words ? c - words : c;
        const mk_h2 kv = mk_bits_h2(kr[c]);
        acc = fmaf(qh[2u * c], (float)kv.x, acc);
        acc = fmaf(qh[2u * c + 1u], (float)kv.y, acc);
      }
      s.ybuf[h * tk + k] = acc * scale;
    }
  }
}

// Online-softmax update per head: m_new = max(m, max_k s), p_k = exp(s_k - m_new) (in place),
// l = l * exp(m - m_new) + sum p, alpha = exp(m - m_new). One wave per head.
MK_DEV void mk_attn_softmax(MkLds& s, uint32_t nk, uint32_t tk, uint32_t gs) {
  const uint32_t lane = mk_lane();
  for (uint32_t h = mk_wave(); h < gs; h += MK_NUM_WAVES) {
    float* sc = s.ybuf + h * tk;
    float mx = -INFINITY;
    for (uint32_t k = lane; k < nk; k += MK_WAVE_SIZE) mx = fmaxf(mx, sc[k]);
    mx = mk_wave_max(mx);
    const float m_old = s.misc.attn_m[h];
    const float m_new = fmaxf(m_old, mx);
    float sum = 0.f;
    for (uint32_t k = lane; k < nk; k += MK_WAVE_SIZE) {
      const float e = __expf(sc[k] - m_new);
      sc[k] = e;
      sum += e;
    }
    sum = mk_wave_sum(sum);
    if (lane == 0) {
      const float alpha = __expf(m_old - m_new);  // m_old = -inf -> 0
      s.misc.attn_alpha[h] = alpha;
      s.misc.attn_l[h] = s.misc.attn_l[h] * alpha + sum;
      s.misc.attn_m[h] = m_new;
    }
  }
}

// o[h][j] = o[h][j] * alpha[h] + sum_k p[h][k] * V[k][j]
MK_DEV void mk_attn_accum(MkLds& s, float (&o)[MK_ATTN_OUT_PER_THREAD], const _Float16* vt, uint32_t nk,
                          uint32_t tk, uint32_t gs, uint32_t d) {
#pragma unroll
  for (int i = 0; i < MK_ATTN_OUT_PER_THREAD; ++i) {
    const uint32_t idx = threadIdx.x + uint32_t(i) * MK_BLOCK_THREADS;
    if (idx < gs * d) {
      const uint32_t h = idx / d, jj = idx - h * d;
      const float* pr = s.ybuf + h * tk;
      float acc = o[i] * s.misc.attn_alpha[h];
      for (uint32_t k = 0; k < nk; ++k) acc = fmaf(pr[k], (float)vt[size_t(k) * d + jj], acc);
      o[i] = acc;
    }
  }
}

MK_DEV void mk_op_attn_partial(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t l = mk_ins_layer(ins);
  const uint32_t kvh = ins.w[MK_ATTN_PARTIAL_KV_HEAD], sp = ins.w[MK_ATTN_PARTIAL_SPLIT];
  const uint32_t S = ins.w[MK_ATTN_PARTIAL_N_SPLITS];
  const uint32_t d = p.m.head_dim, gs = p.m.n_heads / p.m.n_kv_heads;
  const float scale = p.m.attn_scale;
  const MkJob j = mk_make_job(p, ins);

  // q heads of this group -> activation region as fp32; current K/V row after them
  float* q = mk_act_f(s);
  _Float16* kcur = reinterpret_cast<_Float16*>(q + gs * d);
  _Float16* vcur = kcur + d;
  const mk_half* qsrc = p.q_buf + size_t(kvh) * gs * d;
  for (uint32_t i = threadIdx.x * 4u; i < gs * d; i += MK_BLOCK_THREADS * 4u) {
    const uint64_t u = mk_ld_u64(qsrc + i);  // produced by QKV_ROPE: coherent
    const mk_h2 a = mk_bits_h2(uint32_t(u)), b = mk_bits_h2(uint32_t(u >> 32));
    q[i] = (float)a.x; q[i + 1] = (float)a.y; q[i + 2] = (float)b.x; q[i + 3] = (float)b.y;
  }
  if (threadIdx.x < gs) {
    s.misc.attn_m[threadIdx.x] = -INFINITY;
    s.misc.attn_l[threadIdx.x] = 0.f;
  }
  float o[MK_ATTN_OUT_PER_THREAD];
#pragma unroll
  for (int i = 0; i < MK_ATTN_OUT_PER_THREAD; ++i) o[i] = 0.f;
  // (the first ring step's barrier publishes q and the stats)

  const uint32_t ntk = j.n_tiles / 2u;
  for (uint32_t t = 0; t < ntk; ++t) {
    const uint32_t nk = mk_min(j.tk, j.pend - (j.a + t * j.tk));
    mk_ring_step(s, r, g, p, [&](const _Float16* kt) {
      mk_attn_scores(s, q, kt, nk, j.tk, gs, d, scale);
      __syncthreads();  // SYNC POINT (LDS): scores complete
      mk_attn_softmax(s, nk, j.tk, gs);
    });
    // (the ring step's barrier publishes p and alpha before the V tile is used)
    mk_ring_step(s, r, g, p, [&](const _Float16* vt) { mk_attn_accum(s, o, vt, nk, j.tk, gs, d); });
  }
  if (j.has_cur) {
    __syncthreads();  // SYNC POINT (LDS): previous tile's readers of ybuf are done
    const size_t row = mk_kv_index(p, l, kvh, p.pos);
    const mk_half* ksrc = p.k_cache + row;
    const mk_half* vsrc = p.v_cache + row;
    for (uint32_t i = threadIdx.x * 4u; i < d; i += MK_BLOCK_THREADS * 4u) {
      *reinterpret_cast<uint64_t*>(kcur + i) = mk_ld_u64(ksrc + i);  // written this launch: coherent
      *reinterpret_cast<uint64_t*>(vcur + i) = mk_ld_u64(vsrc + i);
    }
    __syncthreads();
    mk_attn_scores(s, q, kcur, 1u, 1u, gs, d, scale);
    __syncthreads();
    mk_attn_softmax(s, 1u, 1u, gs);
    __syncthreads();
    mk_attn_accum(s, o, vcur, 1u, 1u, gs, d);
  }
  __syncthreads();  // SYNC POINT (LDS): final m, l visible to all threads

  // partial: [g][s][h][0..d) = o (unnormalized), [d] = m, [d+1] = l. Empty split: m=-inf, l=0.
  float* out = p.attn_part + (size_t(kvh) * S + sp) * gs * (d + 2u);
#pragma unroll
  for (int i = 0; i < MK_ATTN_OUT_PER_THREAD; ++i) {
    const uint32_t idx = threadIdx.x + uint32_t(i) * MK_BLOCK_THREADS;
    if (idx < gs * d) {
      const uint32_t h = idx / d, jj = idx - h * d;
      out[h * (d + 2u) + jj] = o[i];
    }
  }
  if (threadIdx.x < gs) {
    out[threadIdx.x * (d + 2u) + d] = s.misc.attn_m[threadIdx.x];
    out[threadIdx.x * (d + 2u) + d + 1u] = s.misc.attn_l[threadIdx.x];
  }
}

// ---------------------------------------------------------------------------------------
// ATTN_REDUCE(kv_head g, S): log-sum-exp merge of the S partials, normalize, write fp16.
// ---------------------------------------------------------------------------------------
MK_DEV void mk_op_attn_reduce(MkLds& s, const MkParams& p, const MkIns& ins) {
  const uint32_t kvh = ins.w[MK_ATTN_REDUCE_KV_HEAD], S = ins.w[MK_ATTN_REDUCE_N_SPLITS];
  const uint32_t d = p.m.head_dim, gs = p.m.n_heads / p.m.n_kv_heads;
  const float* base = p.attn_part + size_t(kvh) * S * gs * (d + 2u);
  const uint32_t lane = mk_lane();
  // merge weights w[h][s] = exp(m_s - M) / L  ->  ybuf[h*S + s]   (gs*S <= 512, scheduler)
  for (uint32_t h = mk_wave(); h < gs; h += MK_NUM_WAVES) {
    float M = -INFINITY;
    for (uint32_t sp = lane; sp < S; sp += MK_WAVE_SIZE) M = fmaxf(M, mk_ld_f32(base + (sp * gs + h) * (d + 2u) + d));
    M = mk_wave_max(M);
    float Lsum = 0.f;
    for (uint32_t sp = lane; sp < S; sp += MK_WAVE_SIZE) {
      const float* rec = base + (sp * gs + h) * (d + 2u);
      const float e = __expf(mk_ld_f32(rec + d) - M);  // empty split: exp(-inf) = 0
      s.ybuf[h * S + sp] = e;
      Lsum += e * mk_ld_f32(rec + d + 1u);
    }
    Lsum = mk_wave_sum(Lsum);  // > 0: split 0 always holds key 0
    const float invL = 1.0f / Lsum;
    for (uint32_t sp = lane; sp < S; sp += MK_WAVE_SIZE) s.ybuf[h * S + sp] *= invL;
  }
  __syncthreads();  // SYNC POINT (LDS): merge weights complete
  _Float16* dst = reinterpret_cast<_Float16*>(p.attn_out) + size_t(kvh) * gs * d;
  for (uint32_t idx = threadIdx.x; idx < gs * d; idx += MK_BLOCK_THREADS) {
    const uint32_t h = idx / d, jj = idx - h * d;
    float acc = 0.f;
    for (uint32_t sp = 0; sp < S; ++sp) acc = fmaf(s.ybuf[h * S + sp], mk_ld_f32(base + (sp * gs + h) * (d + 2u) + jj), acc);
    dst[idx] = mk_f2h(acc);
  }
}
