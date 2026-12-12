// megakernel: fp16 matrix-vector engine and activation fills. UNTESTED ON GPU.
//
// y[r] = sum_k W[row0 + r][k] * act[k] for the rows and K range of an MkJob.
//
// Tile order (must equal mk_mv_pos in mk_stream.h): piece -> segment -> row group -> k tile.
// A *piece* is one MK_ACT_PIECE-long slice of K staged in the LDS activation region. Inputs
// longer than the region (deterministic-mode down-projection) are walked piece by piece and
// the partial sums accumulate in ybuf.
//
// Inside a tile (MK_RPT rows x MK_KT columns, row pitch MK_KT halves): wave w owns rows
// w, w + NUM_WAVES, ...; lane l multiplies the 16-byte chunk l of its row with chunk l of the
// activation (4 x v_dot2_f32_f16), so LDS reads are conflict-free and the activation chunk
// is shared by all rows of the wave. Partial sums stay in registers across the k tiles of a
// row group, then one wave reduction per row adds them into ybuf.
//
// Quantized tiles (mk_quant.h, DESIGN §12a): thread t handles data chunks t and t + 256 of
// the page (row = chunk / dchunks), dequantizes the chunk, dots it with the matching 16 or 32
// activations and scales the partial sum by its group's scale. The dchunks lanes of one row
// sit in one wave, so a segmented shuffle reduction gives the row sum.
#pragma once

#include "mk_stream.h"

// ---- inputs ----------------------------------------------------------------------------
// A vector of `n` values: either fp32 produced in-kernel (coherent loads) or a read-only
// fp16 row (embedding).
struct MkSrc {
  const float* f32;
  const _Float16* f16;
};

MK_DEV float4 mk_src_load4(const MkSrc& x, uint32_t i) {  // i multiple of 4
  if (x.f32) {
    const uint64_t a = mk_ld_u64(x.f32 + i), b = mk_ld_u64(x.f32 + i + 2);
    return make_float4(__uint_as_float(uint32_t(a)), __uint_as_float(uint32_t(a >> 32)),
                       __uint_as_float(uint32_t(b)), __uint_as_float(uint32_t(b >> 32)));
  }
  const uint2 h = *reinterpret_cast<const uint2*>(x.f16 + i);  // read-only: cached load
  const mk_h2 h0 = mk_bits_h2(h.x), h1 = mk_bits_h2(h.y);
  return make_float4((float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y);
}

MK_DEV float mk_src_load1(const MkSrc& x, uint32_t i) {
  return x.f32 ? mk_ld_f32(x.f32 + i) : (float)x.f16[i];
}

// Residual stream entering layer l: embedding[token] for layer 0, else resid[par][l-1].out.
MK_DEV MkSrc mk_layer_input(const MkParams& p, uint32_t l, uint32_t parity, bool embed, uint32_t instr_id) {
  MkSrc x;
  x.f32 = nullptr;
  x.f16 = nullptr;
  if (embed) {
    // token_ring[step] was written by the host or by the previous launch's SAMPLE: the
    // kernel boundary makes it visible, so a plain load is enough.
    int32_t tok = (int32_t)mk_uniform((uint32_t)p.token_ring[p.step]);
    if (tok < 0 || (uint32_t)tok >= p.m.vocab) {
      if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_ARGS, instr_id, 0, (uint32_t)tok, p.m.vocab);
      tok = 0;
    }
    x.f16 = reinterpret_cast<const _Float16*>(p.embedding) + size_t(tok) * p.m.hidden;
  } else {
    x.f32 = mk_resid(p, parity, l - 1u, MK_RESID_OUT);
  }
  return x;
}

// 1 / rms(x) over D values (all threads; result in every thread).
MK_DEV float mk_inv_rms(MkLds& s, const MkParams& p, const MkSrc& x, uint32_t D) {
  float ss = 0.f;
  for (uint32_t i = threadIdx.x * 4u; i < D; i += MK_BLOCK_THREADS * 4u) {
    const float4 v = mk_src_load4(x, i);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = mk_block_sum(s, ss);
  return rsqrtf(ss / float(D) + p.m.rms_eps);
}

// act[i] = fp16(x[kp0+i] * inv_rms * w[kp0+i]) for i < kpn, zero up to the k-tile boundary.
// HF casts the normalized x to fp16 before the weight multiply; we multiply in fp32 and round
// once (difference below fp16 resolution in practice; the reference test tolerances cover it).
MK_DEV void mk_fill_norm(MkLds& s, const MkSrc& x, const mk_half* w, float inv, uint32_t kp0, uint32_t kpn) {
  _Float16* act = mk_act_h(s);
  const _Float16* wn = reinterpret_cast<const _Float16*>(w);
  const uint32_t padded = mk_cdiv(kpn, MK_KT) * MK_KT;
  for (uint32_t i = threadIdx.x * 4u; i < padded; i += MK_BLOCK_THREADS * 4u) {
    if (i < kpn) {
      const float4 v = mk_src_load4(x, kp0 + i);
      act[i + 0] = mk_f2h(v.x * inv * (float)wn[kp0 + i + 0]);
      act[i + 1] = mk_f2h(v.y * inv * (float)wn[kp0 + i + 1]);
      act[i + 2] = mk_f2h(v.z * inv * (float)wn[kp0 + i + 2]);
      act[i + 3] = mk_f2h(v.w * inv * (float)wn[kp0 + i + 3]);
    } else {
      act[i] = act[i + 1] = act[i + 2] = act[i + 3] = (_Float16)0.0f;
    }
  }
}

// act[i] = src[kp0+i] (fp16 produced in-kernel: coherent 8-byte loads), zero padded.
MK_DEV void mk_fill_f16(MkLds& s, const mk_half* src, uint32_t kp0, uint32_t kpn) {
  uint2* act = reinterpret_cast<uint2*>(s.act);
  const uint32_t padded = mk_cdiv(kpn, MK_KT) * MK_KT;
  for (uint32_t i = threadIdx.x * 4u; i < padded; i += MK_BLOCK_THREADS * 4u) {
    uint2 v = make_uint2(0u, 0u);
    if (i < kpn) {
      const uint64_t u = mk_ld_u64(src + kp0 + i);
      v = make_uint2(uint32_t(u), uint32_t(u >> 32));
    }
    act[i / 4u] = v;
  }
}

// ---- quantized tiles ----------------------------------------------------------------------
// One activation piece of a quantized job (uniform branch: j.fmt is the same for the whole
// instruction). Consumes rg_total * nkt pages in the order of mk_mv_pos.
MK_DEV void mk_matvec_quant_piece(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkJob& j, uint32_t nkt) {
  const uint4* act4 = mk_act4(s);
  const bool q8 = j.fmt == MK_FMT_INT8;
  const uint32_t dch = mk_q_dchunks(j.fmt);  // 16 (int8) or 8 (int4) chunks per tile row
  const uint32_t epc = MK_QKT / dch;         // elements per chunk: 16 or 32
  for (uint32_t seg = 0; seg < j.nseg; ++seg) {
    for (uint32_t rg = 0; rg < j.rg[seg]; ++rg) {
      float acc[MK_QITEMS_PER_THREAD];
#pragma unroll
      for (int i = 0; i < MK_QITEMS_PER_THREAD; ++i) acc[i] = 0.f;
      for (uint32_t kt = 0; kt < nkt; ++kt) {
        mk_ring_step(s, r, g, p, [&](const _Float16* page) {
          const uint4* pg = reinterpret_cast<const uint4*>(page);
          const uint16_t* ps = reinterpret_cast<const uint16_t*>(pg + j.rpt * dch);
#pragma unroll
          for (int i = 0; i < MK_QITEMS_PER_THREAD; ++i) {
            const uint32_t item = threadIdx.x + uint32_t(i) * MK_BLOCK_THREADS;
            const uint32_t row = item / dch, ci = item - row * dch;
            if (row < j.rpt) {
              const uint4 qv = pg[item];
              const float sc = mk_half_bits_to_f(ps[row * MK_QGPT + (q8 ? (ci >> 1) : ci)]);
              const uint32_t a4 = (kt * MK_QKT + ci * epc) / MK_CHUNK_HALVES;  // uint4 index into act
              float part;
              if (q8) {
                uint32_t x[8];
                const uint4 x0 = act4[a4], x1 = act4[a4 + 1];
                x[0] = x0.x; x[1] = x0.y; x[2] = x0.z; x[3] = x0.w;
                x[4] = x1.x; x[5] = x1.y; x[6] = x1.z; x[7] = x1.w;
                part = mk_q8_dot16(qv, x);
              } else {
                uint32_t x[16];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const uint4 xc = act4[a4 + c];
                  x[4 * c] = xc.x; x[4 * c + 1] = xc.y; x[4 * c + 2] = xc.z; x[4 * c + 3] = xc.w;
                }
                part = mk_q4_dot32(qv, x);
              }
              acc[i] = fmaf(sc, part, acc[i]);
            }
          }
        });
      }
#pragma unroll
      for (int i = 0; i < MK_QITEMS_PER_THREAD; ++i) {
        const float v = mk_seg_sum(acc[i], dch);  // all lanes take part
        const uint32_t item = threadIdx.x + uint32_t(i) * MK_BLOCK_THREADS;
        const uint32_t row = item / dch, ci = item - row * dch;
        const uint32_t grow = rg * j.rpt + row;
        // one lane per row; rows are disjoint across threads, so += needs no atomics
        if (ci == 0u && row < j.rpt && grow < j.nrows[seg]) s.ybuf[j.yoff[seg] + grow] += v;
      }
    }
  }
}

// ---- the engine --------------------------------------------------------------------------
// Consumes exactly j.n_tiles pages from the ring. On return ybuf[yoff[s] + r] holds row r of
// segment s and all threads may read it. `fill(kp0, kpn)` stages one activation piece.
template <class Fill>
MK_DEV void mk_matvec(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkJob& j, Fill&& fill) {
  for (uint32_t i = threadIdx.x; i < MK_YBUF_FLOATS; i += MK_BLOCK_THREADS) s.ybuf[i] = 0.f;
  const uint32_t lane = mk_lane(), wave = mk_wave();
  const uint4* act4 = mk_act4(s);
  for (uint32_t piece = 0; piece < j.npieces; ++piece) {
    const uint32_t kp0 = j.k0 + piece * MK_ACT_PIECE;
    const uint32_t kpn = mk_min(MK_ACT_PIECE, j.k0 + j.kn - kp0);
    const uint32_t nkt = mk_cdiv(kpn, j.kt);
    // SYNC POINT (LDS): all waves are done with the previous piece before it is overwritten.
    // (The first barrier of mk_ring_step makes the new piece visible before any compute.)
    __syncthreads();
    fill(kp0, kpn);
    if (j.fmt != MK_FMT_FP16) {
      mk_matvec_quant_piece(s, r, g, p, j, nkt);
      continue;
    }
    for (uint32_t seg = 0; seg < j.nseg; ++seg) {
      for (uint32_t rg = 0; rg < j.rg[seg]; ++rg) {
        float acc[MK_ROWS_PER_WAVE];
#pragma unroll
        for (int i = 0; i < MK_ROWS_PER_WAVE; ++i) acc[i] = 0.f;
        for (uint32_t kt = 0; kt < nkt; ++kt) {
          mk_ring_step(s, r, g, p, [&](const _Float16* page) {
            const uint4* pg = reinterpret_cast<const uint4*>(page);
            const uint4 x = act4[kt * (MK_KT / MK_CHUNK_HALVES) + lane];
#pragma unroll
            for (int i = 0; i < MK_ROWS_PER_WAVE; ++i) {
              const uint32_t row = wave + uint32_t(i) * MK_NUM_WAVES;
              acc[i] = mk_dot8(pg[row * (MK_KT / MK_CHUNK_HALVES) + lane], x, acc[i]);
            }
          });
        }
#pragma unroll
        for (int i = 0; i < MK_ROWS_PER_WAVE; ++i) {
          const float v = mk_wave_sum(acc[i]);
          const uint32_t row = rg * MK_RPT + wave + uint32_t(i) * MK_NUM_WAVES;
          // each row is owned by one lane of one wave, so += needs no atomics
          if (lane == 0 && row < j.nrows[seg]) s.ybuf[j.yoff[seg] + row] += v;
        }
      }
    }
  }
  // SYNC POINT (LDS): ybuf complete for the epilogue.
  __syncthreads();
}
