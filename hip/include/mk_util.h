// megakernel: LDS layout, reductions and small math helpers. UNTESTED ON GPU.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "mk_config.h"
#include "mk_params.h"

#ifndef MK_DEV
#define MK_DEV __device__ __forceinline__
#endif

// ---------------------------------------------------------------------------------------
// LDS layout (DESIGN §12). One static __shared__ instance per workgroup.
// ---------------------------------------------------------------------------------------
struct MkMisc {
  float red[32];                 // block reductions: one slot per wave
  uint32_t flag[4];              // wait-status broadcast (double buffered) and op flags
  float attn_m[MK_MAX_GROUP];    // running max per query head
  float attn_l[MK_MAX_GROUP];    // running denominator per query head
  float attn_alpha[MK_MAX_GROUP];  // rescale factor of the current key tile
  float top_val[MK_K_CAP];       // SAMPLE: final sorted candidates
  int32_t top_idx[MK_K_CAP];
  uint32_t sel[8];               // radix select / compaction state
};

// Plain words only (trivially constructible, as __shared__ requires); viewed as uint4 below.
struct MkLds {
  alignas(16) uint32_t pages[MK_NUM_PAGES][MK_PAGE_BYTES / 4];  // weight / KV tile ring
  alignas(16) uint32_t act[MK_ACT_BYTES / 4];                   // activation region
  float ybuf[MK_YBUF_FLOATS];
  uint32_t hist[MK_HIST_WORDS];
  MkMisc misc;
};
static_assert(sizeof(MkLds) <= MK_LDS_BYTES, "LDS layout exceeds MK_LDS_BYTES");
static_assert(sizeof(MkMisc) + MK_YBUF_FLOATS * 4 + MK_HIST_WORDS * 4 <= MK_SCRATCH_BYTES,
              "scratch region overflow");

MK_DEV _Float16* mk_act_h(MkLds& s) { return reinterpret_cast<_Float16*>(s.act); }
MK_DEV float* mk_act_f(MkLds& s) { return reinterpret_cast<float*>(s.act); }
MK_DEV uint4* mk_act4(MkLds& s) { return reinterpret_cast<uint4*>(s.act); }
MK_DEV _Float16* mk_page_h(MkLds& s, uint32_t slot) { return reinterpret_cast<_Float16*>(s.pages[slot]); }
MK_DEV uint4* mk_page4(MkLds& s, uint32_t slot) { return reinterpret_cast<uint4*>(s.pages[slot]); }

MK_DEV uint32_t mk_tid() { return threadIdx.x; }
MK_DEV uint32_t mk_lane() { return threadIdx.x % MK_WAVE_SIZE; }
MK_DEV uint32_t mk_wave() { return threadIdx.x / MK_WAVE_SIZE; }

// Force a value the compiler cannot prove uniform into an SGPR. Only valid for values that
// ARE uniform across the wave (instruction words, loop bounds derived from them).
MK_DEV uint32_t mk_uniform(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }

MK_DEV uint32_t mk_cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
MK_DEV uint32_t mk_min(uint32_t a, uint32_t b) { return a < b ? a : b; }

// ---------------------------------------------------------------------------------------
// Reductions, written for any wave size (no hardcoded 32 or 64).
// __shfl_xor lowers to ds_bpermute; DPP row ops would be faster (tuning item, DESIGN §12).
// ---------------------------------------------------------------------------------------
MK_DEV float mk_wave_sum(float v) {
#pragma unroll
  for (int off = MK_WAVE_SIZE / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, MK_WAVE_SIZE);
  return v;
}
MK_DEV float mk_wave_max(float v) {
#pragma unroll
  for (int off = MK_WAVE_SIZE / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, MK_WAVE_SIZE));
  return v;
}
MK_DEV uint32_t mk_wave_sum_u32(uint32_t v) {
#pragma unroll
  for (int off = MK_WAVE_SIZE / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, MK_WAVE_SIZE);
  return v;
}
// Inclusive prefix sum over lanes.
MK_DEV uint32_t mk_wave_incl_scan_u32(uint32_t v) {
  const uint32_t lane = mk_lane();
#pragma unroll
  for (int off = 1; off < MK_WAVE_SIZE; off <<= 1) {
    const uint32_t o = __shfl_up(v, off, MK_WAVE_SIZE);
    if (lane >= (uint32_t)off) v += o;
  }
  return v;
}

// Block-wide sum. Must be called by all threads. Two barriers; result in every thread.
MK_DEV float mk_block_sum(MkLds& s, float v) {
  v = mk_wave_sum(v);
  __syncthreads();  // previous users of misc.red are done
  if (mk_lane() == 0) s.misc.red[mk_wave()] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < MK_NUM_WAVES; ++w) t += s.misc.red[w];
  return t;
}

// ---------------------------------------------------------------------------------------
// fp16 helpers
// ---------------------------------------------------------------------------------------
typedef _Float16 mk_h2 __attribute__((ext_vector_type(2)));

MK_DEV mk_h2 mk_bits_h2(uint32_t u) { return __builtin_bit_cast(mk_h2, u); }
MK_DEV float mk_h2f(_Float16 h) { return (float)h; }
MK_DEV _Float16 mk_f2h(float f) { return (_Float16)f; }  // round to nearest even
MK_DEV float mk_half_bits_to_f(uint16_t b) { return (float)__builtin_bit_cast(_Float16, b); }

// acc + a.x*b.x + a.y*b.y with fp32 accumulation.
// v_dot2_f32_f16 exists on gfx11 and gfx12 (verify: "dot10-insts" / "dot9-insts" target
// features). Build with -DMK_NO_FDOT2 to fall back to plain FMAs.
MK_DEV float mk_dot2(uint32_t a, uint32_t b, float acc) {
#ifndef MK_NO_FDOT2
  return __builtin_amdgcn_fdot2(mk_bits_h2(a), mk_bits_h2(b), acc, false);
#else
  const mk_h2 x = mk_bits_h2(a), y = mk_bits_h2(b);
  acc = fmaf((float)x.x, (float)y.x, acc);
  return fmaf((float)x.y, (float)y.y, acc);
#endif
}
// Dot product of 8 fp16 pairs held in two 16-byte chunks.
MK_DEV float mk_dot8(const uint4& w, const uint4& x, float acc) {
  acc = mk_dot2(w.x, x.x, acc);
  acc = mk_dot2(w.y, x.y, acc);
  acc = mk_dot2(w.z, x.z, acc);
  return mk_dot2(w.w, x.w, acc);
}

MK_DEV float mk_silu(float g) { return g / (1.0f + __expf(-g)); }

// Order-preserving map float -> uint32 (larger float -> larger key), used by radix select.
MK_DEV uint32_t mk_float_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
MK_DEV float mk_key_float(uint32_t k) {
  const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
  return __uint_as_float(u);
}

// ---------------------------------------------------------------------------------------
// Buffer indexing (DESIGN §7)
// ---------------------------------------------------------------------------------------
// resid[2 parity][L][2: mid, out][D] fp32
MK_DEV float* mk_resid(const MkParams& p, uint32_t parity, uint32_t layer, uint32_t part) {
  return p.resid + (size_t(parity * p.m.n_layers + layer) * 2u + part) * p.m.hidden;
}
#define MK_RESID_MID 0u
#define MK_RESID_OUT 1u

// k_cache / v_cache [L][G][T][d] fp16
MK_DEV size_t mk_kv_index(const MkParams& p, uint32_t layer, uint32_t g, uint32_t t) {
  return ((size_t(layer) * p.m.n_kv_heads + g) * p.m.max_ctx + t) * p.m.head_dim;
}
