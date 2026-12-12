// megakernel: int8 / int4 weight formats (GGUF Q8_0 / Q4_0 compatible). UNTESTED ON GPU.
//
// DESIGN §7a / §12a. A quantized [rows][K] matrix is two arrays:
//   data   [rows][K * bits / 8]  row-major; each 32-element group is one (int4) or two (int8)
//                                16-byte chunks. int4 group: element j in the low nibble of
//                                byte j, element j+16 in the high nibble (GGUF order).
//   scales [rows][K / 32] fp16   x = d * q (int8, q signed) or x = d * (q - 8) (int4, q in 0..15)
//
// A quantized tile is MK_QKT (256) K elements x rpt rows (30 for int8, 56 for int4), laid
// out in one LDS page as [rpt rows x dchunks data chunks][rpt x 8 fp16 scales]. Each thread
// handles whole 16-byte data chunks; one chunk never straddles a scale group.
//
// Dequantization uses the fp16 "magic number" trick: for an unsigned byte value u < 1024,
// the fp16 bit pattern 0x6400 | u is exactly 1024 + u. Subtracting 1024 + offset (packed
// fp16, exact for these small integers) gives the signed quant value as fp16, which feeds
// v_dot2_f32_f16 against the fp16 activations. The group scale is applied once per chunk
// in fp32. megakernel/kernel_ref.py mirrors these functions bit for bit (tests).
#pragma once

#include "mk_util.h"

#define MK_QGROUP MK_SCHED_QGROUP
#define MK_QKT MK_SCHED_QKT
#define MK_QGPT (MK_QKT / MK_QGROUP)  // scales per tile row (8)
#define MK_QITEMS_PER_THREAD 2        // data chunks of one quantized tile per thread
#define MK_QSC_PER_THREAD 2           // scales of one quantized tile per thread

static_assert(MK_QKT % MK_QGROUP == 0, "quantized tile must hold whole groups");
static_assert(MK_KT % MK_QKT == 0, "activation padding (to MK_KT) must cover quantized k tiles");
static_assert(MK_ACT_PIECE % MK_QKT == 0, "activation pieces must split on quantized k tiles");
static_assert(MK_QGPT * 2 == 16, "one 16-byte chunk of scales per tile row (8 groups)");
static_assert(MK_SCHED_Q8_RPT * (MK_QKT / 16) <= MK_QITEMS_PER_THREAD * MK_BLOCK_THREADS, "int8 tile items");
static_assert(MK_SCHED_Q4_RPT * (MK_QKT / 32) <= MK_QITEMS_PER_THREAD * MK_BLOCK_THREADS, "int4 tile items");
static_assert(MK_SCHED_Q8_RPT * MK_QGPT <= MK_QSC_PER_THREAD * MK_BLOCK_THREADS, "int8 tile scales");
static_assert(MK_SCHED_Q4_RPT * MK_QGPT <= MK_QSC_PER_THREAD * MK_BLOCK_THREADS, "int4 tile scales");
static_assert(MK_SCHED_Q8_RPT * (MK_QKT + MK_QGPT * 2) <= MK_PAGE_BYTES, "int8 tile exceeds a page");
static_assert(MK_SCHED_Q4_RPT * (MK_QKT / 2 + MK_QGPT * 2) <= MK_PAGE_BYTES, "int4 tile exceeds a page");
static_assert(MK_SCHED_Q8_RPT * (MK_QKT / 16) <= MK_PAGE_CHUNKS && MK_SCHED_Q4_RPT * (MK_QKT / 32) <= MK_PAGE_CHUNKS,
              "data chunks of a quantized tile");
static_assert((MK_QKT / 16) <= MK_WAVE_SIZE && MK_WAVE_SIZE % (MK_QKT / 16) == 0,
              "the chunks of one tile row must sit inside one wave (segmented reduction)");

MK_DEV bool mk_fmt_quantized(uint32_t fmt) { return fmt == MK_FMT_INT8 || fmt == MK_FMT_INT4; }
MK_DEV uint32_t mk_q_bits(uint32_t fmt) { return fmt == MK_FMT_INT8 ? 8u : 4u; }
MK_DEV uint32_t mk_q_rpt(uint32_t fmt) { return fmt == MK_FMT_INT8 ? MK_SCHED_Q8_RPT : MK_SCHED_Q4_RPT; }
// 16-byte data chunks per tile row: 16 (int8) or 8 (int4). A power of two.
MK_DEV uint32_t mk_q_dchunks(uint32_t fmt) { return MK_QKT * mk_q_bits(fmt) / 128u; }

// Byte lanes 0,1 (resp. 2,3) of u -> fp16 pair (1024 + b0, 1024 + b1) as raw bits.
MK_DEV uint32_t mk_bytes01_h2(uint32_t u) { return (u & 0xFFu) | ((u & 0xFF00u) << 8) | 0x64006400u; }
MK_DEV uint32_t mk_bytes23_h2(uint32_t u) { return ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u) | 0x64006400u; }

// (1024 + b) - (1024 + off) for both halves, exact in fp16.
MK_DEV uint32_t mk_q_sub(uint32_t h2bits, float off) {
  const _Float16 o = (_Float16)(1024.0f + off);
  const mk_h2 v = mk_bits_h2(h2bits) - mk_h2{o, o};
  return __builtin_bit_cast(uint32_t, v);
}

// sum_{e<16} q[e] * x[e] for one int8 chunk (16 signed bytes) and 16 fp16 activations
// (x[0..7] = 8 half2 words). Unscaled, fp32 accumulation.
MK_DEV float mk_q8_dot16(const uint4& q, const uint32_t (&x)[8]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t u = w[i] ^ 0x80808080u;  // signed byte b -> b + 128 in [0, 255]
    acc = mk_dot2(mk_q_sub(mk_bytes01_h2(u), 128.0f), x[2 * i], acc);
    acc = mk_dot2(mk_q_sub(mk_bytes23_h2(u), 128.0f), x[2 * i + 1], acc);
  }
  return acc;
}

// sum_{e<32} (q[e] - 8) * x[e] for one int4 chunk (one whole group) and 32 fp16 activations
// (x[0..15]). Element j < 16: low nibble of byte j; element 16 + j: high nibble of byte j.
MK_DEV float mk_q4_dot32(const uint4& q, const uint32_t (&x)[16]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = w[i] & 0x0F0F0F0Fu;         // elements 4i .. 4i+3
    const uint32_t hi = (w[i] >> 4) & 0x0F0F0F0Fu;  // elements 16+4i .. 16+4i+3
    acc = mk_dot2(mk_q_sub(mk_bytes01_h2(lo), 8.0f), x[2 * i], acc);
    acc = mk_dot2(mk_q_sub(mk_bytes23_h2(lo), 8.0f), x[2 * i + 1], acc);
    acc = mk_dot2(mk_q_sub(mk_bytes01_h2(hi), 8.0f), x[8 + 2 * i], acc);
    acc = mk_dot2(mk_q_sub(mk_bytes23_h2(hi), 8.0f), x[9 + 2 * i], acc);
  }
  return acc;
}

// Sum over aligned groups of `width` lanes (width = 8 or 16, a divisor of the wave size).
// All lanes of the wave must call it.
MK_DEV float mk_seg_sum(float v, uint32_t width) {
  if (width >= 16u) v += __shfl_xor(v, 8, MK_WAVE_SIZE);
  v += __shfl_xor(v, 4, MK_WAVE_SIZE);
  v += __shfl_xor(v, 2, MK_WAVE_SIZE);
  v += __shfl_xor(v, 1, MK_WAVE_SIZE);
  return v;
}
