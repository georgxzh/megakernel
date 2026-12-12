// megakernel: host <-> device parameter structs. UNTESTED ON GPU.
//
// These structs are passed by value to the kernel (MkParams) or live in device memory
// (MkLayer table, MkState). The Python binding (megakernel/runtime/, Phase 5) mirrors them
// with ctypes and verifies sizeof/offsetof against mk_query() at load time, so a layout
// mismatch is an error, never silent corruption.
//
// Pointers are plain device addresses. Every weight row is 16-byte aligned (K is a
// multiple of 8), and every buffer base is at least 256-byte aligned (host allocator).
#pragma once

#include <stdint.h>

#include "mk_config.h"

#ifdef __HIPCC__
#include <hip/hip_fp16.h>
typedef __half mk_half;
#else
typedef uint16_t mk_half;
#endif

// Weight formats (Phase 6 adds the quantized ones; the kernel rejects unknown formats).
#define MK_FMT_FP16 0u
#define MK_FMT_INT8 1u  // groups of 32, fp16 scale, x = d*q (GGUF Q8_0)
#define MK_FMT_INT4 2u  // groups of 32, fp16 scale, x = d*(q-8) (GGUF Q4_0)

// Model feature flags (MkModel.flags)
#define MK_MODEL_QKV_BIAS 0x1u
#define MK_MODEL_QK_NORM 0x2u

// Sample modes (MkParams.sample_mode)
#define MK_SAMPLE_NORMAL 0u  // temperature / top-k / top-p
#define MK_SAMPLE_SKIP 1u    // prefill: do not write the token ring (host already placed the next prompt token)
#define MK_SAMPLE_GREEDY 2u  // argmax regardless of temperature

typedef struct MkMatrix {
  const void* w;        // fp16: [rows][cols] row-major. int8/int4: quant data [rows][cols*bits/8] (mk_quant.h)
  const mk_half* scale; // int8/int4: fp16 group scales [rows][cols/32]; NULL for fp16
  uint32_t fmt;         // MK_FMT_*
  uint32_t _pad;
} MkMatrix;

typedef struct MkLayer {
  MkMatrix qkv;          // [(H + 2G) * d][D]; q and k rows pair-interleaved per head (DESIGN §5)
  MkMatrix o;            // [D][H * d]
  MkMatrix gate;         // [F][D]  (separate row-major matrices; see DESIGN §7, deviation D7)
  MkMatrix up;           // [F][D]
  MkMatrix down;         // [D][F]
  const mk_half* b_qkv;  // [(H + 2G) * d] in the same row order, or NULL
  const mk_half* q_norm; // [d] (Qwen3) or NULL
  const mk_half* k_norm; // [d] (Qwen3) or NULL
  const mk_half* ln1;    // [D]
  const mk_half* ln2;    // [D]
} MkLayer;

typedef struct MkModel {
  uint32_t n_layers, hidden, n_heads, n_kv_heads, head_dim, intermediate, vocab, max_ctx;
  uint32_t flags;     // MK_MODEL_*
  float rms_eps;
  float attn_scale;   // 1 / sqrt(head_dim) unless the model says otherwise
  uint32_t _pad;
} MkModel;

// Candidate produced by LM_HEAD for SAMPLE
typedef struct MkCand {
  float value;
  int32_t index;
} MkCand;

typedef struct MkState {
  uint32_t finished;        // set by SAMPLE when a stop token is drawn; later launches exit at once
  uint32_t abort;           // set by any worker on error; every spin loop checks it
  uint32_t error_code;      // MK_ERR_*
  uint32_t error_worker;
  uint32_t error_instr;
  uint32_t error_counter;
  uint32_t error_observed;
  uint32_t error_expected;
  uint32_t last_token;      // debug: token written by the last SAMPLE
  uint32_t _pad[7];
} MkState;

typedef struct MkParams {
  // ---- static for a session ----
  const MkLayer* layers;     // device array [n_layers]
  const mk_half* embedding;  // [V][D] fp16 (row gathers)
  MkMatrix lm_head;          // [V][D]
  const mk_half* ln_f;       // [D]
  const float* inv_freq;     // [d/2]
  mk_half* k_cache;          // [L][G][max_ctx][d]
  mk_half* v_cache;          // [L][G][max_ctx][d]
  mk_half* q_buf;            // [H*d]
  float* attn_part;          // [G][S][H/G][d+2]: o (unnormalized), m, l
  mk_half* attn_out;         // [H*d]
  mk_half* h_buf;            // [F]
  float* resid;              // [2][L][2][D]
  float* logits;             // [V]
  MkCand* cand;              // [n_lm_blocks][lm_candidates]
  uint32_t* counters;        // [n_counters * MK_COUNTER_STRIDE]
  const MkIns* instructions; // all queues back to back
  const uint32_t* queue_offset;  // [num_workers + 1], in instructions
  int32_t* token_ring;       // [ring_len]
  MkState* state;
  uint64_t* timing;          // [num_workers][timing_max_instr][3] or NULL
  MkModel m;
  uint32_t num_workers;      // gridDim.x the schedule was built for
  uint32_t n_counters;       // for bounds checks
  uint32_t attn_splits;
  uint32_t lm_candidates;    // K_b
  uint32_t ring_len;
  uint32_t timing_max_instr;
  uint32_t n_stop;
  uint32_t _pad0;
  int32_t stop_ids[MK_MAX_STOP];
  uint64_t spin_timeout_ticks;  // wall_clock64 ticks before a wait gives up
  uint64_t seed;
  // ---- per launch ----
  uint32_t pos;       // position of the token being processed
  uint32_t epoch;     // 1, 2, 3, ... per program (counters wait for epoch * count)
  uint32_t step;      // reads token_ring[step], SAMPLE writes token_ring[step + 1]
  uint32_t sample_mode;
  float temperature;
  float top_p;
  uint32_t top_k;     // 0 or > K_CAP means K_CAP
  uint32_t parity;    // 0/1: residual slot; alternates every launch of a session, across both
                      // programs (decode and prefill have separate counters and epochs)
} MkParams;

// Build information reported by mk_query() so the host can verify the binary it loaded.
typedef struct MkBuildInfo {
  uint32_t isa_hash;
  uint32_t wave_size, block_threads, lds_bytes, page_bytes, num_pages, act_bytes, scratch_bytes;
  uint32_t kt, rpt, act_piece, max_rows, k_cap, counter_stride, max_stop, attn_tk_max;
  uint32_t sizeof_params, sizeof_layer, sizeof_matrix, sizeof_model, sizeof_state, sizeof_cand;
  uint32_t off_params_m, off_params_pos, off_params_stop_ids, off_params_seed, off_params_top_k;
  uint32_t off_layer_b_qkv, off_layer_ln2;
  uint32_t off_params_parity;
  uint32_t qgroup, qkt, q8_rpt, q4_rpt;  // quantized tile geometry (Phase 6)
  uint32_t _reserved[3];
} MkBuildInfo;

typedef struct MkDeviceInfo {
  char arch[64];                 // gcnArchName
  int32_t warp_size;
  int32_t multiprocessor_count;
  int64_t shared_mem_per_block;
  int32_t max_threads_per_block;
  int32_t cooperative_launch;
  int32_t max_active_blocks_per_cu;  // occupancy of mk_megakernel at MK_BLOCK_THREADS
  int32_t num_regs;                  // VGPRs per thread of mk_megakernel
  int64_t local_size_bytes;          // private memory (spills) per thread
  int64_t static_shared_bytes;
  int64_t wall_clock_rate_khz;
  int32_t device_wave_size_probe;    // wavefront size measured by a probe kernel
  int32_t _pad;
} MkDeviceInfo;
