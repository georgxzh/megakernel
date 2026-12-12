// megakernel: compile-time configuration. UNTESTED ON GPU.
//
// Nothing hardware-specific is hardcoded elsewhere: every size below is a macro that the
// build can override, and the host checks the built values against the device at runtime
// (mk_query / mk_device_info in src/host_api.hip, DESIGN.md §15). The scheduler's view of the
// same limits comes from megakernel/sched/config.py through the generated mk_isa.h; the
// static_asserts at the bottom keep the two consistent.
#pragma once

#include "mk_isa.h"

// ---- Wavefront size -------------------------------------------------------------------
// The build sets MK_WAVE_SIZE together with -mwavefrontsize64 / -mno-wavefrontsize64
// (CMake option MK_WAVE64). In the device pass we cross-check it against the compiler.
#ifndef MK_WAVE_SIZE
#define MK_WAVE_SIZE 32
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == MK_WAVE_SIZE,
              "MK_WAVE_SIZE does not match the compiler's wavefront size; fix the build flags");
#endif
static_assert(MK_WAVE_SIZE == 32 || MK_WAVE_SIZE == 64, "RDNA runs wave32 or wave64");

// ---- Workgroup shape ------------------------------------------------------------------
#ifndef MK_BLOCK_THREADS
#define MK_BLOCK_THREADS 256
#endif
#define MK_NUM_WAVES (MK_BLOCK_THREADS / MK_WAVE_SIZE)

// ---- LDS plan (DESIGN.md §12) ---------------------------------------------------------
#ifndef MK_LDS_BYTES
#define MK_LDS_BYTES 65536
#endif
#define MK_PAGE_BYTES MK_SCHED_PAGE_BYTES  // one weight / KV tile
#ifndef MK_NUM_PAGES
#define MK_NUM_PAGES MK_SCHED_NUM_PAGES
#endif
#ifndef MK_REG_STAGES
#define MK_REG_STAGES 2  // tiles held in VGPRs between global load and LDS write
#endif
#define MK_ACT_BYTES MK_SCHED_ACT_BYTES  // activation region
#define MK_SCRATCH_BYTES (MK_LDS_BYTES - MK_NUM_PAGES * MK_PAGE_BYTES - MK_ACT_BYTES)

#define MK_YBUF_FLOATS MK_SCHED_MAX_INSTR_ROWS  // per-row results, attention scores, merge weights
#define MK_HIST_WORDS 256                       // radix-select histogram (8-bit digits)

// ---- Page loads -----------------------------------------------------------------------
#define MK_CHUNK_HALVES 8                                         // one 16-byte chunk = 8 fp16
#define MK_PAGE_CHUNKS (MK_PAGE_BYTES / 16)                       // 512
#define MK_CHUNKS_PER_THREAD (MK_PAGE_CHUNKS / MK_BLOCK_THREADS)  // 2 at 256 threads

// ---- Matvec tiling --------------------------------------------------------------------
// A matvec tile is RPT rows x KT columns of a row-major fp16 matrix. Each row segment is
// KT*2 bytes (512 B at wave32) contiguous: exactly one fully coalesced 16 B load per lane.
#define MK_KT (MK_WAVE_SIZE * MK_CHUNK_HALVES)    // fp16 elements per k tile (256 / 512)
#define MK_RPT (MK_PAGE_BYTES / (MK_KT * 2))      // rows per tile (16 / 8)
#define MK_ROWS_PER_WAVE (MK_RPT / MK_NUM_WAVES)  // rows of a tile each wave owns (2 / 2)
#define MK_ACT_HALVES (MK_ACT_BYTES / 2)
#define MK_ACT_PIECE ((MK_ACT_HALVES / MK_KT) * MK_KT)  // K elements staged in LDS at once

// ---- Attention ------------------------------------------------------------------------
#define MK_ATTN_TK_MAX MK_SCHED_ATTN_TK_MAX  // keys per KV tile (also capped by the page size)
#define MK_MAX_GROUP MK_SCHED_MAX_GROUP
#define MK_ATTN_OUT_PER_THREAD (MK_SCHED_ATTN_MAX_OUT / MK_BLOCK_THREADS)
#define MK_ATTN_PAIRS_PER_THREAD (MK_SCHED_ATTN_SCORE_CAP / MK_BLOCK_THREADS)

// ---- Sampling -------------------------------------------------------------------------
#define MK_K_CAP MK_SCHED_K_CAP
#define MK_MAX_STOP 16
#define MK_POOL_CAP (MK_NUM_PAGES * MK_PAGE_BYTES / 8)  // (value, index) pairs in the page ring

// ---- Counters -------------------------------------------------------------------------
// Each counter lives on its own 128-byte line so polling one never contends with another.
#define MK_COUNTER_STRIDE 32  // uint32 words
#define MK_SPIN_POLLS 32      // polls by thread 0 between workgroup barriers when nothing can be prefetched

// ---- Sanity checks --------------------------------------------------------------------
static_assert(MK_BLOCK_THREADS == MK_SCHED_BLOCK_THREADS,
              "the scheduler sizes attention for MK_SCHED_BLOCK_THREADS threads");
static_assert(MK_BLOCK_THREADS % MK_WAVE_SIZE == 0, "block must be whole waves");
static_assert(MK_NUM_WAVES <= 32, "block reductions keep one slot per wave");
static_assert(MK_SCRATCH_BYTES >= 4096, "LDS plan leaves less than 4 KB of scratch");
static_assert(MK_RPT >= MK_NUM_WAVES && MK_RPT % MK_NUM_WAVES == 0,
              "rows per tile must be a multiple of the wave count");
static_assert(MK_PAGE_CHUNKS % MK_BLOCK_THREADS == 0, "a page must be whole 16-byte chunks per thread");
static_assert(MK_NUM_PAGES >= 3, "the page ring needs >= 3 pages (1 being read, 1 slack, 1 filling)");
static_assert(MK_REG_STAGES >= 1 && MK_REG_STAGES <= MK_NUM_PAGES - 2, "register stages must fit the ring");
static_assert(MK_ACT_PIECE >= MK_KT, "activation region smaller than one k tile");
static_assert(MK_ACT_PIECE * 2 == MK_SCHED_ACT_BYTES,
              "the scheduler assumes hidden <= ACT_BYTES/2 fits one activation piece");
static_assert(MK_LDS_BYTES <= 65536, "static LDS above 64 KB per workgroup");
static_assert(MK_POOL_CAP >= MK_SCHED_SAMPLE_POOL_CAP, "SAMPLE pool smaller than the scheduler assumes");
static_assert(MK_HIST_WORDS % MK_WAVE_SIZE == 0, "histogram scan assigns whole bins per lane");
static_assert(MK_K_CAP <= MK_BLOCK_THREADS, "final top-K sort uses one thread per candidate");
static_assert(MK_SCHED_ATTN_SCORE_CAP <= MK_YBUF_FLOATS, "attention scores live in ybuf");
static_assert(MK_SCHED_ATTN_MAX_OUT % MK_BLOCK_THREADS == 0, "attention outputs per thread");
static_assert(MK_SCHED_ATTN_SCORE_CAP % MK_BLOCK_THREADS == 0, "attention score pairs per thread");

// ---- Error codes (MkState.error_code) -------------------------------------------------
#define MK_ERR_NONE 0u
#define MK_ERR_TIMEOUT 1u
#define MK_ERR_BAD_OPCODE 2u
#define MK_ERR_BAD_ARGS 3u
#define MK_ERR_BAD_FORMAT 4u  // weight format not implemented in this build (Phase 6 adds int8/int4)
