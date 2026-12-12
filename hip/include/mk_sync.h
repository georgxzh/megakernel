// megakernel: synchronization primitives. UNTESTED ON GPU.
//
// The protocol (DESIGN.md §8), verified in the Python simulator, is:
//
//   producer:  every thread  __threadfence()            (its own stores done, agent scope)
//              __syncthreads()                          (all waves have fenced)
//              thread 0      atomic add, RELEASE, AGENT  (publish)
//
//   consumer:  thread 0      polls an ACQUIRE/AGENT load until (int32)(ctr - epoch*count) >= 0
//              __syncthreads()
//              every thread  acquire fence, AGENT        (invalidate this wave's L0/GL1 view)
//              every thread  reads in-kernel data with mk_ld_* (coherent, bypass L0/GL1)
//
// Both the fence and the coherent loads are used on purpose (belt and braces, risk R2).
// The waiting loop itself lives in mk_stream.h, because it also streams weight tiles.
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "mk_config.h"
#include "mk_params.h"

#ifndef MK_DEV
#define MK_DEV __device__ __forceinline__
#endif

// ---- coherent loads of data produced inside this kernel launch -------------------------
// Agent-scope relaxed atomic loads are emitted with cache-coherence bits on gfx11/gfx12
// (verify in --save-temps ISA: "glc dlc" on gfx11, "scope:SCOPE_DEV" on gfx12), so they
// never hit a stale L0/GL1 line. 8 bytes is the widest atomic load.
MK_DEV uint32_t mk_ld_u32(const uint32_t* p) {
  return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
MK_DEV uint64_t mk_ld_u64(const void* p) {
  return __hip_atomic_load(reinterpret_cast<uint64_t*>(const_cast<void*>(p)), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
}
MK_DEV float mk_ld_f32(const float* p) { return __uint_as_float(mk_ld_u32(reinterpret_cast<const uint32_t*>(p))); }
MK_DEV int32_t mk_ld_i32(const int32_t* p) { return (int32_t)mk_ld_u32(reinterpret_cast<const uint32_t*>(p)); }

// ---- residual atomics -------------------------------------------------------------------
MK_DEV void mk_atomic_add_f32(float* p, float v) {
  // Performed at L2, the coherence point. With -munsafe-fp-atomics the compiler emits the
  // hardware global_atomic_add_f32 on gfx11/gfx12 (verify); otherwise a CAS loop (correct, slower).
  __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// ---- counters ---------------------------------------------------------------------------
MK_DEV uint32_t* mk_counter(const MkParams& p, uint32_t idx) {
  return p.counters + size_t(idx) * MK_COUNTER_STRIDE;
}

MK_DEV bool mk_counter_reached(uint32_t value, uint32_t target) {
  // Wrap-safe: counters are uint32 and only ever increase (DESIGN §8).
  return int32_t(value - target) >= 0;
}

MK_DEV uint32_t mk_poll(const MkParams& p, uint32_t ctr) {
  return __hip_atomic_load(mk_counter(p, ctr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

// SYNC POINT (producer). Must be called by ALL threads of the workgroup, in uniform control
// flow, after the instruction's last global store.
MK_DEV void mk_signal(const MkParams& p, uint32_t ctr) {
  // (1) every thread: complete its own global stores and atomics at agent scope
  __threadfence();
  // (2) all waves have fenced
  __syncthreads();
  // (3) one release RMW publishes everything above to any consumer that acquires the counter
  if (threadIdx.x == 0 && ctr != MK_NO_COUNTER) {
    __hip_atomic_fetch_add(mk_counter(p, ctr), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// SYNC POINT (consumer side, all threads), after thread 0's acquire poll succeeded and a
// __syncthreads(): each wave invalidates its own L0 (and the GL1) so later loads see L2.
MK_DEV void mk_acquire_all() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }

MK_DEV uint64_t mk_now() { return wall_clock64(); }

// Record an error once (first writer wins) and raise the global abort flag. Thread 0 only.
MK_DEV void mk_raise(const MkParams& p, uint32_t code, uint32_t instr, uint32_t ctr, uint32_t observed,
                     uint32_t expected) {
  uint32_t expect0 = 0;
  if (__hip_atomic_compare_exchange_strong(&p.state->error_code, &expect0, code, __ATOMIC_RELAXED,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
    p.state->error_worker = blockIdx.x;
    p.state->error_instr = instr;
    p.state->error_counter = ctr;
    p.state->error_observed = observed;
    p.state->error_expected = expected;
  }
  __hip_atomic_store(&p.state->abort, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

MK_DEV bool mk_aborted(const MkParams& p) {
  return __hip_atomic_load(&p.state->abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u;
}
