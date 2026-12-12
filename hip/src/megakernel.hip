// megakernel: the persistent interpreter kernel. UNTESTED ON GPU.
//
// One launch = one decoded token. grid = num_workers workgroups (one per CU, all co-resident:
// DESIGN §4 conditions O1-O8; the host launches with hipLaunchCooperativeKernel), block =
// MK_BLOCK_THREADS. Each workgroup runs its own instruction queue in order:
//
//     fetch -> wait (streaming tiles meanwhile) -> execute -> signal
//
// Queues are sorted by one global topological order and all workers are co-resident, so the
// program cannot deadlock (DESIGN §11); a spin timeout turns any violation of that (or of
// co-residency) into an error record instead of a hung GPU.
//
// Credits: the megakernel / on-GPU interpreter / counter-sync design follows HazyResearch's
// Megakernels and the "Look Ma, No Bubbles!" write-up; this is an independent HIP
// implementation for AMD RDNA (see README.md).

#include <stddef.h>

#include "mk_ops_attn.h"
#include "mk_ops_head.h"
#include "mk_ops_mlp.h"

// ---------------------------------------------------------------------------------------
// Build information: filled identically by the host pass and by the device pass (mk_query),
// so the runtime can detect a library built with different constants or struct layouts.
// ---------------------------------------------------------------------------------------
__host__ __device__ inline void mk_fill_build_info(MkBuildInfo* o) {
  o->isa_hash = MK_ISA_HASH;
  o->wave_size = MK_WAVE_SIZE;
  o->block_threads = MK_BLOCK_THREADS;
  o->lds_bytes = MK_LDS_BYTES;
  o->page_bytes = MK_PAGE_BYTES;
  o->num_pages = MK_NUM_PAGES;
  o->act_bytes = MK_ACT_BYTES;
  o->scratch_bytes = MK_SCRATCH_BYTES;
  o->kt = MK_KT;
  o->rpt = MK_RPT;
  o->act_piece = MK_ACT_PIECE;
  o->max_rows = MK_SCHED_MAX_INSTR_ROWS;
  o->k_cap = MK_K_CAP;
  o->counter_stride = MK_COUNTER_STRIDE;
  o->max_stop = MK_MAX_STOP;
  o->attn_tk_max = MK_ATTN_TK_MAX;
  o->sizeof_params = sizeof(MkParams);
  o->sizeof_layer = sizeof(MkLayer);
  o->sizeof_matrix = sizeof(MkMatrix);
  o->sizeof_model = sizeof(MkModel);
  o->sizeof_state = sizeof(MkState);
  o->sizeof_cand = sizeof(MkCand);
  o->off_params_m = offsetof(MkParams, m);
  o->off_params_pos = offsetof(MkParams, pos);
  o->off_params_stop_ids = offsetof(MkParams, stop_ids);
  o->off_params_seed = offsetof(MkParams, seed);
  o->off_params_top_k = offsetof(MkParams, top_k);
  o->off_layer_b_qkv = offsetof(MkLayer, b_qkv);
  o->off_layer_ln2 = offsetof(MkLayer, ln2);
  o->off_params_parity = offsetof(MkParams, parity);
  o->qgroup = MK_QGROUP;
  o->qkt = MK_QKT;
  o->q8_rpt = MK_SCHED_Q8_RPT;
  o->q4_rpt = MK_SCHED_Q4_RPT;
  for (int i = 0; i < 3; ++i) o->_reserved[i] = 0;
}

extern "C" __global__ void mk_query(MkBuildInfo* out, int32_t* wave_probe) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    mk_fill_build_info(out);
    *wave_probe = (int32_t)__builtin_amdgcn_wavefrontsize();  // what the hardware runs
  }
}

// ---------------------------------------------------------------------------------------
// The megakernel
// ---------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(MK_BLOCK_THREADS) mk_megakernel(MkParams p) {
  __shared__ MkLds s;

  // ---- launch-level checks; the decision is broadcast so it is uniform per workgroup ----
  if (threadIdx.x == 0) {
    // `finished` is set by SAMPLE of an EARLIER launch (stop token): queued launches after it
    // exit at once. It cannot be set by this launch before this worker's work is done,
    // because SAMPLE transitively depends on every instruction of the token.
    const uint32_t fin = __hip_atomic_load(&p.state->finished, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const bool bad = p.pos >= p.m.max_ctx || gridDim.x != p.num_workers || p.step + 1u >= p.ring_len ||
                     p.epoch == 0u || p.parity > 1u || blockDim.x != MK_BLOCK_THREADS;
    if (bad) mk_raise(p, MK_ERR_BAD_ARGS, 0xffffffffu, 0, p.pos, p.m.max_ctx);
    s.misc.flag[2] = (fin != 0u || bad || mk_aborted(p)) ? 1u : 0u;
  }
  __syncthreads();
  if (s.misc.flag[2]) return;

  const uint32_t q0 = p.queue_offset[blockIdx.x], q1 = p.queue_offset[blockIdx.x + 1];
  const MkIns* q = p.instructions + q0;
  const uint32_t qlen = q1 - q0;
  if (qlen == 0u) return;

  MkRing r;
  MkRegs g;
  mk_ring_init(r, p, q, qlen);  // starts no loads yet; the first wait (or step) does
  uint64_t* tim = p.timing ? p.timing + size_t(blockIdx.x) * p.timing_max_instr * 3u : nullptr;

  for (uint32_t i = 0; i < qlen; ++i) {
    const MkIns ins = mk_load_ins(q + i);
    const uint32_t op = mk_ins_op(ins);
    if (op == MK_OP_END) break;
    r.exec_ins = i;  // the ring may now look ahead into instruction i+1
    const bool timed = tim && (mk_ins_flags(ins) & MK_FLAG_RECORD_TIMING) && i < p.timing_max_instr;
    if (timed && threadIdx.x == 0) tim[i * 3u + 0u] = mk_now();  // fetched

    // SYNC POINT (consumer): spin on the instruction's counters while tiles stream in
    if (!mk_wait_streaming(s, r, g, p, ins)) return;  // grid aborted (uniform)
    if (timed && threadIdx.x == 0) tim[i * 3u + 1u] = mk_now();  // dependencies met

#ifdef MK_DEBUG
    const uint32_t cons_before = r.cons;
    const uint32_t tiles = mk_make_job(p, ins).n_tiles;
#endif
    switch (op) {
      case MK_OP_NOP: break;
      case MK_OP_QKV_ROPE: mk_op_qkv_rope(s, r, g, p, ins); break;
      case MK_OP_ATTN_PARTIAL: mk_op_attn_partial(s, r, g, p, ins); break;
      case MK_OP_ATTN_REDUCE: mk_op_attn_reduce(s, p, ins); break;
      case MK_OP_O_PROJ_RESID: mk_op_o_proj(s, r, g, p, ins); break;
      case MK_OP_GATE_UP_SILU: mk_op_gate_up(s, r, g, p, ins); break;
      case MK_OP_DOWN_RESID: mk_op_down(s, r, g, p, ins); break;
      case MK_OP_LM_HEAD: mk_op_lm_head(s, r, g, p, ins); break;
      case MK_OP_SAMPLE: mk_op_sample(s, r, p, ins); break;
      default:
        if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_OPCODE, ins.w[MK_W_ID], 0, op, 0);
        return;  // uniform: op comes from SGPRs
    }
#ifdef MK_DEBUG
    if (r.cons - cons_before != tiles) {  // the op and the streamer disagree on the tile stream
      if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_ARGS, ins.w[MK_W_ID], 0, r.cons - cons_before, tiles);
      return;
    }
#endif

    // SYNC POINT (producer): fence all waves, then one release add on the signal counter
    mk_signal(p, ins.w[MK_W_SIGNAL]);
    if (timed && threadIdx.x == 0) tim[i * 3u + 2u] = mk_now();  // done
  }
}

// ---------------------------------------------------------------------------------------
// Host C API (same translation unit, see the file's header comment)
// ---------------------------------------------------------------------------------------
#include "mk_host_api.inc"
