// megakernel: O_PROJ_RESID, GATE_UP_SILU, DOWN_RESID. UNTESTED ON GPU.
#pragma once

#include "mk_matvec.h"

// Store-or-add rule (DESIGN §5, identical in megakernel/sim/semantics.py): a FIRST_K_CHUNK
// partial whose K range is the whole input is the only writer of its rows and STORES
// base + sum; every other partial atomically ADDS (the FIRST_K_CHUNK one also adds the base).
MK_DEV void mk_resid_epilogue(const MkParams& p, const float* y, uint32_t rs, uint32_t rc, bool first, bool store,
                              const MkSrc& base, float* dst) {
  for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) {
    float v = y[i];
    if (first) v += mk_src_load1(base, rs + i);
    if (store) {
      dst[rs + i] = v;
    } else {
      mk_atomic_add_f32(dst + rs + i, v);  // split-K: accumulated at L2
    }
  }
}

// O_PROJ_RESID: resid[p][l].mid[rows] (+)= W_o[rows, k-chunk] . attn_out[k-chunk] (+ x_in)
MK_DEV void mk_op_o_proj(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t l = mk_ins_layer(ins), flags = mk_ins_flags(ins);
  const uint32_t rs = ins.w[MK_O_PROJ_RESID_ROW_START], rc = ins.w[MK_O_PROJ_RESID_ROW_COUNT];
  const uint32_t ks = ins.w[MK_O_PROJ_RESID_K_START], kc = ins.w[MK_O_PROJ_RESID_K_COUNT];
  const uint32_t parity = p.parity;  // residual slot of this token (host alternates it)
  const MkJob j = mk_make_job(p, ins);
  if (j.kind != MK_JOB_MATVEC) {
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_FORMAT, ins.w[MK_W_ID], 0, p.layers[l].o.fmt, MK_FMT_FP16);
    return;
  }
  mk_matvec(s, r, g, p, j, [&](uint32_t kp0, uint32_t kpn) { mk_fill_f16(s, p.attn_out, kp0, kpn); });
  const bool first = (flags & MK_FLAG_FIRST_K_CHUNK) != 0u;
  const bool store = first && ks == 0u && kc == p.m.n_heads * p.m.head_dim;
  MkSrc base{nullptr, nullptr};
  if (first) base = mk_layer_input(p, l, parity, (flags & MK_FLAG_EMBED_INPUT) != 0u, ins.w[MK_W_ID]);
  mk_resid_epilogue(p, s.ybuf, rs, rc, first, store, base, mk_resid(p, parity, l, MK_RESID_MID));
}

// GATE_UP_SILU: h[rows] = silu(W_gate[rows] . n) * (W_up[rows] . n), n = RMSNorm(mid) * ln2
MK_DEV void mk_op_gate_up(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t l = mk_ins_layer(ins);
  const uint32_t rs = ins.w[MK_GATE_UP_SILU_ROW_START], rc = ins.w[MK_GATE_UP_SILU_ROW_COUNT];
  const uint32_t parity = p.parity;  // residual slot of this token (host alternates it)
  const MkLayer& L = p.layers[l];
  const MkJob j = mk_make_job(p, ins);
  if (j.kind != MK_JOB_MATVEC) {
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_FORMAT, ins.w[MK_W_ID], 0, L.gate.fmt, MK_FMT_FP16);
    return;
  }
  MkSrc x{mk_resid(p, parity, l, MK_RESID_MID), nullptr};  // produced in-kernel: coherent
  const float inv = mk_inv_rms(s, p, x, p.m.hidden);
  mk_matvec(s, r, g, p, j, [&](uint32_t kp0, uint32_t kpn) { mk_fill_norm(s, x, L.ln2, inv, kp0, kpn); });
  _Float16* h = reinterpret_cast<_Float16*>(p.h_buf);
  for (uint32_t i = threadIdx.x; i < rc; i += MK_BLOCK_THREADS) {
    const float gt = s.ybuf[j.yoff[0] + i], up = s.ybuf[j.yoff[1] + i];
    h[rs + i] = mk_f2h(mk_silu(gt) * up);  // fp32 then one rounding (HF rounds silu(g) first)
  }
}

// DOWN_RESID: resid[p][l].out[rows] (+)= W_down[rows, k-chunk] . h[k-chunk] (+ mid)
MK_DEV void mk_op_down(MkLds& s, MkRing& r, MkRegs& g, const MkParams& p, const MkIns& ins) {
  const uint32_t l = mk_ins_layer(ins), flags = mk_ins_flags(ins);
  const uint32_t rs = ins.w[MK_DOWN_RESID_ROW_START], rc = ins.w[MK_DOWN_RESID_ROW_COUNT];
  const uint32_t ks = ins.w[MK_DOWN_RESID_K_START], kc = ins.w[MK_DOWN_RESID_K_COUNT];
  const uint32_t parity = p.parity;  // residual slot of this token (host alternates it)
  const MkJob j = mk_make_job(p, ins);
  if (j.kind != MK_JOB_MATVEC) {
    if (threadIdx.x == 0) mk_raise(p, MK_ERR_BAD_FORMAT, ins.w[MK_W_ID], 0, p.layers[l].down.fmt, MK_FMT_FP16);
    return;
  }
  mk_matvec(s, r, g, p, j, [&](uint32_t kp0, uint32_t kpn) { mk_fill_f16(s, p.h_buf, kp0, kpn); });
  const bool first = (flags & MK_FLAG_FIRST_K_CHUNK) != 0u;
  const bool store = first && ks == 0u && kc == p.m.intermediate;
  const MkSrc base{mk_resid(p, parity, l, MK_RESID_MID), nullptr};
  mk_resid_epilogue(p, s.ybuf, rs, rc, first, store, base, mk_resid(p, parity, l, MK_RESID_OUT));
}
