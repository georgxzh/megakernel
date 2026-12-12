"""ctypes mirrors of hip/include/mk_params.h (standard library only).

The field order and types here must match the C structs exactly. Two independent checks keep
them honest:

* a unit test parses ``mk_params.h`` and compares every field (name, type, array length) with
  these classes, in order;
* at load time the runtime compares ``sizeof``/``offsetof`` values reported by the compiled
  library (``MkBuildInfo``, filled by both the host and the device compilation pass) with
  :func:`layout_report`, and refuses to run on any mismatch.
"""

from __future__ import annotations

import ctypes as C
from typing import Dict

MK_MAX_STOP = 16  # hip/include/mk_config.h
MK_COUNTER_STRIDE = 32  # uint32 words per counter (128 B)

MK_FMT_FP16, MK_FMT_INT8, MK_FMT_INT4 = 0, 1, 2
MK_MODEL_QKV_BIAS, MK_MODEL_QK_NORM = 0x1, 0x2
MK_SAMPLE_NORMAL, MK_SAMPLE_SKIP, MK_SAMPLE_GREEDY = 0, 1, 2

# error codes (MkState.error_code), hip/include/mk_config.h
MK_ERR_NONE, MK_ERR_TIMEOUT, MK_ERR_BAD_OPCODE, MK_ERR_BAD_ARGS, MK_ERR_BAD_FORMAT = 0, 1, 2, 3, 4
ERROR_NAMES = {0: "none", 1: "timeout", 2: "bad opcode", 3: "bad arguments", 4: "bad weight format"}

ptr = C.c_uint64  # device addresses are carried as integers (64-bit targets only)


class MkMatrix(C.Structure):
    _fields_ = [("w", ptr), ("scale", ptr), ("fmt", C.c_uint32), ("_pad", C.c_uint32)]


class MkLayer(C.Structure):
    _fields_ = [
        ("qkv", MkMatrix), ("o", MkMatrix), ("gate", MkMatrix), ("up", MkMatrix), ("down", MkMatrix),
        ("b_qkv", ptr), ("q_norm", ptr), ("k_norm", ptr), ("ln1", ptr), ("ln2", ptr),
    ]


class MkModel(C.Structure):
    _fields_ = [
        ("n_layers", C.c_uint32), ("hidden", C.c_uint32), ("n_heads", C.c_uint32), ("n_kv_heads", C.c_uint32),
        ("head_dim", C.c_uint32), ("intermediate", C.c_uint32), ("vocab", C.c_uint32), ("max_ctx", C.c_uint32),
        ("flags", C.c_uint32), ("rms_eps", C.c_float), ("attn_scale", C.c_float), ("_pad", C.c_uint32),
    ]


class MkCand(C.Structure):
    _fields_ = [("value", C.c_float), ("index", C.c_int32)]


class MkState(C.Structure):
    _fields_ = [
        ("finished", C.c_uint32), ("abort", C.c_uint32), ("error_code", C.c_uint32), ("error_worker", C.c_uint32),
        ("error_instr", C.c_uint32), ("error_counter", C.c_uint32), ("error_observed", C.c_uint32),
        ("error_expected", C.c_uint32), ("last_token", C.c_uint32), ("_pad", C.c_uint32 * 7),
    ]


class MkParams(C.Structure):
    _fields_ = [
        # ---- static for a session ----
        ("layers", ptr), ("embedding", ptr), ("lm_head", MkMatrix), ("ln_f", ptr), ("inv_freq", ptr),
        ("k_cache", ptr), ("v_cache", ptr), ("q_buf", ptr), ("attn_part", ptr), ("attn_out", ptr),
        ("h_buf", ptr), ("resid", ptr), ("logits", ptr), ("cand", ptr), ("counters", ptr),
        ("instructions", ptr), ("queue_offset", ptr), ("token_ring", ptr), ("state", ptr), ("timing", ptr),
        ("m", MkModel),
        ("num_workers", C.c_uint32), ("n_counters", C.c_uint32), ("attn_splits", C.c_uint32),
        ("lm_candidates", C.c_uint32), ("ring_len", C.c_uint32), ("timing_max_instr", C.c_uint32),
        ("n_stop", C.c_uint32), ("_pad0", C.c_uint32), ("stop_ids", C.c_int32 * MK_MAX_STOP),
        ("spin_timeout_ticks", C.c_uint64), ("seed", C.c_uint64),
        # ---- per launch ----
        ("pos", C.c_uint32), ("epoch", C.c_uint32), ("step", C.c_uint32), ("sample_mode", C.c_uint32),
        ("temperature", C.c_float), ("top_p", C.c_float), ("top_k", C.c_uint32), ("parity", C.c_uint32),
    ]


class MkBuildInfo(C.Structure):
    _fields_ = [
        ("isa_hash", C.c_uint32),
        ("wave_size", C.c_uint32), ("block_threads", C.c_uint32), ("lds_bytes", C.c_uint32),
        ("page_bytes", C.c_uint32), ("num_pages", C.c_uint32), ("act_bytes", C.c_uint32),
        ("scratch_bytes", C.c_uint32),
        ("kt", C.c_uint32), ("rpt", C.c_uint32), ("act_piece", C.c_uint32), ("max_rows", C.c_uint32),
        ("k_cap", C.c_uint32), ("counter_stride", C.c_uint32), ("max_stop", C.c_uint32),
        ("attn_tk_max", C.c_uint32),
        ("sizeof_params", C.c_uint32), ("sizeof_layer", C.c_uint32), ("sizeof_matrix", C.c_uint32),
        ("sizeof_model", C.c_uint32), ("sizeof_state", C.c_uint32), ("sizeof_cand", C.c_uint32),
        ("off_params_m", C.c_uint32), ("off_params_pos", C.c_uint32), ("off_params_stop_ids", C.c_uint32),
        ("off_params_seed", C.c_uint32), ("off_params_top_k", C.c_uint32),
        ("off_layer_b_qkv", C.c_uint32), ("off_layer_ln2", C.c_uint32),
        ("off_params_parity", C.c_uint32),
        ("qgroup", C.c_uint32), ("qkt", C.c_uint32), ("q8_rpt", C.c_uint32), ("q4_rpt", C.c_uint32),
        ("_reserved", C.c_uint32 * 3),
    ]


class MkDeviceInfo(C.Structure):
    _fields_ = [
        ("arch", C.c_char * 64), ("warp_size", C.c_int32), ("multiprocessor_count", C.c_int32),
        ("shared_mem_per_block", C.c_int64), ("max_threads_per_block", C.c_int32),
        ("cooperative_launch", C.c_int32), ("max_active_blocks_per_cu", C.c_int32), ("num_regs", C.c_int32),
        ("local_size_bytes", C.c_int64), ("static_shared_bytes", C.c_int64), ("wall_clock_rate_khz", C.c_int64),
        ("device_wave_size_probe", C.c_int32), ("_pad", C.c_int32),
    ]


def layout_report() -> Dict[str, int]:
    """The sizeof/offsetof values MkBuildInfo reports, as this Python mirror sees them."""
    return {
        "sizeof_params": C.sizeof(MkParams), "sizeof_layer": C.sizeof(MkLayer),
        "sizeof_matrix": C.sizeof(MkMatrix), "sizeof_model": C.sizeof(MkModel),
        "sizeof_state": C.sizeof(MkState), "sizeof_cand": C.sizeof(MkCand),
        "off_params_m": MkParams.m.offset, "off_params_pos": MkParams.pos.offset,
        "off_params_stop_ids": MkParams.stop_ids.offset, "off_params_seed": MkParams.seed.offset,
        "off_params_top_k": MkParams.top_k.offset, "off_layer_b_qkv": MkLayer.b_qkv.offset,
        "off_layer_ln2": MkLayer.ln2.offset, "off_params_parity": MkParams.parity.offset,
    }


def check_build_info(bi: MkBuildInfo, expect: Dict[str, int]) -> list:
    """Differences between a library's MkBuildInfo and the expected values (empty = OK)."""
    problems = []
    for k, v in expect.items():
        got = getattr(bi, k)
        if got != v:
            problems.append(f"{k}: library reports {got}, host expects {v}")
    return problems
