"""The host engine: owns device buffers, uploads weights and programs, runs tokens.

One ``Engine`` = one model on one device with one KV cache (batch 1). It keeps the token
history whose KV rows are valid, so a follow-up request that shares a prefix with the
previous one (multi-turn chat) only processes the new tokens.

Per request (DESIGN §14):

1. Reset per-session device state: both programs' counters, the residual accumulators and
   the state record (one memset each, stream-ordered). Epochs restart at 1, parity at 0.
2. Upload the prompt tokens that are not cached into ``token_ring[pos]`` (``step == pos``).
3. Prefill: one launch of the *prefill* program per prompt token except the last.
4. Decode: one launch of the *decode* program per new token. Up to ``max_inflight`` launches
   are queued ahead; after each launch the host queues an async read-back of
   ``token_ring[pos + 1]`` and the state record, and yields tokens as they arrive.
5. A stop token makes SAMPLE set ``state.finished``; launches already queued exit at once.

Standard library only. Works with any :class:`~megakernel.runtime.device.Device`; the test
suite runs it on the emulator. **The HIP path is UNTESTED ON GPU.**
"""

from __future__ import annotations

import ctypes as C
import random
import struct
import warnings
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Optional, Sequence

from ..hf.config import ModelConfig
from ..quant.formats import QGROUP, QuantConfig
from ..sched import CostModel, ScheduleConfig
from ..sched.config import LM_CANDIDATES_CAP
from .device import Device, DeviceError
from .program import ProgramImage, build_programs
from .structs import (ERROR_NAMES, MK_MAX_STOP, MK_MODEL_QK_NORM, MK_MODEL_QKV_BIAS, MK_SAMPLE_GREEDY,
                      MK_SAMPLE_NORMAL, MK_SAMPLE_SKIP, MkCand, MkLayer, MkModel, MkParams, MkState)
from .weights import TensorSource, WeightPlan


class MegakernelError(RuntimeError):
    """The kernel wrote an error record (timeout, bad arguments, unsupported format...)."""

    def __init__(self, msg: str, state: MkState):
        super().__init__(msg)
        self.state = state


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 = K_cap (64); larger values are capped at 64 (DESIGN D1)
    seed: Optional[int] = None  # None = random per request
    greedy: bool = False

    def mode(self) -> int:
        return MK_SAMPLE_GREEDY if (self.greedy or self.temperature <= 0.0) else MK_SAMPLE_NORMAL


@dataclass
class EngineConfig:
    max_ctx: int = 8192
    num_workers: Optional[int] = None  # default: what the device can keep co-resident
    schedule: Dict[str, object] = field(default_factory=dict)  # ScheduleConfig overrides
    policy: str = "nondelay"
    gpu: str = "RX 7900 XTX"  # cost-model GPU spec (load balancing only)
    prefill_program: bool = True  # False: prefill with the decode program in SKIP mode
    timing: bool = False  # RECORD_TIMING on every instruction
    max_inflight: int = 2
    spin_timeout_ms: float = 2000.0
    # Weight formats per matrix (Phase 6); None = all fp16. E.g. QuantConfig.uniform("int4", lm_head="int8"),
    # or QuantConfig.source() to keep a GGUF file's Q8_0/Q4_0 tensors as they are.
    quant: Optional[QuantConfig] = None


class Engine:
    def __init__(self, mc: ModelConfig, weights: TensorSource, device: Device,
                 config: Optional[EngineConfig] = None):
        self.mc, self.dev = mc, device
        self.cfg = cfg = config or EngineConfig()
        dims = mc.dims
        caps = device.caps()
        if cfg.max_ctx > mc.max_position_embeddings:
            warnings.warn(f"max_ctx={cfg.max_ctx} exceeds the model's max_position_embeddings="
                          f"{mc.max_position_embeddings}")
        W = cfg.num_workers or caps.max_workers
        if W > caps.max_workers:
            raise DeviceError(f"num_workers={W} > {caps.max_workers} co-resident workgroups (DESIGN §4 O1)")
        # The plan needs no tensor data; it decides each matrix's format, which the schedule
        # depends on (quantized K ranges must start on a 32-element group).
        self.plan = WeightPlan(mc, weights, quant=cfg.quant)
        sched_over = dict(cfg.schedule)
        if self.plan.quantized:
            sched_over["k_align"] = max(int(sched_over.get("k_align", QGROUP)), QGROUP)
        sched_cfg = replace(ScheduleConfig(W), **sched_over)
        fmt = cfg.quant.dominant if cfg.quant else "fp16"
        cost = CostModel.default(W, gpu=cfg.gpu, fmt=fmt if self.plan.quantized else "fp16",
                                 ctx=min(cfg.max_ctx, 4096))
        self.decode, self.prefill, self.rcfg = build_programs(dims, sched_cfg, cost, cfg.policy, cfg.timing,
                                                              prefill=cfg.prefill_program)
        self.num_workers = W

        # ---- device buffers ----
        D, F, d, H, G, V, L = dims.hidden, dims.intermediate, dims.head_dim, dims.n_heads, dims.n_kv_heads, \
            dims.vocab, dims.n_layers
        T, S, Kb = cfg.max_ctx, self.rcfg.attn_splits, self.rcfg.lm_candidates
        n_lm = self.rcfg.n_lm_blocks(dims)
        self.ring_len = T + 1
        self.buf: Dict[str, int] = {}
        self.sizes: Dict[str, int] = {}

        def alloc(name: str, nbytes: int) -> int:
            self.buf[name] = device.malloc(nbytes)
            self.sizes[name] = nbytes
            return self.buf[name]

        alloc("weights", self.plan.total_bytes)
        alloc("layers", L * C.sizeof(MkLayer))
        alloc("k_cache", L * G * T * d * 2)
        alloc("v_cache", L * G * T * d * 2)
        alloc("q_buf", H * d * 2)
        alloc("attn_part", G * S * (H // G) * (d + 2) * 4)
        alloc("attn_out", H * d * 2)
        alloc("h_buf", F * 2)
        alloc("resid", 2 * L * 2 * D * 4)
        alloc("logits", V * 4)
        alloc("cand", n_lm * Kb * C.sizeof(MkCand))
        alloc("token_ring", self.ring_len * 4)
        alloc("state", C.sizeof(MkState))
        self.programs: Dict[str, ProgramImage] = {"decode": self.decode}
        if self.prefill is not None:
            self.programs["prefill"] = self.prefill
        for name, prog in self.programs.items():
            alloc(f"{name}.counters", prog.counters_bytes)
            alloc(f"{name}.instructions", len(prog.words) * 4)
            alloc(f"{name}.queue_offset", len(prog.queue_offset) * 4)
        self.timing_max_instr = max(p.max_queue_len for p in self.programs.values())
        if cfg.timing:
            alloc("timing", W * self.timing_max_instr * 3 * 8)

        # ---- uploads ----
        base = self.buf["weights"]
        for entry, blob in self.plan.iter_blobs():
            device.upload(base + entry.offset, blob)
        table = b"".join(bytes(self.plan.layer_struct(base, l)) for l in range(L))
        device.upload(self.buf["layers"], table)
        for name, prog in self.programs.items():
            device.upload(self.buf[f"{name}.instructions"], prog.instructions_bytes())
            device.upload(self.buf[f"{name}.queue_offset"], prog.queue_offset_bytes())

        # ---- static launch parameters ----
        p = MkParams()
        p.layers, p.embedding = self.buf["layers"], base + self.plan.offset("embedding")
        p.lm_head = self.plan.lm_head_matrix(base)
        p.ln_f, p.inv_freq = base + self.plan.offset("ln_f"), base + self.plan.offset("inv_freq")
        for k in ("k_cache", "v_cache", "q_buf", "attn_part", "attn_out", "h_buf", "resid", "logits", "cand",
                  "token_ring", "state"):
            setattr(p, k, self.buf[k])
        p.timing = self.buf.get("timing", 0)
        flags = (MK_MODEL_QKV_BIAS if dims.qkv_bias else 0) | (MK_MODEL_QK_NORM if dims.qk_norm else 0)
        p.m = MkModel(L, D, H, G, d, F, V, T, flags, mc.rms_eps, mc.attn_scale, 0)
        p.num_workers, p.attn_splits, p.lm_candidates = W, S, Kb
        p.ring_len, p.timing_max_instr = self.ring_len, self.timing_max_instr
        p.spin_timeout_ticks = int(cfg.spin_timeout_ms * caps.wall_clock_khz)
        self._base_params = p

        self._tokens: List[int] = []  # context tokens; KV rows valid for the first _kv_len
        self._kv_len = 0
        self._epoch = {name: 0 for name in self.programs}
        self._launch_index = 0
        self._last_program: Optional[str] = None
        self.stats = dict(prefill_launches=0, decode_launches=0, cached_tokens=0)

    # ------------------------------------------------------------------------------------
    @property
    def tokens(self) -> List[int]:
        return list(self._tokens)

    @property
    def kv_len(self) -> int:
        return self._kv_len

    def reset(self):
        """Forget the cached context."""
        self._tokens, self._kv_len = [], 0

    def close(self):
        self.dev.synchronize()
        for ptr in self.buf.values():
            self.dev.free(ptr)
        self.buf.clear()

    # ------------------------------------------------------------------------------------
    def _begin_session(self):
        self.dev.synchronize()
        for name in self.programs:
            self.dev.memset(self.buf[f"{name}.counters"], 0, self.sizes[f"{name}.counters"])
            self._epoch[name] = 0
        self.dev.memset(self.buf["resid"], 0, self.sizes["resid"])
        self.dev.memset(self.buf["state"], 0, self.sizes["state"])
        if "timing" in self.buf:  # entries an instruction never reaches stay 0 (= missing)
            self.dev.memset(self.buf["timing"], 0, self.sizes["timing"])
        self._launch_index = 0

    def _params(self, program: str, pos: int, mode: int, sp: Optional[SamplingParams], seed: int,
                stop_ids: Sequence[int]) -> MkParams:
        p = MkParams.from_buffer_copy(bytes(self._base_params))
        prog = self.programs[program]
        p.counters = self.buf[f"{program}.counters"]
        p.instructions = self.buf[f"{program}.instructions"]
        p.queue_offset = self.buf[f"{program}.queue_offset"]
        p.n_counters = prog.n_counters
        self._epoch[program] += 1
        p.epoch = self._epoch[program]
        p.parity = self._launch_index & 1
        self._launch_index += 1
        p.pos = p.step = pos
        p.sample_mode = mode
        p.seed = seed & 0xFFFFFFFFFFFFFFFF
        if sp is not None:
            p.temperature, p.top_p = float(sp.temperature), float(sp.top_p)
            p.top_k = int(sp.top_k)
        p.n_stop = len(stop_ids)
        for i, t in enumerate(stop_ids):
            p.stop_ids[i] = int(t)
        return p

    def _launch(self, program: str, p: MkParams):
        self._last_program = program
        self.dev.launch(p, self.num_workers)
        self.stats["prefill_launches" if program == "prefill" or p.sample_mode == MK_SAMPLE_SKIP
                   else "decode_launches"] += 1

    def read_state(self) -> MkState:
        return MkState.from_buffer_copy(self.dev.download(self.buf["state"], C.sizeof(MkState)))

    def _check_state(self, st: MkState):
        if st.error_code or st.abort:
            prog = self.programs.get(self._last_program or "decode", self.decode)
            what = prog.describe(st.error_instr) if st.error_instr != 0xFFFFFFFF else "launch check"
            ctr = ""
            if st.error_code == 1 and st.error_counter < prog.n_counters:
                ctr = f", counter {prog.schedule.counters[st.error_counter].name}"
            name = ERROR_NAMES.get(st.error_code, f"code {st.error_code}")
            raise MegakernelError(
                f"megakernel error: {name} on worker {st.error_worker}, {what}{ctr} "
                f"(observed {st.error_observed}, expected {st.error_expected})", st)

    # ------------------------------------------------------------------------------------
    def generate(self, prompt: Sequence[int], max_new_tokens: int, sampling: Optional[SamplingParams] = None,
                 stop_ids: Optional[Sequence[int]] = None) -> Iterator[int]:
        """Yield up to ``max_new_tokens`` sampled tokens after ``prompt`` (a list of ids that
        includes everything in the conversation so far). Stops after a stop token (which is
        yielded). Closing the generator early is allowed; the cache then holds exactly the
        tokens yielded so far."""
        sp = sampling or SamplingParams()
        prompt = [int(t) for t in prompt]
        n = len(prompt)
        V, T = self.mc.dims.vocab, self.cfg.max_ctx
        if n == 0:
            raise ValueError("prompt must not be empty")
        if any(not 0 <= t < V for t in prompt):
            raise ValueError("prompt contains token ids outside the vocabulary")
        if n > T:
            raise ValueError(f"prompt of {n} tokens exceeds max_ctx={T}")
        stops = list(self.mc.eos_token_ids if stop_ids is None else stop_ids)
        if len(stops) > MK_MAX_STOP:
            raise ValueError(f"at most {MK_MAX_STOP} stop ids")
        if sp.top_k > LM_CANDIDATES_CAP:
            warnings.warn(f"top_k={sp.top_k} is capped at {LM_CANDIDATES_CAP} on the GPU (DESIGN D1)")
        max_new = max(0, min(max_new_tokens, T - (n - 1)))  # last decode position is T - 1
        seed = sp.seed if sp.seed is not None else random.getrandbits(64)
        return self._run(prompt, max_new, sp, stops, seed)

    def _run(self, prompt: List[int], max_new: int, sp: SamplingParams, stops: List[int], seed: int) -> Iterator[int]:
        n = len(prompt)
        c = 0
        hist = self._tokens[:self._kv_len]
        while c < min(len(hist), n) and hist[c] == prompt[c]:
            c += 1
        start = min(c, n - 1)  # the last prompt token always runs through decode
        self.stats["cached_tokens"] = start
        self._tokens, self._kv_len = prompt[:start], start
        self._begin_session()
        ring = self.buf["token_ring"]
        self.dev.upload(ring + 4 * start, struct.pack(f"<{n - start}i", *prompt[start:]))

        # prefill
        for pos in range(start, n - 1):
            if self.prefill is not None:
                self._launch("prefill", self._params("prefill", pos, MK_SAMPLE_SKIP, None, seed, ()))
            else:
                self._launch("decode", self._params("decode", pos, MK_SAMPLE_SKIP, None, seed, ()))
        self._tokens, self._kv_len = list(prompt), n - 1
        if max_new == 0:
            self.dev.synchronize()
            self._check_state(self.read_state())
            return

        # decode with lookahead
        mode = sp.mode()
        pending: deque = deque()
        next_pos = n - 1
        last_pos = n - 2 + max_new
        state_sz = C.sizeof(MkState)
        stopped = False
        try:
            while True:
                while not stopped and next_pos <= last_pos and len(pending) < max(1, self.cfg.max_inflight):
                    self._launch("decode", self._params("decode", next_pos, mode, sp, seed, stops))
                    tok_rd = self.dev.download_async(ring + 4 * (next_pos + 1), 4)
                    st_rd = self.dev.download_async(self.buf["state"], state_sz)
                    pending.append((next_pos, tok_rd, st_rd))
                    next_pos += 1
                if not pending:
                    break
                pos, tok_rd, st_rd = pending.popleft()
                st = MkState.from_buffer_copy(st_rd.result())
                self._check_state(st)
                (tok,) = struct.unpack("<i", tok_rd.result())
                self._tokens.append(tok)
                self._kv_len = pos + 1
                yield tok
                if tok in stops:
                    stopped = True
                    break
        finally:
            # Queued launches either ran (their tokens are discarded) or exited at once
            # because SAMPLE set `finished`. Their KV rows lie beyond _kv_len and are simply
            # overwritten by later requests.
            for _, a, b in pending:
                a.result()
                b.result()
            self.dev.synchronize()

    # ---- debugging / comparison helpers ----------------------------------------------
    def read_logits(self) -> List[float]:
        V = self.mc.dims.vocab
        return list(struct.unpack(f"<{V}f", self.dev.download(self.buf["logits"], 4 * V)))

    def read_resid(self, parity: int, layer: int, part: str = "out") -> List[float]:
        D, L = self.mc.dims.hidden, self.mc.dims.n_layers
        off = 4 * ((parity * L + layer) * 2 + (0 if part == "mid" else 1)) * D
        return list(struct.unpack(f"<{D}f", self.dev.download(self.buf["resid"] + off, 4 * D)))

    def last_parity(self) -> int:
        return (self._launch_index - 1) & 1

    def read_timing(self, program: str = "decode") -> List[List[tuple]]:
        """Per worker: [(fetch, ready, done)] wall_clock64 ticks of the last launch (timing builds)."""
        if "timing" not in self.buf:
            raise RuntimeError("engine was built without timing=True")
        W, M = self.num_workers, self.timing_max_instr
        raw = struct.unpack(f"<{W * M * 3}Q", self.dev.download(self.buf["timing"], W * M * 3 * 8))
        prog = self.programs[program]
        out = []
        for w in range(W):
            n = prog.queue_offset[w + 1] - prog.queue_offset[w] - 1
            out.append([tuple(raw[(w * M + i) * 3:(w * M + i) * 3 + 3]) for i in range(min(n, M))])
        return out


def open_engine(model_path: str, device: Optional[Device] = None, config: Optional[EngineConfig] = None) -> Engine:
    """Load a model onto ``device`` (default: HIP device 0).

    ``model_path`` is a Hugging Face directory (``config.json`` + safetensors) or a ``.gguf``
    file. For GGUF files, ``config.quant`` defaults to ``QuantConfig.source()`` (keep the
    file's Q8_0/Q4_0 tensors as they are)."""
    import os

    from ..hf.config import load_config
    from ..hf.safetensors import Checkpoint

    if device is None:
        from .hip import HipDevice
        device = HipDevice(0)
    if os.path.isfile(model_path) and model_path.lower().endswith(".gguf"):
        from ..quant.gguf import open_gguf

        mc, src = open_gguf(model_path)
        cfg = config or EngineConfig()
        if cfg.quant is None:
            cfg = replace(cfg, quant=QuantConfig.source())
        try:
            return Engine(mc, src, device, cfg)
        finally:
            src.close()
    mc = load_config(model_path)
    ckpt = Checkpoint.open(model_path)
    try:
        return Engine(mc, ckpt, device, config)
    finally:
        ckpt.close()
