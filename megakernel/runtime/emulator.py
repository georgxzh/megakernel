"""Functional emulator of the megakernel on host memory (standard library only).

:class:`EmuDevice` implements the :class:`~megakernel.runtime.device.Device` interface with
plain host memory. ``launch`` reads ``MkParams`` *as bytes* (the ctypes layout), follows its
device pointers into that memory, decodes the instruction queues the host uploaded, and
executes every instruction with the semantics of hip/include/mk_ops_*.h:

* instructions run in global ``instr_id`` order (a valid topological order of the program);
  before each one the emulator checks that its counter waits are satisfied in counter
  memory (``epoch * count``), exactly as the kernel's spin loop would; a wait that would never
  be satisfied becomes a TIMEOUT error record, as on the GPU;
* values are stored with the kernel's precision (fp16 activations / KV cache, fp32
  residuals and logits); arithmetic in between is done in double precision;
* the residual parity, ZERO_DUTY slices and the split-K store-or-add rule are emulated
  literally, so a host-side parity or counter mistake corrupts the results;
* LM_HEAD / SAMPLE use the Python mirrors in ``megakernel/kernel_ref.py``.

What it does **not** model: anything about the GPU itself (timing, memory ordering, caches,
LDS, tiling, wave reductions). It tests the host stack and the instruction semantics, not the
HIP code.
"""

from __future__ import annotations

import bisect
import ctypes as C
import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

from .. import kernel_ref as kr
from ..isa import INSTR_WORDS, U32, Flag, Instruction, IsaError, Op, QkvKind
from ..quant.formats import BY_ID as QBY_ID
from ..quant.formats import QGROUP, dequantize_group
from .device import Device, DeviceCaps, DeviceError, Pending, Ready
from .structs import (MK_COUNTER_STRIDE, MK_ERR_BAD_ARGS, MK_ERR_BAD_FORMAT, MK_ERR_BAD_OPCODE, MK_ERR_TIMEOUT,
                      MK_FMT_FP16, MK_FMT_INT4, MK_FMT_INT8, MK_MAX_STOP, MK_MODEL_QK_NORM, MK_SAMPLE_GREEDY, MK_SAMPLE_SKIP, MkCand,
                      MkLayer, MkMatrix, MkParams, MkState)

RESID_MID, RESID_OUT = 0, 1


class EmuFault(DeviceError):
    """An access outside any allocation (the GPU would fault or corrupt memory)."""


class ProtocolError(DeviceError):
    """A host-side protocol mistake the GPU would turn into a silent race (emulator only)."""


class _Abort(Exception):
    pass


# fixed synthetic durations (ticks) for the fake RECORD_TIMING clock; NOT a cost model
SYNTH_TICKS = {Op.NOP: 1, Op.QKV_ROPE: 30, Op.ATTN_PARTIAL: 20, Op.ATTN_REDUCE: 10, Op.O_PROJ_RESID: 30,
               Op.GATE_UP_SILU: 40, Op.DOWN_RESID: 30, Op.LM_HEAD: 40, Op.SAMPLE: 20}


class EmuDevice(Device):
    def __init__(self, max_workers: int = 8, wave_size: int = 32, wall_clock_khz: int = 100_000,
                 strict: bool = True):
        self.strict = strict
        self._caps = DeviceCaps("emulator", "emu", max_workers, max_workers, wave_size, wall_clock_khz)
        self._starts: List[int] = []
        self._mem: Dict[int, bytearray] = {}
        self._next = 0x1000_0000
        self.launches = 0
        self.executed: Dict[str, int] = {}
        # Synthetic wall clock for RECORD_TIMING (ticks at wall_clock_khz). The emulator
        # executes in instr_id order, then assigns each instruction fetch/ready/done times
        # from fixed per-op durations and its waits: a *fake* timeline with the real data
        # layout, so the timeline tools can be tested. Not a performance model.
        self.clock = 1_000_000
        self.launch_gap_ticks = 500

    # ---- memory ----
    def caps(self) -> DeviceCaps:
        return self._caps

    def malloc(self, nbytes: int) -> int:
        ptr = self._next
        self._next += (max(1, nbytes) + 0xFFFF) // 0x1000 * 0x1000 + 0x1000  # guard gap
        bisect.insort(self._starts, ptr)
        self._mem[ptr] = bytearray(nbytes)
        return ptr

    def free(self, ptr: int) -> None:
        del self._mem[ptr]
        self._starts.remove(ptr)

    def _loc(self, addr: int, n: int) -> Tuple[bytearray, int]:
        if addr == 0:
            raise EmuFault("null pointer access")
        i = bisect.bisect_right(self._starts, addr) - 1
        if i >= 0:
            base = self._starts[i]
            buf = self._mem[base]
            off = addr - base
            if off + n <= len(buf):
                return buf, off
        raise EmuFault(f"access [{addr:#x}, +{n}) outside any allocation")

    def upload(self, ptr: int, data: bytes) -> None:
        buf, off = self._loc(ptr, len(data))
        buf[off:off + len(data)] = data

    def download(self, ptr: int, nbytes: int) -> bytes:
        buf, off = self._loc(ptr, nbytes)
        return bytes(buf[off:off + nbytes])

    def memset(self, ptr: int, value: int, nbytes: int) -> None:
        buf, off = self._loc(ptr, nbytes)
        buf[off:off + nbytes] = bytes([value & 0xFF]) * nbytes

    def download_async(self, ptr: int, nbytes: int) -> Pending:
        return Ready(self.download(ptr, nbytes))

    def synchronize(self) -> None:
        pass

    # typed helpers
    def rd(self, fmt: str, addr: int, n: int) -> List:
        size = struct.calcsize("<" + fmt)
        buf, off = self._loc(addr, size * n)
        return list(struct.unpack_from(f"<{n}{fmt}", buf, off))

    def wr(self, fmt: str, addr: int, vals: Sequence) -> None:
        size = struct.calcsize("<" + fmt)
        buf, off = self._loc(addr, size * len(vals))
        struct.pack_into(f"<{len(vals)}{fmt}", buf, off, *vals)

    def rd_struct(self, cls, addr: int):
        buf, off = self._loc(addr, C.sizeof(cls))
        return cls.from_buffer_copy(bytes(buf[off:off + C.sizeof(cls)]))

    # ---- the kernel ----
    def launch(self, params: MkParams, num_workers: int) -> None:
        if params.num_workers != num_workers or num_workers > self._caps.max_workers:
            raise DeviceError(f"mk_launch: bad worker count {num_workers}")
        p = MkParams.from_buffer_copy(bytes(params))  # the kernel argument is a copy
        self.launches += 1
        _Launch(self, p, num_workers).run()


def _f16(x: float) -> float:
    """Round to fp16 like a saturating hardware conversion (kernel stores use __float2half)."""
    if math.isnan(x):
        return x
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _f32(x: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


class _Launch:
    def __init__(self, dev: EmuDevice, p: MkParams, num_workers: int):
        self.d, self.p, self.W = dev, p, num_workers
        m = p.m
        self.L, self.D, self.H, self.G, self.dh = m.n_layers, m.hidden, m.n_heads, m.n_kv_heads, m.head_dim
        self.F, self.V = m.intermediate, m.vocab
        self.gs = self.H // self.G if self.G else 0
        self.worker = 0
        self.cur = 0

    # ---- error records (mk_raise) ----
    def raise_(self, code: int, instr: int, ctr: int = 0, observed: int = 0, expected: int = 0):
        st = self.p.state
        if self.d.rd("I", st + MkState.error_code.offset, 1)[0] == 0:
            self.d.wr("I", st + MkState.error_code.offset, [code])
            self.d.wr("I", st + MkState.error_worker.offset, [self.worker])
            self.d.wr("I", st + MkState.error_instr.offset, [instr & U32])
            self.d.wr("I", st + MkState.error_counter.offset, [ctr & U32])
            self.d.wr("I", st + MkState.error_observed.offset, [observed & U32])
            self.d.wr("I", st + MkState.error_expected.offset, [expected & U32])
        self.d.wr("I", st + MkState.abort.offset, [1])
        raise _Abort()

    # ---- buffers ----
    def resid(self, parity: int, layer: int, part: int) -> int:
        return self.p.resid + 4 * ((parity * self.L + layer) * 2 + part) * self.D

    def kv(self, base: int, layer: int, g: int, t: int) -> int:
        return base + 2 * (((layer * self.G + g) * self.p.m.max_ctx + t) * self.dh)

    def layer(self, l: int) -> MkLayer:
        return self.d.rd_struct(MkLayer, self.p.layers + l * C.sizeof(MkLayer))

    def counter(self, c: int) -> int:
        return self.p.counters + 4 * MK_COUNTER_STRIDE * c

    def check_fmt(self, mats: Sequence[MkMatrix], ins: Instruction, ld: int, k0: int, kn: int):
        """mk_make_job's format checks: one format per job, known formats, quantized K ranges
        on whole groups, scale arrays present."""
        fmt = mats[0].fmt
        quant = fmt in (MK_FMT_INT8, MK_FMT_INT4)
        ok = fmt == MK_FMT_FP16 or (quant and ld % QGROUP == 0 and k0 % QGROUP == 0 and kn % QGROUP == 0)
        ok = ok and all(m.fmt == fmt and (not quant or m.scale) for m in mats)
        if not ok:
            self.raise_(MK_ERR_BAD_FORMAT, ins.instr_id, 0, mats[0].fmt, MK_FMT_FP16)

    def matvec(self, mat: MkMatrix, ld: int, rows: range, k0: int, act: Sequence[float]) -> List[float]:
        out = []
        n = len(act)
        if mat.fmt == MK_FMT_FP16:
            for r in rows:
                w = self.d.rd("e", mat.w + 2 * (r * ld + k0), n)
                out.append(math.fsum(a * b for a, b in zip(w, act)))
            return out
        fmt = QBY_ID[mat.fmt]
        gb, ng = fmt.group_bytes, ld // QGROUP
        for r in rows:
            data = self.d.download(mat.w + (r * ld + k0) * fmt.bits // 8, n * fmt.bits // 8)
            sc = self.d.rd("H", mat.scale + 2 * (r * ng + k0 // QGROUP), n // QGROUP)
            w: List[float] = []
            for g in range(n // QGROUP):
                w += dequantize_group(fmt, sc[g], data[g * gb:(g + 1) * gb])
            out.append(math.fsum(a * b for a, b in zip(w, act)))
        return out

    def layer_input(self, l: int, embed: bool, ins: Instruction) -> List[float]:
        if embed:
            tok = self.d.rd("i", self.p.token_ring + 4 * self.p.step, 1)[0]
            if not 0 <= tok < self.V:
                self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, 0, tok, self.V)
            return self.d.rd("e", self.p.embedding + 2 * tok * self.D, self.D)
        return self.d.rd("f", self.resid(self.p.parity, l - 1, RESID_OUT), self.D)

    def norm_act(self, x: Sequence[float], w_addr: int) -> List[float]:
        D = len(x)
        inv = 1.0 / math.sqrt(math.fsum(v * v for v in x) / D + self.p.m.rms_eps)
        w = self.d.rd("e", w_addr, D)
        return [_f16(v * inv * wi) for v, wi in zip(x, w)]

    # ---- launch ----
    def run(self):
        p, d = self.p, self.d
        fin = d.rd("I", p.state + MkState.finished.offset, 1)[0]
        abort = d.rd("I", p.state + MkState.abort.offset, 1)[0]
        bad = (p.pos >= p.m.max_ctx or p.step + 1 >= p.ring_len or p.epoch == 0 or p.parity > 1)
        try:
            if bad:
                self.raise_(MK_ERR_BAD_ARGS, 0xFFFFFFFF, 0, p.pos, p.m.max_ctx)
            if fin or abort:
                return
            offs = d.rd("I", p.queue_offset, self.W + 1)
            program: List[Tuple[Instruction, int, int]] = []
            for w in range(self.W):
                for i in range(offs[w], offs[w + 1]):
                    words = d.rd("I", p.instructions + 4 * INSTR_WORDS * i, INSTR_WORDS)
                    try:
                        ins = Instruction.decode(words)
                    except IsaError:
                        self.worker = w
                        self.raise_(MK_ERR_BAD_OPCODE, words[6], 0, words[0] & 0xFF, 0)
                    if ins.op == Op.END:
                        break
                    program.append((ins, w, i - offs[w]))
            program.sort(key=lambda t: t[0].instr_id)
            t0 = d.clock + d.launch_gap_ticks
            tw = [t0] * self.W  # synthetic per-worker clocks
            sig_times: Dict[int, List[int]] = {}
            t_end = t0
            for ins, w, qpos in program:
                self.worker = w
                self.wait(ins)
                self.execute(ins)
                fetch = tw[w]
                ready = fetch
                for c, cnt in ins.waits:
                    ts = sorted(sig_times.get(c, ()))
                    if cnt and len(ts) >= cnt:
                        ready = max(ready, ts[cnt - 1])
                done = ready + SYNTH_TICKS.get(ins.op, 10)
                tw[w] = done
                t_end = max(t_end, done)
                if p.timing and (ins.flags & Flag.RECORD_TIMING) and qpos < p.timing_max_instr:
                    d.wr("Q", p.timing + 8 * 3 * (w * p.timing_max_instr + qpos), [fetch, ready, done])
                if ins.signal is not None:
                    if ins.signal >= p.n_counters:
                        self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, ins.signal, ins.signal, p.n_counters)
                    a = self.counter(ins.signal)
                    d.wr("I", a, [(d.rd("I", a, 1)[0] + 1) & U32])
                    sig_times.setdefault(ins.signal, []).append(done)
                d.executed[ins.op.name] = d.executed.get(ins.op.name, 0) + 1
            d.clock = t_end
        except _Abort:
            return

    def wait(self, ins: Instruction):
        for c, cnt in ins.waits:
            if c >= self.p.n_counters:
                self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, c, c, self.p.n_counters)
            v = self.d.rd("I", self.counter(c), 1)[0]
            target = (self.p.epoch * cnt) & U32
            if ((v - target) & U32) >= 0x80000000:  # (int32)(v - target) < 0: would spin forever
                self.raise_(MK_ERR_TIMEOUT, ins.instr_id, c, v, target)
            if v != target and self.d.strict:
                # In instr_id order every signaller has already run, so a correctly reset
                # counter holds exactly epoch*count. More means stale counts from an earlier
                # session or program: on the GPU the wait would pass too early (a race).
                raise ProtocolError(f"counter {c} = {v} at the wait of instr {ins.instr_id}, expected exactly "
                                    f"{target} (epoch {self.p.epoch} x {cnt}): counters not reset?")

    def execute(self, ins: Instruction):
        op = ins.op
        if op == Op.NOP:
            return
        f = {Op.QKV_ROPE: self.qkv_rope, Op.ATTN_PARTIAL: self.attn_partial, Op.ATTN_REDUCE: self.attn_reduce,
             Op.O_PROJ_RESID: self.o_proj, Op.GATE_UP_SILU: self.gate_up, Op.DOWN_RESID: self.down,
             Op.LM_HEAD: self.lm_head, Op.SAMPLE: self.sample}.get(op)
        if f is None:
            self.raise_(MK_ERR_BAD_OPCODE, ins.instr_id, 0, int(op), 0)
        f(ins)

    # ---- ops (hip/include/mk_ops_attn.h) ----
    def qkv_rope(self, ins: Instruction):
        p, d, D, dh = self.p, self.d, self.D, self.dh
        l = ins.layer
        a = ins.args
        rs, rc, fh, kind = a["row_start"], a["row_count"], a["head"], a["kind"]
        Lw = self.layer(l)
        self.check_fmt([Lw.qkv], ins, D, 0, D)
        x = self.layer_input(l, bool(ins.flags & Flag.EMBED_INPUT), ins)
        act = self.norm_act(x, Lw.ln1)
        y = self.matvec(Lw.qkv, D, range(rs, rs + rc), 0, act)
        if Lw.b_qkv:
            b = d.rd("e", Lw.b_qkv + 2 * rs, rc)
            y = [v + bi for v, bi in zip(y, b)]
        off = rs - fh * dh
        if kind == QkvKind.V:
            gv = fh - self.H - self.G
            d.wr("e", self.kv(p.v_cache, l, gv, p.pos) + 2 * off, [_f16(v) for v in y])
        else:
            if p.m.flags & MK_MODEL_QK_NORM:
                nw_addr = Lw.q_norm if kind == QkvKind.Q else Lw.k_norm
                if rc != dh:
                    self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, 0, rc, dh)
                nw = d.rd("e", nw_addr, dh)
                hinv = 1.0 / math.sqrt(math.fsum(v * v for v in y) / rc + p.m.rms_eps)
                y = [v * hinv * nw[(off + i) // 2 + dh // 2 if i & 1 else (off + i) // 2] for i, v in enumerate(y)]
            if kind == QkvKind.Q:
                dst = p.q_buf + 2 * fh * dh
            else:
                dst = self.kv(p.k_cache, l, fh - self.H, p.pos)
            invf = d.rd("f", p.inv_freq, dh // 2)
            for i in range(rc // 2):
                ip = off // 2 + i
                ang = _f32(float(p.pos) * invf[ip])
                c, s = math.cos(ang), math.sin(ang)
                x1, x2 = y[2 * i], y[2 * i + 1]
                d.wr("e", dst + 2 * ip, [_f16(x1 * c - x2 * s)])
                d.wr("e", dst + 2 * (ip + dh // 2), [_f16(x2 * c + x1 * s)])
        if ins.flags & Flag.ZERO_DUTY:
            zs, zc = a["zero_start"], a["zero_count"]
            if zs + zc > 2 * D:
                self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, 0, zs + zc, 2 * D)
            d.wr("f", self.resid(1 - p.parity, l, RESID_MID) + 4 * zs, [0.0] * zc)

    def attn_partial(self, ins: Instruction):
        p, d, dh, gs = self.p, self.d, self.dh, self.gs
        l = ins.layer
        g, sp, S = ins.args["kv_head"], ins.args["split"], ins.args["n_splits"]
        if S != p.attn_splits or sp >= S:
            self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, 0, S, p.attn_splits)
        j = kr.attn_job(p.pos, sp, S, dh)
        q = [d.rd("e", p.q_buf + 2 * (g * gs + h) * dh, dh) for h in range(gs)]
        keys = list(range(j.a, j.pend)) + ([p.pos] if j.has_cur else [])
        K = [d.rd("e", self.kv(p.k_cache, l, g, t), dh) for t in keys]
        Vv = [d.rd("e", self.kv(p.v_cache, l, g, t), dh) for t in keys]
        out = p.attn_part + 4 * (g * S + sp) * gs * (dh + 2)
        for h in range(gs):
            if keys:
                sc = [p.m.attn_scale * math.fsum(a * b for a, b in zip(q[h], k)) for k in K]
                mx = max(sc)
                e = [math.exp(s - mx) for s in sc]
                o = [math.fsum(e[t] * Vv[t][jj] for t in range(len(keys))) for jj in range(dh)]
                rec = o + [mx, math.fsum(e)]
            else:
                rec = [0.0] * dh + [-math.inf, 0.0]
            d.wr("f", out + 4 * h * (dh + 2), [_f32(v) for v in rec])

    def attn_reduce(self, ins: Instruction):
        p, d, dh, gs = self.p, self.d, self.dh, self.gs
        g, S = ins.args["kv_head"], ins.args["n_splits"]
        base = p.attn_part + 4 * g * S * gs * (dh + 2)
        res = []
        for h in range(gs):
            recs = [d.rd("f", base + 4 * (sp * gs + h) * (dh + 2), dh + 2) for sp in range(S)]
            M = max(r[dh] for r in recs)
            w = [math.exp(r[dh] - M) if r[dh] != -math.inf else 0.0 for r in recs]
            Lsum = math.fsum(wi * r[dh + 1] for wi, r in zip(w, recs))
            res += [_f16(math.fsum(wi * r[jj] for wi, r in zip(w, recs)) / Lsum) for jj in range(dh)]
        d.wr("e", p.attn_out + 2 * g * gs * dh, res)

    # ---- ops (hip/include/mk_ops_mlp.h) ----
    def epilogue(self, y: Sequence[float], rs: int, first: bool, store: bool, base: Optional[Sequence[float]], dst: int):
        vals = list(y)
        if first:
            vals = [v + base[rs + i] for i, v in enumerate(vals)]
        if store:
            self.d.wr("f", dst + 4 * rs, [_f32(v) for v in vals])
        else:
            cur = self.d.rd("f", dst + 4 * rs, len(vals))
            self.d.wr("f", dst + 4 * rs, [_f32(c + v) for c, v in zip(cur, vals)])

    def o_proj(self, ins: Instruction):
        p, d = self.p, self.d
        l, a = ins.layer, ins.args
        rs, rc, ks, kc = a["row_start"], a["row_count"], a["k_start"], a["k_count"]
        Lw = self.layer(l)
        qd = self.H * self.dh
        self.check_fmt([Lw.o], ins, qd, ks, kc)
        act = d.rd("e", p.attn_out + 2 * ks, kc)
        y = self.matvec(Lw.o, qd, range(rs, rs + rc), ks, act)
        first = bool(ins.flags & Flag.FIRST_K_CHUNK)
        store = first and ks == 0 and kc == qd
        base = self.layer_input(l, bool(ins.flags & Flag.EMBED_INPUT), ins) if first else None
        self.epilogue(y, rs, first, store, base, self.resid(p.parity, l, RESID_MID))

    def gate_up(self, ins: Instruction):
        p, d = self.p, self.d
        l, a = ins.layer, ins.args
        rs, rc = a["row_start"], a["row_count"]
        Lw = self.layer(l)
        self.check_fmt([Lw.gate, Lw.up], ins, self.D, 0, self.D)
        x = d.rd("f", self.resid(p.parity, l, RESID_MID), self.D)
        act = self.norm_act(x, Lw.ln2)
        g = self.matvec(Lw.gate, self.D, range(rs, rs + rc), 0, act)
        u = self.matvec(Lw.up, self.D, range(rs, rs + rc), 0, act)
        h = [_f16((gi / (1.0 + math.exp(-gi))) * ui) for gi, ui in zip(g, u)]
        d.wr("e", p.h_buf + 2 * rs, h)

    def down(self, ins: Instruction):
        p, d = self.p, self.d
        l, a = ins.layer, ins.args
        rs, rc, ks, kc = a["row_start"], a["row_count"], a["k_start"], a["k_count"]
        Lw = self.layer(l)
        self.check_fmt([Lw.down], ins, self.F, ks, kc)
        act = d.rd("e", p.h_buf + 2 * ks, kc)
        y = self.matvec(Lw.down, self.F, range(rs, rs + rc), ks, act)
        first = bool(ins.flags & Flag.FIRST_K_CHUNK)
        store = first and ks == 0 and kc == self.F
        base = d.rd("f", self.resid(p.parity, l, RESID_MID), self.D)
        self.epilogue(y, rs, first, store, base, self.resid(p.parity, l, RESID_OUT))

    # ---- ops (hip/include/mk_ops_head.h) ----
    def lm_head(self, ins: Instruction):
        p, d = self.p, self.d
        a = ins.args
        rs, rc, blk = a["row_start"], a["row_count"], a["block"]
        self.check_fmt([p.lm_head], ins, self.D, 0, self.D)
        x = d.rd("f", self.resid(p.parity, self.L - 1, RESID_OUT), self.D)
        act = self.norm_act(x, p.ln_f)
        y = [_f32(v) for v in self.matvec(p.lm_head, self.D, range(rs, rs + rc), 0, act)]
        d.wr("f", p.logits + 4 * rs, y)
        cands = kr.lm_head_candidates(y, rs, p.lm_candidates)
        buf = b"".join(bytes(MkCand(v, i)) for v, i in cands)
        d.upload(p.cand + C.sizeof(MkCand) * blk * p.lm_candidates, buf)

    def sample(self, ins: Instruction):
        p, d = self.p, self.d
        if p.sample_mode == MK_SAMPLE_SKIP:
            return
        nb, br = ins.args["n_blocks"], ins.args["block_rows"]
        Kb = p.lm_candidates
        logits = d.rd("f", p.logits, self.V)
        # The kernel builds its pool from `cand`; check that LM_HEAD's candidates are the ones
        # the mirror derives from the logits (catches cand sizing / indexing mistakes).
        raw = d.download(p.cand, C.sizeof(MkCand) * nb * Kb)
        for b in range(nb):
            got = [(MkCand.from_buffer_copy(raw, 8 * (b * Kb + i)).value, MkCand.from_buffer_copy(raw, 8 * (b * Kb + i)).index)
                   for i in range(Kb)]
            want = kr.lm_head_candidates(logits[b * br:(b + 1) * br], b * br, Kb)
            if [(_f32(v), i) for v, i in want] != [(_f32(v), i) for v, i in got]:
                self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, 0, b, nb)
        try:
            top = kr.sample_topk(logits, br, Kb).top
        except ValueError:
            self.raise_(MK_ERR_BAD_ARGS, ins.instr_id, 0, nb * Kb, 0)
        u = kr.uniform01(p.seed, p.step)
        tok = kr.sample_from_sorted(top, p.temperature, p.top_k, p.top_p, u, greedy=p.sample_mode == MK_SAMPLE_GREEDY)
        d.wr("i", p.token_ring + 4 * (p.step + 1), [tok])
        d.wr("I", p.state + MkState.last_token.offset, [tok & U32])
        for i in range(min(p.n_stop, MK_MAX_STOP)):
            if p.stop_ids[i] == tok:
                d.wr("I", p.state + MkState.finished.offset, [1])
