"""The GPU bring-up ladder: ordered steps from "the library loads" to "a real model matches
PyTorch". Each step compares the *device under test* (DUT) with ``EmuDevice``. A failure
names the first position / layer / stage that disagrees (megakernel/diag.py).

WRITTEN, NOT RUN ON A GPU. The default unit test run executes the ladder with
``EmuDevice`` as the DUT (tests/unit/test_tools.py), which checks the ladder's own code.
Every step except ``library`` runs that way. On a GPU, run the ladder with::

    python tools/gpu_ladder.py                      # HipDevice(0), stops at the first failure
    MK_GPU_TESTS=1 python -m unittest tests.gpu.test_gpu_ladder

| # | Step | What it shows |
|---|---|---|
| 0 | library | library found and loaded, build info host == device, occupancy >= 1 |
| 1 | smoke | one launch of a 1-layer model returns a valid token, no error record |
| 2 | one_layer | 1-layer Qwen2 / Qwen3 / Llama: every layer stage matches the emulator |
| 3 | tiny_models | full tiny models, fp16 / int8 / int4, teacher-forced |
| 4 | workers | 1, 3 and the maximum number of workers give the same results |
| 5 | errors | a corrupted wait count raises TIMEOUT instead of hanging, then the engine recovers |
| 6 | determinism | the deterministic schedule gives bit-identical results run after run (races show up here) |
| 7 | long_context | decode at position 9000 with an injected KV cache |
| 8 | real_model | a real checkpoint (MK_MODEL) vs the PyTorch reference (needs torch) |
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import random
import struct
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from megakernel.diag import compare_engines, rel_err  # noqa: E402
from megakernel.hf import Checkpoint, load_config  # noqa: E402
from megakernel.isa import INSTR_WORDS, Instruction  # noqa: E402
from megakernel.quant.formats import QuantConfig  # noqa: E402
from megakernel.runtime import EmuDevice, Engine, EngineConfig, MegakernelError, SamplingParams  # noqa: E402
from tests.tiny_models import write_model  # noqa: E402
from tests.tmpdir import project_tempdir  # noqa: E402

LLAMA_Q = dict(hidden_size=64, head_dim=16)  # quantizable tiny llama


@dataclass
class Ctx:
    dut: Callable[[], Any]  # () -> Device under test
    ref: Callable[[], Any] = lambda: EmuDevice(max_workers=8)
    quick: bool = False  # fewer tokens / models (emulator-as-DUT runs)
    tol: float = 2e-2
    workdir: str = ""
    log: Callable[[str], None] = print


@dataclass
class StepResult:
    name: str
    status: str  # "pass", "fail", "skip"
    seconds: float
    details: str = ""
    data: Dict[str, Any] = field(default_factory=dict)


class Skip(Exception):
    pass


class StepFailed(AssertionError):
    pass


def _check(cond: bool, msg: str):
    if not cond:
        raise StepFailed(msg)


def _model(ctx: Ctx, family: str, seed: int = 1, **over) -> str:
    name = f"{family}_{seed}_" + hashlib.sha1(repr(sorted(over.items())).encode()).hexdigest()[:10]
    path = os.path.join(ctx.workdir, name)
    if not os.path.isdir(path):
        write_model(path, family, seed=seed, **over)
    return path


def _engines(ctx: Ctx, path: str, max_ctx: int = 64, quant=None, workers=None, schedule=None, **cfg):
    """(DUT engine, reference engine). The reference always uses its own 8-worker schedule, so
    every comparison also checks that a different schedule computes the same model."""
    mc = load_config(path)
    sched = dict(row_align=8, **(schedule or {}))
    out = []
    for make, W in ((ctx.dut, workers), (ctx.ref, 8)):
        dev = make()
        ec = EngineConfig(max_ctx=max_ctx, num_workers=W or dev.caps().max_workers, max_inflight=1, quant=quant,
                          schedule=dict(sched), **cfg)
        with Checkpoint.open(path) as ck:
            out.append(Engine(mc, ck, dev, ec))
    return out


def _tokens(n: int, vocab: int, seed: int = 0) -> List[int]:
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(n)]


def _compare(ctx: Ctx, path: str, n: int, **kw) -> str:
    dut, ref = _engines(ctx, path, **kw)
    try:
        rep = compare_engines(dut, ref, _tokens(n, dut.mc.dims.vocab), tol=ctx.tol)
    finally:
        dut.close()
        ref.close()
    _check(rep.ok, rep.summary())
    return rep.summary()


# ---- steps -------------------------------------------------------------------------------
def step_library(ctx: Ctx) -> str:
    dev = ctx.dut()
    caps = dev.caps()
    if caps.arch == "emu":
        raise Skip("the DUT is the emulator (no library)")
    from megakernel.runtime.hip import find_library

    return (f"library {find_library()}; device {caps.name} ({caps.arch}), {caps.max_workers} co-resident "
            f"workers, wave{caps.wave_size}, wall clock {caps.wall_clock_khz} kHz")


def step_smoke(ctx: Ctx) -> str:
    path = _model(ctx, "qwen2", num_hidden_layers=1)
    dut, ref = _engines(ctx, path)
    try:
        toks = list(dut.generate([1, 2, 3], 1, SamplingParams(greedy=True), stop_ids=[]))
        st = dut.read_state()
        _check(len(toks) == 1 and 0 <= toks[0] < dut.mc.dims.vocab, f"bad token {toks}")
        _check(st.error_code == 0 and st.abort == 0, f"error record {st.error_code}")
        rtok = list(ref.generate([1, 2, 3], 1, SamplingParams(greedy=True), stop_ids=[]))
        e = rel_err(dut.read_logits(), ref.read_logits())
        _check(e < ctx.tol, f"logits rel err {e:.2e} vs the emulator")
        return f"token {toks[0]} (emulator {rtok[0]}), logits rel err {e:.2e}"
    finally:
        dut.close()
        ref.close()


def step_one_layer(ctx: Ctx) -> str:
    out = []
    for fam, over in (("qwen2", {}), ("qwen3", {}), ("llama", {})):
        path = _model(ctx, fam, num_hidden_layers=1, **over)
        out.append(f"{fam}: " + _compare(ctx, path, 4 if ctx.quick else 8).splitlines()[-1].strip())
    return "; ".join(out)


def step_tiny_models(ctx: Ctx) -> str:
    cases = [("qwen2", {}, None), ("qwen3", {}, None), ("llama", {}, None),
             ("qwen2", {}, QuantConfig.uniform("int8")), ("qwen3", {}, QuantConfig.uniform("int4", lm_head="int8")),
             ("llama", LLAMA_Q, QuantConfig.uniform("int4"))]
    if ctx.quick:
        cases = [cases[0], cases[4]]
    out = []
    for fam, over, q in cases:
        path = _model(ctx, fam, **over)
        r = _compare(ctx, path, 6 if ctx.quick else 16, quant=q)
        out.append(f"{fam}/{q.dominant if q else 'fp16'}: ok ({r.splitlines()[-2].strip()})")
    return "; ".join(out)


def step_workers(ctx: Ctx) -> str:
    path = _model(ctx, "qwen3")
    maxw = ctx.dut().caps().max_workers
    out = []
    for W in sorted({1, 3, maxw}):
        dut, ref = _engines(ctx, path, workers=W)
        try:
            rep = compare_engines(dut, ref, _tokens(4, dut.mc.dims.vocab, seed=W), tol=ctx.tol)
        finally:
            dut.close()
            ref.close()
        _check(rep.ok, f"W={W}: " + rep.summary())
        out.append(f"W={W} ok")
    return ", ".join(out)


def step_errors(ctx: Ctx) -> str:
    path = _model(ctx, "qwen2")
    mc = load_config(path)
    with Checkpoint.open(path) as ck:
        eng = Engine(mc, ck, ctx.dut(), EngineConfig(max_ctx=32, max_inflight=1, spin_timeout_ms=200,
                                                     schedule=dict(row_align=8)))
    try:
        prog = eng.programs["decode"]
        words = list(prog.words)
        n = len(words) // INSTR_WORDS
        victim = next(i for i in range(n) if Instruction.decode(words[i * INSTR_WORDS:(i + 1) * INSTR_WORDS]).waits)
        ins = Instruction.decode(words[victim * INSTR_WORDS:(victim + 1) * INSTR_WORDS])
        c, cnt = ins.waits[0]
        bad = dataclasses.replace(ins, waits=((c, cnt + 1),) + tuple(ins.waits[1:]))
        base = eng.buf["decode.instructions"]
        eng.dev.upload(base + 4 * INSTR_WORDS * victim, struct.pack(f"<{INSTR_WORDS}I", *bad.encode()))
        t0 = time.perf_counter()
        try:
            list(eng.generate([1, 2], 1, SamplingParams(greedy=True), stop_ids=[]))
            raise StepFailed("a corrupted wait count did not raise")
        except MegakernelError as e:
            _check("timeout" in str(e).lower(), f"expected a timeout, got: {e}")
            msg = str(e)
        dt = time.perf_counter() - t0
        eng.dev.upload(base, prog.instructions_bytes())  # repair; the next session must work
        toks = list(eng.generate([1, 2], 2, SamplingParams(greedy=True), stop_ids=[]))
        _check(len(toks) == 2, "the engine did not recover")
        return f"raised in {dt:.2f} s: {msg}; recovered"
    finally:
        eng.close()


def step_determinism(ctx: Ctx) -> str:
    path = _model(ctx, "qwen2")
    mc = load_config(path)
    n = 12 if ctx.quick else 512
    with Checkpoint.open(path) as ck:
        eng = Engine(mc, ck, ctx.dut(), EngineConfig(max_ctx=n + 8, max_inflight=2,
                                                     schedule=dict(row_align=8, deterministic=True)))
    try:
        runs = []
        for _ in range(2 if ctx.quick else 3):
            eng.reset()
            toks = list(eng.generate([5, 6, 7], n, SamplingParams(temperature=0.8, seed=99), stop_ids=[]))
            runs.append((toks, eng.read_logits()))
        for i, (t, lg) in enumerate(runs[1:], 1):
            first = next((k for k, (a, b) in enumerate(zip(t, runs[0][0])) if a != b), None)
            _check(first is None, f"run {i} differs from run 0 at token {first}")
            _check(lg == runs[0][1], f"run {i}: final logits not bit-identical")
        return f"{len(runs)} runs x {n} tokens bit-identical"
    finally:
        eng.close()


def inject_kv(eng: Engine, P: int, seed: int = 5):
    """Fill KV rows [0, P) with random fp16 values; return (tokens, k rows, v rows)."""
    m = eng.mc.dims
    rng = random.Random(seed)
    L, G, d, T = m.n_layers, m.n_kv_heads, m.head_dim, eng.cfg.max_ctx

    def h16(x):
        return struct.unpack("<e", struct.pack("<e", x))[0]

    kc = [[[[h16(rng.gauss(0, 1.5)) for _ in range(d)] for _ in range(P)] for _ in range(G)] for _ in range(L)]
    vc = [[[[h16(rng.gauss(0, 1)) for _ in range(d)] for _ in range(P)] for _ in range(G)] for _ in range(L)]
    for l in range(L):
        for g in range(G):
            off = (l * G + g) * T * d * 2
            eng.dev.upload(eng.buf["k_cache"] + off, struct.pack(f"<{P * d}e", *[x for r in kc[l][g] for x in r]))
            eng.dev.upload(eng.buf["v_cache"] + off, struct.pack(f"<{P * d}e", *[x for r in vc[l][g] for x in r]))
    toks = [rng.randrange(m.vocab) for _ in range(P)]
    eng._tokens, eng._kv_len = list(toks), P
    return toks, kc, vc


def step_long_context(ctx: Ctx) -> str:
    P = 2000 if ctx.quick else 9000
    path = _model(ctx, "qwen2", max_position_embeddings=32768,
                  rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=4096))
    dut, ref = _engines(ctx, path, max_ctx=P + 64)
    try:
        errs = []
        for e in (dut, ref):
            toks, _, _ = inject_kv(e, P)
        tk = toks + [11]
        a = list(dut.generate(tk, 3, SamplingParams(greedy=True), stop_ids=[]))
        la = dut.read_logits()
        b = list(ref.generate(tk[:], 3, SamplingParams(greedy=True), stop_ids=[]))
        lb = ref.read_logits()
        _check(dut.stats["cached_tokens"] == P, "the injected cache was not reused")
        if a == b:
            errs.append(rel_err(la, lb))
            _check(errs[-1] < ctx.tol, f"logits rel err {errs[-1]:.2e} at position {P + 2}")
        else:  # a near-tie flipped a token: compare the first step only
            _check(a[0] == b[0], f"first token differs at position {P}: {a[0]} vs {b[0]}")
        return f"positions {P}..{P + 2}: tokens {a} (emulator {b})" + (f", rel err {errs[0]:.2e}" if errs else "")
    finally:
        dut.close()
        ref.close()


def step_real_model(ctx: Ctx) -> str:
    path = os.environ.get("MK_MODEL")
    if not path:
        raise Skip("set MK_MODEL to a HF model directory")
    try:
        import torch  # noqa: F401
    except ImportError:
        raise Skip("torch is not installed") from None
    from megakernel.diag import teacher_forced
    from megakernel.reference.torch_ref import TorchReference

    mc = load_config(path)
    with Checkpoint.open(path) as ck:
        eng = Engine(mc, ck, ctx.dut(), EngineConfig(max_ctx=256, max_inflight=1))
    try:
        toks = _tokens(32, mc.dims.vocab, seed=3)
        ref = TorchReference(path, device="cpu")
        out = ref.forward(toks)
        worst = {"mid": 0.0, "out": 0.0, "logits": 0.0}
        for pos, snap in teacher_forced(eng, toks):
            for l in range(mc.dims.n_layers):
                worst["mid"] = max(worst["mid"], rel_err(snap[("mid", l)], out.resid_mid[l][pos].tolist()))
                worst["out"] = max(worst["out"], rel_err(snap[("out", l)], out.resid_out[l][pos].tolist()))
            worst["logits"] = max(worst["logits"], rel_err(snap[("logits", None)], out.logits[pos].tolist()))
        _check(worst["logits"] < 5e-2, f"worst rel errors {worst}")
        return f"32 positions, worst rel errors {worst}"
    finally:
        eng.close()


STEPS = [("library", step_library), ("smoke", step_smoke), ("one_layer", step_one_layer),
         ("tiny_models", step_tiny_models), ("workers", step_workers), ("errors", step_errors),
         ("determinism", step_determinism), ("long_context", step_long_context), ("real_model", step_real_model)]


def run_ladder(ctx: Ctx, only: Optional[Sequence[str]] = None, keep_going: bool = False) -> List[StepResult]:
    results = []
    own_dir = None
    if not ctx.workdir:
        own_dir = project_tempdir()
        ctx.workdir = own_dir.name
    try:
        for name, fn in STEPS:
            if only and name not in only:
                continue
            t0 = time.perf_counter()
            try:
                details = fn(ctx)
                r = StepResult(name, "pass", time.perf_counter() - t0, details)
            except Skip as e:
                r = StepResult(name, "skip", time.perf_counter() - t0, str(e))
            except Exception as e:  # noqa: BLE001 - report every failure kind
                r = StepResult(name, "fail", time.perf_counter() - t0, f"{type(e).__name__}: {e}",
                               {"traceback": traceback.format_exc()})
            ctx.log(f"[{r.status.upper():4s}] {name} ({r.seconds:.1f} s): {r.details}")
            results.append(r)
            if r.status == "fail" and not keep_going:
                break
    finally:
        if own_dir is not None:
            own_dir.cleanup()
            ctx.workdir = ""
    return results
