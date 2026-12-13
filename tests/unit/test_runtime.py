"""Host runtime: struct layouts, weight packing, programs, and the engine end to end on the
functional emulator, against an independent HF-convention reference (standard library only).

Nothing here touches a GPU. "Engine on the emulator" means the real host code (packing,
parameter structs, programs, counters, epochs, parity, token ring, sampling, error records)
drives a Python model of the kernel's instruction semantics.
"""

import ctypes as C
import os
import re
import struct
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel import kernel_ref as kr  # noqa: E402
from megakernel.hf import Checkpoint, load_config  # noqa: E402
from megakernel.isa import Flag, Op  # noqa: E402
from megakernel.reference import PyReference  # noqa: E402
from megakernel.runtime import (EmuDevice, Engine, EngineConfig, MegakernelError, SamplingParams,  # noqa: E402
                                WeightPlan, build_programs, qkv_row_order)
from megakernel.runtime import structs as S  # noqa: E402
from megakernel.runtime.emulator import ProtocolError  # noqa: E402
from megakernel.runtime.hip import expected_constants  # noqa: E402
from megakernel.runtime.weights import WeightError  # noqa: E402
from megakernel.sched import CostModel, ScheduleConfig  # noqa: E402
from megakernel.sched.config import ModelDims  # noqa: E402
from megakernel.sim import CheckError, Program, run_session  # noqa: E402
from tests.tiny_models import write_model  # noqa: E402
from tests.tmpdir import project_tempdir  # noqa: E402

# ----------------------------------------------------------------------------------------
# C header <-> ctypes
# ----------------------------------------------------------------------------------------

_SCALARS = {"uint32_t": C.c_uint32, "int32_t": C.c_int32, "uint64_t": C.c_uint64, "int64_t": C.c_int64,
            "float": C.c_float, "char": C.c_char}
_MACROS = {"MK_MAX_STOP": S.MK_MAX_STOP}


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def parse_structs(path):
    src = _read(path)
    src = re.sub(r"//[^\n]*", "", src)
    out = {}
    for name, body in re.findall(r"typedef struct (\w+) \{(.*?)\} \1;", src, re.S):
        fields = []
        for stmt in body.split(";"):
            stmt = " ".join(stmt.split())
            if not stmt:
                continue
            m = re.match(r"((?:const )?\w+\s*\*?)\s*(.*)$", stmt)
            base, decls = m.group(1), m.group(2)
            for decl in decls.split(","):
                decl = decl.strip()
                is_ptr = base.endswith("*") or decl.startswith("*")
                decl = decl.lstrip("*").strip()
                am = re.match(r"(\w+)(?:\[(\w+)\])?$", decl)
                fname, n = am.group(1), am.group(2)
                count = None if n is None else (int(n) if n.isdigit() else _MACROS[n])
                tname = base.replace("const", "").replace("*", "").strip()
                fields.append((fname, "ptr" if is_ptr else tname, count))
        out[name] = fields
    return out


class TestStructs(unittest.TestCase):
    def test_ctypes_mirror_matches_header(self):
        parsed = parse_structs(os.path.join(ROOT, "hip", "include", "mk_params.h"))
        for cname in ("MkMatrix", "MkLayer", "MkModel", "MkCand", "MkState", "MkParams", "MkBuildInfo",
                      "MkDeviceInfo"):
            cls = getattr(S, cname)
            want = parsed[cname]
            got = cls._fields_
            self.assertEqual([f[0] for f in got], [f[0] for f in want], cname)
            for (fname, ctype), (_, tname, count) in zip(got, want):
                base = ctype._type_ if count is not None else ctype
                if count is not None:
                    self.assertEqual(ctype._length_, count, f"{cname}.{fname}")
                if tname == "ptr":
                    self.assertIs(base, C.c_uint64, f"{cname}.{fname} must be a 64-bit pointer")
                elif tname in _SCALARS:
                    self.assertIs(base, _SCALARS[tname], f"{cname}.{fname}")
                else:
                    self.assertIs(base, getattr(S, tname), f"{cname}.{fname}")

    def test_layout_report(self):
        rep = S.layout_report()
        self.assertEqual(rep["sizeof_matrix"], 24)
        self.assertEqual(rep["sizeof_state"], 64)
        self.assertEqual(rep["sizeof_cand"], 8)
        self.assertEqual(rep["off_params_parity"], C.sizeof(S.MkParams) - 4)
        exp = expected_constants()
        self.assertEqual(exp["page_bytes"], 8192)
        bi = S.MkBuildInfo(**{k: v for k, v in exp.items()})
        self.assertEqual(S.check_build_info(bi, exp), [])
        bi.sizeof_params += 8
        self.assertEqual(len(S.check_build_info(bi, exp)), 1)

    def test_header_constants(self):
        txt = _read(os.path.join(ROOT, "hip", "include", "mk_config.h"))
        self.assertIn(f"#define MK_MAX_STOP {S.MK_MAX_STOP}", txt)
        self.assertIn(f"#define MK_COUNTER_STRIDE {S.MK_COUNTER_STRIDE}", txt)
        for name, v in (("NONE", 0), ("TIMEOUT", 1), ("BAD_OPCODE", 2), ("BAD_ARGS", 3), ("BAD_FORMAT", 4)):
            self.assertIn(f"#define MK_ERR_{name} {v}u", txt)
        ptxt = _read(os.path.join(ROOT, "hip", "include", "mk_params.h"))
        for name, v in (("MK_SAMPLE_NORMAL", 0), ("MK_SAMPLE_SKIP", 1), ("MK_SAMPLE_GREEDY", 2),
                        ("MK_MODEL_QKV_BIAS", 1), ("MK_MODEL_QK_NORM", 2), ("MK_FMT_FP16", 0)):
            self.assertRegex(ptxt, rf"#define {name} (0x)?{v}u")


# ----------------------------------------------------------------------------------------
# packing and programs
# ----------------------------------------------------------------------------------------

class _ModelDir:
    """A tiny model written into the project's .tmp directory for one test class."""

    def __init__(self, family, **kw):
        self.tmp = project_tempdir()
        self.path = os.path.join(self.tmp.name, family)
        write_model(self.path, family, seed=kw.pop("seed", 1), **kw)
        self.mc = load_config(self.path)
        self.ck = Checkpoint.open(self.path)

    def close(self):
        self.ck.close()
        self.tmp.cleanup()


class TestPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {f: _ModelDir(f) for f in ("qwen2", "qwen3", "llama")}

    @classmethod
    def tearDownClass(cls):
        for m in cls.models.values():
            m.close()

    def test_qkv_rows(self):
        for fam, md in self.models.items():
            m = md.mc.dims
            order = qkv_row_order(md.mc)
            self.assertEqual(len(order), m.qkv_rows)
            for which, n in (("q", m.q_dim), ("k", m.kv_dim), ("v", m.kv_dim)):
                self.assertEqual(sorted(r for w, r in order if w == which), list(range(n)), fam)
            plan = WeightPlan(md.mc, md.ck)
            blob = plan.blob("layer.1.qkv")
            D, d = m.hidden, m.head_dim
            q = md.ck.fp16_bytes("model.layers.1.self_attn.q_proj.weight")
            k = md.ck.fp16_bytes("model.layers.1.self_attn.k_proj.weight")
            # fused row 1 = q head 0 original row d/2; first k row = k head 0 row 0
            self.assertEqual(blob[D * 2:2 * D * 2], q[(d // 2) * D * 2:(d // 2 + 1) * D * 2])
            r0 = m.q_dim
            self.assertEqual(blob[r0 * D * 2:(r0 + 1) * D * 2], k[:D * 2])
            if m.qkv_bias:
                b = plan.blob("layer.0.b_qkv")
                qb = md.ck.fp16_bytes("model.layers.0.self_attn.q_proj.bias")
                self.assertEqual(b[2:4], qb[2 * (d // 2):2 * (d // 2) + 2])

    def test_plan_layout(self):
        for fam, md in self.models.items():
            plan = WeightPlan(md.mc, md.ck)
            offs = [e.offset for e in plan.entries]
            self.assertTrue(all(o % 256 == 0 for o in offs))
            self.assertEqual(offs, sorted(offs))
            for a, b in zip(plan.entries, plan.entries[1:]):
                self.assertLessEqual(a.offset + a.nbytes, b.offset)
            self.assertEqual("lm_head" in plan, not md.mc.tie_word_embeddings)
            lm = plan.lm_head_matrix(0x1000)
            self.assertEqual(lm.w, 0x1000 + plan.offset("embedding" if md.mc.tie_word_embeddings else "lm_head"))
            L = plan.layer_struct(0, 0)
            self.assertEqual(bool(L.b_qkv), md.mc.dims.qkv_bias)
            self.assertEqual(bool(L.q_norm), md.mc.dims.qk_norm)
            inv = struct.unpack(f"<{md.mc.dims.head_dim // 2}f", plan.blob("inv_freq"))
            self.assertEqual(list(inv), md.mc.inv_freq())

    def test_shape_mismatch_rejected(self):
        md = self.models["qwen2"]
        with project_tempdir() as d:
            p = os.path.join(d, "bad")
            write_model(p, "qwen2", intermediate_size=128)
            cfg_wrong = load_config(p)
            object.__setattr__(cfg_wrong, "dims", ModelDims(2, 64, 4, 2, 16, 136, 320, True, False))
            with Checkpoint.open(p) as ck, self.assertRaises(WeightError):
                WeightPlan(cfg_wrong, ck)
        self.assertIsNotNone(md)

    def test_programs(self):
        md = self.models["qwen3"]
        dec, pre, rc = build_programs(md.mc.dims, ScheduleConfig(5, row_align=8), CostModel.default(5), timing=True)
        self.assertEqual(sum(1 for q in dec.schedule.queues for i in q if i.op == Op.SAMPLE), 1)
        self.assertFalse(any(i.op in (Op.LM_HEAD, Op.SAMPLE) for q in pre.schedule.queues for i in q))
        self.assertLess(pre.n_counters, dec.n_counters)
        self.assertEqual(dec.num_workers, 5)
        self.assertEqual(len(dec.words), dec.n_instructions * 32)
        self.assertTrue(all(w[0] >> 8 & int(Flag.RECORD_TIMING) for w in
                            [dec.words[i * 32:(i + 1) * 32] for i in range(dec.n_instructions)] if w[0] & 0xFF != 255))
        self.assertEqual(dec.counters_bytes, dec.n_counters * 128)


class TestSessionProtocol(unittest.TestCase):
    """The simulator runs prefill/decode program switches with separate counters."""

    def programs(self, W):
        d = ModelDims(2, 64, 4, 2, 16, 128, 256)
        dec = Program.from_schedule(build_programs(d, ScheduleConfig(W, row_align=8), CostModel.default(W))[0].schedule)
        pre = Program.from_schedule(build_programs(d, ScheduleConfig(W, row_align=8), CostModel.default(W))[1].schedule)
        return pre, dec

    def test_alternating_parity_is_race_free(self):
        for W in (2, 3, 6):
            pre, dec = self.programs(W)
            for seed in range(3):
                for strat in ("random", "bursty", "starve_one"):
                    run_session([pre, dec], [0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1], seed=seed, strategy=strat)

    def test_per_program_parity_is_caught(self):
        pre, dec = self.programs(4)
        seq = [0, 0, 0, 1, 1]
        epochs, parities = {0: 0, 1: 0}, []
        for k in seq:
            epochs[k] += 1
            parities.append(epochs[k] & 1)
        with self.assertRaises(CheckError):
            run_session([pre, dec], seq, parities=parities)


# ----------------------------------------------------------------------------------------
# engine on the emulator
# ----------------------------------------------------------------------------------------

def rel_err(got, want):
    return max(abs(a - b) for a, b in zip(got, want)) / max(abs(x) for x in want)


TOL = 5e-3  # fp16 activations / KV cache vs a double-precision reference


class TestEngineEmulated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {f: _ModelDir(f) for f in ("qwen2", "qwen3", "llama")}

    @classmethod
    def tearDownClass(cls):
        for m in cls.models.values():
            m.close()

    def engine(self, fam, workers=5, dev=None, **kw):
        md = self.models[fam]
        kw.setdefault("max_ctx", 64)
        kw.setdefault("max_inflight", 1)
        kw.setdefault("schedule", dict(row_align=8))
        return Engine(md.mc, md.ck, dev or EmuDevice(max_workers=workers), EngineConfig(num_workers=workers, **kw))

    def check_against_reference(self, eng, ref, prompt, n, sp=None, stop_ids=()):
        """Generate with max_inflight=1 and compare the logits of every decode launch."""
        lg = ref.run(prompt[ref.pos:]) if ref.pos < len(prompt) else []
        toks = []
        for tok in eng.generate(prompt, n, sp or SamplingParams(greedy=True), stop_ids=list(stop_ids)):
            self.assertLess(rel_err(eng.read_logits(), lg[-1]), TOL)
            toks.append(tok)
            lg.append(ref.step(tok))
        return toks

    def test_logits_match_reference(self):
        for fam in ("qwen2", "qwen3", "llama"):
            for workers, sched in ((5, dict(row_align=8)), (1, dict(row_align=8)),
                                   (3, dict(row_align=8, deterministic=True)), (4, dict(row_align=8, attn_splits=3))):
                with self.subTest(fam=fam, workers=workers, sched=sched):
                    eng = self.engine(fam, workers, schedule=sched)
                    ref = PyReference(self.models[fam].mc, self.models[fam].ck)
                    toks = self.check_against_reference(eng, ref, [11, 23, 42, 9, 17, 30, 2], 6)
                    self.assertEqual(len(toks), 6)
                    self.assertEqual(eng.kv_len, 7 + 6 - 1)
                    self.assertEqual(eng.stats["prefill_launches"], 6)

    def test_prefill_with_decode_program(self):
        eng = self.engine("llama", prefill_program=False)
        ref = PyReference(self.models["llama"].mc, self.models["llama"].ck)
        self.check_against_reference(eng, ref, [5, 6, 7, 8, 9], 4)
        self.assertNotIn("prefill", eng.programs)

    def test_greedy_matches_reference_argmax(self):
        md = self.models["qwen3"]
        eng = self.engine("qwen3")
        ref = PyReference(md.mc, md.ck)
        prompt = [3, 14, 15, 92]
        lg = ref.run(prompt)[-1]
        out = []
        for tok in eng.generate(prompt, 8, SamplingParams(greedy=True), stop_ids=[]):
            srt = sorted(lg, reverse=True)
            if srt[0] - srt[1] > 1e-2 * abs(srt[0]):  # skip near-ties (fp16 vs double)
                self.assertEqual(tok, max(range(len(lg)), key=lg.__getitem__))
            out.append(tok)
            lg = ref.step(tok)
        self.assertEqual(len(out), 8)

    def test_multi_turn_prefix_reuse(self):
        md = self.models["qwen2"]
        eng = self.engine("qwen2")
        ref = PyReference(md.mc, md.ck)
        p1 = [11, 12, 13, 14]
        t1 = self.check_against_reference(eng, ref, p1, 3)
        p2 = p1 + t1 + [50, 51]
        # the reference continues from its state; the engine reuses its cached KV rows
        ref.reset()
        ref.run(p1 + t1[:-1])
        self.check_against_reference(eng, ref, p2, 3)
        self.assertEqual(eng.stats["cached_tokens"], len(p1) + len(t1) - 1)
        # a diverging prompt reuses only the common prefix
        p3 = p1[:2] + [99, 98]
        ref.reset()
        ref.run(p1[:2])
        self.check_against_reference(eng, ref, p3, 2)
        self.assertEqual(eng.stats["cached_tokens"], 2)

    def test_early_close_keeps_cache_consistent(self):
        md = self.models["llama"]
        eng = self.engine("llama", max_inflight=3)
        gen = eng.generate([7, 8, 9], 10, SamplingParams(greedy=True), stop_ids=[])
        first = [next(gen), next(gen)]
        gen.close()
        self.assertEqual(eng.tokens, [7, 8, 9] + first)
        self.assertEqual(eng.kv_len, 4)
        ref = PyReference(md.mc, md.ck)
        ref.run([7, 8, 9, first[0]])
        eng.cfg.max_inflight = 1  # read_logits() must see the launch of the token just yielded
        self.check_against_reference(eng, ref, [7, 8, 9] + first, 3)

    def test_stop_token(self):
        eng = self.engine("qwen3", max_inflight=3)
        greedy = list(eng.generate([1, 2, 3], 8, SamplingParams(greedy=True), stop_ids=[]))
        stop = greedy[3]
        k = greedy.index(stop)
        dev = eng.dev
        before = dev.launches
        out = list(eng.generate([1, 2, 3], 8, SamplingParams(greedy=True), stop_ids=[stop]))
        self.assertEqual(out, greedy[:k + 1])
        self.assertTrue(eng.read_state().finished)
        launched = dev.launches - before
        self.assertLessEqual(launched, 2 + (k + 1) + 2)  # prefill + decodes + at most 2 lookahead
        # the next request resets `finished` and works
        again = list(eng.generate([1, 2, 3], 2, SamplingParams(greedy=True), stop_ids=[]))
        self.assertEqual(again, greedy[:2])
        # default stop ids come from config.json
        self.assertEqual(self.models["qwen3"].mc.eos_token_ids, (5, 6))

    def test_sampling_follows_kernel_mirror(self):
        eng = self.engine("llama")
        sp = SamplingParams(temperature=0.8, top_p=0.9, top_k=20, seed=1234)
        prompt = [10, 20, 30]
        toks = []
        for tok in eng.generate(prompt, 6, sp, stop_ids=[]):
            logits = eng.read_logits()
            top = kr.sample_topk(logits, eng.rcfg.lm_rows, eng.rcfg.lm_candidates).top
            pos = len(prompt) - 1 + len(toks)
            want = kr.sample_from_sorted(top, sp.temperature, sp.top_k, sp.top_p, kr.uniform01(sp.seed, pos))
            self.assertEqual(tok, want)
            toks.append(tok)
        again = list(eng.generate(prompt, 6, sp, stop_ids=[]))
        self.assertEqual(again, toks)  # same seed, same tokens (cache reused for the prompt)
        other = [list(eng.generate(prompt, 6, SamplingParams(temperature=1.5, seed=s), stop_ids=[]))
                 for s in range(4)]
        self.assertGreater(len({tuple(o) for o in other}), 1)

    def test_context_limit_and_validation(self):
        eng = self.engine("qwen2", max_ctx=12)
        out = list(eng.generate(list(range(10, 20)), 50, SamplingParams(greedy=True), stop_ids=[]))
        self.assertEqual(len(out), 12 - 9)  # last decode position is max_ctx - 1
        with self.assertRaises(ValueError):
            eng.generate([], 3)
        with self.assertRaises(ValueError):
            eng.generate([10 ** 6], 3)
        with self.assertRaises(ValueError):
            eng.generate(list(range(13)), 1)

    def test_error_record_bad_format(self):
        eng = self.engine("qwen2")
        lay = S.MkLayer.from_buffer_copy(eng.dev.download(eng.buf["layers"], C.sizeof(S.MkLayer)))
        lay.gate.fmt = S.MK_FMT_INT8  # not implemented in the fp16 kernel
        eng.dev.upload(eng.buf["layers"], bytes(lay))
        with self.assertRaises(MegakernelError) as cm:
            list(eng.generate([1, 2], 2, SamplingParams(greedy=True)))
        self.assertIn("bad weight format", str(cm.exception))
        self.assertIn("GATE_UP_SILU", str(cm.exception))

    def test_timeout_names_counter(self):
        eng = self.engine("qwen2")
        prog = eng.decode
        # corrupt one wait count in the uploaded decode program: the wait can never be met
        for i in range(prog.n_instructions):
            w = prog.words[i * 32:(i + 1) * 32]
            if w[0] & 0xFF == int(Op.ATTN_REDUCE):
                eng.dev.upload(eng.buf["decode.instructions"] + 4 * (i * 32 + 2), struct.pack("<I", w[2] + 1))
                break
        with self.assertRaises(MegakernelError) as cm:
            list(eng.generate([1], 1, SamplingParams(greedy=True)))
        self.assertIn("timeout", str(cm.exception))
        self.assertIn("APART", str(cm.exception))

    # ---- fault injection: the comparison must notice host-side mistakes ----
    def test_fault_identity_qkv_permutation_detected(self):
        md = self.models["qwen2"]
        with mock.patch("megakernel.runtime.weights.pair_interleave_perm", lambda d: list(range(d))):
            eng = self.engine("qwen2")
        ref = PyReference(md.mc, md.ck)
        lg = ref.run([11, 23, 42])
        next(eng.generate([11, 23, 42], 1, SamplingParams(greedy=True), stop_ids=[]))
        self.assertGreater(rel_err(eng.read_logits(), lg[-1]), 20 * TOL)

    def test_fault_constant_parity_detected(self):
        md = self.models["qwen2"]
        eng = self.engine("qwen2")
        orig = eng._params

        def bad_params(*a, **k):
            p = orig(*a, **k)
            p.parity = 0
            return p

        eng._params = bad_params
        ref = PyReference(md.mc, md.ck)
        lg = ref.run([11, 23, 42, 9])
        next(eng.generate([11, 23, 42, 9], 1, SamplingParams(greedy=True), stop_ids=[]))
        self.assertGreater(rel_err(eng.read_logits(), lg[-1]), 20 * TOL)

    def test_fault_counters_not_reset_detected(self):
        eng = self.engine("llama")
        list(eng.generate([1, 2, 3], 2, SamplingParams(greedy=True), stop_ids=[]))
        eng._begin_session = lambda: None  # forget the per-session reset
        eng._epoch = {k: 0 for k in eng._epoch}
        with self.assertRaises(ProtocolError):
            list(eng.generate([4, 5, 6], 2, SamplingParams(greedy=True), stop_ids=[]))


class TestHipBindingStatic(unittest.TestCase):
    """What can be checked about the HIP binding without loading a library."""

    def test_c_api_exports_match_the_binding(self):
        import megakernel.runtime.hip as H

        with open(os.path.join(ROOT, "hip", "src", "mk_host_api.inc"), encoding="utf-8") as fh:
            src = fh.read()
        body = src[src.index('extern "C" {'):src.index('}  // extern "C"')]
        defined = set(re.findall(r"(?m)^(?:MK_EXPORT )?(?:int|const char\*) (mk_\w+)\(", body))
        exported = set(re.findall(r"(?m)^MK_EXPORT (?:int|const char\*) (mk_\w+)\(", body))
        self.assertEqual(defined, exported, "every C API function needs MK_EXPORT (Windows DLL)")
        with open(H.__file__, encoding="utf-8") as fh:
            bound = set(re.findall(r'"(mk_\w+)": \(', fh.read()))
        self.assertEqual(bound, exported)

    def test_windows_dll_dirs(self):
        from megakernel.runtime.hip import windows_dll_dirs

        lib = os.path.join(ROOT, "build", "megakernel.dll")
        env = {"HIP_PATH": os.path.join("C:", os.sep, "AMD", "ROCm", "6.1")}
        self.assertEqual(windows_dll_dirs(lib, env), [os.path.join(ROOT, "build"), os.path.join(env["HIP_PATH"], "bin")])
        self.assertEqual(windows_dll_dirs(lib, {}), [os.path.join(ROOT, "build")])
        env2 = {"HIP_PATH": "X", "ROCM_PATH": "X"}
        self.assertEqual(len(windows_dll_dirs(lib, env2)), 2)


if __name__ == "__main__":
    unittest.main()
