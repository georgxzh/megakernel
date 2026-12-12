"""Phase 8 tools on the emulator: divergence diagnostics, the GPU ladder (emulator as the
device under test), timeline capture/analysis/trace, and the benchmark harness (with a fake
llama-bench). Standard library only; no GPU, no network, nothing installed."""

import io
import json
import math
import os
import random
import struct
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel import bench, diag  # noqa: E402
from megakernel import timeline as tl  # noqa: E402
from megakernel.hf import Checkpoint, load_config  # noqa: E402
from megakernel.isa import INSTR_WORDS, Instruction  # noqa: E402
from megakernel.runtime import EmuDevice, Engine, EngineConfig, SamplingParams  # noqa: E402
from megakernel.sched.config import ModelDims  # noqa: E402
from megakernel.specs import MODELS  # noqa: E402
from tests.gpu import ladder  # noqa: E402
from tests.tiny_models import write_model  # noqa: E402
from tests.tmpdir import project_tempdir  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "tools"))
import bench as bench_tool  # noqa: E402
import timeline as timeline_tool  # noqa: E402


class _Model:
    def __init__(self, family="qwen2", **kw):
        self.tmp = project_tempdir()
        self.path = os.path.join(self.tmp.name, family)
        write_model(self.path, family, seed=1, **kw)
        self.mc = load_config(self.path)

    def engine(self, workers=4, **cfg):
        base = dict(max_ctx=64, max_inflight=1, schedule=dict(row_align=8))
        base.update(cfg)
        with Checkpoint.open(self.path) as ck:
            return Engine(self.mc, ck, EmuDevice(max_workers=workers), EngineConfig(**base))

    def close(self):
        self.tmp.cleanup()


# ----------------------------------------------------------------------------------------
class TestDiag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _Model("qwen2")

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def test_rel_err(self):
        self.assertEqual(diag.rel_err([1.0, 2.0], [1.0, 2.0]), 0.0)
        self.assertAlmostEqual(diag.rel_err([1.0, 2.5], [1.0, 2.0]), 0.25)
        self.assertEqual(diag.rel_err([math.nan], [1.0]), math.inf)
        self.assertEqual(diag.rel_err([math.inf, 1.0], [math.inf, 1.0]), 0.0)
        with self.assertRaises(ValueError):
            diag.rel_err([1.0], [1.0, 2.0])

    def test_identical_devices_agree(self):
        a, b = self.m.engine(workers=3), self.m.engine(workers=5)  # different schedules
        rep = diag.compare_engines(a, b, [3, 1, 4, 1, 5])
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.greedy_agree, 5)
        self.assertLess(rep.worst["logits"], 1e-5)
        self.assertIn("OK", rep.summary())

    def test_divergence_is_localized(self):
        cases = [("layer.0.ln1", (0, "k")), ("layer.0.o", (0, "mid")), ("layer.1.down", (1, "out")),
                 ("ln_f", (None, "logits"))]
        rng = random.Random(0)
        for key, (layer, stage) in cases:
            with self.subTest(key=key):
                dut, ref = self.m.engine(), self.m.engine()
                off = dut.buf["weights"] + dut.plan.offset(key)
                n = dut.plan.entry(key).nbytes // 2 if hasattr(dut.plan, "entry") else 64
                vals = [rng.uniform(-3, 3) for _ in range(min(n, 64))]
                dut.dev.upload(off, struct.pack(f"<{len(vals)}e", *vals))
                rep = diag.compare_engines(dut, ref, [3, 1, 4])
                self.assertFalse(rep.ok)
                self.assertEqual((rep.first.pos, rep.first.layer, rep.first.stage), (0, layer, stage), rep.summary())
                self.assertIn("FIRST DIVERGENCE", rep.summary())

    def test_model_mismatch_rejected(self):
        with project_tempdir() as d:
            p = os.path.join(d, "o")
            write_model(p, "qwen3")
            with Checkpoint.open(p) as ck:
                other = Engine(load_config(p), ck, EmuDevice(max_workers=2), EngineConfig(max_ctx=16))
        with self.assertRaises(ValueError):
            diag.compare_engines(self.m.engine(), other, [1])


# ----------------------------------------------------------------------------------------
class _CorruptLogitsEmu(EmuDevice):
    """A 'broken GPU': runs correctly, then scribbles over the logits."""

    def launch(self, params, num_workers):
        super().launch(params, num_workers)
        self.upload(params.logits, struct.pack("<8f", *([1e3] * 8)))


class TestLadder(unittest.TestCase):
    def test_ladder_with_emulator_dut(self):
        logs = []
        ctx = ladder.Ctx(dut=lambda: EmuDevice(max_workers=5), quick=True, log=logs.append)
        res = ladder.run_ladder(ctx, keep_going=True)
        status = {r.name: r.status for r in res}
        self.assertEqual(status["library"], "skip")
        self.assertEqual(status["real_model"], "skip")
        failed = {r.name: r.details for r in res if r.status == "fail"}
        self.assertEqual(failed, {})
        self.assertEqual(len(logs), len(ladder.STEPS))
        self.assertEqual([r.name for r in res], [n for n, _ in ladder.STEPS])

    def test_ladder_catches_a_broken_device(self):
        ctx = ladder.Ctx(dut=lambda: _CorruptLogitsEmu(max_workers=4), quick=True, log=lambda s: None)
        res = ladder.run_ladder(ctx)  # stops at the first failure
        self.assertEqual([r.status for r in res], ["skip", "fail"])
        self.assertIn("logits rel err", res[-1].details)
        res = ladder.run_ladder(ctx, only=["one_layer"])
        self.assertEqual(res[0].status, "fail")
        self.assertIn("logits", res[0].details)

    def test_ladder_cli(self):
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import gpu_ladder

        with project_tempdir() as d:
            out = os.path.join(d, "r.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = gpu_ladder.main(["--device", "emu", "--quick", "--only", "smoke", "errors", "--json", out])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual([r["status"] for r in data["results"]], ["pass", "pass"])
            self.assertIn("2 passed", buf.getvalue())


# ----------------------------------------------------------------------------------------
class TestTimeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _Model("qwen3")
        eng = cls.m.engine(workers=6, timing=True)
        cls.eng = eng
        cls.dump = tl.capture(eng, [1, 2, 3], 4, SamplingParams(greedy=True), meta={"note": "test"})

    @classmethod
    def tearDownClass(cls):
        cls.eng.close()
        cls.m.close()

    def test_capture_shape_and_dependencies(self):
        d = self.dump
        self.assertEqual(len(d.launches), 4)
        self.assertEqual([l.pos for l in d.launches], [2, 3, 4, 5])
        self.assertTrue(d.meta["synthetic"])
        self.assertEqual(d.meta["note"], "test")
        prog = self.eng.programs["decode"]
        q = d.queues["decode"]
        self.assertEqual(len(q), 6)
        self.assertEqual(sum(len(w) for w in q), prog.n_instructions - 6)  # minus one END per worker
        # every wait is satisfied only after the producers' done times
        sched = prog.schedule
        producers = {}
        for w, queue in enumerate(sched.decoded()):
            for i, ins in enumerate(queue):
                if ins.signal is not None:
                    producers.setdefault(ins.signal, []).append((w, i))
        for L in d.launches:
            for w, queue in enumerate(sched.decoded()):
                for i, ins in enumerate(queue):
                    if i >= len(L.ticks[w]):
                        continue
                    f, r, dn = L.ticks[w][i]
                    self.assertTrue(f <= r <= dn)
                    for c, _cnt in ins.waits:
                        self.assertGreaterEqual(r, max(L.ticks[pw][pi][2] for pw, pi in producers[c]))

    def test_analysis_accounts_for_all_worker_time(self):
        a = tl.analyze(self.dump)
        self.assertAlmostEqual(a["busy_share"] + a["wait_share"] + a["tail_share"], 1.0, places=6)
        self.assertEqual((a["missing"], a["bad_order"]), (0, 0))
        self.assertEqual(a["gap_us"]["median"], 5.0)  # the emulator's synthetic 500-tick launch gap
        self.assertEqual(set(a["by_op"]), {"QKV_ROPE", "ATTN_PARTIAL", "ATTN_REDUCE", "O_PROJ_RESID", "GATE_UP_SILU",
                                           "DOWN_RESID", "LM_HEAD", "SAMPLE"})
        self.assertEqual(sorted(a["by_layer_busy_us"]), [0, 1])
        rep = tl.report(self.dump)
        self.assertIn("SYNTHETIC", rep)
        self.assertNotIn("tokens/s", rep)

    def test_round_trip_trace_and_damage(self):
        d2 = tl.TimingDump.from_json(self.dump.to_json())
        self.assertEqual(tl.analyze(d2), tl.analyze(self.dump))
        tr = json.loads(tl.chrome_trace(self.dump))
        execs = [e for e in tr["traceEvents"] if e.get("cat") == "exec"]
        self.assertEqual(len(execs), 4 * sum(len(w) for w in self.dump.queues["decode"]))
        self.assertEqual(len([e for e in tr["traceEvents"] if e.get("cat") == "launch"]), 4)
        self.assertIn("SYNTHETIC", tr["otherData"]["source"])
        ts = [e["ts"] for e in tr["traceEvents"] if e.get("cat") == "launch"]
        self.assertEqual(ts, sorted(ts))
        # missing and out-of-order entries are counted, not trusted
        bad = tl.TimingDump.from_json(self.dump.to_json())
        bad.launches[0].ticks[0][0] = (0, 0, 0)
        f, r, dn = bad.launches[0].ticks[1][0]
        bad.launches[0].ticks[1][0] = (f, dn + 5, dn)
        a = tl.analyze(bad)
        self.assertEqual((a["missing"], a["bad_order"]), (1, 1))
        self.assertIn("WARNING", tl.report(bad))
        with self.assertRaises(ValueError):
            tl.TimingDump.from_json(json.dumps({"format": 99}))
        self.assertEqual(tl.to_timed_result(self.dump, 0).num_workers, 6)

    def test_capture_preconditions(self):
        e = self.m.engine(workers=2)
        with self.assertRaises(ValueError):
            tl.capture(e, [1], 1)
        e2 = self.m.engine(workers=2, timing=True, max_inflight=2)
        with self.assertRaises(ValueError):
            tl.capture(e2, [1], 1)

    def test_cli(self):
        with project_tempdir() as d:
            out = os.path.join(d, "tl")
            with redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(timeline_tool.main(["capture", self.m.path, "--device", "emu", "--workers", "3",
                                                     "--tokens", "2", "--prompt-len", "4", "--max-ctx", "32",
                                                     "--out", out]), 0)
            self.assertIn("SYNTHETIC", buf.getvalue())
            self.assertEqual(sorted(os.listdir(out)), ["report.txt", "timing.json", "trace.json"])
            with redirect_stdout(io.StringIO()) as buf:
                timeline_tool.main(["report", os.path.join(out, "timing.json")])
            self.assertIn("decode launches", buf.getvalue())
            tp = os.path.join(d, "t.json")
            timeline_tool.main(["trace", os.path.join(out, "timing.json"), "--out", tp])
            with open(tp, encoding="utf-8") as fh:
                self.assertIn("traceEvents", json.load(fh))


# ----------------------------------------------------------------------------------------
LLAMA_BENCH_JSON = """build: 1234 (abcdef) with cc
[
  {"build_commit": "abcdef", "model_type": "qwen2 1.5B Q4_0", "n_gpu_layers": 99, "backends": "ROCm",
   "gpu_info": "Radeon RX 7900 XTX", "flash_attn": false, "n_prompt": 4, "n_gen": 0, "n_depth": 0,
   "avg_ts": 1500.5, "stddev_ts": 12.25},
  {"build_commit": "abcdef", "model_type": "qwen2 1.5B Q4_0", "n_gpu_layers": 99, "backends": "ROCm",
   "gpu_info": "Radeon RX 7900 XTX", "flash_attn": false, "n_prompt": 0, "n_gen": 4, "n_depth": 0,
   "avg_ts": 150.0, "stddev_ts": 1.5}
]
"""


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _Model("qwen2")

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def test_bench_engine_with_a_fake_clock(self):
        eng = self.m.engine(max_inflight=2)
        t = [0.0]

        def clock():
            t[0] += 0.5
            return t[0]

        st = bench.bench_engine(eng, 4, 5, repeats=2, warmup=1, clock=clock)
        self.assertEqual(st.ttft_s, [0.5, 0.5])
        self.assertEqual(st.decode_tok_s, [2.0, 2.0])  # 4 tokens in 2 s
        self.assertEqual(len(st.itl_ms), 2 * 4)
        s = st.summary()
        self.assertEqual(s["prefill_tok_s_median"], 8.0)
        self.assertEqual(s["itl_ms"]["p50"], 500.0)
        with self.assertRaises(ValueError):
            bench.bench_engine(eng, 60, 10)
        with self.assertRaises(ValueError):
            bench.bench_engine(eng, 4, 1)

    def test_llama_bench_command_and_parsing(self):
        cmd = bench.llama_bench_command(["llama-bench"], "m.gguf", [128, 1024], 64, 3)
        self.assertEqual(cmd, ["llama-bench", "-m", "m.gguf", "-ngl", "99", "-r", "3", "-o", "json", "-p", "128,1024",
                               "-n", "64"])
        cmd = bench.llama_bench_command(["llama-bench"], "m.gguf", [128], 64, 3, depth=True, extra=["-fa", "1"])
        self.assertEqual(cmd[-8:], ["-p", "0", "-n", "64", "-d", "128", "-fa", "1"])
        rows = bench.parse_llama_bench_json(LLAMA_BENCH_JSON)
        self.assertEqual([(r["kind"], r["avg_ts"]) for r in rows], [("pp", 1500.5), ("tg", 150.0)])
        with self.assertRaises(ValueError):
            bench.parse_llama_bench_json("no json here")

    def test_run_llama_bench_subprocess(self):
        with project_tempdir() as d:
            fake = os.path.join(d, "fake_llama_bench.py")
            with open(fake, "w", encoding="utf-8") as fh:
                fh.write("import sys\nif '-m' not in sys.argv: sys.exit(3)\nprint(" + repr(LLAMA_BENCH_JSON) + ")\n")
            rows = bench.run_llama_bench([sys.executable, fake, "-m", "x"])
            self.assertEqual(len(rows), 2)
            with self.assertRaises(RuntimeError):
                bench.run_llama_bench([sys.executable, fake])

    def test_full_run_and_report(self):
        eng = self.m.engine(max_inflight=2)
        with project_tempdir() as d:
            fake = os.path.join(d, "fake.py")
            with open(fake, "w", encoding="utf-8") as fh:
                fh.write("print(" + repr(LLAMA_BENCH_JSON) + ")\n")
            res = bench.run_benchmark(eng, [4], 4, repeats=1, warmup=0, llama_cmd=[sys.executable, fake])
            md = bench.report_markdown(res)
            self.assertIn("EMULATOR RUN", md)
            self.assertIn("1500.5 ± 12.2", md)
            self.assertIn("150.0 ± 1.5", md)
            self.assertEqual(res["environment"]["arch"], "emu")
            p = os.path.join(d, "r.json")
            bench.save(res, p)
            with open(p, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["megakernel"][0]["prompt_len"], 4)

    def test_theoretical_estimate_is_labeled(self):
        class FakeMc:
            dims = ModelDims.from_spec(MODELS["Qwen2.5-1.5B"])

        self.assertEqual(bench.spec_name_for(FakeMc), "Qwen2.5-1.5B")
        est = bench.theoretical(FakeMc, "RX 7900 XTX", "int4", 1024)
        self.assertIn("THEORETICAL", est["label"])
        self.assertGreater(est["megakernel_tok_s"], 0)
        self.assertIsNone(bench.spec_name_for(self.m.mc))

    def test_cli_on_emulator(self):
        with project_tempdir() as d:
            j, md, tdir = os.path.join(d, "b.json"), os.path.join(d, "b.md"), os.path.join(d, "tl")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = bench_tool.main([self.m.path, "--device", "emu", "--workers", "3", "--prompt-lens", "3,5",
                                        "--gen", "3", "--repeats", "1", "--warmup", "0", "--json", j, "--md", md,
                                        "--timeline", tdir, "--timeline-tokens", "2"])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn("EMULATOR RUN", out.getvalue())
            with open(j, encoding="utf-8") as fh:
                self.assertEqual([r["prompt_len"] for r in json.load(fh)["megakernel"]], [3, 5])
            self.assertTrue(os.path.isfile(md))
            self.assertEqual(sorted(os.listdir(tdir)), ["report.txt", "timing.json", "trace.json"])


if __name__ == "__main__":
    unittest.main()
