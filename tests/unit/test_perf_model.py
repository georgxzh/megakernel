"""Tests for the analytical performance model (standard library only)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from megakernel import perf  # noqa: E402
from megakernel.specs import FORMATS, GPUS, MODELS  # noqa: E402
import perf_model  # noqa: E402


class TestSpecs(unittest.TestCase):
    # Published parameter counts (approximate, in billions) for the planning shapes.
    KNOWN = {
        "Qwen2.5-0.5B": 0.49, "Qwen2.5-1.5B": 1.54, "Qwen2.5-3B": 3.09,
        "Qwen3-0.6B": 0.60, "Qwen3-1.7B": 1.72, "Llama-3.2-1B": 1.24, "Llama-3.2-3B": 3.21,
    }

    def test_param_counts_match_published(self):
        for name, billions in self.KNOWN.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(MODELS[name].total_params / 1e9, billions, delta=0.02)

    def test_format_bits(self):
        self.assertEqual(FORMATS["fp16"].bits_per_weight, 16.0)
        self.assertEqual(FORMATS["int8"].bits_per_weight, 8.5)  # == GGUF Q8_0
        self.assertEqual(FORMATS["int4"].bits_per_weight, 4.5)  # == GGUF Q4_0

    def test_qwen3_q_dim_differs_from_hidden(self):
        m = MODELS["Qwen3-0.6B"]
        self.assertNotEqual(m.q_dim, m.hidden)

    def test_kv_bytes(self):
        m = MODELS["Qwen2.5-1.5B"]  # 28 layers * 2 (K,V) * 2 kv heads * 128 * 2 bytes
        self.assertEqual(m.kv_bytes_per_position(), 28 * 2 * 2 * 128 * 2)

    def test_all_gpus_unverified(self):
        # Honesty guard: nothing may claim to be verified until checked on hardware.
        self.assertTrue(all(not g.verified for g in GPUS.values()))


class TestFormulas(unittest.TestCase):
    def test_ceiling_is_bandwidth_over_bytes(self):
        g, m, f = GPUS["RX 7900 XTX"], MODELS["Llama-3.2-1B"], FORMATS["fp16"]
        expect = g.mem_bw_gbs * 1e9 / m.bytes_per_token(f, 0)
        self.assertAlmostEqual(perf.ceiling_tok_s(g, m, f, 0), expect)

    def test_monotonic_in_format_and_context(self):
        for g in GPUS.values():
            for m in MODELS.values():
                fp16, int8, int4 = (perf.ceiling_tok_s(g, m, FORMATS[k], 1024) for k in ("fp16", "int8", "int4"))
                self.assertLess(fp16, int8)
                self.assertLess(int8, int4)
                self.assertGreater(perf.ceiling_tok_s(g, m, FORMATS["int4"], 512),
                                   perf.ceiling_tok_s(g, m, FORMATS["int4"], 8192))

    def test_estimates_never_exceed_ceiling(self):
        for s in perf.SCENARIOS:
            for m in MODELS:
                for f in FORMATS:
                    e = perf.estimate("RX 9070 XT", m, f, 1024, s)
                    self.assertLess(e.mk_tok_s, e.ceiling_peak_tok_s)
                    self.assertLess(e.conv_tok_s, e.ceiling_peak_tok_s)

    def test_megakernel_overhead_below_conventional(self):
        # The model's assumptions must imply this. If someone edits a scenario so it is
        # false, the doc's conclusions need to be rewritten, so fail loudly.
        for s in perf.SCENARIOS.values():
            for m in MODELS.values():
                self.assertLess(perf.megakernel_overhead_us(m, s), perf.conventional_overhead_us(m, s))

    def test_overhead_matters_more_for_small_quantized_models(self):
        small = perf.estimate("RX 7900 XTX", "Qwen2.5-0.5B", "int4")
        big = perf.estimate("RX 7900 XTX", "Llama-3.2-3B", "fp16")
        self.assertGreater(small.conv_overhead_frac, big.conv_overhead_frac)


class TestCli(unittest.TestCase):
    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = perf_model.main(list(argv))
        return rc, buf.getvalue()

    def test_json_output_parses(self):
        rc, out = self._run("--model", "Qwen2.5-1.5B", "--fmt", "int4", "--format", "json")
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["model"], "Qwen2.5-1.5B")

    def test_markdown_is_labeled_as_estimate(self):
        rc, out = self._run("--model", "Llama-3.2-1B")
        self.assertEqual(rc, 0)
        self.assertIn("Theoretical estimates", out)

    def test_update_doc_is_idempotent(self):
        body = "".join(f"x\n<!-- BEGIN GENERATED:{k} -->\nold\n<!-- END GENERATED:{k} -->\n"
                       for k in perf.generated_doc_sections())
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "doc.md")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(body)
            def read():
                with open(p, encoding="utf-8") as fh:
                    return fh.read()

            with contextlib.redirect_stdout(io.StringIO()):
                perf_model.update_doc(p)
                first = read()
                perf_model.update_doc(p)
                second = read()
            self.assertNotIn("\nold\n", first)
            self.assertEqual(first, second)

    def test_update_doc_fills_empty_markers(self):
        body = "".join(f"<!-- BEGIN GENERATED:{k} -->\n<!-- END GENERATED:{k} -->\n"
                       for k in perf.generated_doc_sections())
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "doc.md")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(body)
            with contextlib.redirect_stdout(io.StringIO()):
                n = perf_model.update_doc(p)
            self.assertEqual(n, len(perf.generated_doc_sections()))
            with open(p, encoding="utf-8") as fh:
                self.assertIn("| Model |", fh.read())


if __name__ == "__main__":
    unittest.main()
