"""safetensors reader/writer, dtype conversion and HF config parsing (standard library only)."""

import json
import math
import os
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel.hf import (Checkpoint, ConversionStats, SafetensorsError, UnsupportedModel, encode_floats,  # noqa: E402
                           expected_shapes, parse_config, rope_inv_freq, save_file, to_floats, to_fp16_bytes)
from megakernel.hf.safetensors import _bf16_table, f32_to_f16_bits  # noqa: E402
from megakernel.specs import MODELS  # noqa: E402
from tests.tmpdir import project_tempdir  # noqa: E402


class TestSafetensors(unittest.TestCase):
    def test_round_trip_all_float_dtypes(self):
        vals = [0.0, 1.0, -2.5, 3.140625, 2.0 ** -10, -65504.0]  # exact in every dtype
        with project_tempdir() as d:
            p = os.path.join(d, "m.safetensors")
            t = {f"t_{dt}": (dt, (2, 3), encode_floats(vals, dt)) for dt in ("F16", "BF16", "F32", "F64")}
            t["ints"] = ("I32", (2,), struct.pack("<2i", 5, -6))
            save_file(p, t, {"format": "pt"})
            with Checkpoint.open(p) as ck:
                self.assertEqual(ck.names(), sorted(t))
                self.assertEqual(ck.files[0].metadata, {"format": "pt"})
                for dt in ("F16", "F32", "F64"):
                    self.assertEqual(ck.floats(f"t_{dt}"), vals)
                    self.assertEqual(ck.info(f"t_{dt}").shape, (2, 3))
                bf = ck.floats("t_BF16")
                for a, b in zip(bf, vals):
                    self.assertAlmostEqual(a, b, delta=abs(b) / 128 + 1e-12)
                self.assertEqual(bytes(ck.raw("ints")), struct.pack("<2i", 5, -6))
                with self.assertRaises(KeyError):
                    ck.info("nope")

    def test_sharded_index(self):
        with project_tempdir() as d:
            save_file(os.path.join(d, "a.safetensors"), {"x": ("F16", (2,), encode_floats([1, 2], "F16"))})
            save_file(os.path.join(d, "b.safetensors"), {"y": ("F16", (1,), encode_floats([3], "F16"))})
            with open(os.path.join(d, "model.safetensors.index.json"), "w") as fh:
                json.dump({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}, fh)
            with Checkpoint.open(d) as ck:
                self.assertEqual(ck.names(), ["x", "y"])
                self.assertEqual(ck.floats("y"), [3.0])
            save_file(os.path.join(d, "c.safetensors"), {"x": ("F16", (1,), encode_floats([9], "F16"))})
            with self.assertRaises(SafetensorsError):
                Checkpoint([os.path.join(d, "a.safetensors"), os.path.join(d, "c.safetensors")])

    def test_malformed_files_rejected(self):
        with project_tempdir() as d:
            def write(name, header: bytes, data: bytes = b""):
                p = os.path.join(d, name)
                with open(p, "wb") as fh:
                    fh.write(struct.pack("<Q", len(header)) + header + data)
                return p

            cases = {
                "len.st": struct.pack("<Q", 10 ** 12),
                "json.st": None,
                "range.st": json.dumps({"x": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}).encode(),
                "size.st": json.dumps({"x": {"dtype": "F16", "shape": [3], "data_offsets": [0, 8]}}).encode(),
                "overlap.st": json.dumps({"x": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
                                          "y": {"dtype": "F16", "shape": [2], "data_offsets": [2, 6]}}).encode(),
                "dtype.st": json.dumps({"x": {"dtype": "Q4", "shape": [1], "data_offsets": [0, 1]}}).encode(),
            }
            for name, hdr in cases.items():
                if name == "len.st":
                    p = os.path.join(d, name)
                    with open(p, "wb") as fh:
                        fh.write(hdr)
                elif name == "json.st":
                    p = write(name, b"{not json")
                else:
                    p = write(name, hdr, b"\0" * 6)
                with self.assertRaises(SafetensorsError, msg=name):
                    Checkpoint([p])

    def test_bf16_to_fp16_table(self):
        tab, flags = _bf16_table()
        rnd = __import__("random").Random(0)
        for b in [0, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0, 0x477F, 0x4780, 0x0001, 0x3380, 0x3300] + \
                [rnd.randrange(65536) for _ in range(3000)]:
            (x,) = struct.unpack("<f", struct.pack("<I", b << 16))
            if math.isnan(x):
                self.assertEqual(tab[b] & 0x7C00, 0x7C00)
                self.assertNotEqual(tab[b] & 0x3FF, 0)
                continue
            (h,) = struct.unpack("<e", struct.pack("<H", tab[b]))
            if math.isinf(x):
                self.assertEqual(h, x)
            elif abs(x) > 65504:
                self.assertEqual(h, math.copysign(65504.0, x))
                self.assertTrue(flags[b] & 1)
            else:
                self.assertEqual(h, struct.unpack("<e", struct.pack("<e", x))[0])  # nearest even
                if abs(x) >= 2 ** -14:
                    self.assertEqual(h, x)  # normal fp16 range: exact (bf16 has fewer mantissa bits)
                self.assertEqual(bool(flags[b] & 2), x != 0 and h == 0)

    def test_conversion_stats(self):
        st = ConversionStats()
        out = to_fp16_bytes(encode_floats([1.0, 1e6, -1e6, 1e-10, 0.0], "F32"), "F32", st, "w")
        self.assertEqual(struct.unpack("<5e", out), (1.0, 65504.0, -65504.0, 0.0, 0.0))
        self.assertEqual(st.saturated, {"w": 2})
        self.assertEqual(st.flushed, {"w": 1})
        self.assertEqual(f32_to_f16_bits(float("inf"))[0], 0x7C00)
        bf = to_fp16_bytes(encode_floats([1.5, -3.0, 7e4], "BF16"), "BF16", st, "b")
        self.assertEqual(struct.unpack("<3e", bf)[:2], (1.5, -3.0))
        self.assertEqual(st.saturated["b"], 1)
        self.assertEqual(to_floats(encode_floats([0.25], "BF16"), "BF16"), [0.25])


def hf_config_for(spec) -> dict:
    """A config.json as HF ships it for the models in megakernel/specs.py (fields from memory)."""
    fam = "llama" if spec.name.startswith("Llama") else ("qwen3" if spec.qk_norm else "qwen2")
    c = dict(model_type=fam, hidden_size=spec.hidden, intermediate_size=spec.intermediate,
             num_hidden_layers=spec.n_layers, num_attention_heads=spec.n_heads, num_key_value_heads=spec.n_kv_heads,
             vocab_size=spec.vocab, rms_norm_eps=spec.rms_eps, rope_theta=spec.rope_theta, hidden_act="silu",
             tie_word_embeddings=spec.tied_embeddings, max_position_embeddings=32768)
    if fam != "qwen2":
        c["head_dim"] = spec.head_dim
    if fam == "llama":
        c.update(rope_scaling=dict(factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                   original_max_position_embeddings=8192, rope_type="llama3"),
                 attention_bias=False, max_position_embeddings=131072, eos_token_id=[128001, 128008, 128009])
    else:
        c["eos_token_id"] = 151645
    return c


class TestConfig(unittest.TestCase):
    def test_supported_models(self):
        for spec in MODELS.values():
            mc = parse_config(hf_config_for(spec), {"eos_token_id": [151643] if "Qwen" in spec.name else 128001})
            m = mc.dims
            self.assertEqual((m.n_layers, m.hidden, m.n_heads, m.n_kv_heads, m.head_dim, m.intermediate, m.vocab),
                             (spec.n_layers, spec.hidden, spec.n_heads, spec.n_kv_heads, spec.head_dim,
                              spec.intermediate, spec.vocab), spec.name)
            self.assertEqual((m.qkv_bias, m.qk_norm), (spec.qkv_bias, spec.qk_norm), spec.name)
            self.assertEqual(len(mc.inv_freq()), spec.head_dim // 2)
            self.assertAlmostEqual(mc.attn_scale, 1 / math.sqrt(spec.head_dim))
            self.assertTrue(mc.eos_token_ids)
            shapes = expected_shapes(mc)
            self.assertEqual("lm_head.weight" in shapes, not spec.tied_embeddings)
            n = sum(math.prod(s) for s in shapes.values())
            self.assertGreater(n, 0.3e9)

    def test_eos_merging(self):
        mc = parse_config(hf_config_for(MODELS["Qwen2.5-1.5B"]), {"eos_token_id": [151645, 151643]})
        self.assertEqual(mc.eos_token_ids, (151645, 151643))

    def test_llama3_rope(self):
        d, theta = 64, 5e5
        sc = dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0,
                  original_max_position_embeddings=8192)
        base, scaled = rope_inv_freq(d, theta), rope_inv_freq(d, theta, sc)
        self.assertEqual(base[0], 1.0)
        for b, s in zip(base, scaled):
            wl = 2 * math.pi / b
            if wl < 8192 / 4:
                self.assertEqual(s, b)  # high frequencies untouched
            elif wl > 8192:
                self.assertAlmostEqual(s, b / 32, delta=b * 1e-6)  # low frequencies divided by factor
            else:
                self.assertTrue(b / 32 <= s <= b)
        self.assertEqual(scaled, sorted(scaled, reverse=True))
        for i, v in enumerate(base):
            self.assertAlmostEqual(v, 1 / theta ** (2 * i / d), delta=v * 1e-6)

    def test_unsupported_rejected(self):
        good = hf_config_for(MODELS["Qwen2.5-0.5B"])
        for bad in (dict(model_type="mistral"), dict(hidden_act="gelu"), dict(use_sliding_window=True),
                    dict(rope_scaling=dict(rope_type="dynamic", factor=4.0)), dict(mlp_bias=True),
                    dict(hidden_size=900)):
            with self.assertRaises(UnsupportedModel, msg=str(bad)):
                parse_config({**good, **bad})


if __name__ == "__main__":
    unittest.main()
