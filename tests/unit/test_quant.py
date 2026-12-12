"""Quantized formats, the kernel's dequantization (through its Python mirror), quantized tile
streams, quantization-aware scheduling and packing, GGUF I/O, and the engine end to end on
the emulator with int8 / int4 / GGUF weights (standard library only)."""

import math
import os
import random
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel import kernel_ref as kr  # noqa: E402
from megakernel.hf import Checkpoint, UnsupportedModel, load_config  # noqa: E402
from megakernel.isa import Op  # noqa: E402
from megakernel.quant import formats as qf  # noqa: E402
from megakernel.quant import gguf  # noqa: E402
from megakernel.quant.formats import INT4, INT8, QuantConfig, QuantError  # noqa: E402
from megakernel.reference import PyReference  # noqa: E402
from megakernel.runtime import EmuDevice, Engine, EngineConfig, MegakernelError, SamplingParams, WeightPlan  # noqa: E402
from megakernel.runtime import structs as S  # noqa: E402
from megakernel.runtime.engine import open_engine  # noqa: E402
from megakernel.runtime.weights import qkv_row_order  # noqa: E402
from megakernel.sched import CostModel, ScheduleConfig, build_schedule  # noqa: E402
from megakernel.sched.config import ModelDims  # noqa: E402
from megakernel.specs import FORMATS as SPEC_FORMATS  # noqa: E402
from megakernel.specs import MODELS  # noqa: E402
from tests.tiny_models import write_gguf_model, write_model  # noqa: E402
from tests.tmpdir import project_tempdir  # noqa: E402


def h16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def rel_err(got, want):
    return max(abs(a - b) for a, b in zip(got, want)) / max(abs(x) for x in want)


# ----------------------------------------------------------------------------------------
# formats
# ----------------------------------------------------------------------------------------
class TestFormats(unittest.TestCase):
    def test_reference_quantizers_by_hand(self):
        # Q8_0: amax 127 -> d = 1, q = round half away from zero
        x = [127.0, -63.5, 0.49, -0.5, 2.5] + [0.0] * 27
        d, q = qf.quantize_group_q8(x)
        self.assertEqual(qf._f16_val(d), 1.0)
        self.assertEqual(list(struct.unpack("<5b", q[:5])), [127, -64, 0, -1, 3])
        # Q4_0: the largest-magnitude value (-2) maps to q = 0, d = max / -8 = 0.25
        x = [-2.0, 1.0, 1.75, 0.1] + [0.0] * 28
        d, q = qf.quantize_group_q4(x)
        self.assertEqual(qf._f16_val(d), 0.25)
        lo = [b & 0xF for b in q]
        self.assertEqual(lo[:4], [0, 12, 15, 8])  # 1/0.25 + 8 = 12, 1.75 -> 15, 0.1 -> 8
        self.assertEqual(qf.dequantize_group(INT4, d, q)[:4], [-2.0, 1.0, 1.75, 0.0])
        # element j + 16 lives in the high nibble of byte j
        x = [0.0] * 32
        x[16], x[0] = -8.0, 4.0
        d, q = qf.quantize_group_q4(x)
        self.assertEqual(q[0] >> 4, 0)
        self.assertEqual(q[0] & 0xF, 12)
        # all-zero groups
        self.assertEqual(qf.quantize_group_q8([0.0] * 32), (0, bytes(32)))
        self.assertEqual(qf.dequantize_group(INT4, *qf.quantize_group_q4([0.0] * 32)), [0.0] * 32)

    def test_error_bounds_and_layout(self):
        rng = random.Random(0)
        for fmt in (INT8, INT4):
            rows, k = 5, 96
            v = [rng.gauss(0, 1) * (10 if i % 7 == 0 else 1) for i in range(rows * k)]
            m = qf.quantize(fmt, v, rows, k)
            self.assertEqual(len(m.data), rows * k * fmt.bits // 8)
            self.assertEqual(len(m.scales), rows * k // 32 * 2)
            dq = m.dequantize()
            for g in range(rows * k // 32):
                d = abs(qf._f16_val(struct.unpack_from("<H", m.scales, 2 * g)[0]))
                for i in range(32):
                    e = abs(v[32 * g + i] - dq[32 * g + i])
                    # half a step, plus the fp16 rounding of the scale (|q| * d * 2^-11); int4
                    # clamps the top code at +7, so values near +8d lose up to a whole step
                    bound = d * (0.5 + 127 / 2048) if fmt is INT8 else d * (1.0 + 8 / 2048)
                    self.assertLessEqual(e, bound * (1 + 1e-6) + 1e-12)
            # GGUF blocks round trip, row selection is exact
            g = qf.to_gguf_blocks(m)
            self.assertEqual(len(g), rows * k // 32 * (2 + fmt.group_bytes))
            m2 = qf.repack_gguf_blocks(fmt, g, rows, k)
            self.assertEqual((m2.data, m2.scales), (m.data, m.scales))
            self.assertEqual(m.select_rows([4, 0]).dequantize(), dq[4 * k:5 * k] + dq[:k])
        with self.assertRaises(QuantError):
            qf.quantize(INT8, [0.0] * 40, 1, 40)
        with self.assertRaises(QuantError):
            qf.repack_gguf_blocks(INT8, b"\0" * 33, 1, 32)

    def test_costs_match_the_performance_model(self):
        for name, fmt in qf.FORMATS.items():
            bits = (fmt.data_bytes(1, 4096) + fmt.scale_bytes(1, 4096)) * 8 / 4096
            self.assertEqual(bits, SPEC_FORMATS[name].bits_per_weight)

    def test_tile_geometry(self):
        for fmt in (INT8, INT4):
            R, dch = fmt.rows_per_tile, fmt.chunks_per_tile_row
            self.assertLessEqual(R * (dch * 16 + qf.GROUPS_PER_TILE * 2), 8192)
            self.assertGreater((R + 1) * (dch * 16 + qf.GROUPS_PER_TILE * 2), 8192)  # as many rows as fit
            self.assertLessEqual(R * dch, 2 * 256)  # MK_QITEMS_PER_THREAD
            self.assertLessEqual(R * qf.GROUPS_PER_TILE, 2 * 256)  # MK_QSC_PER_THREAD
        self.assertEqual((INT8.rows_per_tile, INT4.rows_per_tile), (30, 56))
        with open(os.path.join(ROOT, "hip", "include", "mk_params.h"), encoding="utf-8") as fh:
            hdr = fh.read()
        self.assertIn(f"#define MK_FMT_INT8 {INT8.fmt_id}u", hdr)
        self.assertIn(f"#define MK_FMT_INT4 {INT4.fmt_id}u", hdr)
        self.assertEqual((S.MK_FMT_INT8, S.MK_FMT_INT4), (INT8.fmt_id, INT4.fmt_id))

    def test_quant_config(self):
        q = QuantConfig.uniform("int4", lm_head="int8")
        self.assertEqual((q.format_of("down"), q.format_of("lm_head"), q.dominant), ("int4", "int8", "int4"))
        self.assertFalse(QuantConfig().any_quantized)
        with self.assertRaises(QuantError):
            QuantConfig(gate="int4").validate()
        with self.assertRaises(QuantError):
            QuantConfig.uniform("int3").validate()


# ----------------------------------------------------------------------------------------
# the kernel's dequantization arithmetic (mk_quant.h mirrored in kernel_ref)
# ----------------------------------------------------------------------------------------
class TestKernelDequant(unittest.TestCase):
    def test_magic_number_construction_is_exact(self):
        for b in range(256):
            u = b | (b << 8) | (b << 16) | (b << 24)
            for h in (kr.bytes01_h2(u), kr.bytes23_h2(u)):
                self.assertEqual(kr._h16(h & 0xFFFF), 1024.0 + b)
                self.assertEqual(kr._h16(h >> 16), 1024.0 + b)
            s = kr.q_sub(kr.bytes01_h2(u ^ 0x80808080), 128.0)
            signed = b - 256 if b > 127 else b
            self.assertEqual(kr._h16(s & 0xFFFF), float(signed))
            if b < 16:
                self.assertEqual(kr._h16(kr.q_sub(kr.bytes01_h2(u), 8.0) & 0xFFFF), b - 8.0)
        # lanes are not mixed up
        u = 0x04030201
        self.assertEqual((kr._h16(kr.bytes01_h2(u) & 0xFFFF), kr._h16(kr.bytes01_h2(u) >> 16)), (1025.0, 1026.0))
        self.assertEqual((kr._h16(kr.bytes23_h2(u) & 0xFFFF), kr._h16(kr.bytes23_h2(u) >> 16)), (1027.0, 1028.0))

    def test_chunk_dots_select_the_right_elements(self):
        """One-hot activations read back each quant value: element order equals formats.py."""
        rng = random.Random(3)
        for fmt, n, dot in ((INT8, 16, kr.q8_dot16), (INT4, 32, kr.q4_dot32)):
            q = bytes(rng.randrange(256) for _ in range(16))
            d = 0x3C00  # scale 1.0
            vals = qf.dequantize_group(fmt, d, q if fmt is INT4 else q + bytes(16))[:n]
            for e in range(n):
                x = [0.0] * n
                x[e] = 1.0
                self.assertEqual(dot(q, kr.halves_to_words(x)), vals[e], (fmt.name, e))

    def test_chunk_dots_random(self):
        rng = random.Random(4)
        for fmt, n, dot in ((INT8, 16, kr.q8_dot16), (INT4, 32, kr.q4_dot32)):
            for _ in range(200):
                q = bytes(rng.randrange(256) for _ in range(16))
                x = [h16(rng.gauss(0, 1)) for _ in range(n)]
                vals = qf.dequantize_group(fmt, 0x3C00, q if fmt is INT4 else q + bytes(16))[:n]
                want = math.fsum(a * b for a, b in zip(vals, x))
                self.assertAlmostEqual(dot(q, kr.halves_to_words(x)), want, delta=1e-5 * (1 + abs(want)))

    def test_quantized_tiles_reproduce_the_matvec(self):
        rng = random.Random(5)
        for fmt in (INT8, INT4):
            for rows, K, k0, kn in ((70, 640, 0, 640), (61, 896, 0, 896), (40, 2048, 448, 448), (9, 64, 32, 32)):
                v = [rng.gauss(0, 1) for _ in range(rows * K)]
                qm = qf.quantize(fmt, v, rows, K)
                W = qm.dequantize()
                act = [h16(rng.gauss(0, 1)) for _ in range(K)]
                want = [math.fsum(W[r * K + k] * act[k] for k in range(k0, k0 + kn)) for r in range(rows)]
                job = kr.MvJob([(0, rows)], k0, kn, kr.KernelGeom(), fmt.name)
                order = kr.mv_consume_order(job)
                self.assertEqual(order, [kr.mv_tile(job, t) for t in range(job.n_tiles)])
                got = [0.0] * rows
                for _, r0, nr, kb, kl in order:
                    page = kr.quant_tile_page(qm, r0, nr, kb, kl)
                    res = kr.quant_tile_rows(qm, page, act[kb:kb + kl] + [0.0] * (qf.QKT - kl))
                    self.assertTrue(all(x == 0.0 for x in res[nr:]))  # padding rows contribute nothing
                    for i in range(nr):
                        got[r0 + i] += res[i]
                self.assertLess(rel_err(got, want), 1e-6, (fmt.name, rows, K, k0))

    def test_quantized_tile_streams_cover_once(self):
        g = kr.KernelGeom()
        for fmt in ("int8", "int4"):
            for segs, k0, kn in (([(0, 100)], 0, 896), ([(16, 37), (16, 37)], 0, 2048), ([(0, 512)], 96, 6400),
                                 ([(5, 1)], 32, 32)):
                job = kr.MvJob(segs, k0, kn, g, fmt)
                cells = {}
                for seg, r0, nr, kb, kl in kr.mv_consume_order(job):
                    self.assertEqual(kb % 32, 0)
                    self.assertLessEqual(kl, qf.QKT)
                    self.assertEqual((kb - k0) // g.act_piece, (kb + kl - 1 - k0) // g.act_piece)  # within a piece
                    for r in range(r0, r0 + nr):
                        for k in range(kb, kb + kl, 32):
                            cells[(seg, r, k)] = cells.get((seg, r, k), 0) + 1
                want = {(s, r, k) for s, (row0, n) in enumerate(segs) for r in range(row0, row0 + n)
                        for k in range(k0, k0 + kn, 32)}
                self.assertEqual(set(cells), want)
                self.assertTrue(all(c == 1 for c in cells.values()))


# ----------------------------------------------------------------------------------------
# scheduling and packing
# ----------------------------------------------------------------------------------------
class TestQuantScheduling(unittest.TestCase):
    def test_k_ranges_aligned_for_all_models(self):
        for name, spec in MODELS.items():
            dims = ModelDims.from_spec(spec)
            s = build_schedule(dims, ScheduleConfig(64, k_align=32), CostModel.default(64, fmt="int4"))
            for q in s.queues:
                for ins in q:
                    if ins.op in (Op.O_PROJ_RESID, Op.DOWN_RESID):
                        self.assertEqual(ins.args["k_start"] % 32, 0, name)
                        self.assertEqual(ins.args["k_count"] % 32, 0, name)

    def test_o_chunk_fallback(self):
        # group_size * head_dim = 3 * 16 = 48: KV-head chunks would start mid-group
        dims = ModelDims(2, 64, 6, 2, 16, 128, 256)
        self.assertEqual(ScheduleConfig(4).resolve(dims).o_chunks, 2)
        self.assertEqual(ScheduleConfig(4, k_align=32).resolve(dims).o_chunks, 1)
        with self.assertRaises(ValueError):
            ScheduleConfig(4, k_align=32).resolve(ModelDims(2, 48, 6, 2, 8, 128, 256))
        with self.assertRaises(ValueError):
            ScheduleConfig(4, k_align=12).resolve(dims)


class _Model:
    def __init__(self, family, **kw):
        self.tmp = project_tempdir()
        self.path = os.path.join(self.tmp.name, family)
        self.cfg = write_model(self.path, family, seed=1, **kw)
        self.mc = load_config(self.path)
        self.ck = Checkpoint.open(self.path)
        self.kw = kw

    def close(self):
        self.ck.close()
        self.tmp.cleanup()


LLAMA_Q = dict(hidden_size=64, head_dim=16)  # the tiny llama shape quantized formats accept


class TestQuantPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qwen2 = _Model("qwen2")
        cls.llama = _Model("llama", **LLAMA_Q)

    @classmethod
    def tearDownClass(cls):
        cls.qwen2.close()
        cls.llama.close()

    def test_entries_and_descriptors(self):
        md = self.qwen2
        m = md.mc.dims
        plan = WeightPlan(md.mc, md.ck, quant=QuantConfig.uniform("int4", lm_head="int8"))
        self.assertTrue(plan.quantized)
        self.assertEqual(plan.format_name("layer.0.down"), "int4")
        self.assertEqual(plan.format_name("lm_head"), "int8")
        self.assertIn("lm_head", plan)  # tied head: separate quantized copy
        self.assertTrue(plan.notes)
        self.assertEqual(len(plan.blob("layer.1.gate")), m.intermediate * m.hidden // 2)
        self.assertEqual(len(plan.blob("layer.1.gate.scale")), m.intermediate * m.hidden // 32 * 2)
        L = plan.layer_struct(0x10000, 1)
        self.assertEqual(L.gate.fmt, S.MK_FMT_INT4)
        self.assertEqual(L.gate.scale, 0x10000 + plan.offset("layer.1.gate.scale"))
        lm = plan.lm_head_matrix(0)
        self.assertEqual((lm.fmt, lm.w, lm.scale), (S.MK_FMT_INT8, plan.offset("lm_head"), plan.offset("lm_head.scale")))
        self.assertEqual(plan.matrix(0, "embedding").fmt, S.MK_FMT_FP16)
        total = sum(e.nbytes for e in plan.entries)
        fp16 = sum(e.nbytes for e in WeightPlan(md.mc, md.ck).entries)
        self.assertLess(total, fp16)

    def test_fused_qkv_rows(self):
        md = self.llama
        m = md.mc.dims
        plan = WeightPlan(md.mc, md.ck, quant=QuantConfig.uniform("int8"))
        data, sc = plan.blob("layer.0.qkv"), plan.blob("layer.0.qkv.scale")
        D = m.hidden
        parts = {w: qf.quantize(INT8, md.ck.floats(f"model.layers.0.self_attn.{w}_proj.weight"),
                                {"q": m.q_dim, "k": m.kv_dim, "v": m.kv_dim}[w], D) for w in "qkv"}
        for fr, (w, r) in enumerate(qkv_row_order(md.mc)):
            self.assertEqual(data[fr * D:(fr + 1) * D], parts[w].data[r * D:(r + 1) * D])
            ns = D // 32 * 2
            self.assertEqual(sc[fr * ns:(fr + 1) * ns], parts[w].scales[r * ns:(r + 1) * ns])

    def test_unquantizable_shape_rejected(self):
        with project_tempdir() as d:
            p = os.path.join(d, "m")
            write_model(p, "llama")  # hidden 48
            with Checkpoint.open(p) as ck:
                with self.assertRaises(QuantError):
                    WeightPlan(load_config(p), ck, quant=QuantConfig.uniform("int8"))  # K = hidden = 48

    def test_unquantizable_shape_rejected_k(self):
        with project_tempdir() as d:
            p = os.path.join(d, "m")
            write_model(p, "qwen2", hidden_size=48, num_attention_heads=3, num_key_value_heads=1)
            with Checkpoint.open(p) as ck, self.assertRaises(QuantError):
                WeightPlan(load_config(p), ck, quant=QuantConfig(qkv="int8"))


# ----------------------------------------------------------------------------------------
# GGUF
# ----------------------------------------------------------------------------------------
class TestGguf(unittest.TestCase):
    def test_metadata_and_tensors_round_trip(self):
        with project_tempdir() as d:
            p = os.path.join(d, "t.gguf")
            md = {"a.str": "héllo", "a.u32": 7, "a.neg": -5, "a.f": 1.5, "a.b": True, "a.list": ["x", "yz"],
                  "a.ints": [1, -2, 3], "a.u8": (gguf.T_U8, 200), "a.f64": (gguf.T_F64, 0.125)}
            q = qf.quantize(INT4, [float(i % 9 - 4) for i in range(64 * 3)], 3, 64)
            t = {"w": (gguf.GGML_Q4_0, (3, 64), qf.to_gguf_blocks(q)),
                 "v": (gguf.GGML_F32, (5,), struct.pack("<5f", 1, 2, 3, 4, 5)),
                 "h": (gguf.GGML_F16, (2, 8), struct.pack("<16e", *range(16)))}
            gguf.write_gguf(p, md, t, alignment=64)
            with gguf.GgufFile(p) as g:
                self.assertEqual(g.version, 3)
                for k, v in md.items():
                    self.assertEqual(g.metadata[k], v[1] if isinstance(v, tuple) else v, k)
                self.assertEqual(g.metadata["general.alignment"], 64)
                self.assertEqual(g.tensors["w"].shape, (3, 64))
                self.assertEqual(g.tensors["w"].ne, (64, 3))
                self.assertEqual(g.tensors["w"].offset % 64, 0)
                self.assertEqual(bytes(g.raw("w")), qf.to_gguf_blocks(q))
                self.assertEqual(bytes(g.raw("v")), struct.pack("<5f", 1, 2, 3, 4, 5))

    def test_malformed_files(self):
        with project_tempdir() as d:
            good = os.path.join(d, "g.gguf")
            gguf.write_gguf(good, {"x": 1}, {"t": (gguf.GGML_F32, (4,), bytes(16))})
            with open(good, "rb") as fh:
                raw = fh.read()
            cases = {"magic": b"GGUX" + raw[4:], "version": raw[:4] + struct.pack("<I", 1) + raw[8:],
                     "truncated": raw[:-8], "short": raw[:10]}
            for name, blob in cases.items():
                p = os.path.join(d, name + ".gguf")
                with open(p, "wb") as fh:
                    fh.write(blob)
                with self.assertRaises(gguf.GgufError, msg=name):
                    gguf.GgufFile(p).close()
            p = os.path.join(d, "k.gguf")
            gguf.write_gguf(p, {}, {"q6": (14, (1, 256), bytes(210))})
            with gguf.GgufFile(p) as g:
                with self.assertRaises(UnsupportedModel) as cm:
                    g.raw("q6")
                self.assertIn("--pure", str(cm.exception))

    def test_llama_permutation_orders(self):
        for H, d in ((2, 8), (3, 16)):
            perm, unperm = gguf.llama_qk_permute_order(H, d), gguf.llama_qk_unpermute_order(H, d)
            self.assertEqual([perm[g] for g in unperm], list(range(H * d)))
            # GGUF row order == our pair-interleaved fused order (DESIGN §5)
            from megakernel.runtime.weights import pair_interleave_perm
            pi = pair_interleave_perm(d)
            self.assertEqual(perm[:d], pi)

    def test_gguf_model_matches_safetensors(self):
        with project_tempdir() as d:
            for fam, kw in (("qwen2", {}), ("qwen3", {}), ("llama", LLAMA_Q), ("llama", {})):
                st = os.path.join(d, fam + "st")
                write_model(st, fam, seed=1, **kw)
                gp = os.path.join(d, fam + ".gguf")
                write_gguf_model(gp, fam, seed=1, mtype="F16", **kw)
                mc_s = load_config(st)
                mc_g, src = gguf.open_gguf(gp)
                with src, Checkpoint.open(st) as ck:
                    self.assertEqual(mc_g.dims, mc_s.dims)
                    self.assertEqual(mc_g.tie_word_embeddings, mc_s.tie_word_embeddings)
                    self.assertEqual(set(mc_g.eos_token_ids), set(mc_s.eos_token_ids))
                    for a, b in zip(mc_g.inv_freq(), mc_s.inv_freq()):
                        self.assertAlmostEqual(a, b, delta=1e-6 * b)
                    for name in ck.names():
                        # F16 GGUF of bf16 values: identical fp16 bytes (rows un-permuted for llama q/k)
                        self.assertEqual(src.fp16_bytes(name), ck.fp16_bytes(name), (fam, name))
                    self.assertEqual(src.source_format("model.layers.0.mlp.up_proj.weight"), None)


# ----------------------------------------------------------------------------------------
# engine on the emulator
# ----------------------------------------------------------------------------------------
TOL = 5e-3


class TestQuantEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {"qwen2": _Model("qwen2"), "qwen3": _Model("qwen3"), "llama": _Model("llama", **LLAMA_Q)}

    @classmethod
    def tearDownClass(cls):
        for m in cls.models.values():
            m.close()

    def cfg(self, q, workers=4, **kw):
        return EngineConfig(num_workers=workers, max_ctx=64, max_inflight=1, schedule=dict(row_align=8), quant=q, **kw)

    def run_vs_ref(self, mc, src, q, ref_q, workers=4, prompt=(11, 23, 42, 9), n=4):
        eng = Engine(mc, src, EmuDevice(max_workers=workers), self.cfg(q, workers))
        ref = PyReference(mc, src, quant=ref_q)
        lg = ref.run(list(prompt))
        worst = 0.0
        toks = []
        for tok in eng.generate(list(prompt), n, SamplingParams(greedy=True), stop_ids=[]):
            worst = max(worst, rel_err(eng.read_logits(), lg[-1]))
            toks.append(tok)
            lg.append(ref.step(tok))
        return eng, worst, toks

    def test_quantized_logits_match_reference(self):
        configs = (QuantConfig.uniform("int8"), QuantConfig.uniform("int4", lm_head="int8"),
                   QuantConfig(gate="int4", up="int4", down="int8"), QuantConfig(qkv="int4", o="int8"))
        for fam, md in self.models.items():
            for q in configs:
                for workers in (1, 4):
                    with self.subTest(fam=fam, q=q, workers=workers):
                        eng, worst, _ = self.run_vs_ref(md.mc, md.ck, q, q, workers)
                        self.assertLess(worst, TOL)
                        self.assertTrue(eng.plan.quantized)

    def test_comparison_is_sensitive(self):
        """Against the fp16 reference the int4 engine is far off: the tolerance above means something."""
        md = self.models["qwen3"]
        _, worst, _ = self.run_vs_ref(md.mc, md.ck, QuantConfig.uniform("int4"), None)
        self.assertGreater(worst, 10 * TOL)

    def test_gguf_end_to_end(self):
        with project_tempdir() as d:
            for fam, kw in (("qwen2", {}), ("qwen3", {}), ("llama", LLAMA_Q)):
                for mt, name in (("Q8_0", "int8"), ("Q4_0", "int4")):
                    with self.subTest(fam=fam, mt=mt):
                        gp = os.path.join(d, f"{fam}{mt}.gguf")
                        cfg = write_gguf_model(gp, fam, seed=1, mtype=mt, **kw)
                        mc, src = gguf.open_gguf(gp)
                        with src:
                            self.assertEqual(src.source_format("model.layers.0.mlp.down_proj.weight"), name)
                            eng, worst, toks = self.run_vs_ref(mc, src, QuantConfig.source(), QuantConfig.source())
                            self.assertLess(worst, TOL)
                            la = eng.read_logits()
                        # the same weights quantized from the safetensors model: identical logits
                        st = os.path.join(d, fam)
                        write_model(st, fam, seed=1, **kw)
                        tied = cfg.get("tie_word_embeddings")
                        q = QuantConfig.uniform(name, lm_head=None if tied else name)
                        with Checkpoint.open(st) as ck:
                            es = Engine(load_config(st), ck, EmuDevice(max_workers=4), self.cfg(q))
                        tb = list(es.generate([11, 23, 42, 9], 4, SamplingParams(greedy=True), stop_ids=[]))
                        self.assertEqual(tb, toks)
                        self.assertEqual(es.read_logits(), la)

    def test_open_engine_gguf(self):
        with project_tempdir() as d:
            gp = os.path.join(d, "m.gguf")
            write_gguf_model(gp, "qwen3", seed=2, mtype="Q4_0", embed_type="Q8_0")
            eng = open_engine(gp, EmuDevice(max_workers=3), EngineConfig(max_ctx=32, schedule=dict(row_align=8)))
            self.assertEqual(eng.plan.format_name("layer.1.up"), "int4")
            self.assertEqual(eng.plan.format_name("embedding"), "fp16")  # quantized embedding dequantized
            out = list(eng.generate([1, 2, 3], 3, SamplingParams(greedy=True), stop_ids=[]))
            self.assertEqual(len(out), 3)

    def test_mixed_source_formats(self):
        with project_tempdir() as d:
            gp = os.path.join(d, "m.gguf")
            write_gguf_model(gp, "qwen2", seed=2, mtype="Q4_0", types={"blk.0.attn_k.weight": "Q8_0",
                                                                         "blk.1.ffn_gate.weight": "F16"})
            mc, src = gguf.open_gguf(gp)
            with src:
                plan = WeightPlan(mc, src, quant=QuantConfig.source())
                self.assertEqual(plan.format_name("layer.0.qkv"), "int8")  # q/v Q4_0, k Q8_0 -> int8
                self.assertEqual(plan.format_name("layer.1.gate"), "int8")
                self.assertEqual(plan.format_name("layer.1.up"), "int8")
                self.assertEqual(plan.format_name("layer.1.down"), "int4")
                self.assertEqual(len(plan.notes), 2)
                eng, worst, _ = self.run_vs_ref(mc, src, QuantConfig.source(),
                                                QuantConfig(qkv="int8", gate="int8", up="int8"))
                self.assertLess(worst, 0.05)  # requantized layers differ from the source values

    # ---- fault injection ----
    def test_fault_missing_scales(self):
        md = self.models["qwen2"]
        eng = Engine(md.mc, md.ck, EmuDevice(max_workers=4), self.cfg(QuantConfig.uniform("int8")))
        import ctypes as C
        lay = S.MkLayer.from_buffer_copy(eng.dev.download(eng.buf["layers"], C.sizeof(S.MkLayer)))
        lay.down.scale = 0
        eng.dev.upload(eng.buf["layers"], bytes(lay))
        with self.assertRaises(MegakernelError) as cm:
            list(eng.generate([1, 2], 2, SamplingParams(greedy=True)))
        self.assertIn("DOWN_RESID", str(cm.exception))

    def test_fault_nibble_order_detected(self):
        md = self.models["qwen3"]
        orig = qf.quantize_group_q4

        def swapped(x):
            d, q = orig(x)
            return d, bytes(((b & 0xF) << 4) | (b >> 4) for b in q)

        q = QuantConfig.uniform("int4")
        qf.quantize_group_q4 = swapped
        try:
            eng = Engine(md.mc, md.ck, EmuDevice(max_workers=4), self.cfg(q))
        finally:
            qf.quantize_group_q4 = orig
        ref = PyReference(md.mc, md.ck, quant=q)
        lg = ref.run([11, 23, 42])
        next(eng.generate([11, 23, 42], 1, SamplingParams(greedy=True), stop_ids=[]))
        self.assertGreater(rel_err(eng.read_logits(), lg[-1]), 10 * TOL)


if __name__ == "__main__":
    unittest.main()
