"""Scheduler tests (standard library only)."""

import math
import os
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from megakernel.isa import Flag, Op  # noqa: E402
from megakernel.sched import (CostModel, ModelDims, ScheduleConfig, build_schedule, build_token_graph,  # noqa: E402
                              validate_static)
from megakernel.sched.config import ACT_FP16_CAPACITY  # noqa: E402
from megakernel.sched.scheduler import POLICIES  # noqa: E402
from megakernel.specs import MODELS  # noqa: E402

TINY = ModelDims(3, 64, 4, 2, 16, 192, 300, qkv_bias=True)
TINY_QKNORM = ModelDims(2, 48, 6, 3, 16, 160, 257, qk_norm=True)
TINY_MHA = ModelDims(2, 32, 2, 2, 16, 96, 100)  # n_kv_heads == n_heads
TINY_MQA = ModelDims(2, 40, 5, 1, 8, 120, 131)  # a single KV head, ragged sizes
TINY_MODELS = [TINY, TINY_QKNORM, TINY_MHA, TINY_MQA]


def tiles(ranges, total):
    """True if [(start, count)] tiles [0, total) exactly."""
    pos = 0
    for s, c in sorted(ranges):
        if s != pos or c <= 0:
            return False
        pos = s + c
    return pos == total


class TestConfig(unittest.TestCase):
    def test_resolution_constraints_real_models(self):
        for name, spec in MODELS.items():
            dims = ModelDims.from_spec(spec)
            for W in (1, 32, 64, 96):
                for det in (False, True):
                    with self.subTest(model=name, W=W, det=det):
                        c = ScheduleConfig(W, deterministic=det).resolve(dims)
                        self.assertEqual(dims.head_dim % c.qkv_rows, 0)
                        self.assertEqual(c.qkv_rows % 2, 0)
                        self.assertEqual(c.down_k_chunk % c.gu_rows, 0)
                        if not det:
                            self.assertLessEqual(c.down_k_chunk, ACT_FP16_CAPACITY)
                        self.assertEqual(c.down_chunks, math.ceil(dims.intermediate / c.down_k_chunk))
                        if det:
                            self.assertEqual((c.o_chunks, c.down_chunks), (1, 1))
                        else:
                            self.assertEqual(c.o_chunks, dims.n_kv_heads)

    def test_bad_qkv_rows_rejected(self):
        with self.assertRaises(ValueError):
            ScheduleConfig(8, qkv_rows=6).resolve(TINY)  # 16 % 6 != 0
        with self.assertRaises(ValueError):
            ScheduleConfig(8, qkv_rows=1).resolve(TINY)  # odd

    def test_dims_validation(self):
        with self.assertRaises(ValueError):
            ModelDims(1, 64, 3, 2, 16, 64, 10)  # heads not multiple of kv heads
        with self.assertRaises(ValueError):
            ModelDims(1, 64, 2, 2, 15, 64, 10)  # odd head_dim
        with self.assertRaises(ValueError):
            ModelDims(1, 8192, 2, 2, 16, 64, 10)  # hidden too large for LDS activation region


class TestGraph(unittest.TestCase):
    def check_graph(self, dims, cfg):
        g = build_token_graph(dims, cfg.resolve(dims))
        rc = g.cfg
        ops = Counter(n.op for n in g.nodes)
        L = dims.n_layers
        self.assertEqual(ops[Op.SAMPLE], 1)
        self.assertEqual(ops[Op.ATTN_REDUCE], L * dims.n_kv_heads)
        self.assertEqual(ops[Op.ATTN_PARTIAL], L * dims.n_kv_heads * rc.attn_splits)
        for i, n in enumerate(g.nodes):
            self.assertEqual(n.instr_id, i)
            for c, cnt in n.waits:
                self.assertEqual(cnt, g.counters[c].count)
        for l in range(L):
            lay = [n for n in g.nodes if n.layer == l]
            # QKV rows tile the fused weight exactly
            q = [(n.args["row_start"], n.args["row_count"]) for n in lay if n.op == Op.QKV_ROPE]
            self.assertTrue(tiles(q, dims.qkv_rows))
            # O / DOWN: every (row block, k chunk) pair once; k chunks tile K for every row block
            for op, K in ((Op.O_PROJ_RESID, dims.q_dim), (Op.DOWN_RESID, dims.intermediate)):
                rows = {}
                for n in lay:
                    if n.op == op:
                        rows.setdefault((n.args["row_start"], n.args["row_count"]), []).append(
                            (n.args["k_start"], n.args["k_count"]))
                        first = bool(n.flags & Flag.FIRST_K_CHUNK)
                        self.assertEqual(first, n.args["k_start"] == 0)
                self.assertTrue(tiles(list(rows), dims.hidden))
                for ks in rows.values():
                    self.assertTrue(tiles(ks, K))
            gu = [(n.args["row_start"], n.args["row_count"]) for n in lay if n.op == Op.GATE_UP_SILU]
            self.assertTrue(tiles(gu, dims.intermediate))
            # zero duty covers resid[1-p][l] (mid + out = 2*hidden) exactly, unless deterministic
            z = [(n.args["zero_start"], n.args["zero_count"]) for n in lay
                 if n.op == Op.QKV_ROPE and n.flags & Flag.ZERO_DUTY]
            if rc.deterministic:
                self.assertEqual(z, [])
            else:
                self.assertTrue(tiles(z, 2 * dims.hidden))
            # only layer 0 reads the embedding
            for n in lay:
                if n.flags & Flag.EMBED_INPUT:
                    self.assertEqual(l, 0)
        lm = [(n.args["row_start"], n.args["row_count"]) for n in g.nodes if n.op == Op.LM_HEAD]
        self.assertTrue(tiles(lm, dims.vocab))

    def test_graphs(self):
        for dims in TINY_MODELS + [ModelDims.from_spec(MODELS["Qwen3-0.6B"])]:
            for det in (False, True):
                for il in (False, True):
                    with self.subTest(dims=dims, det=det, il=il):
                        self.check_graph(dims, ScheduleConfig(7, deterministic=det, interleave=il,
                                                              row_align=8, down_chunks=3))

    def test_qk_norm_forces_whole_head_blocks(self):
        g = build_token_graph(TINY_QKNORM, ScheduleConfig(16, row_align=8).resolve(TINY_QKNORM))
        H, G, d = TINY_QKNORM.n_heads, TINY_QKNORM.n_kv_heads, TINY_QKNORM.head_dim
        for n in g.by_op(Op.QKV_ROPE):
            if n.args["head"] < H + G:
                self.assertEqual(n.args["row_count"], d)


class TestSchedules(unittest.TestCase):
    def test_static_valid_real_models(self):
        for name, spec in MODELS.items():
            for pol in POLICIES:
                with self.subTest(model=name, policy=pol):
                    s = build_schedule(spec, ScheduleConfig(96), CostModel.default(96), policy=pol)
                    self.assertEqual(validate_static(s.decoded(), s.counters), [])

    def test_static_valid_many_shapes(self):
        for dims in TINY_MODELS:
            for W in (1, 2, 5, 13, 64, 300):
                for pol in POLICIES:
                    with self.subTest(dims=dims, W=W, pol=pol):
                        s = build_schedule(dims, ScheduleConfig(W, row_align=8), CostModel.default(W), policy=pol)
                        self.assertEqual(validate_static(s.decoded(), s.counters), [])
                        self.assertEqual(s.n_instructions, len(build_token_graph(dims, s.cfg).nodes))

    def test_deterministic_output(self):
        a = build_schedule(TINY, ScheduleConfig(9, row_align=8), CostModel.default(9))
        b = build_schedule(TINY, ScheduleConfig(9, row_align=8), CostModel.default(9))
        self.assertEqual(a.encode(), b.encode())

    def test_seeded_tie_breaking_differs_but_valid(self):
        encs = set()
        for seed in range(5):
            s = build_schedule(TINY, ScheduleConfig(9, row_align=8), CostModel.default(9), seed=seed)
            self.assertEqual(validate_static(s.decoded(), s.counters), [])
            encs.add(tuple(s.encode()[1]))
        self.assertGreater(len(encs), 1)

    def test_load_balance_reasonable(self):
        # Busiest worker's estimated busy time within 1.5x of the mean.
        cm = CostModel.default(96)
        s = build_schedule(MODELS["Llama-3.2-1B"], ScheduleConfig(96), cm)
        loads = [sum(i.cost_ns for i in q) for q in s.queues]
        self.assertLess(max(loads), 1.5 * sum(loads) / len(loads))

    def test_validator_catches_unsorted_queue(self):
        s = build_schedule(TINY, ScheduleConfig(1, row_align=8), CostModel.default(1))
        q = s.decoded()
        q[0][3], q[0][4] = q[0][4], q[0][3]
        self.assertTrue(any("not sorted" in p for p in validate_static(q, s.counters)))

    def test_validator_catches_wrong_count(self):
        s = build_schedule(TINY, ScheduleConfig(4, row_align=8), CostModel.default(4))
        q = s.decoded()
        ins = next(i for qq in q for i in qq if i.op == Op.ATTN_REDUCE)
        (c, cnt), = ins.waits
        ins.waits = ((c, cnt - 1),)
        self.assertTrue(any("signallers" in p for p in validate_static(q, s.counters)))


if __name__ == "__main__":
    unittest.main()
