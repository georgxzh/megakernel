"""Simulator tests (standard library only).

Two kinds:
1. The real scheduler's output survives adversarial interleavings with no deadlock, no
   race, and complete dataflow, for many model shapes and configurations.
2. Fault injection: deliberately broken programs MUST be caught. This proves the checkers
   actually check something.

Set MK_SLOW_TESTS=1 to also run every real model (about 30 s).
"""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from megakernel.isa import Flag, Op  # noqa: E402
from megakernel.sched import CostModel, ModelDims, ScheduleConfig, build_schedule, validate_static  # noqa: E402
from megakernel.sched.scheduler import POLICIES  # noqa: E402
from megakernel.sim import (STRATEGIES, CheckError, CoverageError, DeadlockError, Program, RaceError,  # noqa: E402
                            SemanticError, chrome_trace, run_interleaved, run_timed, summary)
from megakernel.specs import MODELS  # noqa: E402

from tests.unit.test_scheduler import TINY, TINY_MODELS, TINY_QKNORM  # noqa: E402

SLOW = os.environ.get("MK_SLOW_TESTS") == "1"


def program(dims=TINY, W=6, **kw) -> Program:
    policy = kw.pop("policy", "nondelay")
    kw.setdefault("row_align", 8)
    s = build_schedule(dims, ScheduleConfig(W, **kw), CostModel.default(W), policy=policy)
    return Program.from_schedule(s)


def clone(p: Program) -> Program:
    return copy.deepcopy(p)


def all_instrs(p: Program):
    for w, q in enumerate(p.queues):
        for i, ins in enumerate(q):
            yield w, i, ins


class TestCorrectPrograms(unittest.TestCase):
    def test_tiny_models_all_strategies(self):
        configs = [dict(), dict(deterministic=True), dict(interleave=True), dict(down_chunks=3),
                   dict(policy="rank", interleave=True), dict(attn_splits=1), dict(attn_splits=5)]
        for dims in TINY_MODELS:
            for cfg in configs:
                for W in (1, 3, 8):
                    p = program(dims, W, **dict(cfg))
                    for strat in STRATEGIES:
                        for seed in range(2):
                            with self.subTest(dims=dims, cfg=cfg, W=W, strat=strat, seed=seed):
                                r = run_interleaved(p, tokens=3, seed=seed, strategy=strat)
                                self.assertEqual(r.executed, 3 * sum(len(q) for q in p.queues))

    def test_more_workers_than_instructions(self):
        p = program(TINY, 500, attn_splits=1)
        self.assertTrue(any(len(q) == 0 for q in p.queues))
        run_interleaved(p, tokens=2, seed=3)

    def test_counter_wraparound(self):
        # Start so that epoch * count overflows uint32 during the run.
        p = program(TINY, 4)
        maxcount = max(c.count for c in p.counters)
        start = (1 << 32) // maxcount - 1
        for strat in ("random", "starve_one"):
            run_interleaved(p, tokens=4, seed=1, strategy=strat, start_epoch=start)

    def test_many_tokens_parity_and_zeroing(self):
        # Accumulators are double-buffered by parity and zeroed one token ahead (DESIGN §7).
        run_interleaved(program(TINY, 5, down_chunks=3), tokens=7, seed=11)

    def test_real_model_smoke(self):
        names = list(MODELS) if SLOW else ["Qwen2.5-0.5B"]
        for name in names:
            with self.subTest(model=name):
                s = build_schedule(MODELS[name], ScheduleConfig(96), CostModel.default(96))
                p = Program.from_schedule(s)
                run_interleaved(p, tokens=2 if SLOW else 1, seed=0)


class TestTimed(unittest.TestCase):
    def test_records_and_report(self):
        p = program(TINY, 6)
        cm = CostModel.default(6)
        r = run_timed(p, cm, tokens=2, seed=1)
        self.assertEqual(len(r.records), sum(len(q) for q in p.queues))
        ideal = r.stream_bytes / r.bw_bytes_per_ns
        self.assertGreaterEqual(r.makespan_ns, ideal)
        for o in r.per_worker():
            self.assertLessEqual(o["busy"] + o["wait"] + o["tail"], r.makespan_ns * 1.0001)
            self.assertGreaterEqual(o["util"], 0.0)
        text = summary(r, top=2)
        self.assertIn("SIMULATED", text)
        self.assertIn('"traceEvents"', chrome_trace(r))

    def test_dependencies_respected_in_time(self):
        p = program(TINY, 6)
        r = run_timed(p, CostModel.default(6), seed=2)
        done = {x.instr_id: x.t_done for x in r.records}
        by_id = {ins.instr_id: ins for _, _, ins in all_instrs(p)}
        sig = {}
        for i, ins in by_id.items():
            if ins.signal is not None:
                sig.setdefault(ins.signal, []).append(i)
        for x in r.records:
            for c, _ in by_id[x.instr_id].waits:
                self.assertGreaterEqual(x.t_ready, max(done[j] for j in sig[c]))

    def test_unit_durations_single_worker_is_serial(self):
        p = program(TINY, 1)
        cm = CostModel.default(1, signal_latency_ns=0.0)
        r = run_timed(p, cm, duration_fn=lambda ins, idle: 1.0, poll_ns=0.0)
        n = len(p.queues[0])
        self.assertAlmostEqual(r.makespan_ns, n, delta=1e-6)

    def test_prefetch_shortens_waited_instructions(self):
        cm = CostModel.default(4)
        p = program(TINY, 4)
        ins = next(i for _, _, i in all_instrs(p) if i.op == Op.GATE_UP_SILU)
        self.assertLess(cm.exec_ns_after_wait(ins, p.dims, None, 10_000), cm.exec_ns_after_wait(ins, p.dims, None, 0))


class TestFaultInjection(unittest.TestCase):
    """Every broken program here must be rejected."""

    def explore(self, p: Program, tokens: int = 3, seeds: int = 4):
        """Run several strategies and seeds. Return the first CheckError raised, else None."""
        for strat in STRATEGIES:
            for seed in range(seeds):
                try:
                    run_interleaved(p, tokens=tokens, seed=seed, strategy=strat)
                except (CheckError, SemanticError) as e:
                    return e
        return None

    def test_missing_wait_is_caught(self):
        p = clone(program(TINY, 6))
        _, _, ins = next(x for x in all_instrs(p) if x[2].op == Op.ATTN_PARTIAL and x[2].layer == 1)
        ins.waits = ()
        self.assertIsInstance(self.explore(p), (RaceError, CoverageError))

    def test_wrong_wait_count_is_caught(self):
        p = clone(program(TINY, 6))
        _, _, ins = next(x for x in all_instrs(p) if x[2].op == Op.GATE_UP_SILU and x[2].layer == 1)
        (c, cnt), = ins.waits
        ins.waits = ((c, cnt - 1),)
        self.assertNotEqual(validate_static(p.queues, p.counters), [])
        self.assertIsInstance(self.explore(p), (RaceError, CoverageError))

    def test_consumer_before_producer_on_same_worker_deadlocks(self):
        p = clone(program(TINY, 1))
        q = p.queues[0]
        # move the first ATTN_REDUCE in front of its ATTN_PARTIALs
        i = next(k for k, ins in enumerate(q) if ins.op == Op.ATTN_REDUCE)
        j = next(k for k, ins in enumerate(q) if ins.op == Op.ATTN_PARTIAL)
        q.insert(j, q.pop(i))
        self.assertNotEqual(validate_static(p.queues, p.counters), [])
        with self.assertRaises(DeadlockError):
            run_interleaved(p, tokens=1)

    def test_non_resident_worker_deadlocks(self):
        # Why the persistent kernel needs every workgroup co-resident (DESIGN §4).
        p = program(TINY, 4)
        with self.assertRaises(DeadlockError):
            run_interleaved(p, tokens=1, absent_workers=[2])

    def test_dropped_partial_is_caught(self):
        p = clone(program(TINY, 3, down_chunks=3))
        w, i, ins = next(x for x in all_instrs(p) if x[2].op == Op.DOWN_RESID and not x[2].flags & Flag.FIRST_K_CHUNK
                         and x[2].layer == 0)
        del p.queues[w][i]
        # Keep the counter arithmetic consistent so only the *dataflow* is wrong.
        for _, _, other in all_instrs(p):
            other.waits = tuple((c, cnt - 1 if c == ins.signal else cnt) for c, cnt in other.waits)
        p.counters[ins.signal].count -= 1
        self.assertEqual(validate_static(p.queues, p.counters), [])
        self.assertIsInstance(self.explore(p, tokens=1, seeds=1), CoverageError)

    def test_missing_zero_duty_is_caught(self):
        p = clone(program(TINY, 3, down_chunks=3))
        for _, _, ins in all_instrs(p):
            if ins.flags & Flag.ZERO_DUTY:
                ins.flags &= ~Flag.ZERO_DUTY
                ins.args["zero_start"] = ins.args["zero_count"] = 0
        e = self.explore(p, tokens=3, seeds=1)
        self.assertIsInstance(e, CoverageError)
        self.assertIn("not zeroed", str(e))

    def test_missing_base_is_caught(self):
        p = clone(program(TINY, 3))
        _, _, ins = next(x for x in all_instrs(p) if x[2].op == Op.O_PROJ_RESID and x[2].flags & Flag.FIRST_K_CHUNK)
        ins.flags &= ~Flag.FIRST_K_CHUNK
        self.assertIsInstance(self.explore(p, tokens=1, seeds=1), CoverageError)

    def test_overlapping_qkv_blocks_are_caught(self):
        p = clone(program(TINY, 3))
        blocks = [x for x in all_instrs(p) if x[2].op == Op.QKV_ROPE and x[2].layer == 0 and x[2].args["kind"] == 0]
        a, b = blocks[0][2], blocks[1][2]
        b.args["row_start"] = a.args["row_start"]
        b.args["head"] = a.args["head"]
        self.assertIsInstance(self.explore(p, tokens=1, seeds=1), (RaceError, CoverageError))

    def test_kind_mismatch_is_rejected(self):
        p = clone(program(TINY, 3))
        _, _, ins = next(x for x in all_instrs(p) if x[2].op == Op.QKV_ROPE and x[2].args["kind"] == 2)
        ins.args["kind"] = 1
        with self.assertRaises(SemanticError):
            run_interleaved(p, tokens=1)

    def test_split_qk_head_rejected_for_qk_norm(self):
        p = clone(program(TINY_QKNORM, 3))
        _, _, ins = next(x for x in all_instrs(p) if x[2].op == Op.QKV_ROPE and x[2].args["kind"] == 0)
        ins.args["row_count"] //= 2
        with self.assertRaises(SemanticError):
            run_interleaved(p, tokens=1)

    def test_race_detected_independent_of_timing(self):
        # A WAR hazard: let layer-1 QKV overwrite q_buf without waiting for layer 0. Even
        # orderings where nothing visibly goes wrong must be flagged by the race checker.
        p = clone(program(TINY, 4))
        for _, _, ins in all_instrs(p):
            if ins.op == Op.QKV_ROPE and ins.layer == 1:
                ins.waits = ()
        self.assertIsInstance(self.explore(p, tokens=1, seeds=2), (RaceError, CoverageError))


if __name__ == "__main__":
    unittest.main()
