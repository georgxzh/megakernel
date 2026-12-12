#!/usr/bin/env python3
"""Simulate the megakernel schedule for a model (standard library only).

Builds the real schedule (the same instruction words the GPU would get), then:
  * checks it statically (sorted queues, counter counts);
  * explores interleavings for deadlocks, races and dataflow-coverage errors;
  * runs a timed simulation with fake work and prints per-worker idle time.

Durations come from the cost model, so all times are SIMULATED, not measurements.

Examples:
    python tools/simulate.py --model Qwen2.5-1.5B
    python tools/simulate.py --model Llama-3.2-1B --fmt int4 --workers 64 --gpu "RX 9070 XT"
    python tools/simulate.py --model Qwen3-0.6B --explore 20 --tokens 3
    python tools/simulate.py --model Qwen2.5-0.5B --trace trace.json   # open in ui.perfetto.dev
    python tools/simulate.py --tiny --explore 200
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from megakernel.sched import CostModel, ModelDims, ScheduleConfig, build_schedule, validate_static  # noqa: E402
from megakernel.sched.scheduler import POLICIES  # noqa: E402
from megakernel.sim import (STRATEGIES, CheckError, Program, chrome_trace, per_worker_table,  # noqa: E402
                            run_interleaved, run_timed, summary)
from megakernel.specs import FORMATS, GPUS, MODELS  # noqa: E402

TINY = ModelDims(n_layers=3, hidden=64, n_heads=4, n_kv_heads=2, head_dim=16, intermediate=192, vocab=300,
                 qkv_bias=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen2.5-1.5B", choices=list(MODELS))
    ap.add_argument("--tiny", action="store_true", help="use a tiny 3-layer model (fast exploration)")
    ap.add_argument("--gpu", default="RX 7900 XTX", choices=list(GPUS))
    ap.add_argument("--fmt", default="fp16", choices=list(FORMATS))
    ap.add_argument("--workers", type=int, help="number of persistent workers (default: GPU CU count)")
    ap.add_argument("--ctx", type=int, default=1024, help="context length for attention costs")
    ap.add_argument("--policy", default="nondelay", choices=sorted(POLICIES))
    ap.add_argument("--interleave", action="store_true", help="interleave stage ranks")
    ap.add_argument("--deterministic", action="store_true", help="no split-K atomics")
    ap.add_argument("--explore", type=int, default=3, help="interleavings to explore per strategy")
    ap.add_argument("--tokens", type=int, default=2, help="tokens per interleaving run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.1)
    ap.add_argument("--per-worker", action="store_true", help="print the full per-worker table")
    ap.add_argument("--trace", metavar="PATH", help="write a Chrome/Perfetto trace of the timed run")
    args = ap.parse_args(argv)

    gpu = GPUS[args.gpu]
    W = args.workers or gpu.compute_units
    dims = TINY if args.tiny else ModelDims.from_spec(MODELS[args.model])
    cost = CostModel(gpu, FORMATS[args.fmt], W, ctx=args.ctx)
    cfg = ScheduleConfig(W, deterministic=args.deterministic, interleave=args.interleave,
                         row_align=8 if args.tiny else 16)

    t0 = time.time()
    sched = build_schedule(dims, cfg, cost, policy=args.policy)
    prog = Program.from_schedule(sched)
    c = sched.cfg
    print(f"model: {'tiny' if args.tiny else args.model}   gpu: {gpu.name} (specs: verify)   fmt: {args.fmt}   "
          f"workers: {W}   policy: {args.policy}")
    print(f"schedule: {sched.n_instructions} instructions, {len(sched.counters)} counters, "
          f"{sched.n_instructions * 128 / 1e6:.2f} MB of queue; blocks qkv={c.qkv_rows} o={c.o_rows}x{c.o_chunks} "
          f"gu={c.gu_rows} down={c.down_rows}x{c.down_chunks} lm={c.lm_rows} splits={c.attn_splits}  "
          f"({time.time() - t0:.1f}s)")

    problems = validate_static(prog.queues, prog.counters)
    if problems:
        print("STATIC CHECK FAILED:\n  " + "\n  ".join(problems[:20]))
        return 1
    print("static check: OK (queues sorted by a global topological order; counter counts consistent)")

    t0 = time.time()
    n = 0
    try:
        for strat in STRATEGIES:
            for k in range(args.explore):
                run_interleaved(prog, tokens=args.tokens, seed=args.seed + k, strategy=strat)
                n += 1
    except CheckError as e:
        print(f"INTERLEAVING CHECK FAILED ({type(e).__name__}):\n{e}")
        return 1
    print(f"interleavings: {n} runs x {args.tokens} tokens, {len(STRATEGIES)} strategies: no deadlock, "
          f"no race, dataflow complete ({time.time() - t0:.1f}s)")

    res = run_timed(prog, cost, tokens=1, seed=args.seed, jitter=args.jitter)
    print()
    print(summary(res, top=5))
    if args.per_worker:
        print()
        print(per_worker_table(res))
    if args.trace:
        with open(args.trace, "w", encoding="utf-8") as fh:
            fh.write(chrome_trace(res))
        print(f"\ntrace written to {args.trace}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
