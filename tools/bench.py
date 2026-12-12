#!/usr/bin/env python3
"""Benchmark megakernel against llama.cpp (megakernel/bench.py, method in docs/BENCHMARK.md).

WRITTEN, NOT RUN ON A GPU. Nothing is installed or downloaded: pass the paths of an
existing llama-bench binary and GGUF file.

    python tools/bench.py model.gguf --prompt-lens 128,1024,4096 --gen 128 \\
        --llama-bench /path/to/llama-bench --estimate-gpu "RX 7900 XTX" --json bench.json --md bench.md
    python tools/bench.py path/to/Qwen2.5-1.5B-Instruct --quant int4-lm8 --timeline timeline_dir
    python tools/bench.py tiny_model_dir --device emu --prompt-lens 4 --gen 4    # plumbing check only
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from megakernel import bench  # noqa: E402
from megakernel.cli import QUANT_CHOICES, _is_gguf, _quant  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="HF model directory or .gguf")
    ap.add_argument("--quant", choices=QUANT_CHOICES + ("auto",), default="auto")
    ap.add_argument("--prompt-lens", default="128,1024,4096")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, help="default: longest prompt + gen")
    ap.add_argument("--device", choices=("hip", "emu"), default="hip")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--llama-bench", help="llama-bench binary (or a quoted command)")
    ap.add_argument("--llama-model", help="GGUF for llama.cpp (default: MODEL if it is a .gguf)")
    ap.add_argument("--llama-depth", action="store_true", help="measure llama.cpp tg after -d PROMPT tokens (verify -d)")
    ap.add_argument("--llama-args", default="", help="extra llama-bench arguments, e.g. '-fa 1'")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--estimate-gpu", help="add the THEORETICAL estimate for this GPU spec (megakernel/specs.py)")
    ap.add_argument("--json", help="write raw results")
    ap.add_argument("--md", help="write a markdown report")
    ap.add_argument("--timeline", help="also capture a RECORD_TIMING timeline (separate engine) into this directory")
    ap.add_argument("--timeline-tokens", type=int, default=8)
    args = ap.parse_args(argv)

    from megakernel.runtime.engine import EngineConfig, open_engine

    plens = [int(x) for x in args.prompt_lens.split(",") if x]
    max_ctx = args.max_ctx or max(plens) + args.gen
    q = _quant(args.quant, _is_gguf(args.model))

    def device():
        if args.device == "emu":
            from megakernel.runtime.emulator import EmuDevice
            return EmuDevice(max_workers=args.workers or 8)
        from megakernel.runtime.hip import HipDevice
        return HipDevice(args.gpu)

    eng = open_engine(args.model, device(), EngineConfig(max_ctx=max_ctx, num_workers=args.workers, quant=q))
    llama_cmd = None
    if args.llama_bench:
        lm = args.llama_model or (args.model if _is_gguf(args.model) else None)
        if lm is None:
            ap.error("--llama-bench needs a GGUF: pass --llama-model")
        binary = [args.llama_bench] if os.path.exists(args.llama_bench) else shlex.split(args.llama_bench)
        llama_cmd = bench.llama_bench_command(binary, lm, plens, args.gen, args.repeats, args.ngl, args.llama_depth,
                                              shlex.split(args.llama_args, posix=os.name != "nt"))
    fmt = q.dominant if q is not None and eng.plan.quantized else "fp16"
    try:
        res = bench.run_benchmark(eng, plens, args.gen, args.repeats, args.warmup, llama_cmd, args.estimate_gpu, fmt,
                                  log=lambda s: print(s, file=sys.stderr))
    finally:
        eng.close()
    md = bench.report_markdown(res)
    print(md)
    if args.json:
        bench.save(res, args.json)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(md + "\n")
    if args.timeline:
        from megakernel import timeline as tl
        from megakernel.runtime.engine import SamplingParams

        os.makedirs(args.timeline, exist_ok=True)
        te = open_engine(args.model, device(), EngineConfig(max_ctx=max_ctx, num_workers=args.workers, quant=q,
                                                            timing=True, max_inflight=1))
        try:
            dump = tl.capture(te, list(range(1, min(plens) + 1)), args.timeline_tokens, SamplingParams(greedy=True))
        finally:
            te.close()
        dump.save(os.path.join(args.timeline, "timing.json"))
        with open(os.path.join(args.timeline, "trace.json"), "w", encoding="utf-8") as fh:
            fh.write(tl.chrome_trace(dump))
        with open(os.path.join(args.timeline, "report.txt"), "w", encoding="utf-8") as fh:
            fh.write(tl.report(dump) + "\n")
        print(f"\ntimeline: {args.timeline}/trace.json (ui.perfetto.dev), report.txt", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
