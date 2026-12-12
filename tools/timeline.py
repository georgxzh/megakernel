#!/usr/bin/env python3
"""Per-CU timeline of decode launches from the kernel's RECORD_TIMING timestamps
(megakernel/timeline.py).

WRITTEN, NOT RUN ON A GPU. Capture writes timing.json (raw), trace.json (Chrome /
Perfetto: one row per worker, wait and exec slices, one row of launches) and report.txt.

    python tools/timeline.py capture MODEL --tokens 16 --out tl/          # HipDevice(0)
    python tools/timeline.py report tl/timing.json                         # re-analyze a dump
    python tools/timeline.py trace tl/timing.json --out trace.json
    python tools/timeline.py capture tiny_dir --device emu --out tl/       # SYNTHETIC timestamps
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from megakernel import timeline as tl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("model")
    c.add_argument("--out", required=True)
    c.add_argument("--tokens", type=int, default=16)
    c.add_argument("--prompt-len", type=int, default=32)
    c.add_argument("--quant", default="auto")
    c.add_argument("--max-ctx", type=int, default=1024)
    c.add_argument("--device", choices=("hip", "emu"), default="hip")
    c.add_argument("--gpu", type=int, default=0)
    c.add_argument("--workers", type=int)
    r = sub.add_parser("report")
    r.add_argument("dump")
    t = sub.add_parser("trace")
    t.add_argument("dump")
    t.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "report":
        print(tl.report(tl.TimingDump.load(args.dump)))
        return 0
    if args.cmd == "trace":
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(tl.chrome_trace(tl.TimingDump.load(args.dump)))
        return 0

    from megakernel.cli import _is_gguf, _quant
    from megakernel.runtime.engine import EngineConfig, SamplingParams, open_engine

    if args.device == "emu":
        from megakernel.runtime.emulator import EmuDevice
        dev = EmuDevice(max_workers=args.workers or 8)
    else:
        from megakernel.runtime.hip import HipDevice
        dev = HipDevice(args.gpu)
    cfg = EngineConfig(max_ctx=args.max_ctx, num_workers=args.workers, quant=_quant(args.quant, _is_gguf(args.model)),
                       timing=True, max_inflight=1)
    eng = open_engine(args.model, dev, cfg)
    try:
        prompt = [(7 * i + 3) % eng.mc.dims.vocab for i in range(args.prompt_len)]
        dump = tl.capture(eng, prompt, args.tokens, SamplingParams(greedy=True), meta={"model_path": args.model})
    finally:
        eng.close()
    os.makedirs(args.out, exist_ok=True)
    dump.save(os.path.join(args.out, "timing.json"))
    with open(os.path.join(args.out, "trace.json"), "w", encoding="utf-8") as fh:
        fh.write(tl.chrome_trace(dump))
    rep = tl.report(dump)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")
    print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
