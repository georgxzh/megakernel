#!/usr/bin/env python3
"""Run the GPU bring-up ladder (tests/gpu/ladder.py) and write a JSON report.

WRITTEN, NOT RUN ON A GPU. Steps stop at the first failure unless --keep-going.

    python tools/gpu_ladder.py                          # HipDevice(0)
    python tools/gpu_ladder.py --only smoke one_layer   # a subset
    python tools/gpu_ladder.py --device emu --quick     # the emulator as DUT (checks the ladder itself)
    MK_MODEL=path/to/Qwen2.5-0.5B-Instruct python tools/gpu_ladder.py --only real_model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.gpu import ladder  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("hip", "emu"), default="hip")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--only", nargs="*", choices=[n for n, _ in ladder.STEPS])
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--quick", action="store_true", help="fewer tokens and models")
    ap.add_argument("--tol", type=float, default=2e-2, help="relative error tolerance vs the emulator")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args(argv)

    if args.device == "hip":
        from megakernel.runtime.hip import HipDevice

        def dut():
            return HipDevice(args.gpu)
    else:
        from megakernel.runtime import EmuDevice

        def dut():
            return EmuDevice(max_workers=6)

    ctx = ladder.Ctx(dut=dut, quick=args.quick, tol=args.tol)
    results = ladder.run_ladder(ctx, only=args.only, keep_going=args.keep_going)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"device": args.device, "results": [asdict(r) for r in results]}, fh, indent=1)
    failed = [r for r in results if r.status == "fail"]
    for r in failed:
        print(f"\n--- {r.name} ---\n{r.data.get('traceback', '')}", file=sys.stderr)
    print(f"\n{sum(r.status == 'pass' for r in results)} passed, {len(failed)} failed, "
          f"{sum(r.status == 'skip' for r in results)} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
