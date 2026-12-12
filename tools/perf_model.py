#!/usr/bin/env python3
"""Performance model CLI (standard library only).

Prints THEORETICAL ESTIMATES: bandwidth-bound tok/s ceilings for Radeon GPUs, and the time a
conventional engine loses to kernel-launch gaps compared with the megakernel. Nothing here is
a measurement. GPU specs come from memory and are marked "verify".

Examples:
    python tools/perf_model.py                         # summary for the default GPU
    python tools/perf_model.py --gpu "RX 9070 XT" --model Qwen2.5-1.5B --fmt int4
    python tools/perf_model.py --all --format csv > estimates.csv
    python tools/perf_model.py --scenario pessimistic --ctx 8192
    python tools/perf_model.py --update-doc docs/PERF_MODEL.md
    python tools/perf_model.py --list
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from megakernel import perf  # noqa: E402
from megakernel.specs import DEFAULT_GPU, FORMATS, GPUS, MODELS  # noqa: E402


def _rows(args) -> list:
    gpus = list(GPUS) if args.all or args.gpu == ["all"] else (args.gpu or [DEFAULT_GPU])
    models = list(MODELS) if not args.model else args.model
    fmts = list(FORMATS) if not args.fmt else args.fmt
    out = []
    for g in gpus:
        if g not in GPUS:
            sys.exit(f"unknown GPU {g!r}; use --list")
        for m in models:
            if m not in MODELS:
                sys.exit(f"unknown model {m!r}; use --list")
            for f in fmts:
                if f not in FORMATS:
                    sys.exit(f"unknown format {f!r}; use --list")
                out.append(perf.estimate(g, m, f, args.ctx, args.scenario, args.efficiency))
    return out


def _print_table(estimates, fmt: str) -> None:
    if fmt == "json":
        print(json.dumps([e.as_dict() for e in estimates], indent=2))
        return
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(estimates[0].as_dict()))
        w.writeheader()
        for e in estimates:
            w.writerow(e.as_dict())
        sys.stdout.write(buf.getvalue())
        return
    header = ["GPU", "Model", "fmt", "ctx", "fits", "ceiling tok/s (100% BW)",
              "conv tok/s", "MK tok/s", "MK/conv", "conv idle", "MK idle"]
    rows = [[e.gpu, e.model, e.fmt, str(e.ctx), "yes" if e.fits_vram else "NO",
             f"{e.ceiling_peak_tok_s:,.0f}", f"{e.conv_tok_s:,.0f}", f"{e.mk_tok_s:,.0f}",
             f"{e.speedup:.2f}x", f"{100 * e.conv_overhead_frac:.0f}%", f"{100 * e.mk_overhead_frac:.0f}%"]
            for e in estimates]
    print(perf.LABEL)
    print(f"Scenario: {estimates[0].scenario}; achieved bandwidth fraction: {estimates[0].efficiency:.2f}; "
          f"GPU specs from memory (verify).\n")
    print(perf._md(header, rows))


def update_doc(path: str) -> int:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    sections = perf.generated_doc_sections()
    n = 0
    for name, body in sections.items():
        begin = f"<!-- BEGIN GENERATED:{name} -->"
        end = f"<!-- END GENERATED:{name} -->"
        pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
        text, k = pat.subn(lambda _m: f"{begin}\n{body}\n{end}", text)
        if k == 0:
            print(f"warning: no marker for section {name!r} in {path}", file=sys.stderr)
        n += k
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="append", help="GPU name (repeatable, or 'all')")
    ap.add_argument("--model", action="append", help="model name (repeatable); default all")
    ap.add_argument("--fmt", action="append", choices=list(FORMATS), help="weight format (repeatable)")
    ap.add_argument("--all", action="store_true", help="all GPUs")
    ap.add_argument("--ctx", type=int, default=perf.DEFAULT_CTX, help="context length (KV read per token)")
    ap.add_argument("--scenario", default=perf.DEFAULT_SCENARIO, choices=list(perf.SCENARIOS))
    ap.add_argument("--efficiency", type=float, default=perf.DEFAULT_EFFICIENCY,
                    help="achieved fraction of peak bandwidth (assumption)")
    ap.add_argument("--format", default="md", choices=["md", "csv", "json"])
    ap.add_argument("--list", action="store_true", help="list known GPUs, models, formats, scenarios")
    ap.add_argument("--update-doc", metavar="PATH", help="regenerate tables in a markdown file between markers")
    args = ap.parse_args(argv)

    if not (0.0 < args.efficiency <= 1.0):
        ap.error("--efficiency must be in (0, 1]")
    if args.ctx < 0:
        ap.error("--ctx must be >= 0")

    if args.list:
        print("GPUs (all specs: verify):")
        for g in GPUS.values():
            print(f"  {g.name:22s} {g.arch:8s} {g.compute_units:3d} CU  {g.mem_bw_gbs:6.0f} GB/s  {g.vram_gb:g} GB")
        print("Models:", ", ".join(MODELS))
        print("Formats:", ", ".join(f"{f.name} ({f.bits_per_weight:g} bpw)" for f in FORMATS.values()))
        print("Scenarios:", ", ".join(perf.SCENARIOS))
        return 0

    if args.update_doc:
        n = update_doc(args.update_doc)
        print(f"updated {n} generated section(s) in {args.update_doc}")
        return 0

    _print_table(_rows(args), args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
