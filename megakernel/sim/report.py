"""Idle-time reports and trace export for simulator runs (standard library only)."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from typing import Dict, List

from .engine import TimedResult


SIM_LABEL = "SIMULATED (fake work from the cost model; not a measurement)"


def summary(res: TimedResult, top: int = 0, label: str = SIM_LABEL) -> str:
    """Human-readable report: makespan, bandwidth efficiency, idle time per worker."""
    pw = res.per_worker()
    span = res.makespan_ns
    ideal = res.stream_bytes / res.bw_bytes_per_ns if res.bw_bytes_per_ns else 0.0
    busy = [o["busy"] for o in pw]
    wait = [o["wait"] for o in pw]
    tail = [o["tail"] for o in pw]
    util = [o["util"] for o in pw]
    lines = [
        label,
        f"workers: {res.num_workers}   instructions: {len(res.records)}",
        f"makespan: {span / 1e3:,.1f} us   bandwidth-only ideal: {ideal / 1e3:,.1f} us   "
        f"efficiency: {ideal / span * 100 if span else 0:.1f}%",
        "",
        "per-worker time (us)      min      median   max      mean",
    ]

    def row(name, xs, scale=1e3, fmt="{:8.1f}"):
        return (f"  {name:22s}" + " ".join(fmt.format(v / scale) for v in
                (min(xs), statistics.median(xs), max(xs), statistics.fmean(xs))))

    lines += [row("busy", busy), row("waiting on counters", wait), row("idle after END", tail)]
    lines.append(f"  {'utilization %':22s}" + " ".join(f"{v * 100:8.1f}" for v in
                 (min(util), statistics.median(util), max(util), statistics.fmean(util))))
    total = span * res.num_workers or 1.0
    lines += ["", "time share of all worker-time:",
              f"  busy {sum(busy) / total * 100:5.1f}%   waiting {sum(wait) / total * 100:5.1f}%   "
              f"tail {sum(tail) / total * 100:5.1f}%"]
    by_op: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for r in res.records:
        v = by_op[r.op]
        v[0] += r.t_done - r.t_ready
        v[1] += r.t_ready - r.t_fetch
        v[2] += 1
    lines += ["", f"  {'op':14s} {'count':>7s} {'busy us':>11s} {'wait us':>11s}"]
    for op, (b, w, n) in sorted(by_op.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"  {op:14s} {n:7d} {b / 1e3:11.1f} {w / 1e3:11.1f}")
    if top:
        worst = sorted(pw, key=lambda o: o["util"])[:top]
        lines += ["", f"least utilized workers (top {top}):"]
        for o in worst:
            lines.append(f"  worker {o['worker']:3d}: util {o['util'] * 100:5.1f}%  busy {o['busy'] / 1e3:8.1f}  "
                         f"wait {o['wait'] / 1e3:8.1f}  tail {o['tail'] / 1e3:8.1f} us  ({o['n']} instr)")
    return "\n".join(lines)


def per_worker_table(res: TimedResult) -> str:
    lines = ["worker  instr   busy_us   wait_us   tail_us  util%"]
    for o in res.per_worker():
        lines.append(f"{o['worker']:6d} {o['n']:6d} {o['busy'] / 1e3:9.1f} {o['wait'] / 1e3:9.1f} "
                     f"{o['tail'] / 1e3:9.1f} {o['util'] * 100:6.1f}")
    return "\n".join(lines)


def chrome_trace(res: TimedResult, source: str = "megakernel simulator (fake work)") -> str:
    """Chrome / Perfetto trace JSON (open in chrome://tracing or ui.perfetto.dev).

    Each worker is a thread. Waits and executions are separate slices. The same format is
    used by the real per-CU timeline tool (Phase 8), so simulated and measured runs can be
    compared side by side.
    """
    ev = []
    for r in res.records:
        if r.t_ready > r.t_fetch:
            ev.append(dict(name="wait", cat="wait", ph="X", pid=0, tid=r.worker, ts=r.t_fetch / 1e3,
                           dur=(r.t_ready - r.t_fetch) / 1e3, args=dict(instr=r.instr_id)))
        ev.append(dict(name=r.op, cat="exec", ph="X", pid=0, tid=r.worker, ts=r.t_ready / 1e3,
                       dur=(r.t_done - r.t_ready) / 1e3, args=dict(instr=r.instr_id, layer=r.layer)))
    return json.dumps({"traceEvents": ev, "displayTimeUnit": "ns",
                       "otherData": {"source": source}})
