"""Per-CU timelines from the kernel's RECORD_TIMING timestamps (standard library only).

With ``EngineConfig(timing=True)``, every instruction writes three ``wall_clock64``
timestamps to ``timing[worker][queue_pos]``:

* *fetch*: the worker has decoded the instruction;
* *ready*: its counter waits are satisfied;
* *done*: its work is finished, just before the signal.

This module captures them over several decode launches, saves and loads them as JSON,
computes the numbers that matter for a megakernel, and exports a Chrome / Perfetto trace in
the same format as the simulator's (``tools/simulate.py --trace``), so a measured run and a
simulated run can be compared side by side. The numbers are:

* the makespan of each launch;
* the gap between launches (host, launch and lookahead overhead);
* time waiting on counters versus working, per worker and per op;
* the share of idle worker-time ("bubbles").

The timestamps are taken by one thread per workgroup. The ``wall_clock64`` counter is
assumed to be a constant-rate clock shared by all CUs **(verify)**. On ``EmuDevice`` the
timestamps are synthetic (fixed per-op durations): they test the plumbing, not performance.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .isa import INSTR_WORDS, Instruction, Op
from .sim.engine import InstrRecord, TimedResult

FORMAT_VERSION = 1


@dataclass
class QueueEntry:
    instr_id: int
    op: str
    layer: int


@dataclass
class LaunchTiming:
    program: str
    pos: int  # token position this launch decoded
    ticks: List[List[Tuple[int, int, int]]]  # [worker][queue position] (fetch, ready, done); 0s = not recorded


@dataclass
class TimingDump:
    meta: Dict[str, Any]
    queues: Dict[str, List[List[QueueEntry]]]  # program -> [worker][queue position]
    launches: List[LaunchTiming] = field(default_factory=list)

    @property
    def ns_per_tick(self) -> float:
        return 1e6 / float(self.meta["clock_khz"])

    # ---- persistence ----
    def to_json(self) -> str:
        return json.dumps({"format": FORMAT_VERSION, "meta": self.meta,
                           "queues": {k: [[asdict(e) for e in q] for q in v] for k, v in self.queues.items()},
                           "launches": [asdict(l) for l in self.launches]})

    @staticmethod
    def from_json(text: str) -> "TimingDump":
        o = json.loads(text)
        if o.get("format") != FORMAT_VERSION:
            raise ValueError(f"timing dump format {o.get('format')!r}, expected {FORMAT_VERSION}")
        queues = {k: [[QueueEntry(**e) for e in q] for q in v] for k, v in o["queues"].items()}
        launches = [LaunchTiming(l["program"], l["pos"], [[tuple(t) for t in w] for w in l["ticks"]])
                    for l in o["launches"]]
        return TimingDump(o["meta"], queues, launches)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())

    @staticmethod
    def load(path: str) -> "TimingDump":
        with open(path, encoding="utf-8") as fh:
            return TimingDump.from_json(fh.read())


def program_queues(prog) -> List[List[QueueEntry]]:
    """Decode a ProgramImage's uploaded words back into per-worker queues (END excluded)."""
    out = []
    for w in range(prog.num_workers):
        q = []
        for i in range(prog.queue_offset[w], prog.queue_offset[w + 1]):
            ins = Instruction.decode(prog.words[i * INSTR_WORDS:(i + 1) * INSTR_WORDS])
            if ins.op == Op.END:
                break
            q.append(QueueEntry(ins.instr_id, ins.op.name, ins.layer))
        out.append(q)
    return out


def capture(engine, prompt: Sequence[int], n_tokens: int, sampling=None, meta: Optional[Dict[str, Any]] = None
            ) -> TimingDump:
    """Run ``prompt`` and record the timing of each of the next ``n_tokens`` decode launches.

    Needs ``EngineConfig(timing=True, max_inflight=1)``: with lookahead, the next launch
    would overwrite the timing buffer before it is read."""
    if "timing" not in engine.buf:
        raise ValueError("the engine was built without EngineConfig(timing=True)")
    if engine.cfg.max_inflight != 1:
        raise ValueError("timeline capture needs EngineConfig(max_inflight=1)")
    caps = engine.dev.caps()
    m = engine.mc.dims
    dump = TimingDump(
        meta=dict(meta or {}, device=caps.name, arch=caps.arch, clock_khz=caps.wall_clock_khz,
                  num_workers=engine.num_workers, family=engine.mc.family, n_layers=m.n_layers, hidden=m.hidden,
                  formats=sorted({engine.plan.format_name(k) for k in engine.plan.formats}) or ["fp16"],
                  synthetic=caps.arch == "emu"),
        queues={name: program_queues(p) for name, p in engine.programs.items()})
    pos = len(prompt) - 1
    for _tok in engine.generate(list(prompt), n_tokens, sampling, stop_ids=[]):
        ticks = engine.read_timing("decode")
        dump.launches.append(LaunchTiming("decode", pos, [[tuple(int(x) for x in t) for t in w] for w in ticks]))
        pos += 1
    return dump


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
@dataclass
class LaunchStats:
    pos: int
    start_ns: float  # first fetch, relative to the first launch
    makespan_ns: float
    gap_before_ns: Optional[float]  # previous launch's last done -> this launch's first fetch
    records: int
    missing: int
    bad_order: int  # fetch > ready or ready > done
    busy_ns: float
    wait_ns: float
    tail_ns: float  # worker idle after its last instruction until the launch ends


def launch_records(dump: TimingDump, li: int, t0: Optional[int] = None) -> Tuple[List[InstrRecord], int, int]:
    """InstrRecords (ns relative to ``t0`` ticks; default this launch's first fetch)."""
    L = dump.launches[li]
    queues = dump.queues[L.program]
    k = dump.ns_per_tick
    recs, missing, bad = [], 0, 0
    firsts = [t[0] for w in L.ticks for t in w if t[0]]
    if not firsts:
        return [], sum(len(q) for q in queues), 0
    base = min(firsts) if t0 is None else t0
    for w, q in enumerate(queues):
        row = L.ticks[w] if w < len(L.ticks) else []
        for i, e in enumerate(q):
            if i >= len(row) or not any(row[i]):
                missing += 1
                continue
            f, r, d = row[i]
            if not f <= r <= d:
                bad += 1
                continue
            recs.append(InstrRecord(w, e.instr_id, e.op, e.layer, (f - base) * k, (r - base) * k, (d - base) * k))
    return recs, missing, bad


def to_timed_result(dump: TimingDump, li: int) -> TimedResult:
    recs, _, _ = launch_records(dump, li)
    span = max((r.t_done for r in recs), default=0.0)
    return TimedResult(len(dump.queues[dump.launches[li].program]), span, recs)


def analyze(dump: TimingDump) -> Dict[str, Any]:
    if not dump.launches:
        raise ValueError("no launches recorded")
    first = [t[0] for w in dump.launches[0].ticks for t in w if t[0]]
    t_origin = min(first) if first else 0
    k = dump.ns_per_tick
    stats: List[LaunchStats] = []
    by_op: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    by_layer: Dict[int, float] = defaultdict(float)
    worker_busy: Dict[int, float] = defaultdict(float)
    worker_wait: Dict[int, float] = defaultdict(float)
    prev_end = None
    for li, L in enumerate(dump.launches):
        recs, missing, bad = launch_records(dump, li)
        if not recs:
            stats.append(LaunchStats(L.pos, 0.0, 0.0, None, 0, missing, bad, 0.0, 0.0, 0.0))
            continue
        start_ticks = min(t[0] for w in L.ticks for t in w if t[0])
        end_ticks = max(t[2] for w in L.ticks for t in w if t[0])
        span = (end_ticks - start_ticks) * k
        busy = sum(r.t_done - r.t_ready for r in recs)
        wait = sum(r.t_ready - r.t_fetch for r in recs)
        last = defaultdict(float)
        for r in recs:
            last[r.worker] = max(last[r.worker], r.t_done)
            v = by_op[r.op]
            v[0] += r.t_done - r.t_ready
            v[1] += r.t_ready - r.t_fetch
            v[2] += 1
            by_layer[r.layer] += r.t_done - r.t_ready
            worker_busy[r.worker] += r.t_done - r.t_ready
            worker_wait[r.worker] += r.t_ready - r.t_fetch
        n_workers = len(dump.queues[L.program])
        tail = sum(span - last.get(w, 0.0) for w in range(n_workers))
        gap = (start_ticks - prev_end) * k if prev_end is not None else None
        prev_end = end_ticks
        stats.append(LaunchStats(L.pos, (start_ticks - t_origin) * k, span, gap, len(recs), missing, bad,
                                 busy, wait, tail))
    spans = [s.makespan_ns for s in stats if s.records]
    gaps = [s.gap_before_ns for s in stats if s.gap_before_ns is not None]
    W = dump.meta.get("num_workers") or len(next(iter(dump.queues.values())))
    total_worker_time = sum(s.makespan_ns for s in stats) * W or 1.0
    return {
        "launches": [asdict(s) for s in stats],
        "makespan_us": _dist([x / 1e3 for x in spans]),
        "gap_us": _dist([x / 1e3 for x in gaps]) if gaps else None,
        "tokens_per_s_from_timeline": (1e9 / (statistics.fmean(spans) + (statistics.fmean(gaps) if gaps else 0.0))
                                       if spans else None),
        "busy_share": sum(s.busy_ns for s in stats) / total_worker_time,
        "wait_share": sum(s.wait_ns for s in stats) / total_worker_time,
        "tail_share": sum(s.tail_ns for s in stats) / total_worker_time,
        "by_op": {op: {"count": int(n), "busy_us": b / 1e3, "wait_us": w / 1e3}
                  for op, (b, w, n) in sorted(by_op.items(), key=lambda kv: -kv[1][0])},
        "by_layer_busy_us": {int(l): v / 1e3 for l, v in sorted(by_layer.items())},
        "worker_util": {int(w): worker_busy[w] / max(1e-9, sum(s.makespan_ns for s in stats))
                        for w in sorted(worker_busy)},
        "missing": sum(s.missing for s in stats),
        "bad_order": sum(s.bad_order for s in stats),
    }


def _dist(xs: List[float]) -> Optional[Dict[str, float]]:
    if not xs:
        return None
    s = sorted(xs)
    return {"min": s[0], "median": statistics.median(s), "mean": statistics.fmean(s), "max": s[-1],
            "p90": s[min(len(s) - 1, int(0.9 * len(s)))]}


def report(dump: TimingDump, top_workers: int = 5) -> str:
    a = analyze(dump)
    m = dump.meta
    head = ("SYNTHETIC timestamps from the emulator (plumbing check, not performance)" if m.get("synthetic")
            else f"MEASURED with wall_clock64 on {m.get('device')} ({m.get('arch')})")
    lines = [head, f"{m.get('family')} model, formats {', '.join(m.get('formats', []))}, {m.get('num_workers')} "
             f"workers, {len(dump.launches)} decode launches"]
    ms = a["makespan_us"]
    if ms:
        lines.append(f"launch makespan us: median {ms['median']:.1f}  min {ms['min']:.1f}  p90 {ms['p90']:.1f}  "
                     f"max {ms['max']:.1f}")
    if a["gap_us"]:
        g = a["gap_us"]
        lines.append(f"gap between launches us: median {g['median']:.1f}  max {g['max']:.1f}")
    if a["tokens_per_s_from_timeline"] and not m.get("synthetic"):
        lines.append(f"tokens/s implied by makespan + gap: {a['tokens_per_s_from_timeline']:.1f}")
    lines.append(f"worker-time: busy {a['busy_share'] * 100:.1f}%  waiting {a['wait_share'] * 100:.1f}%  "
                 f"idle after END {a['tail_share'] * 100:.1f}%")
    if a["missing"] or a["bad_order"]:
        lines.append(f"WARNING: {a['missing']} timestamps missing, {a['bad_order']} out of order")
    lines += ["", f"  {'op':14s} {'count':>7s} {'busy us':>11s} {'wait us':>11s}"]
    for op, v in a["by_op"].items():
        lines.append(f"  {op:14s} {v['count']:7d} {v['busy_us']:11.1f} {v['wait_us']:11.1f}")
    util = sorted(a["worker_util"].items(), key=lambda kv: kv[1])[:top_workers]
    if util:
        lines += ["", "least utilized workers: " + ", ".join(f"{w} ({u * 100:.0f}%)" for w, u in util)]
    return "\n".join(lines)


def chrome_trace(dump: TimingDump) -> str:
    """All launches on one time axis (gaps between launches visible). One thread per worker,
    plus a 'launches' row with one slice per decode launch."""
    first = [t[0] for w in dump.launches[0].ticks for t in w if t[0]] if dump.launches else []
    t0 = min(first) if first else 0
    ev = []
    for li, L in enumerate(dump.launches):
        recs, _, _ = launch_records(dump, li, t0)
        for r in recs:
            if r.t_ready > r.t_fetch:
                ev.append(dict(name="wait", cat="wait", ph="X", pid=0, tid=r.worker, ts=r.t_fetch / 1e3,
                               dur=(r.t_ready - r.t_fetch) / 1e3, args=dict(instr=r.instr_id, pos=L.pos)))
            ev.append(dict(name=r.op, cat="exec", ph="X", pid=0, tid=r.worker, ts=r.t_ready / 1e3,
                           dur=(r.t_done - r.t_ready) / 1e3, args=dict(instr=r.instr_id, layer=r.layer, pos=L.pos)))
        if recs:
            s = min(r.t_fetch for r in recs)
            e = max(r.t_done for r in recs)
            ev.append(dict(name=f"pos {L.pos}", cat="launch", ph="X", pid=1, tid=0, ts=s / 1e3, dur=(e - s) / 1e3))
    ev.append(dict(name="process_name", ph="M", pid=0, args=dict(name="workers")))
    ev.append(dict(name="process_name", ph="M", pid=1, args=dict(name="launches")))
    src = "megakernel emulator (SYNTHETIC timestamps)" if dump.meta.get("synthetic") else \
        f"megakernel RECORD_TIMING on {dump.meta.get('device')}"
    return json.dumps({"traceEvents": ev, "displayTimeUnit": "ns", "otherData": {"source": src}})
