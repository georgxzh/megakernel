"""Pure-Python simulator of the megakernel interpreter (standard library only).

It executes the per-worker instruction lists *exactly as encoded* (decoded from the 32-word
format) with fake work. It models:

* the interpreter loop per worker: fetch -> wait -> execute -> signal (DESIGN §4);
* epoch-based uint32 counters with wrap-safe comparison (DESIGN §8);
* release/acquire happens-before through vector clocks (signal = release, satisfied wait =
  acquire), plus a full ordering at every token (kernel) boundary.

Two engines share the same machine:

* :func:`run_interleaved`: no time. At every step a *strategy* picks which runnable worker
  advances one phase. Exploring many seeds and strategies searches for deadlocks and races
  that depend on the interleaving.
* :func:`run_timed`: discrete-event simulation with durations from the cost model
  (including prefetch-during-wait) plus jitter. Produces the per-worker idle-time report.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..isa import U32, Instruction, Op
from ..sched.config import ModelDims
from ..sched.cost import CostModel
from ..sched.graph import CounterInfo
from ..sched.scheduler import Schedule
from .checker import CheckError, RaceChecker, ValueChecker
from .semantics import accesses, buffer_sizes

FETCH, WAIT, EXEC, SIGNAL, DONE = range(5)
PHASE_NAMES = ["fetch", "wait", "exec", "signal", "done"]


class DeadlockError(CheckError):
    pass


@dataclass
class Program:
    """What the GPU would receive: decoded queues + counter table + model dims."""

    dims: ModelDims
    queues: List[List[Instruction]]
    counters: List[CounterInfo]

    @staticmethod
    def from_schedule(s: Schedule) -> "Program":
        return Program(s.dims, s.decoded(), [CounterInfo(c.name, c.count) for c in s.counters])

    @property
    def num_workers(self) -> int:
        return len(self.queues)

    def n_lm_blocks(self) -> int:
        n = [i.args["n_blocks"] for q in self.queues for i in q if i.op == Op.SAMPLE]
        return n[0] if n else 0

    def attn_splits(self) -> int:
        n = [i.args["n_splits"] for q in self.queues for i in q if i.op == Op.ATTN_PARTIAL]
        return n[0] if n else 1


def _wrap_ge(value: int, target: int) -> bool:
    """Wrap-safe uint32 comparison used by the kernel: (int32)(value - target) >= 0."""
    diff = (value - target) & U32
    return diff < 0x80000000


class Machine:
    def __init__(self, prog: Program, check_races: bool = True, check_values: bool = True,
                 start_epoch: int = 1):
        self.prog = prog
        W = prog.num_workers
        self.W = W
        n = len(prog.counters)
        # Counters as if (start_epoch - 1) tokens already ran: exercises uint32 wrap-around.
        self.ctr = [((start_epoch - 1) * c.count) & U32 for c in prog.counters]
        self.ctr_vc: List[List[int]] = [[0] * W for _ in range(n)]
        self.vc: List[List[int]] = [[0] * W for _ in range(W)]
        self.epoch = start_epoch - 1
        self.token = 0
        self.races = RaceChecker() if check_races else None
        self.values = (ValueChecker(buffer_sizes(prog.dims, prog.n_lm_blocks(), prog.attn_splits()))
                       if check_values else None)
        self.pc = [0] * W
        self.phase = [DONE] * W
        self.executed = 0
        self.parity_override: Optional[int] = None  # session runs: parity set by the host

    # ---- token lifecycle ----
    def begin_token(self):
        self.epoch += 1
        self.token += 1
        # Kernel boundary: everything before is ordered before everything after.
        joined = [max(col) for col in zip(*self.vc)] if self.W else []
        for w in range(self.W):
            self.vc[w] = list(joined)
        if self.races:
            self.races.token_boundary()
        if self.values:
            self.values.begin_token(self.token)
        for w in range(self.W):
            self.pc[w] = 0
            self.phase[w] = FETCH if self.prog.queues[w] else DONE

    @property
    def parity(self) -> int:
        return self.epoch & 1 if self.parity_override is None else self.parity_override

    def all_done(self) -> bool:
        return all(p == DONE for p in self.phase)

    def current(self, w: int) -> Instruction:
        return self.prog.queues[w][self.pc[w]]

    # ---- phases ----
    def wait_satisfied(self, w: int) -> bool:
        ins = self.current(w)
        for c, cnt in ins.waits:
            if not _wrap_ge(self.ctr[c], (self.epoch * cnt) & U32):
                return False
        return True

    def blocking_counter(self, w: int) -> Optional[int]:
        ins = self.current(w)
        for c, cnt in ins.waits:
            if not _wrap_ge(self.ctr[c], (self.epoch * cnt) & U32):
                return c
        return None

    def do_fetch(self, w: int):
        self.vc[w][w] += 1  # each instruction is a new epoch of its worker
        self.phase[w] = WAIT

    def do_acquire(self, w: int):
        v = self.vc[w]
        for c, _ in self.current(w).waits:
            cv = self.ctr_vc[c]
            for i in range(self.W):
                if cv[i] > v[i]:
                    v[i] = cv[i]
        self.phase[w] = EXEC

    def do_exec(self, w: int):
        ins = self.current(w)
        accs = accesses(ins, self.prog.dims, self.parity)
        for acc in accs:
            if self.races:
                self.races.access(acc, w, self.vc[w], ins.instr_id)
            if self.values:
                self.values.access(acc, ins.instr_id)
        self.executed += 1
        self.phase[w] = SIGNAL

    def do_signal(self, w: int, vc_snapshot: Optional[List[int]] = None) -> Optional[int]:
        ins = self.current(w)
        sig = ins.signal
        if sig is not None:
            self.release(sig, vc_snapshot or self.vc[w])
        self.pc[w] += 1
        self.phase[w] = FETCH if self.pc[w] < len(self.prog.queues[w]) else DONE
        return sig

    def release(self, c: int, vc: Sequence[int]):
        self.ctr[c] = (self.ctr[c] + 1) & U32
        cv = self.ctr_vc[c]
        for i in range(self.W):
            if vc[i] > cv[i]:
                cv[i] = vc[i]

    def describe_stuck(self) -> str:
        lines = []
        for w in range(self.W):
            if self.phase[w] == DONE:
                continue
            ins = self.current(w)
            c = self.blocking_counter(w) if self.phase[w] == WAIT else None
            if c is not None:
                cnt = dict(ins.waits)[c]
                lines.append(f"worker {w}: instr {ins.instr_id} {ins.op.name} L{ins.layer} waits on "
                             f"{self.prog.counters[c].name} = {self.ctr[c]} < {(self.epoch * cnt) & U32}")
            else:
                lines.append(f"worker {w}: instr {ins.instr_id} in phase {PHASE_NAMES[self.phase[w]]}")
        return "\n".join(lines[:20]) + ("\n..." if len(lines) > 20 else "")


# ----------------------------------------------------------------------------------------
# Interleaving explorer
# ----------------------------------------------------------------------------------------

STRATEGIES = ("random", "round_robin", "lowest_first", "highest_first", "starve_one", "bursty")


@dataclass
class InterleaveResult:
    tokens: int
    steps: int
    executed: int


def run_interleaved(prog: Program, tokens: int = 2, seed: int = 0, strategy: str = "random",
                    check_races: bool = True, check_values: bool = True, start_epoch: int = 1,
                    max_steps: Optional[int] = None, absent_workers: Sequence[int] = ()) -> InterleaveResult:
    """Execute ``tokens`` tokens under an adversarial ordering of worker steps.

    ``absent_workers`` are never scheduled. They model workgroups that are not resident
    (DESIGN §4, condition O1/O2), which must deadlock any program that gives them work.

    Raises DeadlockError, RaceError or CoverageError (all CheckError) on a violation.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    rng = random.Random(seed)
    m = Machine(prog, check_races, check_values, start_epoch)
    steps = 0
    for _ in range(tokens):
        m.begin_token()
        steps = _run_token(m, rng, strategy, seed, steps, max_steps, absent_workers)
    return InterleaveResult(tokens, steps, m.executed)


def _run_token(m: "Machine", rng: random.Random, strategy: str, seed: int, steps: int,
               max_steps: Optional[int], absent_workers: Sequence[int] = ()) -> int:
    """Run the token begun by ``m.begin_token()`` to completion; returns the step count."""
    W = m.W
    # Runnable set with O(1) random choice: list + index map.
    runnable: List[int] = []
    pos: Dict[int, int] = {}
    waiters: Dict[int, List[int]] = {}

    def add(w):
        if w not in pos:
            pos[w] = len(runnable)
            runnable.append(w)

    def remove(w):
        i = pos.pop(w)
        last = runnable.pop()
        if last != w:
            runnable[i] = last
            pos[last] = i

    absent = set(absent_workers)
    for w in range(W):
        if m.phase[w] != DONE and w not in absent:
            add(w)
    victim = rng.randrange(W) if W else 0
    rr = 0
    burst_w, burst_left = None, 0
    while runnable:
        if strategy == "random":
            w = runnable[rng.randrange(len(runnable))]
        elif strategy == "round_robin":
            w = min(runnable, key=lambda x: (x - rr) % W)
            rr = (w + 1) % W
        elif strategy == "lowest_first":
            w = min(runnable)
        elif strategy == "highest_first":
            w = max(runnable)
        elif strategy == "starve_one":
            others = [x for x in runnable if x != victim] if len(runnable) > 1 else runnable
            w = others[rng.randrange(len(others))]
        else:  # bursty: run one worker for a random number of steps
            if burst_left <= 0 or burst_w not in pos:
                burst_w = runnable[rng.randrange(len(runnable))]
                burst_left = rng.randint(1, 64)
            w = burst_w
            burst_left -= 1
        steps += 1
        if max_steps and steps > max_steps:
            raise DeadlockError(f"step limit {max_steps} exceeded (livelock?)")
        ph = m.phase[w]
        if ph == FETCH:
            m.do_fetch(w)
        elif ph == WAIT:
            c = m.blocking_counter(w)
            if c is not None:
                remove(w)
                waiters.setdefault(c, []).append(w)
                continue
            m.do_acquire(w)
        elif ph == EXEC:
            m.do_exec(w)
        elif ph == SIGNAL:
            sig = m.do_signal(w)
            if m.phase[w] == DONE:
                remove(w)
            if sig is not None and sig in waiters:
                woken = waiters.pop(sig)
                for x in woken:
                    if x in absent:
                        continue
                    c2 = m.blocking_counter(x)
                    if c2 is None:
                        add(x)
                    else:
                        waiters.setdefault(c2, []).append(x)
    if not m.all_done():
        raise DeadlockError(f"deadlock in token {m.token} (strategy={strategy}, seed={seed}):\n"
                            + m.describe_stuck())
    return steps


def run_session(programs: Sequence[Program], sequence: Sequence[int], seed: int = 0,
                strategy: str = "random", check_races: bool = True, check_values: bool = True,
                max_steps: Optional[int] = None, parities: Optional[Sequence[int]] = None) -> InterleaveResult:
    """Run a host session that switches programs between launches (DESIGN §14): e.g. the
    prefill program (no LM head) for prompt tokens, then the decode program.

    Each program has its own counter table and epoch (counters reset at session start);
    the residual parity alternates with every launch, whichever program it runs, exactly as
    the host runtime sets ``MkParams.parity``. Race and value checkers are shared, so a
    residual slice that one program forgets to zero for the other is caught.
    ``parities`` overrides the per-launch parity (fault injection in tests).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    rng = random.Random(seed)
    sizes = None
    for pr in programs:  # buffer sizes from the program with an LM head, if any
        if pr.n_lm_blocks() or sizes is None:
            sizes = buffer_sizes(pr.dims, pr.n_lm_blocks(), pr.attn_splits())
    races = RaceChecker() if check_races else None
    values = ValueChecker(sizes) if check_values else None
    machines = []
    for pr in programs:
        mm = Machine(pr, check_races=False, check_values=False)
        mm.races, mm.values = races, values
        machines.append(mm)
    steps = executed = 0
    for launch, k in enumerate(sequence):
        mm = machines[k]
        mm.parity_override = (launch & 1) if parities is None else parities[launch]
        mm.token = launch  # shared token numbering for the value checker
        mm.begin_token()
        steps = _run_token(mm, rng, strategy, seed, steps, max_steps)
    executed = sum(mm.executed for mm in machines)
    return InterleaveResult(len(sequence), steps, executed)


# ----------------------------------------------------------------------------------------
# Timed discrete-event simulation
# ----------------------------------------------------------------------------------------


@dataclass
class InstrRecord:
    worker: int
    instr_id: int
    op: str
    layer: int
    t_fetch: float  # worker became free / started fetching (ns, from token start)
    t_ready: float  # dependencies satisfied
    t_done: float


@dataclass
class TimedResult:
    num_workers: int
    makespan_ns: float
    records: List[InstrRecord]
    token_makespans: List[float] = field(default_factory=list)
    stream_bytes: float = 0.0
    bw_bytes_per_ns: float = 0.0  # total achieved-bandwidth assumption

    def per_worker(self) -> List[dict]:
        out = [dict(worker=w, busy=0.0, wait=0.0, n=0, last_done=0.0) for w in range(self.num_workers)]
        for r in self.records:
            o = out[r.worker]
            o["busy"] += r.t_done - r.t_ready
            o["wait"] += r.t_ready - r.t_fetch
            o["n"] += 1
            o["last_done"] = max(o["last_done"], r.t_done)
        for o in out:
            o["tail"] = self.makespan_ns - o["last_done"] if o["n"] else self.makespan_ns
            o["util"] = o["busy"] / self.makespan_ns if self.makespan_ns else 0.0
        return out


def run_timed(prog: Program, cost: CostModel, tokens: int = 1, seed: int = 0, jitter: float = 0.1,
              poll_ns: float = 100.0, check_races: bool = True, check_values: bool = True,
              duration_fn: Optional[Callable[[Instruction, float], float]] = None) -> TimedResult:
    """Discrete-event run. Times are per token, starting at 0 when the kernel starts.

    ``duration_fn(ins, idle_ns)`` overrides the cost model (for tests). Otherwise the
    duration is ``cost.exec_ns_after_wait`` times a uniform jitter factor in
    [1-jitter, 1+jitter].
    """
    if cost.num_workers != prog.num_workers:
        raise ValueError("cost model and program disagree on num_workers")
    rng = random.Random(seed)
    m = Machine(prog, check_races, check_values)
    dims = prog.dims

    def duration(ins: Instruction, idle: float) -> float:
        if duration_fn is not None:
            return duration_fn(ins, idle)
        base = cost.exec_ns_after_wait(ins, dims, None, idle)
        return base * rng.uniform(1.0 - jitter, 1.0 + jitter)

    records: List[InstrRecord] = []
    makespans = []
    total_bytes = 0.0
    for _ in range(tokens):
        m.begin_token()
        seq = 0
        ev: List[Tuple[float, int, str, tuple]] = []

        def push(t, kind, data):
            nonlocal seq
            seq += 1
            heapq.heappush(ev, (t, seq, kind, data))

        free_at = [0.0] * m.W
        waiting: Dict[int, List[int]] = {}
        tok_records: List[InstrRecord] = []
        for w in range(m.W):
            if m.phase[w] != DONE:
                push(0.0, "fetch", (w,))
        while ev:
            t, _, kind, data = heapq.heappop(ev)
            if kind == "fetch":
                (w,) = data
                m.do_fetch(w)
                free_at[w] = t
                c = m.blocking_counter(w)
                if c is None:
                    push(t, "ready", (w,))
                else:
                    waiting.setdefault(c, []).append(w)
            elif kind == "ready":
                (w,) = data
                m.do_acquire(w)
                ins = m.current(w)
                m.do_exec(w)  # checks happen at the start of execution
                dur = duration(ins, t - free_at[w])
                total_bytes += cost.stream_bytes(ins, dims)
                tok_records.append(InstrRecord(w, ins.instr_id, ins.op.name, ins.layer, free_at[w], t, t + dur))
                snap = list(m.vc[w])
                push(t + dur, "done", (w, snap))
            elif kind == "done":
                w, snap = data
                ins = m.current(w)
                sig = ins.signal
                # The counter update becomes visible to consumers after the signal latency.
                m.pc[w] += 1
                m.phase[w] = FETCH if m.pc[w] < len(prog.queues[w]) else DONE
                if sig is not None:
                    push(t + cost.signal_latency_ns, "visible", (sig, snap))
                if m.phase[w] != DONE:
                    push(t, "fetch", (w,))
            elif kind == "visible":
                c, snap = data
                m.release(c, snap)
                for x in waiting.pop(c, []):
                    c2 = m.blocking_counter(x)
                    if c2 is None:
                        push(t + rng.uniform(0.0, poll_ns), "ready", (x,))
                    else:
                        waiting.setdefault(c2, []).append(x)
        if not m.all_done():
            raise DeadlockError(f"deadlock in timed run, token {m.token}:\n" + m.describe_stuck())
        span = max((r.t_done for r in tok_records), default=0.0)
        makespans.append(span)
        records = tok_records  # report the last token
    return TimedResult(m.W, makespans[-1] if makespans else 0.0, records, makespans,
                       total_bytes / max(1, tokens), cost.worker_bw * cost.num_workers)
