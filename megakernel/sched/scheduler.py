"""Static list scheduler: token graph -> per-worker instruction queues (DESIGN §11).

Standard library only. The output is what the GPU runs (after :meth:`Schedule.encode`)
*and* what the simulator executes. The simulator decodes the encoded words, so it tests the
real bytes.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..isa import Instruction, Op, decode_queues, encode_queues
from ..specs import ModelSpec
from .config import ModelDims, ResolvedConfig, ScheduleConfig
from .cost import CostModel
from .graph import CounterInfo, TokenGraph, build_token_graph


@dataclass
class Schedule:
    dims: ModelDims
    cfg: ResolvedConfig
    queues: List[List[Instruction]]
    counters: List[CounterInfo]
    est_finish_ns: Dict[int, float] = field(default_factory=dict)  # instr_id -> estimate
    est_makespan_ns: float = 0.0

    @property
    def num_workers(self) -> int:
        return len(self.queues)

    @property
    def n_instructions(self) -> int:
        return sum(len(q) for q in self.queues)

    def encode(self) -> Tuple[List[int], List[int]]:
        return encode_queues(self.queues)

    def decoded(self) -> List[List[Instruction]]:
        """Round-trip through the binary encoding (what the GPU would see)."""
        offsets, words = self.encode()
        return decode_queues(offsets, words)


class ScheduleError(Exception):
    pass


def list_schedule(graph: TokenGraph, cost: CostModel, seed: Optional[int] = None) -> Schedule:
    """Assign instructions in rank order, each to the worker that becomes free first.

    With prefetch-during-wait (CostModel.exec_ns_after_wait) the finish time on a worker is
    non-decreasing in that worker's free time, so the earliest-free worker is always the
    best choice. Ties go to the lowest worker id, or to a seeded random choice when ``seed``
    is given (useful to generate many different valid schedules for testing).
    """
    import random

    W = graph.cfg.num_workers
    rng = random.Random(seed) if seed is not None else None
    dims, cfg = graph.dims, graph.cfg
    queues: List[List[Instruction]] = [[] for _ in range(W)]
    heap = [(0.0, (rng.random() if rng else 0.0), w) for w in range(W)]
    heapq.heapify(heap)
    ctr_ready: Dict[int, float] = {}
    finish: Dict[int, float] = {}
    for node in graph.nodes:
        ready = 0.0
        for c, _ in node.waits:
            if c not in ctr_ready:
                raise ScheduleError(f"instr {node.instr_id} waits on counter {c} before any signaller")
            ready = max(ready, ctr_ready[c] + cost.signal_latency_ns)
        free, _, w = heapq.heappop(heap)
        start = max(free, ready)
        dur = cost.exec_ns_after_wait(node, dims, cfg, start - free)
        fin = start + dur
        ins = Instruction(node.op, node.layer, node.flags, node.waits, node.signal, node.instr_id,
                          int(round(cost.cost_ns(node, dims, cfg))), dict(node.args))
        queues[w].append(ins)
        finish[node.instr_id] = fin
        if node.signal is not None:
            ctr_ready[node.signal] = max(ctr_ready.get(node.signal, 0.0), fin)
        heapq.heappush(heap, (fin, (rng.random() if rng else 0.0), w))
    return Schedule(dims, cfg, queues, [CounterInfo(c.name, c.count) for c in graph.counters],
                    finish, max(finish.values()) if finish else 0.0)


def nondelay_schedule(graph: TokenGraph, cost: CostModel, seed: Optional[int] = None) -> Schedule:
    """Event-driven list scheduling that avoids assigning work a worker would wait for.

    Repeatedly take the earliest-free worker (free time ``f``). Among *eligible*
    instructions (all signallers of their counters already assigned, so their estimated ready
    time is known), pick the lowest-rank one that is ready by ``f``. If none is ready, pick
    the one that becomes ready first.

    Instructions are re-numbered in assignment order. Assignment order is a topological
    order (an instruction becomes eligible only after all its producers are assigned), and
    every queue is sorted by it, so the deadlock-freedom argument of DESIGN §11 still holds.
    ``validate_static`` checks it.
    """
    import random

    W = graph.cfg.num_workers
    dims, cfg = graph.dims, graph.cfg
    rng = random.Random(seed) if seed is not None else None
    nodes = graph.nodes
    signallers: Dict[int, List[int]] = {}
    for n in nodes:
        if n.signal is not None:
            signallers.setdefault(n.signal, []).append(n.instr_id)
    # remaining unassigned producers per node; consumers per counter
    pending: List[int] = []
    consumers: Dict[int, List[int]] = {}
    for n in nodes:
        k = 0
        for c, _ in n.waits:
            k += len(signallers.get(c, []))
            consumers.setdefault(c, []).append(n.instr_id)
        pending.append(k)
    ctr_assigned: Dict[int, int] = {}
    ctr_ready: Dict[int, float] = {}
    finish: Dict[int, float] = {}

    future: List[Tuple[float, int]] = []  # (ready_est, rank) not ready by current f
    now: List[int] = []  # ranks ready by current f

    def ready_est(n: Instruction) -> float:
        r = 0.0
        for c, _ in n.waits:
            r = max(r, ctr_ready.get(c, 0.0) + cost.signal_latency_ns)
        return r

    for n in nodes:
        if pending[n.instr_id] == 0:
            heapq.heappush(future, (ready_est(n), n.instr_id))
    workers = [(0.0, (rng.random() if rng else 0.0), w) for w in range(W)]
    heapq.heapify(workers)
    queues: List[List[Instruction]] = [[] for _ in range(W)]
    order: List[int] = []
    while future or now:
        f, tie, w = heapq.heappop(workers)
        while future and future[0][0] <= f:
            heapq.heappush(now, heapq.heappop(future)[1])
        if now:
            rid = heapq.heappop(now)
        else:
            _, rid = heapq.heappop(future)
        node = nodes[rid]
        start = max(f, ready_est(node))
        fin = start + cost.exec_ns_after_wait(node, dims, cfg, start - f)
        finish[rid] = fin
        order.append(rid)
        queues[w].append(node)
        heapq.heappush(workers, (fin, (rng.random() if rng else 0.0), w))
        if node.signal is not None:
            c = node.signal
            ctr_ready[c] = max(ctr_ready.get(c, 0.0), fin)
            ctr_assigned[c] = ctr_assigned.get(c, 0) + 1
            for cid in consumers.get(c, []):
                pending[cid] -= 1
                if pending[cid] == 0:
                    heapq.heappush(future, (ready_est(nodes[cid]), cid))
    if len(order) != len(nodes):
        raise ScheduleError("graph has a cycle or an unsatisfiable wait")
    new_id = {old: i for i, old in enumerate(order)}
    out_q = []
    for q in queues:
        out_q.append([Instruction(n.op, n.layer, n.flags, n.waits, n.signal, new_id[n.instr_id],
                                  int(round(cost.cost_ns(n, dims, cfg))), dict(n.args)) for n in q])
    est = {new_id[k]: v for k, v in finish.items()}
    return Schedule(dims, cfg, out_q, [CounterInfo(c.name, c.count) for c in graph.counters],
                    est, max(est.values()) if est else 0.0)


POLICIES = {"nondelay": nondelay_schedule, "rank": list_schedule}


def build_schedule(model: ModelSpec | ModelDims, sched_cfg: ScheduleConfig,
                   cost: Optional[CostModel] = None, seed: Optional[int] = None,
                   policy: str = "nondelay", with_head: bool = True) -> Schedule:
    dims = model if isinstance(model, ModelDims) else ModelDims.from_spec(model)
    cfg = sched_cfg.resolve(dims)
    cost = cost or CostModel.default(cfg.num_workers)
    if cost.num_workers != cfg.num_workers:
        raise ValueError("CostModel.num_workers must match the schedule's num_workers")
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {sorted(POLICIES)}")
    return POLICIES[policy](build_token_graph(dims, cfg, with_head), cost, seed)


# ----------------------------------------------------------------------------------------
# Static validation (cheap, no simulation needed)
# ----------------------------------------------------------------------------------------


def validate_static(queues: Sequence[Sequence[Instruction]], counters: Sequence[CounterInfo]) -> List[str]:
    """Return a list of problems (empty = OK):

    * every queue strictly increasing in instr_id (= global topological rank);
    * every waited counter's signallers all have a lower id than the waiter;
    * every wait count equals the number of signallers of that counter;
    * instruction ids unique.
    """
    problems: List[str] = []
    signallers: Dict[int, List[int]] = {}
    seen = set()
    for w, q in enumerate(queues):
        last = -1
        for ins in q:
            if ins.instr_id in seen:
                problems.append(f"duplicate instr_id {ins.instr_id}")
            seen.add(ins.instr_id)
            if ins.instr_id <= last:
                problems.append(f"worker {w}: queue not sorted by rank at instr {ins.instr_id}")
            last = ins.instr_id
            if ins.signal is not None:
                if ins.signal >= len(counters):
                    problems.append(f"instr {ins.instr_id}: signal counter {ins.signal} out of range")
                signallers.setdefault(ins.signal, []).append(ins.instr_id)
    for q in queues:
        for ins in q:
            for c, cnt in ins.waits:
                if c >= len(counters):
                    problems.append(f"instr {ins.instr_id}: wait counter {c} out of range")
                    continue
                sig = signallers.get(c, [])
                if cnt != len(sig):
                    problems.append(f"instr {ins.instr_id}: waits for {cnt} on {counters[c].name} "
                                    f"but it has {len(sig)} signallers")
                if sig and max(sig) >= ins.instr_id:
                    problems.append(f"instr {ins.instr_id}: depends on later-ranked instr {max(sig)}")
    return problems
