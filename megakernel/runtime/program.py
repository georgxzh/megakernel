"""Instruction programs the runtime uploads (standard library only).

A session uses two programs built from one resolved schedule configuration:

* **decode**: the full token graph (all layers, LM head, SAMPLE);
* **prefill**: the same layers without LM_HEAD / SAMPLE, for prompt tokens whose successor is
  already known (DESIGN §14, deviation D10).

Each program has its own counter table and its own epoch. The residual parity is passed
separately (``MkParams.parity``) and alternates with every launch of the session, whichever
program runs; the simulator's ``run_session`` checks this protocol.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional

from ..isa import Flag, Instruction, Op, encode_queues, words_to_bytes
from ..sched import CostModel, ModelDims, Schedule, ScheduleConfig, build_schedule, validate_static
from .structs import MK_COUNTER_STRIDE


class ProgramError(ValueError):
    pass


@dataclass
class ProgramImage:
    name: str
    schedule: Schedule
    queue_offset: List[int]  # [num_workers + 1], in instructions
    words: List[int]
    n_counters: int
    timing: bool

    @property
    def num_workers(self) -> int:
        return len(self.queue_offset) - 1

    @property
    def n_instructions(self) -> int:
        return self.queue_offset[-1]  # including one END per queue

    @property
    def max_queue_len(self) -> int:
        return max(b - a for a, b in zip(self.queue_offset, self.queue_offset[1:]))

    def instructions_bytes(self) -> bytes:
        return words_to_bytes(self.words)

    def queue_offset_bytes(self) -> bytes:
        return struct.pack(f"<{len(self.queue_offset)}I", *self.queue_offset)

    @property
    def counters_bytes(self) -> int:
        return self.n_counters * MK_COUNTER_STRIDE * 4

    def find(self, instr_id: int) -> Optional[Instruction]:
        for q in self.schedule.queues:
            for ins in q:
                if ins.instr_id == instr_id:
                    return ins
        return None

    def describe(self, instr_id: int) -> str:
        ins = self.find(instr_id)
        if ins is None:
            return f"instr {instr_id} (not in {self.name} program)"
        return f"instr {instr_id} {ins.op.name} layer {ins.layer} args {ins.args}"


def _image(name: str, sched: Schedule, timing: bool) -> ProgramImage:
    problems = validate_static(sched.queues, sched.counters)
    if problems:
        raise ProgramError(f"{name} schedule failed static validation:\n  " + "\n  ".join(problems[:10]))
    queues = sched.queues
    if timing:
        queues = [[Instruction(i.op, i.layer, i.flags | Flag.RECORD_TIMING, i.waits, i.signal, i.instr_id,
                               i.cost_ns, dict(i.args)) for i in q] for q in queues]
    offsets, words = encode_queues(queues)
    return ProgramImage(name, sched, offsets, words, len(sched.counters), timing)


def build_programs(dims: ModelDims, sched_cfg: ScheduleConfig, cost: Optional[CostModel] = None,
                   policy: str = "nondelay", timing: bool = False, prefill: bool = True):
    """Returns ``(decode, prefill_or_None, resolved_config)``."""
    cost = cost or CostModel.default(sched_cfg.num_workers)
    dec = build_schedule(dims, sched_cfg, cost, policy=policy)
    pre = build_schedule(dims, sched_cfg, cost, policy=policy, with_head=False) if prefill else None
    if pre is not None and pre.cfg != dec.cfg:
        raise ProgramError("decode and prefill programs resolved different configurations")
    if any(i.op in (Op.LM_HEAD, Op.SAMPLE) for q in (pre.queues if pre else []) for i in q):
        raise ProgramError("prefill program must not contain LM_HEAD / SAMPLE")
    n_sample = sum(1 for q in dec.queues for i in q if i.op == Op.SAMPLE)
    if n_sample != 1:
        raise ProgramError(f"decode program has {n_sample} SAMPLE instructions, expected 1")
    return _image("decode", dec, timing), (_image("prefill", pre, timing) if pre else None), dec.cfg
