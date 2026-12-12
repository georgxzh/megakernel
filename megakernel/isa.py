"""Instruction set of the megakernel interpreter. This is the single source of truth.

Every instruction is 32 x uint32 words (128 bytes), laid out as described in
docs/DESIGN.md §6. ``tools/gen_isa_header.py`` (Phase 4) generates ``hip/include/mk_isa.h``
from the tables in this module, and a unit test keeps the two in sync.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import Dict, List, Optional, Sequence, Tuple

INSTR_WORDS = 32
INSTR_BYTES = INSTR_WORDS * 4
NO_COUNTER = 0xFFFFFFFF
MAX_WAITS = 2
ARG_WORD0 = 8  # first op-specific word
ARG_WORDS = INSTR_WORDS - ARG_WORD0  # 24 op-specific words (8..31); 16..31 reserved today
U32 = 0xFFFFFFFF


class Op(IntEnum):
    NOP = 0
    QKV_ROPE = 1
    ATTN_PARTIAL = 2
    ATTN_REDUCE = 3
    O_PROJ_RESID = 4
    GATE_UP_SILU = 5
    DOWN_RESID = 6
    LM_HEAD = 7
    SAMPLE = 8
    END = 255


class Flag(IntFlag):
    NONE = 0
    FIRST_K_CHUNK = 1 << 0  # split-K partial that also adds the residual base
    EMBED_INPUT = 1 << 1  # layer-0 input is embedding[token]
    ZERO_DUTY = 1 << 2  # also zero a slice of the other parity's residual accumulators
    FINAL_LAYER = 1 << 3  # reads the last layer's output (LM head)
    RECORD_TIMING = 1 << 7  # write timestamps


class QkvKind(IntEnum):
    Q = 0
    K = 1
    V = 2


# Op-specific argument names, in word order starting at word 8. "_" = unused (must be 0).
ARG_LAYOUT: Dict[Op, Tuple[str, ...]] = {
    Op.NOP: (),
    Op.QKV_ROPE: ("row_start", "row_count", "head", "kind", "_", "_", "zero_start", "zero_count"),
    Op.ATTN_PARTIAL: ("kv_head", "split", "n_splits"),
    Op.ATTN_REDUCE: ("kv_head", "n_splits"),
    Op.O_PROJ_RESID: ("row_start", "row_count", "k_start", "k_count"),
    Op.GATE_UP_SILU: ("row_start", "row_count"),
    Op.DOWN_RESID: ("row_start", "row_count", "k_start", "k_count"),
    Op.LM_HEAD: ("row_start", "row_count", "block"),
    Op.SAMPLE: ("n_blocks", "block_rows"),  # block_rows: LM_HEAD rows per block (saturated rescan)
    Op.END: (),
}

# Header word indices (documented in DESIGN.md §6)
W_OPWORD, W_WAIT0_CTR, W_WAIT0_COUNT, W_WAIT1_CTR, W_WAIT1_COUNT, W_SIGNAL, W_ID, W_COST = range(8)


class IsaError(ValueError):
    pass


def _u32(name: str, v: int) -> int:
    if not isinstance(v, int) or v < 0 or v > U32:
        raise IsaError(f"{name}={v!r} does not fit in uint32")
    return v


@dataclass
class Instruction:
    op: Op
    layer: int = 0
    flags: Flag = Flag.NONE
    waits: Tuple[Tuple[int, int], ...] = ()  # (counter index, per-token count)
    signal: Optional[int] = None
    instr_id: int = 0
    cost_ns: int = 0
    args: Dict[str, int] = field(default_factory=dict)

    def arg(self, name: str) -> int:
        return self.args.get(name, 0)

    # ---- encoding ----
    def encode(self) -> List[int]:
        op = Op(self.op)
        if not 0 <= self.layer <= 0xFFFF:
            raise IsaError(f"layer {self.layer} does not fit in 16 bits")
        if int(self.flags) & ~0xFF:
            raise IsaError(f"flags {self.flags!r} do not fit in 8 bits")
        if len(self.waits) > MAX_WAITS:
            raise IsaError(f"at most {MAX_WAITS} waits, got {len(self.waits)}")
        layout = ARG_LAYOUT[op]
        unknown = set(self.args) - {n for n in layout if n != "_"}
        if unknown:
            raise IsaError(f"{op.name}: unknown args {sorted(unknown)}")
        w = [0] * INSTR_WORDS
        w[W_OPWORD] = int(op) | (int(self.flags) << 8) | (self.layer << 16)
        w[W_WAIT0_CTR] = w[W_WAIT1_CTR] = NO_COUNTER
        for i, (ctr, cnt) in enumerate(self.waits):
            if ctr == NO_COUNTER:
                raise IsaError("wait on NO_COUNTER")
            if cnt <= 0:
                raise IsaError(f"wait count must be positive, got {cnt}")
            w[W_WAIT0_CTR + 2 * i] = _u32("wait counter", ctr)
            w[W_WAIT0_COUNT + 2 * i] = _u32("wait count", cnt)
        w[W_SIGNAL] = NO_COUNTER if self.signal is None else _u32("signal", self.signal)
        if self.signal == NO_COUNTER:
            raise IsaError("signal must be None, not NO_COUNTER")
        w[W_ID] = _u32("instr_id", self.instr_id)
        w[W_COST] = _u32("cost_ns", min(int(self.cost_ns), U32))
        for i, name in enumerate(layout):
            if name != "_":
                w[ARG_WORD0 + i] = _u32(f"{op.name}.{name}", self.args.get(name, 0))
        return w

    @staticmethod
    def decode(words: Sequence[int]) -> "Instruction":
        if len(words) != INSTR_WORDS:
            raise IsaError(f"instruction must be {INSTR_WORDS} words, got {len(words)}")
        opword = words[W_OPWORD]
        try:
            op = Op(opword & 0xFF)
        except ValueError:
            raise IsaError(f"unknown opcode {opword & 0xFF}") from None
        flags = Flag((opword >> 8) & 0xFF)
        layer = (opword >> 16) & 0xFFFF
        waits = []
        for i in range(MAX_WAITS):
            ctr = words[W_WAIT0_CTR + 2 * i]
            if ctr != NO_COUNTER:
                waits.append((ctr, words[W_WAIT0_COUNT + 2 * i]))
        sig = words[W_SIGNAL]
        layout = ARG_LAYOUT[op]
        args = {name: words[ARG_WORD0 + i] for i, name in enumerate(layout) if name != "_"}
        for i in range(len(layout), ARG_WORDS):
            if words[ARG_WORD0 + i] != 0:
                raise IsaError(f"{op.name}: reserved word {ARG_WORD0 + i} is non-zero")
        return Instruction(op, layer, flags, tuple(waits), None if sig == NO_COUNTER else sig,
                           words[W_ID], words[W_COST], args)


END_INSTRUCTION = Instruction(Op.END)


def encode_queues(queues: Sequence[Sequence[Instruction]]) -> Tuple[List[int], List[int]]:
    """Flatten per-worker queues. Returns (queue_offset[num_workers + 1], words).

    Each queue gets a trailing END. ``queue_offset`` counts *instructions*, not words.
    """
    offsets = [0]
    words: List[int] = []
    for q in queues:
        for ins in q:
            if ins.op == Op.END:
                raise IsaError("queues must not contain END; it is appended by the encoder")
            words.extend(ins.encode())
        words.extend(END_INSTRUCTION.encode())
        offsets.append(len(words) // INSTR_WORDS)
    return offsets, words


def decode_queues(offsets: Sequence[int], words: Sequence[int]) -> List[List[Instruction]]:
    """Inverse of :func:`encode_queues`. The trailing END is checked and dropped."""
    if len(words) % INSTR_WORDS:
        raise IsaError("word stream length is not a multiple of the instruction size")
    if offsets[-1] * INSTR_WORDS != len(words):
        raise IsaError("last queue offset does not match the word stream length")
    queues = []
    for a, b in zip(offsets, offsets[1:]):
        if b <= a:
            raise IsaError("every queue must hold at least its END instruction")
        q = [Instruction.decode(words[i * INSTR_WORDS:(i + 1) * INSTR_WORDS]) for i in range(a, b)]
        if q[-1].op != Op.END:
            raise IsaError("queue does not end with END")
        if any(ins.op == Op.END for ins in q[:-1]):
            raise IsaError("END in the middle of a queue")
        queues.append(q[:-1])
    return queues


def words_to_bytes(words: Sequence[int]) -> bytes:
    import struct
    return struct.pack(f"<{len(words)}I", *words)


def layout_hash() -> int:
    """32-bit hash of everything that defines the binary interface of instructions. Emitted as
    ``MK_ISA_HASH`` by tools/gen_isa_header.py; the runtime compares it with the loaded library."""
    import hashlib
    parts = [f"words={INSTR_WORDS}", f"argw0={ARG_WORD0}", f"noctr={NO_COUNTER}"]
    parts += [f"op:{o.name}={int(o)}" for o in Op]
    parts += [f"flag:{f.name}={int(f)}" for f in Flag if f.name and f != Flag.NONE]
    parts += [f"args:{o.name}=" + ",".join(ARG_LAYOUT[o]) for o in Op]
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)
