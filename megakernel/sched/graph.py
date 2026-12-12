"""Build the per-token instruction DAG (DESIGN §9). Standard library only.

The graph is emitted in a *global topological order*: every instruction only waits on
counters signalled by instructions emitted before it. ``instr_id`` equals that rank. The
scheduler keeps every worker queue sorted by it, which makes the program deadlock-free
(DESIGN §11).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..isa import Flag, Instruction, Op, QkvKind
from .config import ModelDims, ResolvedConfig


@dataclass
class CounterInfo:
    name: str
    count: int = 0  # increments per token


@dataclass
class TokenGraph:
    dims: ModelDims
    cfg: ResolvedConfig
    nodes: List[Instruction] = field(default_factory=list)  # in rank order; instr_id == index
    counters: List[CounterInfo] = field(default_factory=list)

    def by_op(self, op: Op) -> List[Instruction]:
        return [n for n in self.nodes if n.op == op]


class _Builder:
    def __init__(self, dims: ModelDims, cfg: ResolvedConfig):
        self.g = TokenGraph(dims, cfg)

    def counter(self, name: str) -> int:
        self.g.counters.append(CounterInfo(name))
        return len(self.g.counters) - 1

    def emit(self, ins: Instruction) -> Instruction:
        ins.instr_id = len(self.g.nodes)
        if ins.signal is not None:
            self.g.counters[ins.signal].count += 1
        self.g.nodes.append(ins)
        return ins

    def wait_on(self, ctr: int) -> Tuple[int, int]:
        """A wait for *all* increments a counter receives per token. The count is taken
        lazily in :func:`build_token_graph` once all signallers exist."""
        return (ctr, -1)


def _ranges(n: int, step: int) -> List[Tuple[int, int]]:
    return [(s, min(step, n - s)) for s in range(0, n, step)]


def qkv_blocks(dims: ModelDims, cfg: ResolvedConfig) -> List[Tuple[int, int, QkvKind, int, int]]:
    """QKV row blocks as (kv_group, fused_head, kind, row_start, row_count), ordered group by
    group (q heads of group 0, k head 0, v head 0, then group 1, ...) so attention for group 0
    can start first. Rows are in the fused, pair-interleaved weight layout (DESIGN §5)."""
    d, H, G = dims.head_dim, dims.n_heads, dims.n_kv_heads
    gs = dims.group_size
    out = []
    for g in range(G):
        heads = [(h, QkvKind.Q) for h in range(g * gs, (g + 1) * gs)] + [(H + g, QkvKind.K), (H + G + g, QkvKind.V)]
        for fh, kind in heads:
            rb = d if (dims.qk_norm and kind != QkvKind.V) else cfg.qkv_rows
            for off, cnt in _ranges(d, rb):
                out.append((g, fh, kind, fh * d + off, cnt))
    return out


def build_token_graph(dims: ModelDims, cfg: ResolvedConfig, with_head: bool = True) -> TokenGraph:
    """``with_head=False`` builds the prefill program: all layers, no LM_HEAD / SAMPLE
    (the next token is known, DESIGN §14). It has its own counter table (fewer counters)."""
    b = _Builder(dims, cfg)
    L, D, F, G = dims.n_layers, dims.hidden, dims.intermediate, dims.n_kv_heads
    d, gs = dims.head_dim, dims.group_size
    S = cfg.attn_splits
    prev_done: Optional[int] = None

    qblocks = qkv_blocks(dims, cfg)
    # O-projection input chunks: groups of KV heads (one per head unless deterministic).
    groups_per_ochunk = math.ceil(G / cfg.o_chunks)
    o_chunk_of_group = [g // groups_per_ochunk for g in range(G)]
    o_chunk_ranges = []  # (k_start, k_count) in q_dim elements
    for c in range(cfg.o_chunks):
        g0, g1 = c * groups_per_ochunk, min(G, (c + 1) * groups_per_ochunk)
        o_chunk_ranges.append((g0 * gs * d, (g1 - g0) * gs * d))
    o_row_blocks = _ranges(D, cfg.o_rows)
    gu_blocks = _ranges(F, cfg.gu_rows)
    down_k = _ranges(F, cfg.down_k_chunk)
    down_row_blocks = _ranges(D, cfg.down_rows)
    zero_total = 0 if cfg.deterministic else 2 * D  # resid[1-p][l]: mid (D) + out (D)
    zero_step = math.ceil(zero_total / len(qblocks)) if zero_total else 0

    for l in range(L):
        c_qkv = [b.counter(f"QKV[{l}][{g}]") for g in range(G)]
        c_apart = [b.counter(f"APART[{l}][{g}]") for g in range(G)]
        c_adone = [b.counter(f"ADONE[{l}][{c}]") for c in range(cfg.o_chunks)]
        c_odone = b.counter(f"ODONE[{l}]")
        c_gu = [b.counter(f"GU[{l}][{c}]") for c in range(len(down_k))]
        c_ldone = b.counter(f"LDONE[{l}]")

        base_flags = Flag.EMBED_INPUT if l == 0 else Flag.NONE
        layer_wait = (b.wait_on(prev_done),) if prev_done is not None else ()

        def emit_qkv_group(g: int, zero_cursor: List[int]):
            for (bg, fh, kind, rs, rc) in qblocks:
                if bg != g:
                    continue
                flags = base_flags
                args = dict(row_start=rs, row_count=rc, head=fh, kind=int(kind))
                if zero_total and zero_cursor[0] < zero_total:
                    zs = zero_cursor[0]
                    zc = min(zero_step, zero_total - zs)
                    zero_cursor[0] += zc
                    flags |= Flag.ZERO_DUTY
                    args.update(zero_start=zs, zero_count=zc)
                b.emit(Instruction(Op.QKV_ROPE, l, flags, layer_wait, c_qkv[g], args=args))

        def emit_attn_group(g: int):
            for s in range(S):
                b.emit(Instruction(Op.ATTN_PARTIAL, l, Flag.NONE, (b.wait_on(c_qkv[g]),), c_apart[g],
                                   args=dict(kv_head=g, split=s, n_splits=S)))
            b.emit(Instruction(Op.ATTN_REDUCE, l, Flag.NONE, (b.wait_on(c_apart[g]),),
                               c_adone[o_chunk_of_group[g]], args=dict(kv_head=g, n_splits=S)))

        def emit_o_chunk(c: int):
            ks, kc = o_chunk_ranges[c]
            for rs, rc in o_row_blocks:
                flags = (Flag.FIRST_K_CHUNK | base_flags) if c == 0 else Flag.NONE
                b.emit(Instruction(Op.O_PROJ_RESID, l, flags, (b.wait_on(c_adone[c]),), c_odone,
                                   args=dict(row_start=rs, row_count=rc, k_start=ks, k_count=kc)))

        def emit_gu_chunk(c: int):
            ks, kc = down_k[c]
            for rs, rc in gu_blocks:
                if ks <= rs < ks + kc:
                    b.emit(Instruction(Op.GATE_UP_SILU, l, Flag.NONE, (b.wait_on(c_odone),), c_gu[c],
                                       args=dict(row_start=rs, row_count=rc)))

        def emit_down_chunk(c: int):
            ks, kc = down_k[c]
            for rs, rc in down_row_blocks:
                flags = Flag.FIRST_K_CHUNK if c == 0 else Flag.NONE
                b.emit(Instruction(Op.DOWN_RESID, l, flags, (b.wait_on(c_gu[c]),), c_ldone,
                                   args=dict(row_start=rs, row_count=rc, k_start=ks, k_count=kc)))

        zc = [0]
        if cfg.interleave:
            # QKV(g) -> ATTN(g) per group, then each O chunk as soon as its groups are done.
            done_groups = set()
            for g in range(G):
                emit_qkv_group(g, zc)
                emit_attn_group(g)
                done_groups.add(g)
                c = o_chunk_of_group[g]
                if all(gg in done_groups for gg in range(G) if o_chunk_of_group[gg] == c):
                    emit_o_chunk(c)
            for c in range(len(down_k)):
                emit_gu_chunk(c)
                emit_down_chunk(c)
        else:
            for g in range(G):
                emit_qkv_group(g, zc)
            for g in range(G):
                emit_attn_group(g)
            for c in range(cfg.o_chunks):
                emit_o_chunk(c)
            for c in range(len(down_k)):
                emit_gu_chunk(c)
            for c in range(len(down_k)):
                emit_down_chunk(c)
        prev_done = c_ldone

    if with_head:
        c_lm = b.counter("LM")
        for i, (rs, rc) in enumerate(_ranges(dims.vocab, cfg.lm_rows)):
            b.emit(Instruction(Op.LM_HEAD, L - 1, Flag.FINAL_LAYER, (b.wait_on(prev_done),), c_lm,
                               args=dict(row_start=rs, row_count=rc, block=i)))
        n_lm = b.g.counters[c_lm].count
        b.emit(Instruction(Op.SAMPLE, L - 1, Flag.NONE, (b.wait_on(c_lm),), None,
                           args=dict(n_blocks=n_lm, block_rows=cfg.lm_rows)))
    else:
        # The last layer's LDONE counter has no waiter in this program; it is still counted
        # (harmless: counters are reset per session).
        pass

    # Resolve lazy wait counts: every wait is for all increments the counter gets per token.
    for n in b.g.nodes:
        n.waits = tuple((c, b.g.counters[c].count) for c, _ in n.waits)
    for i, c in enumerate(b.g.counters):
        if c.count == 0:
            raise AssertionError(f"counter {c.name} has no signallers")
    return b.g
