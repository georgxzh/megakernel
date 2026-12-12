"""Memory-access semantics of each opcode, derived from the *decoded instruction words*.

This module deliberately does not use the graph builder. It recomputes from first
principles (DESIGN §5, §7) which buffer elements an instruction reads and writes, so the
simulator can catch builder and scheduler bugs instead of repeating them.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

from ..isa import Flag, Instruction, Op, QkvKind
from ..sched.config import ModelDims

Range = Tuple[int, int]  # [start, end)


class Mode(Enum):
    READ = "read"  # plain produced buffer; must be written exactly once with the same tag
    READ_ACC = "read_acc"  # residual accumulator; must be complete for this token
    READ_CONST = "read_const"  # weights / embedding: never written in-kernel
    WRITE = "write"  # plain produce, tagged (token, layer)
    ACC_ADD = "acc_add"  # split-K atomic add into an accumulator
    STORE_ACC = "store_acc"  # sole writer covering the full K range: plain store
    ZERO = "zero"  # ZERO_DUTY: reset accumulator for the next token


READ_MODES = (Mode.READ, Mode.READ_ACC, Mode.READ_CONST)


@dataclass(frozen=True)
class Access:
    buf: str
    ranges: Tuple[Range, ...]
    mode: Mode
    layer: int = 0  # tag layer for READ/WRITE
    k_start: int = 0  # ACC_ADD / STORE_ACC
    k_count: int = 0
    k_total: int = 0  # ACC_* and READ_ACC: size of the summed dimension
    base: bool = False  # ACC_ADD / STORE_ACC also adds the residual base


class SemanticError(Exception):
    pass


def resid(parity: int, layer: int, part: str) -> str:
    return f"resid[{parity}][{layer}].{part}"


def buffer_sizes(dims: ModelDims, n_lm_blocks: int, attn_splits: int) -> dict:
    L, D = dims.n_layers, dims.hidden
    sizes = {"q": dims.q_dim, "apart": dims.n_kv_heads * attn_splits, "attn_out": dims.q_dim,
             "h": dims.intermediate, "logits": dims.vocab, "cand": n_lm_blocks, "token": 1}
    for l in range(L):
        sizes[f"kpos[{l}]"] = dims.kv_dim
        sizes[f"vpos[{l}]"] = dims.kv_dim
        for p in (0, 1):
            sizes[resid(p, l, "mid")] = D
            sizes[resid(p, l, "out")] = D
    return sizes


def _check(cond: bool, ins: Instruction, msg: str):
    if not cond:
        raise SemanticError(f"instr {ins.instr_id} ({ins.op.name}, layer {ins.layer}): {msg}")


def _x_in(dims: ModelDims, ins: Instruction, parity: int, rng: Range) -> Access:
    """The residual stream entering layer ``ins.layer``."""
    if ins.layer == 0:
        _check(bool(ins.flags & Flag.EMBED_INPUT), ins, "layer 0 must read the embedding (EMBED_INPUT)")
        return Access("embed", (rng,), Mode.READ_CONST)
    _check(not (ins.flags & Flag.EMBED_INPUT), ins, "EMBED_INPUT only valid on layer 0")
    return Access(resid(parity, ins.layer - 1, "out"), (rng,), Mode.READ_ACC, k_total=dims.intermediate)


def _acc_write(ins: Instruction, buf: str, rng: Range, ks: int, kc: int, ktot: int) -> Access:
    first = bool(ins.flags & Flag.FIRST_K_CHUNK)
    # Kernel rule (DESIGN §5): a FIRST_K_CHUNK partial covering the whole K range is the sole
    # writer of its rows, so it stores; anything else adds atomically.
    if first and ks == 0 and kc == ktot:
        return Access(buf, (rng,), Mode.STORE_ACC, k_start=ks, k_count=kc, k_total=ktot, base=True)
    return Access(buf, (rng,), Mode.ACC_ADD, k_start=ks, k_count=kc, k_total=ktot, base=first)


def accesses(ins: Instruction, dims: ModelDims, parity: int) -> List[Access]:
    """All buffer accesses of one instruction in token parity ``parity``."""
    L, D, d = dims.n_layers, dims.hidden, dims.head_dim
    H, G, gs = dims.n_heads, dims.n_kv_heads, dims.group_size
    l = ins.layer
    a = ins.args
    op = ins.op
    _check(op in (Op.NOP, Op.END) or 0 <= l < L, ins, f"layer {l} out of range")
    out: List[Access] = []

    if op == Op.QKV_ROPE:
        rs, rc, fh, kind = a["row_start"], a["row_count"], a["head"], a["kind"]
        _check(0 <= fh < dims.n_fused_heads, ins, f"head {fh} out of range")
        _check(fh * d <= rs and rs + rc <= (fh + 1) * d and rc > 0, ins, "row block crosses a head boundary")
        expect = QkvKind.Q if fh < H else (QkvKind.K if fh < H + G else QkvKind.V)
        _check(kind == expect, ins, f"kind {kind} does not match head {fh} ({expect.name})")
        off = rs - fh * d
        if expect == QkvKind.V:
            base = (fh - H - G) * d
            out.append(Access(f"vpos[{l}]", ((base + off, base + off + rc),), Mode.WRITE, layer=l))
        else:
            _check(off % 2 == 0 and rc % 2 == 0, ins, "q/k blocks must hold whole RoPE pairs")
            if dims.qk_norm:
                _check(off == 0 and rc == d, ins, "q/k-norm models need whole-head q/k blocks")
            half = d // 2
            i0, i1 = off // 2, (off + rc) // 2  # pair-interleaved rows -> original indices
            buf, base = ("q", fh * d) if expect == QkvKind.Q else (f"kpos[{l}]", (fh - H) * d)
            out.append(Access(buf, ((base + i0, base + i1), (base + half + i0, base + half + i1)),
                              Mode.WRITE, layer=l))
        out.append(_x_in(dims, ins, parity, (0, D)))
        if ins.flags & Flag.ZERO_DUTY:
            zs, zc = a["zero_start"], a["zero_count"]
            _check(zc > 0 and zs + zc <= 2 * D, ins, "zero-duty range out of bounds")
            other = 1 - parity
            mid = (max(zs, 0), min(zs + zc, D))
            outr = (max(zs, D) - D, min(zs + zc, 2 * D) - D)
            if mid[0] < mid[1]:
                out.append(Access(resid(other, l, "mid"), (mid,), Mode.ZERO))
            if outr[0] < outr[1]:
                out.append(Access(resid(other, l, "out"), (outr,), Mode.ZERO))
        else:
            _check(a.get("zero_count", 0) == 0, ins, "zero_count set without ZERO_DUTY")

    elif op == Op.ATTN_PARTIAL:
        g, s, S = a["kv_head"], a["split"], a["n_splits"]
        _check(0 <= g < G and 0 <= s < S, ins, "kv_head/split out of range")
        out.append(Access("q", ((g * gs * d, (g + 1) * gs * d),), Mode.READ, layer=l))
        out.append(Access(f"kpos[{l}]", ((g * d, (g + 1) * d),), Mode.READ, layer=l))
        out.append(Access(f"vpos[{l}]", ((g * d, (g + 1) * d),), Mode.READ, layer=l))
        out.append(Access("apart", ((g * S + s, g * S + s + 1),), Mode.WRITE, layer=l))

    elif op == Op.ATTN_REDUCE:
        g, S = a["kv_head"], a["n_splits"]
        _check(0 <= g < G, ins, "kv_head out of range")
        out.append(Access("apart", ((g * S, (g + 1) * S),), Mode.READ, layer=l))
        out.append(Access("attn_out", ((g * gs * d, (g + 1) * gs * d),), Mode.WRITE, layer=l))

    elif op == Op.O_PROJ_RESID:
        rs, rc, ks, kc = a["row_start"], a["row_count"], a["k_start"], a["k_count"]
        _check(rc > 0 and rs + rc <= D and kc > 0 and ks + kc <= dims.q_dim, ins, "block out of range")
        out.append(Access("attn_out", ((ks, ks + kc),), Mode.READ, layer=l))
        if ins.flags & Flag.FIRST_K_CHUNK:
            out.append(_x_in(dims, ins, parity, (rs, rs + rc)))
        out.append(_acc_write(ins, resid(parity, l, "mid"), (rs, rs + rc), ks, kc, dims.q_dim))

    elif op == Op.GATE_UP_SILU:
        rs, rc = a["row_start"], a["row_count"]
        _check(rc > 0 and rs + rc <= dims.intermediate, ins, "block out of range")
        out.append(Access(resid(parity, l, "mid"), ((0, D),), Mode.READ_ACC, k_total=dims.q_dim))
        out.append(Access("h", ((rs, rs + rc),), Mode.WRITE, layer=l))

    elif op == Op.DOWN_RESID:
        rs, rc, ks, kc = a["row_start"], a["row_count"], a["k_start"], a["k_count"]
        _check(rc > 0 and rs + rc <= D and kc > 0 and ks + kc <= dims.intermediate, ins, "block out of range")
        out.append(Access("h", ((ks, ks + kc),), Mode.READ, layer=l))
        if ins.flags & Flag.FIRST_K_CHUNK:
            out.append(Access(resid(parity, l, "mid"), ((rs, rs + rc),), Mode.READ_ACC, k_total=dims.q_dim))
        out.append(_acc_write(ins, resid(parity, l, "out"), (rs, rs + rc), ks, kc, dims.intermediate))

    elif op == Op.LM_HEAD:
        rs, rc, blk = a["row_start"], a["row_count"], a["block"]
        _check(l == L - 1 and bool(ins.flags & Flag.FINAL_LAYER), ins, "LM_HEAD must read the final layer")
        _check(rc > 0 and rs + rc <= dims.vocab, ins, "block out of range")
        out.append(Access(resid(parity, L - 1, "out"), ((0, D),), Mode.READ_ACC, k_total=dims.intermediate))
        out.append(Access("logits", ((rs, rs + rc),), Mode.WRITE, layer=L - 1))
        out.append(Access("cand", ((blk, blk + 1),), Mode.WRITE, layer=L - 1))

    elif op == Op.SAMPLE:
        n = a["n_blocks"]
        _check(n > 0 and a.get("block_rows", 0) > 0 and (n - 1) * a["block_rows"] < dims.vocab <= n * a["block_rows"],
               ins, "n_blocks/block_rows do not tile the vocabulary")
        out.append(Access("cand", ((0, n),), Mode.READ, layer=L - 1))
        out.append(Access("logits", ((0, dims.vocab),), Mode.READ, layer=L - 1))  # saturated rescan
        out.append(Access("token", ((0, 1),), Mode.WRITE, layer=L - 1))

    elif op in (Op.NOP, Op.END):
        pass
    else:  # pragma: no cover
        raise SemanticError(f"unknown op {op}")
    return out
