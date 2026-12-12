"""Where do two devices disagree? Teacher-forced, layer-by-layer comparison of two engines.

The first GPU run will need this. The GPU engine and an ``EmuDevice`` engine get the same
model and the same tokens (teacher forcing, so one differently sampled token does not
derail the rest). After every position the tool compares:

* the per-layer residual stream, both halves: ``mid`` after attention + O-projection, and
  ``out`` after the MLP;
* the K/V cache rows written at that position, per layer;
* the logits.

The report names the first (position, layer, stage) whose relative error is over the
tolerance. That points at an op (``mid`` = QKV/attention/O-proj, ``out`` = gate/up/down,
``logits`` = LM head) rather than at "the output is wrong".

Teacher forcing reuses the engine's prefix cache: ``generate(tokens[:k+1], 1)`` runs exactly
one decode launch at position ``k``. Both engines therefore compute every position with the
decode program, as in real decoding; the first prompt token is the only prefill.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .runtime.engine import Engine, SamplingParams


def rel_err(a: Sequence[float], b: Sequence[float]) -> float:
    """max |a - b| / max |b| (inf when either side has NaN/inf where the other does not)."""
    if len(a) != len(b):
        raise ValueError("length mismatch")
    den = max((abs(x) for x in b if math.isfinite(x)), default=0.0) or 1.0
    worst = 0.0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            if not (x == y or (math.isnan(x) and math.isnan(y))):
                return math.inf
            continue
        worst = max(worst, abs(x - y))
    return worst / den


@dataclass
class Divergence:
    pos: int
    layer: Optional[int]  # None for logits
    stage: str  # "mid", "out", "k", "v", "logits"
    err: float

    def describe(self) -> str:
        where = {"mid": "attention block (QKV_ROPE / ATTN_* / O_PROJ_RESID)",
                 "out": "MLP block (GATE_UP_SILU / DOWN_RESID)",
                 "k": "K cache row (QKV_ROPE: projection, q/k-norm, RoPE)",
                 "v": "V cache row (QKV_ROPE)", "logits": "LM head"}[self.stage]
        lay = f"layer {self.layer} " if self.layer is not None else ""
        return f"position {self.pos}: {lay}{self.stage} (rel err {self.err:.2e}) -> {where}"


@dataclass
class CompareReport:
    positions: int
    tol: float
    worst: Dict[str, float] = field(default_factory=dict)  # stage -> worst error over everything
    per_pos_logits: List[float] = field(default_factory=list)
    first: Optional[Divergence] = None
    greedy_agree: int = 0  # positions where both argmax agree
    near_ties: int = 0  # disagreements where the reference's top-2 gap is within tolerance

    @property
    def ok(self) -> bool:
        return self.first is None

    def summary(self) -> str:
        lines = [f"compared {self.positions} positions (tolerance {self.tol:g})"]
        for k in ("k", "v", "mid", "out", "logits"):
            if k in self.worst:
                lines.append(f"  worst {k:6s} rel err {self.worst[k]:.2e}")
        lines.append(f"  argmax agrees at {self.greedy_agree}/{self.positions} positions"
                     f" ({self.near_ties} disagreements at near-ties)")
        lines.append("  OK" if self.ok else "  FIRST DIVERGENCE: " + self.first.describe())
        return "\n".join(lines)


def _kv_row(eng: Engine, which: str, layer: int, g: int, pos: int) -> List[float]:
    m = eng.mc.dims
    d, T = m.head_dim, eng.cfg.max_ctx
    off = 2 * ((layer * m.n_kv_heads + g) * T + pos) * d
    return list(struct.unpack(f"<{d}e", eng.dev.download(eng.buf[which] + off, 2 * d)))


def snapshot(eng: Engine, pos: int) -> Dict[Tuple[str, Optional[int]], List[float]]:
    """Everything compared after the launch that decoded ``pos``."""
    m = eng.mc.dims
    par = eng.last_parity()
    snap: Dict[Tuple[str, Optional[int]], List[float]] = {}
    for l in range(m.n_layers):
        snap[("mid", l)] = eng.read_resid(par, l, "mid")
        snap[("out", l)] = eng.read_resid(par, l, "out")
        snap[("k", l)] = [x for g in range(m.n_kv_heads) for x in _kv_row(eng, "k_cache", l, g, pos)]
        snap[("v", l)] = [x for g in range(m.n_kv_heads) for x in _kv_row(eng, "v_cache", l, g, pos)]
    snap[("logits", None)] = eng.read_logits()
    return snap


def teacher_forced(eng: Engine, tokens: Sequence[int]):
    """Yield (pos, snapshot) for every position 0..len(tokens)-1, feeding ``tokens``."""
    tokens = list(tokens)
    eng.reset()
    for k in range(len(tokens)):
        for _ in eng.generate(tokens[:k + 1], 1, SamplingParams(greedy=True), stop_ids=[]):
            pass
        yield k, snapshot(eng, k)


ORDER = ("k", "v", "mid", "out")  # within a layer, the order data flows


def compare_engines(dut: Engine, ref: Engine, tokens: Sequence[int], tol: float = 2e-2) -> CompareReport:
    """``dut`` is the device under test, ``ref`` the reference (e.g. EmuDevice). Both must
    hold the same model and ``max_ctx`` >= len(tokens)."""
    if dut.mc.dims != ref.mc.dims:
        raise ValueError("the engines hold different models")
    rep = CompareReport(len(tokens), tol)
    L = dut.mc.dims.n_layers
    for (pos, a), (_, b) in zip(teacher_forced(dut, tokens), teacher_forced(ref, tokens)):
        for l in range(L):
            for st in ORDER:
                e = rel_err(a[(st, l)], b[(st, l)])
                rep.worst[st] = max(rep.worst.get(st, 0.0), e)
                if e > tol and rep.first is None:
                    rep.first = Divergence(pos, l, st, e)
        la, lb = a[("logits", None)], b[("logits", None)]
        e = rel_err(la, lb)
        rep.worst["logits"] = max(rep.worst.get("logits", 0.0), e)
        rep.per_pos_logits.append(e)
        if e > tol and rep.first is None:
            rep.first = Divergence(pos, None, "logits", e)
        ia = max(range(len(la)), key=la.__getitem__)
        ib = max(range(len(lb)), key=lb.__getitem__)
        if ia == ib:
            rep.greedy_agree += 1
        else:
            top = sorted(lb, reverse=True)
            scale = max(abs(x) for x in lb) or 1.0
            if top[0] - top[1] <= tol * scale:
                rep.near_ties += 1
    return rep
