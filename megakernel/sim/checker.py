"""Correctness checkers used by the simulator (standard library only).

* :class:`RaceChecker`: happens-before race detection with vector clocks (FastTrack-style,
  but over element *ranges*). Two conflicting accesses must be ordered by program order, a
  counter release/acquire pair, or a token (kernel) boundary.
* :class:`ValueChecker`: dataflow coverage. Every element a consumer reads must have been
  produced exactly once for this (token, layer). Every accumulator must be zeroed, then
  receive exactly the split-K partials that tile its K range, plus exactly one residual base.
"""

from __future__ import annotations

import bisect
from typing import Dict, List, Optional, Sequence, Tuple

from .semantics import Access, Mode, READ_MODES

Epoch = Tuple[int, int]  # (worker, that worker's clock value)


class CheckError(Exception):
    """A correctness violation found by the simulator."""


class RaceError(CheckError):
    pass


class CoverageError(CheckError):
    pass


# ----------------------------------------------------------------------------------------
# Race checker
# ----------------------------------------------------------------------------------------


class _Seg:
    __slots__ = ("write", "reads", "adds")

    def __init__(self, write=None, reads=None, adds=None):
        self.write: Optional[Tuple[int, int, int]] = write  # (worker, clk, instr_id)
        self.reads: Dict[int, Tuple[int, int]] = reads or {}  # worker -> (clk, instr_id)
        self.adds: Dict[int, Tuple[int, int]] = adds or {}

    def copy(self) -> "_Seg":
        return _Seg(self.write, dict(self.reads), dict(self.adds))


class _Shadow:
    """Piecewise-constant segment map over [0, inf)."""

    def __init__(self):
        self.starts: List[int] = [0]
        self.segs: List[_Seg] = [_Seg()]

    def _split(self, x: int) -> int:
        i = bisect.bisect_right(self.starts, x) - 1
        if self.starts[i] == x:
            return i
        self.starts.insert(i + 1, x)
        self.segs.insert(i + 1, self.segs[i].copy())
        return i + 1

    def segments(self, a: int, b: int):
        i = self._split(a)
        j = self._split(b)
        return self.segs[i:j]


class RaceChecker:
    def __init__(self):
        self.mem: Dict[str, _Shadow] = {}

    def token_boundary(self):
        # A kernel boundary orders everything before it with everything after it.
        self.mem.clear()

    @staticmethod
    def _hb(e_worker: int, e_clk: int, vc: Sequence[int]) -> bool:
        return vc[e_worker] >= e_clk

    def access(self, acc: Access, worker: int, vc: Sequence[int], instr_id: int):
        if acc.mode == Mode.READ_CONST:
            return
        sh = self.mem.setdefault(acc.buf, _Shadow())
        clk = vc[worker]
        is_read = acc.mode in READ_MODES
        is_add = acc.mode == Mode.ACC_ADD
        for a, b in acc.ranges:
            if a >= b:
                continue
            for seg in sh.segments(a, b):
                w = seg.write
                if w is not None and not self._hb(w[0], w[1], vc):
                    raise RaceError(f"{acc.buf}[{a}:{b}]: {acc.mode.value} by instr {instr_id} (worker {worker}) "
                                    f"races with write by instr {w[2]} (worker {w[0]})")
                if not is_read:
                    for rw, (rc, rid) in seg.reads.items():
                        if not self._hb(rw, rc, vc):
                            raise RaceError(f"{acc.buf}[{a}:{b}]: {acc.mode.value} by instr {instr_id} "
                                            f"(worker {worker}) races with read by instr {rid} (worker {rw})")
                if not is_add:
                    for aw, (ac, aid) in seg.adds.items():
                        if not self._hb(aw, ac, vc):
                            raise RaceError(f"{acc.buf}[{a}:{b}]: {acc.mode.value} by instr {instr_id} "
                                            f"(worker {worker}) races with atomic add by instr {aid} (worker {aw})")
                if is_read:
                    seg.reads[worker] = (clk, instr_id)
                elif is_add:
                    seg.adds[worker] = (clk, instr_id)
                else:
                    seg.write = (worker, clk, instr_id)
                    seg.reads = {}
                    seg.adds = {}


# ----------------------------------------------------------------------------------------
# Value / coverage checker
# ----------------------------------------------------------------------------------------


class ValueChecker:
    def __init__(self, sizes: Dict[str, int]):
        self.sizes = sizes
        self.tags: Dict[str, List[Optional[Tuple[int, int]]]] = {}
        # accumulator element state
        self.owner: Dict[str, List[Optional[int]]] = {}
        self.ksum: Dict[str, List[int]] = {}
        self.kstarts: Dict[str, List[Optional[set]]] = {}
        self.basecnt: Dict[str, List[int]] = {}
        self._memo = set()
        self.token = 0

    def begin_token(self, token: int):
        self.token = token
        self._memo.clear()

    def _size(self, buf: str) -> int:
        if buf not in self.sizes:
            raise CoverageError(f"unknown buffer {buf}")
        return self.sizes[buf]

    def _bounds(self, acc: Access, instr_id: int):
        n = self._size(acc.buf)
        for a, b in acc.ranges:
            if not 0 <= a <= b <= n:
                raise CoverageError(f"instr {instr_id}: {acc.buf}[{a}:{b}] out of bounds (size {n})")

    def _acc_arrays(self, buf: str):
        if buf not in self.owner:
            n = self._size(buf)
            self.owner[buf] = [None] * n
            self.ksum[buf] = [0] * n
            self.kstarts[buf] = [None] * n
            self.basecnt[buf] = [0] * n
        return self.owner[buf], self.ksum[buf], self.kstarts[buf], self.basecnt[buf]

    def access(self, acc: Access, instr_id: int):
        m = acc.mode
        if m == Mode.READ_CONST:
            return
        self._bounds(acc, instr_id)
        t = self.token
        if m in (Mode.READ, Mode.WRITE):
            tags = self.tags.setdefault(acc.buf, [None] * self._size(acc.buf))
            tag = (t, acc.layer)
            if m == Mode.WRITE:
                for a, b in acc.ranges:
                    for e in range(a, b):
                        if tags[e] == tag:
                            raise CoverageError(f"instr {instr_id}: {acc.buf}[{e}] written twice for "
                                                f"token {t} layer {acc.layer}")
                        tags[e] = tag
            else:
                key = (acc.buf, acc.ranges, tag)
                if key in self._memo:
                    return
                for a, b in acc.ranges:
                    for e in range(a, b):
                        if tags[e] != tag:
                            raise CoverageError(f"instr {instr_id}: reads {acc.buf}[{e}] expecting token {t} "
                                                f"layer {acc.layer}, found {tags[e]}")
                self._memo.add(key)
            return

        owner, ksum, kst, basec = self._acc_arrays(acc.buf)
        if m == Mode.ZERO:
            for a, b in acc.ranges:
                for e in range(a, b):
                    owner[e], ksum[e], kst[e], basec[e] = None, 0, None, 0
        elif m == Mode.ACC_ADD:
            for a, b in acc.ranges:
                for e in range(a, b):
                    if owner[e] is not None and owner[e] != t:
                        raise CoverageError(f"instr {instr_id}: {acc.buf}[{e}] still holds token {owner[e]}'s "
                                            f"sum (not zeroed before token {t})")
                    owner[e] = t
                    s = kst[e]
                    if s is None:
                        s = kst[e] = set()
                    if acc.k_start in s:
                        raise CoverageError(f"instr {instr_id}: {acc.buf}[{e}] k-chunk {acc.k_start} added twice")
                    s.add(acc.k_start)
                    ksum[e] += acc.k_count
                    if acc.base:
                        basec[e] += 1
        elif m == Mode.STORE_ACC:
            for a, b in acc.ranges:
                for e in range(a, b):
                    owner[e], ksum[e], kst[e], basec[e] = t, acc.k_total, {0}, 1
        elif m == Mode.READ_ACC:
            key = (acc.buf, acc.ranges, t)
            if key in self._memo:
                return
            for a, b in acc.ranges:
                for e in range(a, b):
                    if owner[e] != t or ksum[e] != acc.k_total or basec[e] != 1:
                        raise CoverageError(
                            f"instr {instr_id}: reads incomplete accumulator {acc.buf}[{e}] "
                            f"(token={owner[e]} expected {t}, k covered={ksum[e]}/{acc.k_total}, "
                            f"base added {basec[e]}x)")
            self._memo.add(key)
        else:  # pragma: no cover
            raise CoverageError(f"unhandled mode {m}")
