"""Pack Hugging Face weights into the kernel's device layout (standard library only).

Layout (DESIGN §7, deviation D7): every matrix stays row-major fp16. The only rearrangement
is the fused QKV matrix of each layer: rows ``[q heads; k heads; v heads]``, with the rows of
every q and k head *pair-interleaved* (fused row ``2i`` = original row ``i``, ``2i+1`` =
original ``i + d/2``) so one QKV instruction holds both halves of each RoPE pair. The q/k/v
biases get the same row order. q_norm/k_norm weights stay in the original order (the kernel
maps indices). All tensors live in one arena; each starts on a 256-byte boundary.

The plan is computed from shapes alone (no tensor data is read until :meth:`WeightPlan.blob`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Protocol, Tuple

from ..hf.config import EMBED, FINAL_NORM, LM_HEAD, ModelConfig, expected_shapes, layer_names
from ..hf.safetensors import ConversionStats
from .structs import MK_FMT_FP16, MkLayer, MkMatrix

ALIGN = 256


class TensorSource(Protocol):
    """What the packer needs from a checkpoint (``hf.Checkpoint`` implements it)."""

    def __contains__(self, name: str) -> bool: ...

    def info(self, name: str): ...  # .dtype, .shape

    def fp16_bytes(self, name: str, stats: Optional[ConversionStats] = None) -> bytes: ...


class WeightError(ValueError):
    pass


def pair_interleave_perm(d: int) -> List[int]:
    """perm[r] = original row stored at fused row r (same as kernel_ref.pair_interleave_perm)."""
    return [r // 2 if r % 2 == 0 else r // 2 + d // 2 for r in range(d)]


def qkv_row_order(mc: ModelConfig) -> List[Tuple[str, int]]:
    """Fused QKV row -> (source "q"/"k"/"v", row in that source matrix)."""
    m = mc.dims
    d, H, G = m.head_dim, m.n_heads, m.n_kv_heads
    perm = pair_interleave_perm(d)
    out: List[Tuple[str, int]] = []
    for h in range(H):
        out += [("q", h * d + perm[r]) for r in range(d)]
    for g in range(G):
        out += [("k", g * d + perm[r]) for r in range(d)]
    for g in range(G):
        out += [("v", g * d + r) for r in range(d)]
    return out


@dataclass
class PackedTensor:
    key: str  # e.g. "layer.3.qkv"
    nbytes: int
    produce: Callable[[], bytes]
    offset: int = 0


class WeightPlan:
    def __init__(self, mc: ModelConfig, src: TensorSource, stats: Optional[ConversionStats] = None):
        self.mc = mc
        self.src = src
        self.stats = stats if stats is not None else ConversionStats()
        self._check_shapes()
        m = mc.dims
        D, F, d, H, G, V = m.hidden, m.intermediate, m.head_dim, m.n_heads, m.n_kv_heads, m.vocab
        self.entries: List[PackedTensor] = []
        f16 = lambda name: (lambda: self._f16(name))  # noqa: E731
        for l in range(m.n_layers):
            n = layer_names(l)
            self._add(f"layer.{l}.qkv", (H + 2 * G) * d * D * 2, lambda n=n: self._qkv(n))
            if m.qkv_bias:
                self._add(f"layer.{l}.b_qkv", (H + 2 * G) * d * 2, lambda n=n: self._qkv_bias(n))
            if m.qk_norm:
                self._add(f"layer.{l}.q_norm", d * 2, f16(n.q_norm))
                self._add(f"layer.{l}.k_norm", d * 2, f16(n.k_norm))
            self._add(f"layer.{l}.o", D * H * d * 2, f16(n.o))
            self._add(f"layer.{l}.gate", F * D * 2, f16(n.gate))
            self._add(f"layer.{l}.up", F * D * 2, f16(n.up))
            self._add(f"layer.{l}.down", D * F * 2, f16(n.down))
            self._add(f"layer.{l}.ln1", D * 2, f16(n.ln1))
            self._add(f"layer.{l}.ln2", D * 2, f16(n.ln2))
        self._add("embedding", V * D * 2, f16(EMBED))
        if not mc.tie_word_embeddings:
            self._add("lm_head", V * D * 2, f16(LM_HEAD))
        self._add("ln_f", D * 2, f16(FINAL_NORM))
        inv = mc.inv_freq()
        self._add("inv_freq", 4 * len(inv), lambda inv=inv: struct.pack(f"<{len(inv)}f", *inv))
        off = 0
        for e in self.entries:
            e.offset = off
            off += (e.nbytes + ALIGN - 1) // ALIGN * ALIGN
        self.total_bytes = off
        self._by_key = {e.key: e for e in self.entries}

    # ---- construction helpers ----
    def _add(self, key: str, nbytes: int, produce: Callable[[], bytes]):
        self.entries.append(PackedTensor(key, nbytes, produce))

    def _check_shapes(self):
        problems = []
        for name, shape in expected_shapes(self.mc).items():
            if name not in self.src:
                problems.append(f"missing tensor {name}")
                continue
            got = tuple(self.src.info(name).shape)
            if got != shape:
                problems.append(f"{name}: shape {got}, expected {shape}")
            dt = self.src.info(name).dtype
            if dt not in ("F16", "BF16", "F32", "F64"):
                problems.append(f"{name}: dtype {dt} is not a float type")
        if problems:
            raise WeightError("checkpoint does not match config.json:\n  " + "\n  ".join(problems[:20]))

    def _f16(self, name: str) -> bytes:
        return self.src.fp16_bytes(name, self.stats)

    def _qkv(self, n) -> bytes:
        D = self.mc.dims.hidden
        blobs = {"q": self._f16(n.q), "k": self._f16(n.k), "v": self._f16(n.v)}
        rb = D * 2
        out = bytearray()
        for which, r in qkv_row_order(self.mc):
            out += blobs[which][r * rb:(r + 1) * rb]
        return bytes(out)

    def _qkv_bias(self, n) -> bytes:
        blobs = {"q": self._f16(n.q_bias), "k": self._f16(n.k_bias), "v": self._f16(n.v_bias)}
        return b"".join(blobs[which][2 * r:2 * r + 2] for which, r in qkv_row_order(self.mc))

    # ---- access ----
    def __contains__(self, key: str) -> bool:
        return key in self._by_key

    def offset(self, key: str) -> int:
        return self._by_key[key].offset

    def blob(self, key: str) -> bytes:
        e = self._by_key[key]
        b = e.produce()
        if len(b) != e.nbytes:
            raise WeightError(f"{key}: produced {len(b)} bytes, planned {e.nbytes}")
        return b

    def iter_blobs(self) -> Iterator[Tuple[PackedTensor, bytes]]:
        for e in self.entries:
            yield e, self.blob(e.key)

    # ---- descriptors (device pointers = arena base + offset) ----
    def _addr(self, base: int, key: str) -> int:
        return base + self._by_key[key].offset if key in self._by_key else 0

    def matrix(self, base: int, key: str) -> MkMatrix:
        return MkMatrix(self._addr(base, key), 0, MK_FMT_FP16, 0)

    def layer_struct(self, base: int, l: int) -> MkLayer:
        p = f"layer.{l}."
        return MkLayer(
            qkv=self.matrix(base, p + "qkv"), o=self.matrix(base, p + "o"), gate=self.matrix(base, p + "gate"),
            up=self.matrix(base, p + "up"), down=self.matrix(base, p + "down"),
            b_qkv=self._addr(base, p + "b_qkv"), q_norm=self._addr(base, p + "q_norm"),
            k_norm=self._addr(base, p + "k_norm"), ln1=self._addr(base, p + "ln1"), ln2=self._addr(base, p + "ln2"))

    def lm_head_matrix(self, base: int) -> MkMatrix:
        return self.matrix(base, "embedding" if self.mc.tie_word_embeddings else "lm_head")
