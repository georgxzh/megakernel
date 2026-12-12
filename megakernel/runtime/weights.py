"""Pack Hugging Face weights into the kernel's device layout (standard library only).

Layout (DESIGN §7, deviation D7): every matrix stays row-major fp16. The only rearrangement
is the fused QKV matrix of each layer: rows ``[q heads; k heads; v heads]``, with the rows of
every q and k head *pair-interleaved* (fused row ``2i`` = original row ``i``, ``2i+1`` =
original ``i + d/2``) so one QKV instruction holds both halves of each RoPE pair. The q/k/v
biases get the same row order. q_norm/k_norm weights stay in the original order (the kernel
maps indices). All tensors live in one arena; each starts on a 256-byte boundary.

Quantized matrices (Phase 6, DESIGN §7a) are stored as two entries, ``<key>`` (quant data)
and ``<key>.scale`` (fp16 group scales); row reordering (fused QKV) moves whole rows of both,
which is exact because groups run along K. The embedding table always stays fp16 (one row is
gathered per token); a tied LM head that is quantized gets its own quantized copy.

The plan is computed from shapes alone (no tensor data is read until :meth:`WeightPlan.blob`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Protocol, Tuple

from ..hf.config import EMBED, FINAL_NORM, LM_HEAD, ModelConfig, expected_shapes, layer_names
from ..hf.safetensors import ConversionStats
from ..quant.formats import FORMATS, QuantConfig, QuantFormat, QuantMatrix, quantize
from .structs import MK_FMT_FP16, MkLayer, MkMatrix

ALIGN = 256


class TensorSource(Protocol):
    """What the packer needs from a checkpoint (``hf.Checkpoint`` implements it)."""

    def __contains__(self, name: str) -> bool: ...

    def info(self, name: str): ...  # .dtype, .shape

    def fp16_bytes(self, name: str, stats: Optional[ConversionStats] = None) -> bytes: ...

    # Optional (quantization): ``floats(name)`` (full precision values) and
    # ``native_quant(name, fmt) -> Optional[QuantMatrix]`` (a tensor already stored in that
    # format, e.g. GGUF Q4_0, repacked without requantizing); ``source_format(name)`` -> "int8",
    # "int4" or None.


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
    def __init__(self, mc: ModelConfig, src: TensorSource, stats: Optional[ConversionStats] = None,
                 quant: Optional[QuantConfig] = None):
        self.mc = mc
        self.src = src
        self.stats = stats if stats is not None else ConversionStats()
        self.quant = quant or QuantConfig()
        self.quant.validate()
        self.notes: List[str] = []  # packing decisions worth telling the user
        self._check_shapes()
        m = mc.dims
        D, F, d, H, G, V = m.hidden, m.intermediate, m.head_dim, m.n_heads, m.n_kv_heads, m.vocab
        self.entries: List[PackedTensor] = []
        self.formats: Dict[str, Optional[QuantFormat]] = {}  # matrix key -> format (None = fp16)
        self._memo: Dict[str, QuantMatrix] = {}
        f16 = lambda name: (lambda: self._f16(name))  # noqa: E731
        for l in range(m.n_layers):
            n = layer_names(l)
            qfmt = self._pick("qkv", [n.q, n.k, n.v])
            if qfmt is None:
                self._add(f"layer.{l}.qkv", (H + 2 * G) * d * D * 2, lambda n=n: self._qkv(n))
            else:
                self._add_quant(f"layer.{l}.qkv", qfmt, (H + 2 * G) * d, D, lambda n=n, f=qfmt: self._qkv_quant(n, f))
            if m.qkv_bias:
                self._add(f"layer.{l}.b_qkv", (H + 2 * G) * d * 2, lambda n=n: self._qkv_bias(n))
            if m.qk_norm:
                self._add(f"layer.{l}.q_norm", d * 2, f16(n.q_norm))
                self._add(f"layer.{l}.k_norm", d * 2, f16(n.k_norm))
            self._matrix(f"layer.{l}.o", "o", n.o, D, H * d)
            gu = self._pick("gate", [n.gate, n.up])  # one instruction streams both: one format
            self._matrix(f"layer.{l}.gate", "gate", n.gate, F, D, gu, explicit=True)
            self._matrix(f"layer.{l}.up", "up", n.up, F, D, gu, explicit=True)
            self._matrix(f"layer.{l}.down", "down", n.down, D, F)
            self._add(f"layer.{l}.ln1", D * 2, f16(n.ln1))
            self._add(f"layer.{l}.ln2", D * 2, f16(n.ln2))
        self._add("embedding", V * D * 2, f16(EMBED))
        lm_src = EMBED if mc.tie_word_embeddings else LM_HEAD
        lm_fmt = self._pick("lm_head", [lm_src])
        if lm_fmt is not None:
            self._matrix("lm_head", "lm_head", lm_src, V, D, lm_fmt)
            if mc.tie_word_embeddings:
                self.notes.append(f"tied LM head stored as a separate {lm_fmt.name} copy; embedding stays fp16")
        elif not mc.tie_word_embeddings:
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

    def _pick(self, kind: str, names: List[str]) -> Optional[QuantFormat]:
        """Storage format of a matrix built from ``names`` (one, or q/k/v)."""
        want = self.quant.format_of(kind)
        if want is None:
            return None
        if want != "source":
            return FORMATS[want]
        sf = getattr(self.src, "source_format", None)
        got = {sf(n) if sf else None for n in names}
        if got == {None}:
            return None
        if len(got) == 1:
            return FORMATS[got.pop()]
        self.notes.append(f"{kind}: source formats {sorted(str(g) for g in got)} differ; using int8")
        return FORMATS["int8"]

    def _add_quant(self, key: str, fmt: QuantFormat, rows: int, k: int, make: Callable[[], QuantMatrix]):
        self.formats[key] = fmt

        def data() -> bytes:
            qm = make()
            self._memo[key] = qm
            return qm.data

        def scales() -> bytes:
            qm = self._memo.pop(key, None) or make()
            return qm.scales

        self._add(key, fmt.data_bytes(rows, k), data)
        self._add(key + ".scale", fmt.scale_bytes(rows, k), scales)

    def _matrix(self, key: str, kind: str, name: str, rows: int, k: int, fmt: Optional[QuantFormat] = None,
                explicit: bool = False):
        if not explicit and fmt is None:
            fmt = self._pick(kind, [name])
        if fmt is None:
            self.formats[key] = None
            self._add(key, rows * k * 2, lambda: self._f16(name))
        else:
            self._add_quant(key, fmt, rows, k, lambda: self._quant(name, fmt, rows, k))

    def _quant(self, name: str, fmt: QuantFormat, rows: int, k: int) -> QuantMatrix:
        nq = getattr(self.src, "native_quant", None)
        qm = nq(name, fmt) if nq else None
        if qm is None:
            fl = getattr(self.src, "floats", None)
            if fl is None:
                raise WeightError(f"{name}: the tensor source cannot provide values to quantize")
            qm = quantize(fmt, fl(name), rows, k)
        if (qm.rows, qm.k) != (rows, k):
            raise WeightError(f"{name}: quantized shape {(qm.rows, qm.k)}, expected {(rows, k)}")
        return qm

    def _qkv_quant(self, n, fmt: QuantFormat) -> QuantMatrix:
        m = self.mc.dims
        D = m.hidden
        parts = {"q": self._quant(n.q, fmt, m.q_dim, D), "k": self._quant(n.k, fmt, m.kv_dim, D),
                 "v": self._quant(n.v, fmt, m.kv_dim, D)}
        rd, rs = parts["q"].row_data_bytes, parts["q"].row_scale_bytes
        data, sc = bytearray(), bytearray()
        for which, r in qkv_row_order(self.mc):
            p = parts[which]
            data += p.data[r * rd:(r + 1) * rd]
            sc += p.scales[r * rs:(r + 1) * rs]
        return QuantMatrix(fmt, m.qkv_rows, D, bytes(data), bytes(sc))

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
            if dt not in ("F16", "BF16", "F32", "F64", "Q8_0", "Q4_0"):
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
        fmt = self.formats.get(key)
        if fmt is None:
            return MkMatrix(self._addr(base, key), 0, MK_FMT_FP16, 0)
        return MkMatrix(self._addr(base, key), self._addr(base, key + ".scale"), fmt.fmt_id, 0)

    def layer_struct(self, base: int, l: int) -> MkLayer:
        p = f"layer.{l}."
        return MkLayer(
            qkv=self.matrix(base, p + "qkv"), o=self.matrix(base, p + "o"), gate=self.matrix(base, p + "gate"),
            up=self.matrix(base, p + "up"), down=self.matrix(base, p + "down"),
            b_qkv=self._addr(base, p + "b_qkv"), q_norm=self._addr(base, p + "q_norm"),
            k_norm=self._addr(base, p + "k_norm"), ln1=self._addr(base, p + "ln1"), ln2=self._addr(base, p + "ln2"))

    def lm_head_matrix(self, base: int) -> MkMatrix:
        return self.matrix(base, "lm_head" if "lm_head" in self else "embedding")

    def format_name(self, key: str) -> str:
        f = self.formats.get(key)
        return f.name if f else "fp16"

    @property
    def quantized(self) -> bool:
        return any(f is not None for f in self.formats.values())
