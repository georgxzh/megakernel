"""Quantized weight formats (standard library only).

Two native formats, numerically identical to GGUF's Q8_0 and Q4_0 (DESIGN §7a):

* ``int8``: groups of 32 along K, one fp16 scale ``d`` per group, ``x = d * q`` with
  ``q`` in [-127, 127] (int8). 8.5 bits per weight.
* ``int4``: groups of 32, one fp16 scale, ``x = d * (q - 8)`` with ``q`` in [0, 15]. Within a
  group, the 16 bytes hold element ``j`` in the low nibble of byte ``j`` and element ``j + 16``
  in the high nibble (GGUF's order). 4.5 bits per weight.

Storage of a ``[rows][K]`` matrix (K a multiple of 32): the *data* array is row-major, each
row the concatenation of its groups' quant bytes (``K`` or ``K/2`` bytes per row, so every
group is one or two whole 16-byte chunks), and the *scale* array is row-major
``[rows][K/32]`` fp16. A GGUF Q8_0/Q4_0 tensor repacks into this layout by moving bytes; no
requantization (``repack_gguf_blocks``).

The quantizers follow llama.cpp's reference ``quantize_row_q8_0_ref`` / ``q4_0_ref``
(fp32 arithmetic emulated with ``struct``). They are pure Python: fine for tests and small
models, slow (minutes) for 1-3B models; ``numpy`` is used when available (untested path).
"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..sched.config import PAGE_BYTES

QGROUP = 32  # elements per scale group
QKT = 256  # K elements per quantized tile (DESIGN §12a)
GROUPS_PER_TILE = QKT // QGROUP  # 8 scales per tile row


@dataclass(frozen=True)
class QuantFormat:
    name: str
    fmt_id: int  # MK_FMT_*
    bits: int
    gguf_type: int  # GGML type id of the byte-compatible GGUF format

    @property
    def group_bytes(self) -> int:
        """Quant bytes per group of 32."""
        return QGROUP * self.bits // 8

    def data_bytes(self, rows: int, k: int) -> int:
        check_k(k)
        return rows * k * self.bits // 8

    def scale_bytes(self, rows: int, k: int) -> int:
        check_k(k)
        return rows * (k // QGROUP) * 2

    @property
    def chunks_per_tile_row(self) -> int:
        """16-byte data chunks per row of one quantized tile (16 for int8, 8 for int4)."""
        return QKT * self.bits // 8 // 16

    @property
    def rows_per_tile(self) -> int:
        """Rows of one quantized tile: as many as fit one LDS page with their scales."""
        return PAGE_BYTES // (QKT * self.bits // 8 + GROUPS_PER_TILE * 2)


# fmt ids must equal MK_FMT_* in hip/include/mk_params.h; GGML types: Q4_0 = 2, Q8_0 = 8.
INT8 = QuantFormat("int8", 1, 8, 8)
INT4 = QuantFormat("int4", 2, 4, 2)
FORMATS: Dict[str, QuantFormat] = {"int8": INT8, "int4": INT4}
BY_ID: Dict[int, QuantFormat] = {f.fmt_id: f for f in FORMATS.values()}


class QuantError(ValueError):
    pass


def check_k(k: int):
    if k % QGROUP:
        raise QuantError(f"K={k} is not a multiple of the quantization group ({QGROUP})")


def get_format(name: str) -> QuantFormat:
    try:
        return FORMATS[name]
    except KeyError:
        raise QuantError(f"unknown quantized format {name!r} (supported: {', '.join(FORMATS)})") from None


# ---------------------------------------------------------------------------------------
# fp32 / fp16 helpers (llama.cpp computes in fp32)
# ---------------------------------------------------------------------------------------
_F = struct.Struct("<f")
_E = struct.Struct("<e")


def _f32(x: float) -> float:
    return _F.unpack(_F.pack(x))[0]


def _f16_bits(x: float) -> int:
    """fp32 -> fp16 bits, round to nearest even (GGML_FP32_TO_FP16). Scales never exceed
    the fp16 range for real weights; larger values raise."""
    return struct.unpack("<H", _E.pack(x))[0]


def _f16_val(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _roundf(x: float) -> int:
    """C roundf: half away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


# ---------------------------------------------------------------------------------------
# Quantize / dequantize one group (reference semantics)
# ---------------------------------------------------------------------------------------
def quantize_group_q8(x: Sequence[float]) -> Tuple[int, bytes]:
    amax = max(abs(v) for v in x)
    d = _f32(amax / 127.0)
    idd = _f32(1.0 / d) if d else 0.0
    q = bytes((_roundf(_f32(v * idd)) & 0xFF) for v in x)
    return _f16_bits(d), q


def quantize_group_q4(x: Sequence[float]) -> Tuple[int, bytes]:
    amax, mx = 0.0, 0.0
    for v in x:
        if abs(v) > amax:
            amax, mx = abs(v), v
    d = _f32(mx / -8.0)
    idd = _f32(1.0 / d) if d else 0.0
    q = []
    for v in x:
        t = _f32(_f32(v * idd) + 8.5)
        q.append(min(15, int(t)))  # (int8_t) truncation; t >= 0.5 here
    h = QGROUP // 2
    return _f16_bits(d), bytes(q[j] | (q[j + h] << 4) for j in range(h))


def dequantize_group(fmt: QuantFormat, d_bits: int, qs: bytes) -> List[float]:
    d = _f16_val(d_bits)
    if fmt is INT8:
        return [d * (b - 256 if b > 127 else b) for b in qs]
    lo = [d * ((b & 0xF) - 8) for b in qs]
    hi = [d * ((b >> 4) - 8) for b in qs]
    return lo + hi


# ---------------------------------------------------------------------------------------
# Whole matrices
# ---------------------------------------------------------------------------------------
@dataclass
class QuantMatrix:
    fmt: QuantFormat
    rows: int
    k: int
    data: bytes  # [rows][K * bits / 8]
    scales: bytes  # [rows][K / 32] fp16

    def __post_init__(self):
        if len(self.data) != self.fmt.data_bytes(self.rows, self.k):
            raise QuantError(f"data is {len(self.data)} bytes, expected {self.fmt.data_bytes(self.rows, self.k)}")
        if len(self.scales) != self.fmt.scale_bytes(self.rows, self.k):
            raise QuantError("scale array has the wrong size")

    @property
    def row_data_bytes(self) -> int:
        return self.k * self.fmt.bits // 8

    @property
    def row_scale_bytes(self) -> int:
        return self.k // QGROUP * 2

    def select_rows(self, order: Sequence[int]) -> "QuantMatrix":
        """A matrix made of the given rows (quantization is per row, so this is exact)."""
        rd, rs = self.row_data_bytes, self.row_scale_bytes
        data = b"".join(self.data[r * rd:(r + 1) * rd] for r in order)
        sc = b"".join(self.scales[r * rs:(r + 1) * rs] for r in order)
        return QuantMatrix(self.fmt, len(order), self.k, data, sc)

    def dequantize(self) -> List[float]:
        out: List[float] = []
        gb = self.fmt.group_bytes
        ng = self.k // QGROUP
        for r in range(self.rows):
            for g in range(ng):
                (dbits,) = struct.unpack_from("<H", self.scales, 2 * (r * ng + g))
                off = (r * ng + g) * gb
                out += dequantize_group(self.fmt, dbits, self.data[off:off + gb])
        return out


def _use_numpy() -> bool:
    if os.environ.get("MEGAKERNEL_NO_NUMPY"):
        return False
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def quantize(fmt: QuantFormat, values: Sequence[float], rows: int, k: int) -> QuantMatrix:
    """Quantize a row-major ``[rows][k]`` matrix."""
    check_k(k)
    if len(values) != rows * k:
        raise QuantError(f"{len(values)} values for a {rows}x{k} matrix")
    if _use_numpy() and rows * k >= 1 << 16:
        return _quantize_numpy(fmt, values, rows, k)
    qfun = quantize_group_q8 if fmt is INT8 else quantize_group_q4
    data = bytearray()
    sc = bytearray()
    for g in range(rows * k // QGROUP):
        d, q = qfun(values[g * QGROUP:(g + 1) * QGROUP])
        sc += struct.pack("<H", d)
        data += q
    return QuantMatrix(fmt, rows, k, bytes(data), bytes(sc))


def _quantize_numpy(fmt: QuantFormat, values, rows: int, k: int) -> QuantMatrix:  # pragma: no cover
    """Vectorized version of the reference quantizers. UNTESTED (numpy is not installed in
    the development environment); results may differ from the pure-Python path at exact
    rounding ties."""
    import numpy as np

    x = np.asarray(values, dtype=np.float32).reshape(-1, QGROUP)
    if fmt is INT8:
        amax = np.abs(x).max(axis=1)
        d = (amax / np.float32(127.0)).astype(np.float32)
        idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1), 0).astype(np.float32)
        v = x * idd[:, None]
        q = np.where(v >= 0, np.floor(v + 0.5), -np.floor(-v + 0.5)).astype(np.int8)
        data = q.tobytes()
    else:
        idx = np.abs(x).argmax(axis=1)
        mx = x[np.arange(x.shape[0]), idx]
        d = (mx / np.float32(-8.0)).astype(np.float32)
        idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1), 0).astype(np.float32)
        q = np.minimum(15, (x * idd[:, None] + np.float32(8.5)).astype(np.int8)).astype(np.uint8)
        data = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8).tobytes()
    return QuantMatrix(fmt, rows, k, data, d.astype(np.float16).tobytes())


def quant_dequant(fmt: QuantFormat, values: Sequence[float], rows: int, k: int) -> List[float]:
    """What the engine computes with after quantizing ``values`` (for references)."""
    return quantize(fmt, values, rows, k).dequantize()


# ---------------------------------------------------------------------------------------
# GGUF blocks <-> native layout
# ---------------------------------------------------------------------------------------
def repack_gguf_blocks(fmt: QuantFormat, raw: bytes, rows: int, k: int) -> QuantMatrix:
    """GGUF Q8_0 (34-byte blocks: fp16 d + 32 int8) or Q4_0 (18-byte blocks: fp16 d + 16
    nibble bytes) -> native data + scales. Pure byte moves (extended slicing, C speed)."""
    check_k(k)
    gb = fmt.group_bytes
    bb = 2 + gb
    nblk = rows * k // QGROUP
    if len(raw) != nblk * bb:
        raise QuantError(f"GGUF {fmt.name} tensor has {len(raw)} bytes, expected {nblk * bb}")
    raw = bytes(raw)
    sc = bytearray(2 * nblk)
    sc[0::2] = raw[0::bb]
    sc[1::2] = raw[1::bb]
    data = bytearray(gb * nblk)
    for j in range(gb):
        data[j::gb] = raw[2 + j::bb]
    return QuantMatrix(fmt, rows, k, bytes(data), bytes(sc))


def to_gguf_blocks(m: QuantMatrix) -> bytes:
    """Inverse of :func:`repack_gguf_blocks` (used to write test GGUF files)."""
    gb = m.fmt.group_bytes
    bb = 2 + gb
    nblk = m.rows * m.k // QGROUP
    raw = bytearray(bb * nblk)
    raw[0::bb] = m.scales[0::2]
    raw[1::bb] = m.scales[1::2]
    for j in range(gb):
        raw[2 + j::bb] = m.data[j::gb]
    return bytes(raw)


def dequantize_gguf(ggml_type: int, raw: bytes, rows: int, k: int) -> List[float]:
    fmt = {INT8.gguf_type: INT8, INT4.gguf_type: INT4}.get(ggml_type)
    if fmt is None:
        raise QuantError(f"cannot dequantize GGML type {ggml_type}")
    return repack_gguf_blocks(fmt, raw, rows, k).dequantize()


# ---------------------------------------------------------------------------------------
# Which matrices get which format
# ---------------------------------------------------------------------------------------
MATRIX_KINDS = ("qkv", "o", "gate", "up", "down", "lm_head")


@dataclass(frozen=True)
class QuantConfig:
    """Per-matrix storage format. ``None`` / "fp16" keeps fp16.

    ``QuantConfig.uniform("int4", lm_head="int8")`` is the usual choice: most bytes at 4.5
    bits, the LM head (which decides the token directly) at 8.5 bits. ``"source"`` keeps a
    GGUF tensor's own format (Q8_0/Q4_0 repacked, F16 stays fp16)."""

    qkv: Optional[str] = None
    o: Optional[str] = None
    gate: Optional[str] = None
    up: Optional[str] = None
    down: Optional[str] = None
    lm_head: Optional[str] = None

    @staticmethod
    def uniform(fmt: str, lm_head: Optional[str] = "same") -> "QuantConfig":
        lh = fmt if lm_head == "same" else lm_head
        return QuantConfig(fmt, fmt, fmt, fmt, fmt, lh)

    @staticmethod
    def source() -> "QuantConfig":
        return QuantConfig.uniform("source")

    def format_of(self, kind: str) -> Optional[str]:
        v = getattr(self, kind)
        return None if v in (None, "fp16") else v

    @property
    def any_quantized(self) -> bool:
        return any(self.format_of(k) for k in MATRIX_KINDS)

    def validate(self):
        for k in MATRIX_KINDS:
            v = self.format_of(k)
            if v is not None and v != "source":
                get_format(v)
        if self.format_of("gate") != self.format_of("up"):
            raise QuantError("gate and up must use the same format (one GATE_UP_SILU instruction streams both)")

    @property
    def dominant(self) -> str:
        """Format of the bulk of the bytes (for the scheduler's cost model)."""
        v = self.format_of("gate")
        return v if v in FORMATS else "fp16"
