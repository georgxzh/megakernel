"""Reader and writer for the safetensors format, standard library only.

Format: an 8-byte little-endian header length N, N bytes of JSON
``{name: {"dtype", "shape", "data_offsets": [begin, end]}, "__metadata__": {...}}``, then the
tensor data (offsets are relative to the end of the header). Files are memory-mapped
read-only, so opening a multi-GB checkpoint costs nothing until a tensor is read.

Conversion to fp16 (what the fp16 kernel consumes) is exact for every bf16 value inside the
fp16 range, rounds to nearest-even below it (fp16 subnormals), and *saturates* at +-65504
above it (counted in :attr:`ConversionStats`). It is table-driven; when NumPy happens to be
importable the same table is applied with NumPy (identical results, much faster). The
standard-library path is the one the tests cover.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
from array import array
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DTYPE_SIZES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "BOOL": 1, "U16": 2, "U32": 4, "U64": 8, "F8_E4M3": 1, "F8_E5M2": 1,
}
FLOAT_DTYPES = ("F64", "F32", "F16", "BF16")
MAX_HEADER = 100 * 1024 * 1024
FP16_MAX = 65504.0


class SafetensorsError(ValueError):
    pass


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    begin: int  # absolute byte offset in the file
    end: int

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


class SafetensorsFile:
    """One ``.safetensors`` file. Use as a context manager or call :meth:`close`."""

    def __init__(self, path: str):
        self.path = path
        self._mm = None
        self._fh = open(path, "rb")
        try:
            self._parse()
        except BaseException:
            self._fh.close()  # a rejected file must not stay open
            raise

    def _parse(self):
        path = self.path
        size = os.fstat(self._fh.fileno()).st_size
        if size < 8:
            raise SafetensorsError(f"{path}: file too small")
        (n,) = struct.unpack("<Q", self._fh.read(8))
        if n > MAX_HEADER or 8 + n > size:
            raise SafetensorsError(f"{path}: bad header length {n}")
        try:
            header = json.loads(self._fh.read(n).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SafetensorsError(f"{path}: header is not valid JSON ({e})") from None
        if not isinstance(header, dict):
            raise SafetensorsError(f"{path}: header is not a JSON object")
        self.metadata: Dict[str, str] = header.pop("__metadata__", None) or {}
        data_start = 8 + n
        self.tensors: Dict[str, TensorInfo] = {}
        spans = []
        for name, meta in header.items():
            try:
                dtype, shape, (b, e) = meta["dtype"], tuple(int(x) for x in meta["shape"]), meta["data_offsets"]
            except (KeyError, TypeError, ValueError):
                raise SafetensorsError(f"{path}: malformed entry for {name!r}") from None
            if dtype not in DTYPE_SIZES:
                raise SafetensorsError(f"{path}: {name}: unsupported dtype {dtype}")
            info = TensorInfo(name, dtype, shape, data_start + int(b), data_start + int(e))
            if not data_start <= info.begin <= info.end <= size:
                raise SafetensorsError(f"{path}: {name}: data offsets out of range")
            if info.nbytes != info.numel * DTYPE_SIZES[dtype]:
                raise SafetensorsError(f"{path}: {name}: {info.nbytes} bytes for shape {shape} {dtype}")
            self.tensors[name] = info
            spans.append((info.begin, info.end, name))
        spans.sort()
        for (b0, e0, n0), (b1, e1, n1) in zip(spans, spans[1:]):
            if b1 < e0:
                raise SafetensorsError(f"{path}: tensors {n0} and {n1} overlap")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ) if size else None

    def raw(self, name: str) -> memoryview:
        info = self.tensors[name]
        return memoryview(self._mm)[info.begin:info.end]

    def close(self):
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Checkpoint:
    """All tensors of a model directory: ``model.safetensors`` or a sharded set described by
    ``model.safetensors.index.json``. Duplicate names across shards are an error."""

    def __init__(self, paths: Sequence[str]):
        self.files: List[SafetensorsFile] = []
        try:
            for p in paths:
                self.files.append(SafetensorsFile(p))
            self._where: Dict[str, SafetensorsFile] = {}
            for f in self.files:
                for name in f.tensors:
                    if name in self._where:
                        raise SafetensorsError(f"tensor {name} appears in {self._where[name].path} and {f.path}")
                    self._where[name] = f
        except BaseException:
            for f in self.files:
                f.close()
            raise

    @staticmethod
    def open(path: str) -> "Checkpoint":
        if os.path.isfile(path):
            return Checkpoint([path])
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding="utf-8") as fh:
                wm = json.load(fh).get("weight_map", {})
            shards = sorted(set(wm.values()))
            return Checkpoint([os.path.join(path, s) for s in shards])
        single = os.path.join(path, "model.safetensors")
        if os.path.isfile(single):
            return Checkpoint([single])
        raise FileNotFoundError(f"no model.safetensors(.index.json) in {path}")

    def names(self) -> List[str]:
        return sorted(self._where)

    def __contains__(self, name: str) -> bool:
        return name in self._where

    def info(self, name: str) -> TensorInfo:
        try:
            return self._where[name].tensors[name]
        except KeyError:
            raise KeyError(f"tensor {name!r} not in checkpoint") from None

    def raw(self, name: str) -> memoryview:
        self.info(name)
        return self._where[name].raw(name)

    def fp16_bytes(self, name: str, stats: Optional["ConversionStats"] = None) -> bytes:
        info = self.info(name)
        return to_fp16_bytes(self.raw(name), info.dtype, stats, name)

    def floats(self, name: str) -> List[float]:
        info = self.info(name)
        return to_floats(self.raw(name), info.dtype)

    def close(self):
        for f in self.files:
            f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------------------------
# dtype conversion
# ----------------------------------------------------------------------------------------


@dataclass
class ConversionStats:
    saturated: Dict[str, int] = field(default_factory=dict)  # tensor -> values clamped to +-65504
    flushed: Dict[str, int] = field(default_factory=dict)  # tensor -> nonzero values that became 0

    def note(self, name: str, sat: int, flush: int):
        if sat:
            self.saturated[name] = self.saturated.get(name, 0) + sat
        if flush:
            self.flushed[name] = self.flushed.get(name, 0) + flush


def f32_to_f16_bits(x: float) -> Tuple[int, bool, bool]:
    """fp16 bit pattern of x (round to nearest even, saturating). Returns (bits, saturated, flushed)."""
    if math.isnan(x):
        return 0x7E00, False, False
    if math.isinf(x):
        return (0xFC00 if x < 0 else 0x7C00), False, False
    sat = abs(x) > FP16_MAX
    if sat:
        x = math.copysign(FP16_MAX, x)
    try:
        (bits,) = struct.unpack("<H", struct.pack("<e", x))
    except OverflowError:  # rounds up past 65504 (x in (65504, 65520))
        bits, sat = (0xFBFF if x < 0 else 0x7BFF), True
    flushed = x != 0.0 and (bits & 0x7FFF) == 0
    return bits, sat, flushed


_BF16_TABLE: Optional[array] = None
_BF16_FLAGS: Optional[bytearray] = None  # bit 0: saturated, bit 1: flushed


def _bf16_table() -> Tuple[array, bytearray]:
    global _BF16_TABLE, _BF16_FLAGS
    if _BF16_TABLE is None:
        tab = array("H", bytes(2 * 65536))
        flags = bytearray(65536)
        for b in range(65536):
            (x,) = struct.unpack("<f", struct.pack("<I", b << 16))
            bits, sat, fl = f32_to_f16_bits(x)
            tab[b] = bits
            flags[b] = int(sat) | (int(fl) << 1)
        _BF16_TABLE, _BF16_FLAGS = tab, flags
    return _BF16_TABLE, _BF16_FLAGS


def _numpy():
    if os.environ.get("MEGAKERNEL_NO_NUMPY"):
        return None
    try:
        import numpy  # optional accelerator; never required
        return numpy
    except Exception:  # pragma: no cover - environment dependent
        return None


def to_fp16_bytes(buf, dtype: str, stats: Optional[ConversionStats] = None, name: str = "?") -> bytes:
    """Convert a little-endian tensor buffer to little-endian fp16 bytes."""
    if dtype == "F16":
        return bytes(buf)
    if dtype == "BF16":
        tab, flags = _bf16_table()
        np = _numpy()
        if np is not None:  # pragma: no cover - not exercised by the stdlib test suite
            src = np.frombuffer(buf, dtype="<u2")
            out = np.frombuffer(tab.tobytes(), dtype="<u2")[src]
            if stats is not None:
                f = np.frombuffer(bytes(flags), dtype=np.uint8)[src]
                stats.note(name, int((f & 1).sum()), int((f >> 1).sum()))
            return out.astype("<u2").tobytes()
        src = array("H")
        src.frombytes(bytes(buf))
        if struct.pack("=H", 1) != b"\x01\x00":  # pragma: no cover - big-endian host
            src.byteswap()
        out = array("H", map(tab.__getitem__, src))
        if stats is not None:
            fl = bytes(map(flags.__getitem__, src))
            stats.note(name, sum(1 for v in fl if v & 1), sum(1 for v in fl if v & 2))
        if struct.pack("=H", 1) != b"\x01\x00":  # pragma: no cover
            out.byteswap()
        return out.tobytes()
    if dtype in ("F32", "F64"):
        fmt = "f" if dtype == "F32" else "d"
        n = len(buf) // struct.calcsize(fmt)
        vals = struct.unpack(f"<{n}{fmt}", bytes(buf))
        out = array("H", bytes(2 * n))
        sat = fl = 0
        for i, x in enumerate(vals):
            out[i], s, f = f32_to_f16_bits(x)
            sat += s
            fl += f
        if stats is not None:
            stats.note(name, sat, fl)
        return out.tobytes()
    raise SafetensorsError(f"cannot convert {dtype} to fp16")


def to_floats(buf, dtype: str) -> List[float]:
    """Decode a float tensor to Python floats (small tensors / tests only)."""
    b = bytes(buf)
    if dtype == "F16":
        return list(struct.unpack(f"<{len(b) // 2}e", b))
    if dtype == "BF16":
        n = len(b) // 2
        hs = struct.unpack(f"<{n}H", b)
        return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *(h << 16 for h in hs))))
    if dtype == "F32":
        return list(struct.unpack(f"<{len(b) // 4}f", b))
    if dtype == "F64":
        return list(struct.unpack(f"<{len(b) // 8}d", b))
    raise SafetensorsError(f"{dtype} is not a float dtype")


def encode_floats(values: Iterable[float], dtype: str) -> bytes:
    vals = list(values)
    if dtype == "F16":
        return struct.pack(f"<{len(vals)}e", *vals)
    if dtype == "F32":
        return struct.pack(f"<{len(vals)}f", *vals)
    if dtype == "F64":
        return struct.pack(f"<{len(vals)}d", *vals)
    if dtype == "BF16":  # round to nearest even from fp32
        out = []
        for x in vals:
            (u,) = struct.unpack("<I", struct.pack("<f", x))
            if (u & 0x7F800000) == 0x7F800000 and (u & 0x7FFFFF):
                out.append(0x7FC0)
                continue
            u += 0x7FFF + ((u >> 16) & 1)
            out.append((u >> 16) & 0xFFFF)
        return struct.pack(f"<{len(out)}H", *out)
    raise SafetensorsError(f"cannot encode {dtype}")


# ----------------------------------------------------------------------------------------
# writer (tests, and caches of converted weights in later phases)
# ----------------------------------------------------------------------------------------


def save_file(path: str, tensors: Mapping[str, Tuple[str, Sequence[int], bytes]],
              metadata: Optional[Mapping[str, str]] = None, align: int = 8) -> None:
    """Write ``{name: (dtype, shape, data)}`` as a safetensors file (sorted by name)."""
    header: Dict[str, object] = {}
    off = 0
    order = sorted(tensors)
    for name in order:
        dtype, shape, data = tensors[name]
        n = 1
        for s in shape:
            n *= int(s)
        if len(data) != n * DTYPE_SIZES[dtype]:
            raise SafetensorsError(f"{name}: {len(data)} bytes for shape {tuple(shape)} {dtype}")
        header[name] = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [off, off + len(data)]}
        off += len(data)
    if metadata:
        header["__metadata__"] = dict(metadata)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % align)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for name in order:
            fh.write(tensors[name][2])
    os.replace(tmp, path)
