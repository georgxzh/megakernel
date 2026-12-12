"""GGUF (v2/v3) reader and a small writer (standard library only, memory-mapped).

Supported tensor types: F32, F16, BF16, Q8_0, Q4_0. Q8_0/Q4_0 tensors repack into the
native int8/int4 layout without requantizing (``quant.formats.repack_gguf_blocks``). Other
types (Q4_K, Q6_K, ...) are refused with a hint; re-quantize the file with llama.cpp's
``llama-quantize --pure`` to get a pure Q4_0/Q8_0 file.

:class:`GgufSource` presents a GGUF model with **Hugging Face tensor names and conventions**
so the rest of the pipeline (packing, references) is shared with safetensors checkpoints:

* names are mapped (``blk.3.attn_q.weight`` -> ``model.layers.3.self_attn.q_proj.weight``);
* shapes are reported HF-style ``(rows, cols)`` (GGUF lists ``ne[0]`` = columns first);
* for ``llama``, llama.cpp's converter permutes the q/k rows of every head into GGML's
  interleaved-pair RoPE order. That order is exactly our pair-interleaved fused layout, but
  the packer expects HF order, so the rows are put back (``_unpermute``). **(verify** against
  a real llama.cpp-converted Llama-3.2 file: tests/unit/test_quant.py checks the round trip
  with our own writer only.**)** qwen2/qwen3 files use NEOX RoPE and are not permuted.
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..hf.config import EMBED, FINAL_NORM, LM_HEAD, ModelConfig, UnsupportedModel, layer_names, parse_config
from ..hf.safetensors import ConversionStats, encode_floats, to_floats, to_fp16_bytes
from .formats import INT4, INT8, QGROUP, QuantFormat, QuantMatrix, repack_gguf_blocks

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# GGML tensor types (ggml.h)
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0, GGML_BF16 = 0, 1, 2, 8, 30
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16"}
# (block elements, block bytes) of the types we read
_BLOCK = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_BF16: (1, 2), GGML_Q8_0: (32, 34), GGML_Q4_0: (32, 18)}

# GGUF metadata value types
(T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64) = range(13)
_SCALAR = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
           T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


class GgufError(ValueError):
    pass


@dataclass
class GgufTensor:
    name: str
    ne: Tuple[int, ...]  # GGML order: ne[0] = innermost (columns)
    ggml_type: int
    offset: int  # absolute file offset
    nbytes: int

    @property
    def shape(self) -> Tuple[int, ...]:
        """HF / row-major order (rows first)."""
        return tuple(reversed(self.ne))

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")


def _nbytes(ne: Sequence[int], t: int, name: str) -> int:
    if t not in _BLOCK:
        return -1
    be, bb = _BLOCK[t]
    n = 1
    for x in ne:
        n *= x
    if ne and ne[0] % be:
        raise GgufError(f"{name}: row length {ne[0]} is not a multiple of the {TYPE_NAMES[t]} block ({be})")
    return n // be * bb


class GgufFile:
    """A memory-mapped GGUF file: ``metadata`` (dict) and ``tensors`` (name -> GgufTensor)."""

    def __init__(self, path: str):
        self.path = path
        self._fh = open(path, "rb")
        size = os.fstat(self._fh.fileno()).st_size
        if size < 24:
            self._fh.close()
            raise GgufError(f"{path}: too small for a GGUF file")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._parse(size)
        except (struct.error, UnicodeDecodeError, IndexError) as e:
            self.close()
            raise GgufError(f"{path}: malformed GGUF ({e})") from None
        except GgufError:
            self.close()
            raise

    def _parse(self, size: int):
        mm = self._mm
        if mm[:4] != GGUF_MAGIC:
            raise GgufError(f"{self.path}: not a GGUF file (magic {bytes(mm[:4])!r})")
        self.version, n_t, n_kv = struct.unpack_from("<IQQ", mm, 4)
        if self.version not in (2, 3):
            raise GgufError(f"{self.path}: GGUF version {self.version} not supported (2 or 3)")
        if n_t > 1 << 20 or n_kv > 1 << 20:
            raise GgufError(f"{self.path}: implausible tensor/metadata counts")
        self._pos = 24
        self.metadata: Dict[str, Any] = {}
        for _ in range(n_kv):
            k = self._str()
            (t,) = self._unpack("<I")
            self.metadata[k] = self._value(t)
        align = int(self.metadata.get("general.alignment", DEFAULT_ALIGNMENT))
        if align <= 0 or align & (align - 1):
            raise GgufError(f"general.alignment={align} is not a power of two")
        infos = []
        for _ in range(n_t):
            name = self._str()
            (nd,) = self._unpack("<I")
            if nd > 4:
                raise GgufError(f"{name}: {nd} dimensions")
            ne = struct.unpack_from(f"<{nd}Q", mm, self._pos)
            self._pos += 8 * nd
            t, off = self._unpack("<IQ")
            infos.append((name, tuple(int(x) for x in ne), t, off))
        data_start = (self._pos + align - 1) // align * align
        self.tensors: Dict[str, GgufTensor] = {}
        for name, ne, t, off in infos:
            if name in self.tensors:
                raise GgufError(f"duplicate tensor {name}")
            nb = _nbytes(ne, t, name)
            a = data_start + off
            if off % align:
                raise GgufError(f"{name}: offset {off} not aligned to {align}")
            if nb >= 0 and a + nb > size:
                raise GgufError(f"{name}: data runs past the end of the file")
            self.tensors[name] = GgufTensor(name, ne, t, a, nb)

    # ---- low-level readers ----
    def _unpack(self, fmt: str):
        v = struct.unpack_from(fmt, self._mm, self._pos)
        self._pos += struct.calcsize(fmt)
        return v

    def _str(self) -> str:
        (n,) = self._unpack("<Q")
        if n > 1 << 24:
            raise GgufError("implausible string length")
        s = bytes(self._mm[self._pos:self._pos + n]).decode("utf-8")
        self._pos += n
        return s

    def _value(self, t: int):
        if t in _SCALAR:
            return self._unpack(_SCALAR[t])[0]
        if t == T_STR:
            return self._str()
        if t == T_ARR:
            et, n = self._unpack("<IQ")
            if n > 1 << 26:
                raise GgufError("implausible array length")
            if et in _SCALAR:
                f = _SCALAR[et]
                sz = struct.calcsize(f)
                vals = list(struct.unpack_from(f"<{n}{f[1]}", self._mm, self._pos))
                self._pos += sz * n
                return vals
            return [self._value(et) for _ in range(n)]
        raise GgufError(f"unknown metadata value type {t}")

    # ---- access ----
    def raw(self, name: str) -> memoryview:
        t = self.tensors[name]
        if t.nbytes < 0:
            raise UnsupportedModel(f"{name}: GGUF type {t.type_name} is not supported (F32/F16/BF16/Q8_0/Q4_0); "
                                   "re-quantize with `llama-quantize --pure` to Q4_0 or Q8_0")
        return memoryview(self._mm)[t.offset:t.offset + t.nbytes]

    def close(self):
        try:
            self._mm.close()
        finally:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


# ---------------------------------------------------------------------------------------
# HF view of a GGUF model
# ---------------------------------------------------------------------------------------
def gguf_name_map(n_layers: int) -> Dict[str, str]:
    """HF name -> GGUF name."""
    m = {EMBED: "token_embd.weight", FINAL_NORM: "output_norm.weight", LM_HEAD: "output.weight"}
    for l in range(n_layers):
        n = layer_names(l)
        b = f"blk.{l}."
        m.update({n.q: b + "attn_q.weight", n.k: b + "attn_k.weight", n.v: b + "attn_v.weight",
                  n.o: b + "attn_output.weight", n.gate: b + "ffn_gate.weight", n.up: b + "ffn_up.weight",
                  n.down: b + "ffn_down.weight", n.ln1: b + "attn_norm.weight", n.ln2: b + "ffn_norm.weight",
                  n.q_bias: b + "attn_q.bias", n.k_bias: b + "attn_k.bias", n.v_bias: b + "attn_v.bias",
                  n.q_norm: b + "attn_q_norm.weight", n.k_norm: b + "attn_k_norm.weight"})
    return m


def llama_qk_unpermute_order(n_heads: int, head_dim: int) -> List[int]:
    """order[hf_row] = GGUF row, undoing llama.cpp's ``permute`` (GGML interleaved RoPE):
    GGUF row h*d + 2i + j holds HF row h*d + j*d/2 + i."""
    d, h2 = head_dim, head_dim // 2
    out = []
    for h in range(n_heads):
        for r in range(d):
            j, i = divmod(r, h2)
            out.append(h * d + 2 * i + j)
    return out


def llama_qk_permute_order(n_heads: int, head_dim: int) -> List[int]:
    """order[gguf_row] = HF row (what llama.cpp's converter does; used to write test files)."""
    inv = llama_qk_unpermute_order(n_heads, head_dim)
    out = [0] * len(inv)
    for hf, g in enumerate(inv):
        out[g] = hf
    return out


@dataclass
class _Info:
    dtype: str
    shape: Tuple[int, ...]


def _mdget(md: Dict[str, Any], key: str, default=None):
    v = md.get(key, default)
    if v is None:
        raise GgufError(f"GGUF metadata {key!r} missing")
    return v


def gguf_model_config(g: GgufFile) -> ModelConfig:
    md = g.metadata
    arch = md.get("general.architecture")
    if arch not in ("qwen2", "qwen3", "llama"):
        raise UnsupportedModel(f"GGUF architecture {arch!r} is not supported (qwen2, qwen3, llama)")
    a = arch + "."
    L = int(_mdget(md, a + "block_count"))
    D = int(_mdget(md, a + "embedding_length"))
    H = int(_mdget(md, a + "attention.head_count"))
    G = int(md.get(a + "attention.head_count_kv", H))
    d = int(md.get(a + "attention.key_length", D // H))
    if int(md.get(a + "attention.value_length", d)) != d:
        raise UnsupportedModel("key_length != value_length is not supported")
    emb = g.tensors.get("token_embd.weight")
    if emb is None:
        raise GgufError("token_embd.weight missing")
    V = emb.shape[0]
    stype = md.get(a + "rope.scaling.type", "none")
    scaling = None
    if stype in ("linear", "yarn"):
        scaling = {"rope_type": stype, "factor": float(_mdget(md, a + "rope.scaling.factor"))}
        if stype == "yarn":
            scaling["original_max_position_embeddings"] = int(_mdget(md, a + "rope.scaling.original_context_length"))
            if a + "rope.scaling.attn_factor" in md:
                scaling["attention_factor"] = float(md[a + "rope.scaling.attn_factor"])
    elif stype not in ("none", None):
        raise UnsupportedModel(f"GGUF rope scaling type {stype!r} is not supported")
    cfg: Dict[str, Any] = dict(
        model_type=arch, hidden_size=D, intermediate_size=int(_mdget(md, a + "feed_forward_length")),
        num_hidden_layers=L, num_attention_heads=H, num_key_value_heads=G, head_dim=d, vocab_size=V,
        rms_norm_eps=float(md.get(a + "attention.layer_norm_rms_epsilon", 1e-6)),
        rope_theta=float(md.get(a + "rope.freq_base", 10000.0)),
        max_position_embeddings=int(md.get(a + "context_length", 4096)),
        tie_word_embeddings="output.weight" not in g.tensors,
        attention_bias="blk.0.attn_q.bias" in g.tensors, hidden_act="silu")
    if scaling:
        cfg["rope_scaling"] = scaling
    if "rope_freqs.weight" in g.tensors:
        if scaling:
            raise UnsupportedModel("both rope_freqs.weight and rope.scaling.type")
        t = g.tensors["rope_freqs.weight"]
        cfg["rope_scaling"] = {"rope_type": "factors",
                               "factors": to_floats(g.raw("rope_freqs.weight"), TYPE_NAMES[t.ggml_type])}
    eos: List[int] = []
    for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        if k in md and int(md[k]) not in eos:
            eos.append(int(md[k]))
    cfg["eos_token_id"] = eos
    if "tokenizer.ggml.bos_token_id" in md:
        cfg["bos_token_id"] = int(md["tokenizer.ggml.bos_token_id"])
    if arch == "qwen3" and "blk.0.attn_q_norm.weight" not in g.tensors:
        raise UnsupportedModel("qwen3 GGUF without attn_q_norm tensors")
    mc = parse_config(cfg)
    if mc.dims.qkv_bias != ("blk.0.attn_q.bias" in g.tensors):
        raise UnsupportedModel("q/k/v bias tensors do not match the architecture")
    return mc


class GgufSource:
    """TensorSource over a GGUF file, in HF names and conventions (see module docstring)."""

    def __init__(self, path: str):
        self.g = GgufFile(path)
        try:
            self.mc = gguf_model_config(self.g)
        except Exception:
            self.g.close()
            raise
        m = self.mc.dims
        self._map = gguf_name_map(m.n_layers)
        self._rows_order: Dict[str, List[int]] = {}
        if self.mc.family == "llama":
            qo = llama_qk_unpermute_order(m.n_heads, m.head_dim)
            ko = llama_qk_unpermute_order(m.n_kv_heads, m.head_dim)
            for l in range(m.n_layers):
                n = layer_names(l)
                self._rows_order[n.q] = qo
                self._rows_order[n.k] = ko
                self._rows_order[n.q_bias] = qo
                self._rows_order[n.k_bias] = ko

    def _t(self, name: str) -> GgufTensor:
        gn = self._map.get(name)
        if gn is None or gn not in self.g.tensors:
            raise KeyError(name)
        return self.g.tensors[gn]

    def __contains__(self, name: str) -> bool:
        gn = self._map.get(name)
        return gn is not None and gn in self.g.tensors

    def names(self) -> List[str]:
        return sorted(n for n in self._map if n in self)

    def info(self, name: str) -> _Info:
        t = self._t(name)
        return _Info(t.type_name, t.shape)

    def source_format(self, name: str) -> Optional[str]:
        t = self._t(name).ggml_type
        return "int8" if t == GGML_Q8_0 else "int4" if t == GGML_Q4_0 else None

    def _reorder(self, name: str, rows_bytes: bytes, row_bytes: int) -> bytes:
        order = self._rows_order.get(name)
        if order is None:
            return rows_bytes
        if len(order) * row_bytes != len(rows_bytes):  # 1-D bias: one "row" per element
            raise GgufError(f"{name}: cannot reorder rows")
        return b"".join(rows_bytes[r * row_bytes:(r + 1) * row_bytes] for r in order)

    def floats(self, name: str) -> List[float]:
        t = self._t(name)
        cols = t.ne[0]
        if t.ggml_type in (GGML_Q8_0, GGML_Q4_0):
            qm = self.native_quant(name, INT8 if t.ggml_type == GGML_Q8_0 else INT4)
            return qm.dequantize()
        if t.ggml_type not in (GGML_F32, GGML_F16, GGML_BF16):
            self.g.raw(t.name)  # raises UnsupportedModel with the hint
        es = _BLOCK[t.ggml_type][1]
        raw = bytes(self.g.raw(t.name))
        row_bytes = cols * es if len(t.shape) == 2 else es
        return to_floats(self._reorder(name, raw, row_bytes), t.type_name)

    def fp16_bytes(self, name: str, stats: Optional[ConversionStats] = None) -> bytes:
        t = self._t(name)
        if t.ggml_type in (GGML_F32, GGML_F16, GGML_BF16):
            es = _BLOCK[t.ggml_type][1]
            row_bytes = t.ne[0] * es if len(t.shape) == 2 else es
            raw = self._reorder(name, bytes(self.g.raw(t.name)), row_bytes)
            return to_fp16_bytes(raw, t.type_name, stats, name)
        vals = self.floats(name)
        return to_fp16_bytes(encode_floats(vals, "F32"), "F32", stats, name)

    def native_quant(self, name: str, fmt: QuantFormat) -> Optional[QuantMatrix]:
        t = self._t(name)
        if t.ggml_type != fmt.gguf_type or len(t.shape) != 2:
            return None
        rows, k = t.shape
        if k % QGROUP:
            return None
        qm = repack_gguf_blocks(fmt, bytes(self.g.raw(t.name)), rows, k)
        order = self._rows_order.get(name)
        return qm.select_rows(order) if order else qm

    def close(self):
        self.g.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def open_gguf(path: str) -> Tuple[ModelConfig, GgufSource]:
    src = GgufSource(path)
    return src.mc, src


# ---------------------------------------------------------------------------------------
# Writer (tests, small models)
# ---------------------------------------------------------------------------------------
def _enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _enc_value(v) -> Tuple[int, bytes]:
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int) and v[0] in range(13):
        t, x = v
        if t in _SCALAR:
            return t, struct.pack(_SCALAR[t], x)
        if t == T_STR:
            return t, _enc_str(x)
        if t == T_ARR:
            raise GgufError("give arrays as Python lists")
    if isinstance(v, bool):
        return T_BOOL, struct.pack("<?", v)
    if isinstance(v, int):
        return (T_U32, struct.pack("<I", v)) if 0 <= v < 1 << 32 else (T_I64, struct.pack("<q", v))
    if isinstance(v, float):
        return T_F32, struct.pack("<f", v)
    if isinstance(v, str):
        return T_STR, _enc_str(v)
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            return T_ARR, struct.pack("<IQ", T_STR, len(v)) + b"".join(_enc_str(x) for x in v)
        if all(isinstance(x, int) for x in v):
            return T_ARR, struct.pack("<IQ", T_I32, len(v)) + struct.pack(f"<{len(v)}i", *v)
        if all(isinstance(x, float) for x in v):
            return T_ARR, struct.pack("<IQ", T_F32, len(v)) + struct.pack(f"<{len(v)}f", *v)
    raise GgufError(f"cannot encode metadata value {v!r}")


def write_gguf(path: str, metadata: Dict[str, Any], tensors: Dict[str, Tuple[int, Tuple[int, ...], bytes]],
               version: int = 3, alignment: int = DEFAULT_ALIGNMENT):
    """``tensors``: GGUF name -> (ggml type, HF shape (rows, cols) or (n,), raw bytes)."""
    md = dict(metadata)
    if alignment != DEFAULT_ALIGNMENT:
        md["general.alignment"] = (T_U32, alignment)
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", version, len(tensors), len(md)))
    for k, v in md.items():
        t, b = _enc_value(v)
        head += _enc_str(k) + struct.pack("<I", t) + b
    off = 0
    blobs = []
    for name, (t, shape, raw) in tensors.items():
        ne = tuple(reversed(shape))
        nb = _nbytes(ne, t, name)
        if nb >= 0 and nb != len(raw):
            raise GgufError(f"{name}: {len(raw)} bytes, expected {nb}")
        head += _enc_str(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        head += struct.pack("<IQ", t, off)
        blobs.append((off, raw))
        off = (off + len(raw) + alignment - 1) // alignment * alignment
    start = (len(head) + alignment - 1) // alignment * alignment
    with open(path, "wb") as fh:
        fh.write(head)
        fh.write(b"\0" * (start - len(head)))
        pos = 0
        for o, raw in blobs:
            fh.write(b"\0" * (o - pos))
            fh.write(raw)
            pos = o + len(raw)
