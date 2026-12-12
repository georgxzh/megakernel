"""Hugging Face ``config.json`` -> what the engine needs (standard library only).

Supported families (DESIGN §17): ``qwen2`` (Qwen2.5: q/k/v bias), ``qwen3`` (q/k RMSNorm,
explicit ``head_dim``) and ``llama`` (Llama-3.2, ``llama3`` RoPE frequency scaling). Anything
else, or an unsupported feature of these (sliding-window attention, dynamic RoPE,
non-SiLU activations), is refused with a clear message instead of silently producing wrong
outputs.
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..sched.config import ModelDims

SUPPORTED = ("qwen2", "qwen3", "llama")


class UnsupportedModel(ValueError):
    pass


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


@dataclass(frozen=True)
class ModelConfig:
    family: str
    dims: ModelDims
    rms_eps: float
    rope_theta: float
    rope_scaling: Optional[Dict[str, Any]]
    max_position_embeddings: int
    tie_word_embeddings: bool
    bos_token_id: Optional[int]
    eos_token_ids: Tuple[int, ...]
    torch_dtype: str = "bfloat16"
    generation: Dict[str, Any] = field(default_factory=dict, compare=False)  # generation_config.json

    @property
    def attn_scale(self) -> float:
        """Softmax scale. YaRN multiplies cos and sin by an attention factor m, so q and k
        both carry m and every logit carries m^2: it is folded in here (exact up to the fp16
        rounding of the cached keys)."""
        m = rope_attention_factor(self.rope_scaling)
        return m * m / math.sqrt(self.dims.head_dim)

    def inv_freq(self) -> List[float]:
        """RoPE inverse frequencies (fp32 values), including Llama-3 scaling."""
        return rope_inv_freq(self.dims.head_dim, self.rope_theta, self.rope_scaling)


ROPE_KINDS = (None, "default", "linear", "llama3", "yarn", "factors")


def _rope_kind(scaling: Optional[Mapping[str, Any]]):
    return scaling.get("rope_type", scaling.get("type")) if scaling else None


def rope_attention_factor(scaling: Optional[Mapping[str, Any]]) -> float:
    """YaRN's cos/sin multiplier (HF ``_compute_yarn_parameters``); 1 for other kinds."""
    if _rope_kind(scaling) != "yarn":
        return 1.0
    if scaling.get("attention_factor") is not None:
        return float(scaling["attention_factor"])
    factor = float(scaling["factor"])

    def get_mscale(scale: float, m: float = 1.0) -> float:
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    ms, msa = scaling.get("mscale"), scaling.get("mscale_all_dim")
    if ms and msa:
        return get_mscale(factor, float(ms)) / get_mscale(factor, float(msa))
    return get_mscale(factor)


def rope_inv_freq(head_dim: int, theta: float, scaling: Optional[Mapping[str, Any]] = None) -> List[float]:
    """HF ``_compute_default_rope_parameters`` / ``_linear_`` / ``_llama3_`` / ``_yarn_parameters``,
    rounded to fp32.

    HF evaluates these formulas in float32 torch ops; we evaluate in double and round once, so
    individual values may differ from HF by an ulp (an angle error far below fp16 resolution
    of the rotated q/k)."""
    d = head_dim
    inv = [1.0 / (theta ** (2 * i / d)) for i in range(d // 2)]
    kind = _rope_kind(scaling)
    if kind in (None, "default"):
        pass
    elif kind == "linear":
        inv = [f / float(scaling["factor"]) for f in inv]
    elif kind == "yarn":
        # Static YaRN (Qwen2.5 / Qwen3 long-context configs). The factor comes from
        # rope_scaling; the correction range from original_max_position_embeddings (verify
        # against the transformers version used for comparison: newer releases derive the
        # attention factor from max_position_embeddings / original_max_position_embeddings).
        factor = float(scaling["factor"])
        old = float(scaling.get("original_max_position_embeddings") or 4096)
        beta_fast = float(scaling.get("beta_fast") or 32)
        beta_slow = float(scaling.get("beta_slow") or 1)
        truncate = scaling.get("truncate", True)

        def corr_dim(rot: float) -> float:
            return (d * math.log(old / (rot * 2 * math.pi))) / (2 * math.log(theta))

        lo, hi = corr_dim(beta_fast), corr_dim(beta_slow)
        if truncate:
            lo, hi = math.floor(lo), math.ceil(hi)
        lo, hi = max(lo, 0), min(hi, d - 1)
        if lo == hi:
            hi += 0.001
        out = []
        for i, f in enumerate(inv):
            ramp = min(1.0, max(0.0, (i - lo) / (hi - lo)))
            extrap = 1.0 - ramp  # share of the original (extrapolated) frequency
            out.append((f / factor) * (1 - extrap) + f * extrap)
        inv = out
    elif kind == "llama3":
        factor = float(scaling["factor"])
        lo = float(scaling["low_freq_factor"])
        hi = float(scaling["high_freq_factor"])
        old = float(scaling["original_max_position_embeddings"])
        lo_wl, hi_wl = old / lo, old / hi
        out = []
        for f in inv:
            wl = 2 * math.pi / f
            if wl < hi_wl:
                out.append(f)
            elif wl > lo_wl:
                out.append(f / factor)
            else:
                smooth = (old / wl - lo) / (hi - lo)
                out.append((1 - smooth) * f / factor + smooth * f)
        inv = out
    elif kind == "factors":
        # Per-frequency divisors, as GGUF files store Llama-3 scaling (tensor rope_freqs.weight).
        fac = [float(x) for x in scaling["factors"]]
        if len(fac) != len(inv):
            raise UnsupportedModel(f"rope factors: {len(fac)} values for head_dim {d}")
        inv = [f / g for f, g in zip(inv, fac)]
    else:
        raise UnsupportedModel(f"RoPE scaling {kind!r} is not supported (default, linear, llama3, yarn)")
    return [_f32(x) for x in inv]


def parse_config(cfg: Mapping[str, Any], generation: Optional[Mapping[str, Any]] = None) -> ModelConfig:
    mt = cfg.get("model_type")
    if mt not in SUPPORTED:
        raise UnsupportedModel(f"model_type {mt!r} is not supported (supported: {', '.join(SUPPORTED)})")
    act = cfg.get("hidden_act", "silu")
    if act != "silu":
        raise UnsupportedModel(f"hidden_act {act!r} is not supported (SiLU only)")
    if cfg.get("use_sliding_window"):
        raise UnsupportedModel("sliding-window attention is not supported")
    if cfg.get("mlp_bias"):
        raise UnsupportedModel("MLP biases are not supported")
    D = int(cfg["hidden_size"])
    H = int(cfg["num_attention_heads"])
    G = int(cfg.get("num_key_value_heads") or H)
    d = int(cfg.get("head_dim") or D // H)
    if mt == "qwen2":
        qkv_bias = True  # Qwen2 always has q/k/v biases (no config key)
        if cfg.get("attention_bias") is False:
            qkv_bias = False
        qk_norm = False
    elif mt == "qwen3":
        qkv_bias = bool(cfg.get("attention_bias", False))
        qk_norm = True
    else:
        qkv_bias = bool(cfg.get("attention_bias", False))
        qk_norm = False
    try:
        dims = ModelDims(int(cfg["num_hidden_layers"]), D, H, G, d, int(cfg["intermediate_size"]),
                         int(cfg["vocab_size"]), qkv_bias, qk_norm)
    except ValueError as e:
        raise UnsupportedModel(f"model shape not supported by this kernel build: {e}") from None
    eos = cfg.get("eos_token_id")
    gen = dict(generation or {})
    geos = gen.get("eos_token_id")
    ids: List[int] = []
    for v in (eos, geos):
        if isinstance(v, int):
            v = [v]
        for x in v or []:
            if int(x) not in ids:
                ids.append(int(x))
    scaling = cfg.get("rope_scaling")
    if scaling and _rope_kind(scaling) not in ROPE_KINDS:
        raise UnsupportedModel(f"rope_scaling {scaling!r} is not supported")
    mc = ModelConfig(
        family=mt, dims=dims, rms_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)), rope_scaling=dict(scaling) if scaling else None,
        max_position_embeddings=int(cfg.get("max_position_embeddings", 4096)),
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        bos_token_id=cfg.get("bos_token_id"), eos_token_ids=tuple(ids),
        torch_dtype=str(cfg.get("torch_dtype", "bfloat16")), generation=gen)
    mc.inv_freq()  # validates the RoPE settings
    return mc


def load_config(model_dir: str) -> ModelConfig:
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    gen = None
    gpath = os.path.join(model_dir, "generation_config.json")
    if os.path.isfile(gpath):
        with open(gpath, encoding="utf-8") as fh:
            gen = json.load(fh)
    return parse_config(cfg, gen)


# ----------------------------------------------------------------------------------------
# Tensor names (HF layout, shared by the three families)
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerNames:
    q: str
    k: str
    v: str
    o: str
    gate: str
    up: str
    down: str
    ln1: str
    ln2: str
    q_bias: str
    k_bias: str
    v_bias: str
    q_norm: str
    k_norm: str


def layer_names(l: int) -> LayerNames:
    p = f"model.layers.{l}."
    a = p + "self_attn."
    return LayerNames(
        q=a + "q_proj.weight", k=a + "k_proj.weight", v=a + "v_proj.weight", o=a + "o_proj.weight",
        gate=p + "mlp.gate_proj.weight", up=p + "mlp.up_proj.weight", down=p + "mlp.down_proj.weight",
        ln1=p + "input_layernorm.weight", ln2=p + "post_attention_layernorm.weight",
        q_bias=a + "q_proj.bias", k_bias=a + "k_proj.bias", v_bias=a + "v_proj.bias",
        q_norm=a + "q_norm.weight", k_norm=a + "k_norm.weight")


EMBED = "model.embed_tokens.weight"
FINAL_NORM = "model.norm.weight"
LM_HEAD = "lm_head.weight"


def expected_shapes(mc: ModelConfig) -> Dict[str, Tuple[int, ...]]:
    """Every tensor the engine reads, with its HF shape. ``lm_head`` only if untied."""
    m = mc.dims
    D, F, d, H, G, V = m.hidden, m.intermediate, m.head_dim, m.n_heads, m.n_kv_heads, m.vocab
    out: Dict[str, Tuple[int, ...]] = {EMBED: (V, D), FINAL_NORM: (D,)}
    if not mc.tie_word_embeddings:
        out[LM_HEAD] = (V, D)
    for l in range(m.n_layers):
        n = layer_names(l)
        out.update({n.q: (H * d, D), n.k: (G * d, D), n.v: (G * d, D), n.o: (D, H * d),
                    n.gate: (F, D), n.up: (F, D), n.down: (D, F), n.ln1: (D,), n.ln2: (D,)})
        if m.qkv_bias:
            out.update({n.q_bias: (H * d,), n.k_bias: (G * d,), n.v_bias: (G * d,)})
        if m.qk_norm:
            out.update({n.q_norm: (d,), n.k_norm: (d,)})
    return out
