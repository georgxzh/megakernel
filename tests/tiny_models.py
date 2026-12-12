"""Tiny random HF-format checkpoints (config.json + model.safetensors) for host-side tests.

Written into a directory inside the project (tests/tmpdir.py), standard library only.
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Dict

from megakernel.hf.config import layer_names
from megakernel.hf.safetensors import encode_floats, save_file, to_floats
from megakernel.quant import formats as qf
from megakernel.quant import gguf

QWEN2 = dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"], hidden_size=64, intermediate_size=128,
             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=320,
             rms_norm_eps=1e-6, rope_theta=1e6, max_position_embeddings=512, tie_word_embeddings=True,
             hidden_act="silu", eos_token_id=7, bos_token_id=1, torch_dtype="bfloat16")
QWEN3 = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], hidden_size=64, intermediate_size=96,
             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=200,
             rms_norm_eps=1e-6, rope_theta=1e6, max_position_embeddings=512, tie_word_embeddings=True,
             attention_bias=False, hidden_act="silu", eos_token_id=[5, 6], torch_dtype="bfloat16")
LLAMA = dict(model_type="llama", architectures=["LlamaForCausalLM"], hidden_size=48, intermediate_size=64,
             num_hidden_layers=3, num_attention_heads=6, num_key_value_heads=2, head_dim=8, vocab_size=150,
             rms_norm_eps=1e-5, rope_theta=5e5, max_position_embeddings=1024, tie_word_embeddings=False,
             attention_bias=False, mlp_bias=False, hidden_act="silu", eos_token_id=[3, 4], bos_token_id=2,
             rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                               original_max_position_embeddings=64),
             torch_dtype="bfloat16")
CONFIGS = {"qwen2": QWEN2, "qwen3": QWEN3, "llama": LLAMA}


def make_tensors(cfg: Dict, seed: int = 0, dtype: str = "BF16", scale: float = 1.0) -> Dict:
    rng = random.Random(seed)
    D, F = cfg["hidden_size"], cfg["intermediate_size"]
    H, G = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = cfg.get("head_dim") or D // H
    V, Lc = cfg["vocab_size"], cfg["num_hidden_layers"]
    out = {}

    def mat(name, rows, cols, s=None):
        sd = (s if s is not None else 1.0 / math.sqrt(cols)) * scale
        out[name] = (dtype, (rows, cols), encode_floats([rng.gauss(0.0, sd) for _ in range(rows * cols)], dtype))

    def vec(name, n, mean=1.0, sd=0.1):
        out[name] = (dtype, (n,), encode_floats([mean + rng.gauss(0.0, sd) for _ in range(n)], dtype))

    mat("model.embed_tokens.weight", V, D, 0.25)  # small, so tied models do not just echo the input
    if not cfg.get("tie_word_embeddings"):
        mat("lm_head.weight", V, D)
    vec("model.norm.weight", D)
    bias = cfg["model_type"] == "qwen2"
    for l in range(Lc):
        n = layer_names(l)
        mat(n.q, H * d, D)
        mat(n.k, G * d, D)
        mat(n.v, G * d, D)
        mat(n.o, D, H * d, 2.0 / math.sqrt(H * d))
        mat(n.gate, F, D)
        mat(n.up, F, D)
        mat(n.down, D, F, 2.0 / math.sqrt(F))
        vec(n.ln1, D)
        vec(n.ln2, D)
        if bias:
            vec(n.q_bias, H * d, 0.0, 0.2)
            vec(n.k_bias, G * d, 0.0, 0.2)
            vec(n.v_bias, G * d, 0.0, 0.2)
        if cfg["model_type"] == "qwen3":
            vec(n.q_norm, d)
            vec(n.k_norm, d)
    return out


def write_model(path: str, family: str, seed: int = 0, dtype: str = "BF16", **overrides) -> Dict:
    cfg = dict(CONFIGS[family])
    cfg.update(overrides)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    save_file(os.path.join(path, "model.safetensors"), make_tensors(cfg, seed, dtype), {"format": "pt"})
    return cfg


GGML_OF = {"F32": gguf.GGML_F32, "F16": gguf.GGML_F16, "Q8_0": gguf.GGML_Q8_0, "Q4_0": gguf.GGML_Q4_0}


def write_gguf_model(path: str, family: str, seed: int = 0, mtype: str = "Q8_0", embed_type: str = "F16",
                     out_type: str = None, types: Dict = None, **overrides) -> Dict:
    """The same random model as :func:`write_model`, written as one GGUF file the way
    llama.cpp's converter lays it out (names, metadata, llama q/k row permutation, 1-D norms
    in F32, matrices in ``mtype``; ``types`` overrides per GGUF tensor name)."""
    cfg = dict(CONFIGS[family])
    cfg.update(overrides)
    hf = make_tensors(cfg, seed)
    D, H, G = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = cfg.get("head_dim") or D // H
    L = cfg["num_hidden_layers"]
    names = gguf.gguf_name_map(L)
    arch = cfg["model_type"]
    a = arch + "."
    md = {"general.architecture": arch, a + "block_count": L, a + "embedding_length": D,
          a + "feed_forward_length": cfg["intermediate_size"], a + "attention.head_count": H,
          a + "attention.head_count_kv": G, a + "attention.key_length": d, a + "attention.value_length": d,
          a + "attention.layer_norm_rms_epsilon": float(cfg["rms_norm_eps"]),
          a + "rope.freq_base": float(cfg["rope_theta"]), a + "context_length": cfg["max_position_embeddings"]}
    eos = cfg["eos_token_id"]
    md["tokenizer.ggml.eos_token_id"] = eos if isinstance(eos, int) else eos[0]
    if isinstance(eos, list) and len(eos) > 1:
        md["tokenizer.ggml.eot_token_id"] = eos[1]
    tensors = {}
    perm = {}
    if arch == "llama":
        for l in range(L):
            n = layer_names(l)
            perm[n.q] = gguf.llama_qk_permute_order(H, d)
            perm[n.k] = gguf.llama_qk_permute_order(G, d)
    for hname, (dt, shape, raw) in hf.items():
        vals = to_floats(raw, dt)
        gname = names[hname]
        if len(shape) == 1:
            t = "F32"
        elif hname == "model.embed_tokens.weight":
            t = embed_type
        elif hname == "lm_head.weight":
            t = out_type or mtype
        else:
            t = mtype
        t = (types or {}).get(gname, t)
        if hname in perm:
            cols = shape[1]
            vals = [v for r in perm[hname] for v in vals[r * cols:(r + 1) * cols]]
        if t in ("F32", "F16"):
            data = encode_floats(vals, t)
        else:
            fmt = qf.INT8 if t == "Q8_0" else qf.INT4
            data = qf.to_gguf_blocks(qf.quantize(fmt, vals, shape[0], shape[1]))
        tensors[gname] = (GGML_OF[t], shape, data)
    if arch == "llama" and cfg.get("rope_scaling"):
        from megakernel.hf.config import rope_inv_freq
        base = rope_inv_freq(d, cfg["rope_theta"])
        scaled = rope_inv_freq(d, cfg["rope_theta"], cfg["rope_scaling"])
        tensors["rope_freqs.weight"] = (gguf.GGML_F32, (d // 2,), encode_floats([b / s for b, s in zip(base, scaled)], "F32"))
    gguf.write_gguf(path, md, tensors)
    return cfg
