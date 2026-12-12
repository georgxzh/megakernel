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
from megakernel.hf.safetensors import encode_floats, save_file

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
