"""A plain-Python (double precision) forward pass in the *Hugging Face* convention.

It reads the original HF tensors by name (no fused QKV, no pair-interleaving, rotate_half
RoPE, ``repeat_kv`` GQA, causal softmax) and so is written independently of the kernel
layout. The test suite compares the engine running on the emulator against it, which checks
weight packing, the RoPE row permutation, KV-cache layout, residual parity and the sampling
path end to end, on tiny random models.

Only for tiny models: it is pure Python. Use ``reference/torch_ref.py`` for real ones.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from ..hf.config import EMBED, FINAL_NORM, LM_HEAD, ModelConfig, layer_names
from ..quant.formats import QuantConfig, get_format, quant_dequant


def _rows(flat: Sequence[float], cols: int) -> List[List[float]]:
    return [list(flat[r * cols:(r + 1) * cols]) for r in range(len(flat) // cols)]


def _mv(W: List[List[float]], x: Sequence[float]) -> List[float]:
    return [math.fsum(a * b for a, b in zip(row, x)) for row in W]


def _rms(x: Sequence[float], w: Sequence[float], eps: float) -> List[float]:
    inv = 1.0 / math.sqrt(math.fsum(v * v for v in x) / len(x) + eps)
    return [v * inv * wi for v, wi in zip(x, w)]


class PyReference:
    def __init__(self, mc: ModelConfig, src, fp16_weights: bool = True, quant: Optional[QuantConfig] = None):
        """``src``: an object with ``floats(name)`` (hf.Checkpoint). With ``fp16_weights``
        the weights are first rounded to fp16, like the engine stores them. With ``quant``,
        each matrix the engine would quantize is quantized and dequantized the same way
        (``"source"`` keeps the source values: a GGUF tensor's floats are already dequantized)."""
        import struct

        self.mc = mc
        m = mc.dims
        self.D, self.H, self.G, self.d, self.F, self.V = m.hidden, m.n_heads, m.n_kv_heads, m.head_dim, \
            m.intermediate, m.vocab

        def get(name: str) -> List[float]:
            v = src.floats(name)
            if fp16_weights:
                v = list(struct.unpack(f"<{len(v)}e", struct.pack(f"<{len(v)}e", *v)))
            return v

        def mat(name: str, kind: str, cols: int) -> List[List[float]]:
            f = quant.format_of(kind) if quant else None
            if f is None:
                return _rows(get(name), cols)
            v = src.floats(name)
            if f != "source":
                v = quant_dequant(get_format(f), v, len(v) // cols, cols)
            return _rows(v, cols)

        D = self.D
        self.embed = _rows(get(EMBED), D)
        lm_q = quant.format_of("lm_head") if quant else None
        if mc.tie_word_embeddings:
            self.lm = mat(EMBED, "lm_head", D) if lm_q else self.embed
        else:
            self.lm = mat(LM_HEAD, "lm_head", D)
        self.ln_f = get(FINAL_NORM)
        self.layers: List[Dict[str, object]] = []
        for l in range(m.n_layers):
            n = layer_names(l)
            L = dict(q=mat(n.q, "qkv", D), k=mat(n.k, "qkv", D), v=mat(n.v, "qkv", D),
                     o=mat(n.o, "o", self.H * self.d), gate=mat(n.gate, "gate", D), up=mat(n.up, "up", D),
                     down=mat(n.down, "down", self.F), ln1=get(n.ln1), ln2=get(n.ln2))
            if m.qkv_bias:
                L.update(qb=get(n.q_bias), kb=get(n.k_bias), vb=get(n.v_bias))
            if m.qk_norm:
                L.update(qn=get(n.q_norm), kn=get(n.k_norm))
            self.layers.append(L)
        self.inv_freq = mc.inv_freq()
        self.reset()

    def reset(self):
        self.k_cache: List[List[List[List[float]]]] = [[[] for _ in range(self.G)] for _ in self.layers]
        self.v_cache: List[List[List[List[float]]]] = [[[] for _ in range(self.G)] for _ in self.layers]
        self.pos = 0

    def _rope(self, x: List[float], pos: int) -> List[float]:
        h = self.d // 2
        out = [0.0] * self.d
        for i in range(h):
            ang = pos * self.inv_freq[i]
            c, s = math.cos(ang), math.sin(ang)
            out[i] = x[i] * c - x[i + h] * s  # rotate_half
            out[i + h] = x[i + h] * c + x[i] * s
        return out

    def step(self, token: int) -> List[float]:
        """Process one token at the next position; returns the logits."""
        mc, d, H, G = self.mc, self.d, self.H, self.G
        eps = mc.rms_eps
        gs = H // G
        pos = self.pos
        x = list(self.embed[token])
        for li, L in enumerate(self.layers):
            n1 = _rms(x, L["ln1"], eps)
            q, k, v = _mv(L["q"], n1), _mv(L["k"], n1), _mv(L["v"], n1)
            if "qb" in L:
                q = [a + b for a, b in zip(q, L["qb"])]
                k = [a + b for a, b in zip(k, L["kb"])]
                v = [a + b for a, b in zip(v, L["vb"])]
            qh = [q[h * d:(h + 1) * d] for h in range(H)]
            kh = [k[g * d:(g + 1) * d] for g in range(G)]
            vh = [v[g * d:(g + 1) * d] for g in range(G)]
            if "qn" in L:
                qh = [_rms(t, L["qn"], eps) for t in qh]
                kh = [_rms(t, L["kn"], eps) for t in kh]
            qh = [self._rope(t, pos) for t in qh]
            kh = [self._rope(t, pos) for t in kh]
            for g in range(G):
                self.k_cache[li][g].append(kh[g])
                self.v_cache[li][g].append(vh[g])
            attn: List[float] = []
            for h in range(H):
                g = h // gs  # repeat_kv
                K, Vv = self.k_cache[li][g], self.v_cache[li][g]
                sc = [mc.attn_scale * math.fsum(a * b for a, b in zip(qh[h], kk)) for kk in K]
                mx = max(sc)
                e = [math.exp(s - mx) for s in sc]
                Z = math.fsum(e)
                attn += [math.fsum(e[t] * Vv[t][j] for t in range(len(K))) / Z for j in range(d)]
            x = [a + b for a, b in zip(x, _mv(L["o"], attn))]
            n2 = _rms(x, L["ln2"], eps)
            gt, up = _mv(L["gate"], n2), _mv(L["up"], n2)
            hdn = [(g_ / (1.0 + math.exp(-g_))) * u for g_, u in zip(gt, up)]
            x = [a + b for a, b in zip(x, _mv(L["down"], hdn))]
        self.pos += 1
        return _mv(self.lm, _rms(x, self.ln_f, eps))

    def run(self, tokens: Sequence[int]) -> List[List[float]]:
        return [self.step(t) for t in tokens]
