"""PyTorch reference for real models. **UNTESTED: PyTorch is not installed in this repo's
environment.** Requires ``torch`` (any device: CPU, CUDA or ROCm); ``transformers`` is
optional (only for :func:`compare_with_transformers`).

Two numerics modes:

* ``"kernel"``: mirrors the megakernel's precision choices: fp32 residual stream, fp16
  activations entering every matvec (RMSNorm output, attention output, SiLU(gate)*up),
  fp32 accumulation, fp16 KV cache, fp32 logits. Comparing the engine's per-layer residuals
  against this mode isolates kernel bugs from precision effects.
* ``"hf"``: plain fp16 inference the way HF runs it (fp16 residual stream), for comparison
  against ``transformers`` itself.

The model code follows the HF convention (rotate_half RoPE, repeat_kv), independent of the
kernel's fused/pair-interleaved layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..hf.config import EMBED, FINAL_NORM, LM_HEAD, ModelConfig, layer_names, load_config
from ..hf.safetensors import Checkpoint
from ..quant.formats import QuantConfig

_DT = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64}


def load_tensor(ckpt: Checkpoint, name: str, device, dtype=torch.float16) -> torch.Tensor:
    info = ckpt.info(name)
    t = torch.frombuffer(bytearray(ckpt.raw(name)), dtype=_DT[info.dtype]).reshape(info.shape)
    if dtype == torch.float16 and t.dtype == torch.bfloat16:
        t = t.float().clamp(-65504.0, 65504.0)  # same saturation as hf.safetensors.to_fp16_bytes
    return t.to(device=device, dtype=dtype)


def quant_dequant(w: torch.Tensor, fmt: str) -> torch.Tensor:
    """Vectorized llama.cpp Q8_0 / Q4_0 reference quantizers followed by dequantization (what
    the engine computes with for an int8 / int4 matrix). fp32 math; returns fp16."""
    rows, k = w.shape
    x = w.float().reshape(-1, 32)
    if fmt == "int8":
        d = x.abs().amax(dim=1) / 127.0
        idd = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
        v = x * idd[:, None]
        q = torch.where(v >= 0, torch.floor(v + 0.5), -torch.floor(-v + 0.5))
        y = q * d.half().float()[:, None]
    elif fmt == "int4":
        idx = x.abs().argmax(dim=1)
        mx = x.gather(1, idx[:, None])[:, 0]
        d = mx / -8.0
        idd = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
        q = torch.clamp(torch.trunc(x * idd[:, None] + 8.5), max=15)
        y = (q - 8) * d.half().float()[:, None]
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return y.reshape(rows, k).half()


@dataclass
class StepOutput:
    logits: torch.Tensor  # [T, V] fp32
    resid_mid: List[torch.Tensor]  # per layer [T, D] fp32: after attention
    resid_out: List[torch.Tensor]  # per layer [T, D] fp32: after the MLP


class TorchReference:
    def __init__(self, model_dir: str, device: str = "cpu", numerics: str = "kernel",
                 quant: Optional[QuantConfig] = None):
        """``quant``: quantize-dequantize the matrices the engine would quantize (safetensors
        models; for a GGUF model compare against the engine's own fp16 dequantization)."""
        if numerics not in ("kernel", "hf"):
            raise ValueError("numerics must be 'kernel' or 'hf'")
        self.mc: ModelConfig = load_config(model_dir)
        self.numerics = numerics
        self.device = torch.device(device)
        m = self.mc.dims
        with Checkpoint.open(model_dir) as ck:
            ld = lambda n: load_tensor(ck, n, self.device)  # noqa: E731

            def mat(name: str, kind: str) -> torch.Tensor:
                f = quant.format_of(kind) if quant else None
                if f is None:
                    return ld(name)
                return quant_dequant(load_tensor(ck, name, self.device, torch.float32), f)

            self.embed = ld(EMBED)
            if self.mc.tie_word_embeddings:
                lmq = quant.format_of("lm_head") if quant else None
                self.lm = mat(EMBED, "lm_head") if lmq else self.embed
            else:
                self.lm = mat(LM_HEAD, "lm_head")
            self.ln_f = ld(FINAL_NORM)
            self.layers: List[Dict[str, torch.Tensor]] = []
            for l in range(m.n_layers):
                n = layer_names(l)
                L = dict(q=mat(n.q, "qkv"), k=mat(n.k, "qkv"), v=mat(n.v, "qkv"), o=mat(n.o, "o"),
                         gate=mat(n.gate, "gate"), up=mat(n.up, "up"), down=mat(n.down, "down"),
                         ln1=ld(n.ln1), ln2=ld(n.ln2))
                if m.qkv_bias:
                    L.update(qb=ld(n.q_bias), kb=ld(n.k_bias), vb=ld(n.v_bias))
                if m.qk_norm:
                    L.update(qn=ld(n.q_norm), kn=ld(n.k_norm))
                self.layers.append(L)
        self.inv_freq = torch.tensor(self.mc.inv_freq(), dtype=torch.float32, device=self.device)
        self.range_stats: Optional[List[Tuple[int, float, float, float, float]]] = None
        self.reset()

    def reset(self):
        self.k: List[Optional[torch.Tensor]] = [None] * len(self.layers)  # [G, T, d] fp16
        self.v: List[Optional[torch.Tensor]] = [None] * len(self.layers)
        self.pos = 0

    # ---- pieces ----
    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.mc.rms_eps)
        if self.numerics == "kernel":
            return (y * w.float()).half()  # fp32 multiply, one rounding (mk_fill_norm)
        return w * y.half()  # HF: cast, then weight multiply in fp16

    @staticmethod
    def _mm(x16: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """fp16 inputs, fp32 accumulation, fp32 result."""
        return torch.matmul(x16.float(), w.float().t())

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: [..., T, d]; HF rotate_half convention, angles in fp32 like HF and the kernel
        ang = pos.float()[:, None] * self.inv_freq[None, :]
        cos, sin = torch.cos(ang).repeat(1, 2), torch.sin(ang).repeat(1, 2)
        h = x.shape[-1] // 2
        xf = x.float()
        rot = torch.cat([-xf[..., h:], xf[..., :h]], dim=-1)
        return xf * cos + rot * sin

    # ---- forward over a chunk of tokens (prefill or one decode step) ----
    @torch.no_grad()
    def forward(self, tokens: Sequence[int]) -> StepOutput:
        m, mc = self.mc.dims, self.mc
        T = len(tokens)
        H, G, d = m.n_heads, m.n_kv_heads, m.head_dim
        gs = H // G
        pos = torch.arange(self.pos, self.pos + T, device=self.device)
        ids = torch.tensor(list(tokens), device=self.device)
        x = self.embed[ids].float()  # [T, D] residual (fp32 in kernel numerics)
        if self.numerics == "hf":
            x = x.half()
        mids, outs = [], []
        for li, L in enumerate(self.layers):
            n1 = self._rms(x, L["ln1"])
            q, k, v = self._mm(n1, L["q"]), self._mm(n1, L["k"]), self._mm(n1, L["v"])
            if "qb" in L:
                q, k, v = q + L["qb"].float(), k + L["kb"].float(), v + L["vb"].float()
            q = q.view(T, H, d).transpose(0, 1)  # [H, T, d]
            k = k.view(T, G, d).transpose(0, 1)
            v = v.view(T, G, d).transpose(0, 1)
            if "qn" in L:
                q = self._qk_norm(q, L["qn"])
                k = self._qk_norm(k, L["kn"])
            q = self._rope(q, pos).half()
            k = self._rope(k, pos).half()
            v = v.half()
            self.k[li] = k if self.k[li] is None else torch.cat([self.k[li], k], dim=1)
            self.v[li] = v if self.v[li] is None else torch.cat([self.v[li], v], dim=1)
            K = self.k[li].repeat_interleave(gs, dim=0).float()  # repeat_kv
            Vv = self.v[li].repeat_interleave(gs, dim=0).float()
            S = self.pos + T
            sc = torch.matmul(q.float(), K.transpose(1, 2)) * mc.attn_scale  # [H, T, S]
            mask = torch.ones(T, S, dtype=torch.bool, device=self.device).tril(diagonal=self.pos)
            sc = sc.masked_fill(~mask, float("-inf"))
            att = torch.matmul(torch.softmax(sc, dim=-1), Vv)  # [H, T, d] fp32
            att16 = att.transpose(0, 1).reshape(T, H * d).half()
            o = self._mm(att16, L["o"])
            x = (x.float() + o) if self.numerics == "kernel" else (x + o.half())
            mids.append(x.float().clone())
            n2 = self._rms(x, L["ln2"])
            g, u = self._mm(n2, L["gate"]), self._mm(n2, L["up"])
            if self.numerics == "kernel":
                h32 = torch.nn.functional.silu(g) * u
                if self.range_stats is not None:  # fp16 range check (fp16_range_report)
                    self.range_stats.append((li, float(h32.abs().max()), float(n1.abs().max()),
                                             float(n2.abs().max()), float(x.abs().max())))
                hdn = h32.half()  # one rounding (mk_op_gate_up)
            else:
                hdn = torch.nn.functional.silu(g.half()) * u.half()
            dn = self._mm(hdn, L["down"])
            x = (x.float() + dn) if self.numerics == "kernel" else (x + dn.half())
            outs.append(x.float().clone())
        logits = self._mm(self._rms(x, self.ln_f), self.lm)
        self.pos += T
        return StepOutput(logits, mids, outs)

    def _qk_norm(self, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        y = tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + self.mc.rms_eps)
        return y * w.float()

    @torch.no_grad()
    def greedy(self, prompt: Sequence[int], n: int) -> List[int]:
        self.reset()
        out = self.forward(prompt).logits[-1]
        toks = []
        for _ in range(n):
            t = int(torch.argmax(out))
            toks.append(t)
            out = self.forward([t]).logits[-1]
        return toks

    def kv_rows(self, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """K (RoPE applied) and V of ``layer`` as [G, pos, d] fp16: the kernel's cache layout
        ``[L][G][max_ctx][d]`` restricted to one layer (for a torch prefill path)."""
        return self.k[layer], self.v[layer]


FP16_MAX = 65504.0


def fp16_range_report(model_dir: str, tokens: Sequence[int], device: str = "cpu",
                      quant: Optional[QuantConfig] = None) -> Dict[str, object]:
    """Does this model's activations fit the kernel's fp16 buffers? (top risk: fp16 range).

    The kernel keeps the residual stream in fp32, but rounds the RMSNorm outputs and the MLP
    intermediate SiLU(gate)·up to fp16 (D11). Runs the kernel-numerics reference over
    ``tokens`` and reports, per layer, the largest |value| of each fp16 buffer. Any value
    above 65504 becomes inf in the kernel, and then NaN logits. UNTESTED (no torch here)."""
    ref = TorchReference(model_dir, device=device, numerics="kernel", quant=quant)
    ref.range_stats = []
    out = ref.forward(tokens)
    per_layer: Dict[int, Dict[str, float]] = {}
    for li, h, n1, n2, x in ref.range_stats:
        d = per_layer.setdefault(li, {"h_max": 0.0, "norm1_max": 0.0, "norm2_max": 0.0, "resid_max": 0.0})
        d["h_max"] = max(d["h_max"], h)
        d["norm1_max"] = max(d["norm1_max"], n1)
        d["norm2_max"] = max(d["norm2_max"], n2)
        d["resid_max"] = max(d["resid_max"], x)
    over = [li for li, d in per_layer.items() if max(d["h_max"], d["norm1_max"], d["norm2_max"]) > FP16_MAX]
    return {"layers": per_layer, "overflow_layers": over,
            "worst_h": max((d["h_max"] for d in per_layer.values()), default=0.0),
            "finite_logits": bool(torch.isfinite(out.logits).all())}


def compare_with_transformers(model_dir: str, tokens: Sequence[int], device: str = "cpu") -> Dict[str, float]:
    """Max |logit difference| between this reference (hf numerics) and ``transformers``
    loaded in fp16. Requires ``transformers``."""
    from transformers import AutoModelForCausalLM  # optional dependency

    ref = TorchReference(model_dir, device=device, numerics="hf")
    ours = ref.forward(tokens).logits
    hf = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).to(device).eval()
    with torch.no_grad():
        theirs = hf(torch.tensor([list(tokens)], device=device)).logits[0].float()
    diff = (ours - theirs).abs()
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "argmax_agree": float((ours.argmax(-1) == theirs.argmax(-1)).float().mean())}
