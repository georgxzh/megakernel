"""Hardware and model specifications (standard library only).

Every GPU number here comes from memory and has ``verified=False``. Check them against
``rocminfo`` / ``hipDeviceProp_t`` and AMD's spec pages before trusting them. Model shapes
are for planning only. At load time the real ``config.json`` / GGUF metadata is always used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


# --------------------------------------------------------------------------------------
# GPUs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuSpec:
    name: str
    arch: str  # gfx target
    family: str  # "RDNA3" / "RDNA4"
    compute_units: int
    mem_bw_gbs: float  # peak DRAM bandwidth, GB/s (1e9 bytes/s)
    vram_gb: float
    infinity_cache_mb: int
    lds_kb_per_cu: int = 64
    wave_sizes: tuple = (32, 64)
    verified: bool = False  # True only once checked on real hardware / official docs


GPUS: Dict[str, GpuSpec] = {
    g.name: g
    for g in [
        # ---- RDNA3 (all values: verify) ----
        GpuSpec("RX 7900 XTX", "gfx1100", "RDNA3", 96, 960.0, 24, 96),
        GpuSpec("RX 7900 XT", "gfx1100", "RDNA3", 84, 800.0, 20, 80),
        GpuSpec("RX 7900 GRE", "gfx1100", "RDNA3", 80, 576.0, 16, 64),
        GpuSpec("Radeon PRO W7900", "gfx1100", "RDNA3", 96, 864.0, 48, 96),
        GpuSpec("RX 7800 XT", "gfx1101", "RDNA3", 60, 624.0, 16, 64),
        GpuSpec("RX 7700 XT", "gfx1101", "RDNA3", 54, 432.0, 12, 48),
        GpuSpec("RX 7600 XT", "gfx1102", "RDNA3", 32, 288.0, 16, 32),
        # ---- RDNA4 (all values: verify) ----
        GpuSpec("RX 9070 XT", "gfx1201", "RDNA4", 64, 640.0, 16, 64),
        GpuSpec("RX 9070", "gfx1201", "RDNA4", 56, 640.0, 16, 64),
        GpuSpec("Radeon AI PRO R9700", "gfx1201", "RDNA4", 64, 640.0, 32, 64),
        GpuSpec("RX 9060 XT 16GB", "gfx1200", "RDNA4", 32, 320.0, 16, 32),
    ]
}

DEFAULT_GPU = "RX 7900 XTX"


# --------------------------------------------------------------------------------------
# Weight formats
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightFormat:
    """Storage cost of a weight format, including group-wise scales."""

    name: str
    value_bits: int
    group_size: int  # 0 = no groups (fp16)
    scale_bits: int  # per group

    @property
    def bits_per_weight(self) -> float:
        if self.group_size == 0:
            return float(self.value_bits)
        return self.value_bits + self.scale_bits / self.group_size


# The native int8/int4 formats are deliberately byte-compatible in cost with GGUF Q8_0 / Q4_0
# (32-element groups, one fp16 scale each), so GGUF files can be repacked without requantizing.
FORMATS: Dict[str, WeightFormat] = {
    "fp16": WeightFormat("fp16", 16, 0, 0),
    "int8": WeightFormat("int8", 8, 32, 16),  # 8.5 bits/weight
    "int4": WeightFormat("int4", 4, 32, 16),  # 4.5 bits/weight
}


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied_embeddings: bool
    qkv_bias: bool
    qk_norm: bool
    rope_theta: float
    rope_scaling: Optional[str] = None
    rms_eps: float = 1e-6
    extra: dict = field(default_factory=dict, compare=False)

    # ---- parameter counts (matrices only; norms/biases listed separately) ----
    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def layer_matrix_params(self) -> Dict[str, int]:
        D, F = self.hidden, self.intermediate
        return {
            "qkv": (self.q_dim + 2 * self.kv_dim) * D,
            "o": D * self.q_dim,
            "gate_up": 2 * F * D,
            "down": D * F,
        }

    def layer_small_params(self) -> int:
        """Norm weights and biases per layer (kept in fp16 regardless of format)."""
        n = 2 * self.hidden  # ln1, ln2
        if self.qkv_bias:
            n += self.q_dim + 2 * self.kv_dim
        if self.qk_norm:
            n += 2 * self.head_dim
        return n

    @property
    def embedding_params(self) -> int:
        return self.vocab * self.hidden

    @property
    def total_params(self) -> int:
        per_layer = sum(self.layer_matrix_params().values()) + self.layer_small_params()
        lm = 0 if self.tied_embeddings else self.embedding_params
        return self.n_layers * per_layer + self.embedding_params + lm + self.hidden

    # ---- bytes streamed per decoded token ----
    def weight_bytes_per_token(self, fmt: WeightFormat, lm_head_fmt: Optional[WeightFormat] = None) -> float:
        """Bytes of weights read from DRAM for one decode step.

        Every layer matrix is read once. The LM head (tied or not) is read once, in full.
        The embedding lookup reads one row (negligible, still counted). Small fp16 params
        are counted too.
        """
        lm_fmt = lm_head_fmt or fmt
        bpw = fmt.bits_per_weight / 8.0
        layers = self.n_layers * sum(self.layer_matrix_params().values()) * bpw
        small = (self.n_layers * self.layer_small_params() + self.hidden) * 2.0
        lm_head = self.embedding_params * lm_fmt.bits_per_weight / 8.0
        embed_row = self.hidden * 2.0
        return layers + small + lm_head + embed_row

    def kv_bytes_per_position(self) -> int:
        """fp16 K and V for one position across all layers."""
        return self.n_layers * 2 * self.kv_dim * 2

    def kv_read_bytes(self, ctx: int) -> float:
        """KV cache bytes read by one decode step at context length ``ctx``."""
        return float(self.kv_bytes_per_position() * ctx)

    def bytes_per_token(self, fmt: WeightFormat, ctx: int, lm_head_fmt: Optional[WeightFormat] = None) -> float:
        return self.weight_bytes_per_token(fmt, lm_head_fmt) + self.kv_read_bytes(ctx)

    def resident_bytes(self, fmt: WeightFormat, max_ctx: int, lm_head_fmt: Optional[WeightFormat] = None) -> float:
        """Approximate VRAM: weights + fp16 embedding table + KV cache (activations ignored).

        The embedding table is always kept in fp16 for row gathers. It is shared with the
        LM head only when the embeddings are tied *and* the LM head is fp16.
        """
        lm_fmt = lm_head_fmt or fmt
        bpw = fmt.bits_per_weight / 8.0
        layers = self.n_layers * sum(self.layer_matrix_params().values()) * bpw
        small = (self.n_layers * self.layer_small_params() + self.hidden) * 2.0
        lm_head = self.embedding_params * lm_fmt.bits_per_weight / 8.0
        shared = self.tied_embeddings and lm_fmt.name == "fp16"
        embed = 0.0 if shared else self.embedding_params * 2.0
        return layers + small + lm_head + embed + self.kv_bytes_per_position() * max_ctx


MODELS: Dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 24, 896, 14, 2, 64, 4864, 151936,
                  True, True, False, 1e6),
        ModelSpec("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 28, 1536, 12, 2, 128, 8960, 151936,
                  True, True, False, 1e6),
        ModelSpec("Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", 36, 2048, 16, 2, 128, 11008, 151936,
                  True, True, False, 1e6),
        ModelSpec("Qwen3-0.6B", "Qwen/Qwen3-0.6B", 28, 1024, 16, 8, 128, 3072, 151936,
                  True, False, True, 1e6),
        ModelSpec("Qwen3-1.7B", "Qwen/Qwen3-1.7B", 28, 2048, 16, 8, 128, 6144, 151936,
                  True, False, True, 1e6),
        ModelSpec("Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct", 16, 2048, 32, 8, 64, 8192, 128256,
                  True, False, False, 5e5, "llama3", 1e-5),
        ModelSpec("Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct", 28, 3072, 24, 8, 128, 8192, 128256,
                  True, False, False, 5e5, "llama3", 1e-5),
    ]
}
