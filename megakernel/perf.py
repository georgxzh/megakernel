"""Analytical performance model (standard library only).

Everything this module computes is a THEORETICAL ESTIMATE. It is not a measurement. See
docs/PERF_MODEL.md for the assumptions behind every number.

Two quantities:

1. **Bandwidth ceiling.** At batch size 1, decoding one token reads every weight once (plus
   the KV cache). ``tok/s <= bandwidth / bytes_per_token``. No engine can beat this, only
   approach it.
2. **Synchronization overhead.** Time per token during which the memory system is not
   streaming useful bytes. In a conventional engine it comes from the gaps between dependent
   kernel launches. In the megakernel it comes from one launch per token plus counter waits
   that prefetch cannot hide.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from .specs import FORMATS, GPUS, MODELS, GpuSpec, ModelSpec, WeightFormat


# --------------------------------------------------------------------------------------
# Scenarios: explicit, tunable assumptions (all are guesses until measured)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    name: str
    # Conventional (one kernel per op) engine
    conv_kernels_per_layer: int  # dependent kernels per transformer layer
    conv_extra_kernels: int  # embedding, final norm, LM head, sampling prep, ...
    conv_gap_us: float  # idle time per dependent kernel boundary (tail + dispatch + ramp-up)
    conv_sample_us: float  # logits readback + sampling (often on the CPU)
    # Megakernel
    mk_launch_us: float  # one launch gap per token
    mk_barrier_us: float  # exposed cost of a full barrier (all workers wait on one counter)
    mk_hop_us: float  # exposed cost of a partial dependency hop (mostly hidden by prefetch)
    mk_barriers_per_layer: int = 2  # before GATE_UP and before next layer's QKV (DESIGN §9)
    mk_hops_per_layer: int = 4  # QKV->ATTN, ATTN->REDUCE, REDUCE->O, GU->DOWN
    mk_extra_barriers: int = 2  # before LM_HEAD's final norm and before SAMPLE
    mk_sample_us: float = 10.0  # single-worker SAMPLE instruction on the critical path


SCENARIOS: Dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario("optimistic", 10, 4, 2.0, 10.0, 4.0, 0.8, 0.3, mk_sample_us=5.0),
        Scenario("mid", 16, 6, 4.0, 30.0, 6.0, 1.5, 0.5, mk_sample_us=10.0),
        Scenario("pessimistic", 24, 8, 8.0, 80.0, 10.0, 3.0, 1.0, mk_sample_us=20.0),
    ]
}

DEFAULT_SCENARIO = "mid"
DEFAULT_EFFICIENCY = 0.85  # fraction of peak DRAM bandwidth a streaming GEMV reaches (assumption)
DEFAULT_CTX = 1024


# --------------------------------------------------------------------------------------
# Core formulas
# --------------------------------------------------------------------------------------


def ceiling_tok_s(gpu: GpuSpec, model: ModelSpec, fmt: WeightFormat, ctx: int,
                  efficiency: float = 1.0, lm_head_fmt: Optional[WeightFormat] = None) -> float:
    """Upper bound on tokens/second if the GPU did nothing but stream bytes at
    ``efficiency x peak`` bandwidth."""
    bytes_tok = model.bytes_per_token(fmt, ctx, lm_head_fmt)
    return gpu.mem_bw_gbs * 1e9 * efficiency / bytes_tok


def stream_time_us(gpu: GpuSpec, model: ModelSpec, fmt: WeightFormat, ctx: int,
                   efficiency: float, lm_head_fmt: Optional[WeightFormat] = None) -> float:
    return model.bytes_per_token(fmt, ctx, lm_head_fmt) / (gpu.mem_bw_gbs * 1e9 * efficiency) * 1e6


def conventional_kernels_per_token(model: ModelSpec, sc: Scenario) -> int:
    return model.n_layers * sc.conv_kernels_per_layer + sc.conv_extra_kernels


def conventional_overhead_us(model: ModelSpec, sc: Scenario) -> float:
    return conventional_kernels_per_token(model, sc) * sc.conv_gap_us + sc.conv_sample_us


def megakernel_overhead_us(model: ModelSpec, sc: Scenario) -> float:
    per_layer = sc.mk_barriers_per_layer * sc.mk_barrier_us + sc.mk_hops_per_layer * sc.mk_hop_us
    return (sc.mk_launch_us + model.n_layers * per_layer
            + sc.mk_extra_barriers * sc.mk_barrier_us + sc.mk_sample_us)


@dataclass(frozen=True)
class Estimate:
    gpu: str
    model: str
    fmt: str
    ctx: int
    scenario: str
    efficiency: float
    bytes_per_token: float
    fits_vram: bool
    ceiling_peak_tok_s: float  # at 100% of peak bandwidth, zero overhead
    stream_us: float  # at `efficiency`
    conv_kernels: int
    conv_overhead_us: float
    mk_overhead_us: float
    conv_tok_s: float
    mk_tok_s: float

    @property
    def conv_overhead_frac(self) -> float:
        return self.conv_overhead_us / (self.stream_us + self.conv_overhead_us)

    @property
    def mk_overhead_frac(self) -> float:
        return self.mk_overhead_us / (self.stream_us + self.mk_overhead_us)

    @property
    def speedup(self) -> float:
        return self.mk_tok_s / self.conv_tok_s

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(conv_overhead_frac=self.conv_overhead_frac, mk_overhead_frac=self.mk_overhead_frac,
                 speedup=self.speedup)
        return d


def estimate(gpu_name: str, model_name: str, fmt_name: str, ctx: int = DEFAULT_CTX,
             scenario: str = DEFAULT_SCENARIO, efficiency: float = DEFAULT_EFFICIENCY,
             max_ctx_for_fit: int = 8192) -> Estimate:
    gpu, model, fmt, sc = GPUS[gpu_name], MODELS[model_name], FORMATS[fmt_name], SCENARIOS[scenario]
    s_us = stream_time_us(gpu, model, fmt, ctx, efficiency)
    conv_us = conventional_overhead_us(model, sc)
    mk_us = megakernel_overhead_us(model, sc)
    return Estimate(
        gpu=gpu.name, model=model.name, fmt=fmt.name, ctx=ctx, scenario=sc.name, efficiency=efficiency,
        bytes_per_token=model.bytes_per_token(fmt, ctx),
        fits_vram=model.resident_bytes(fmt, max_ctx_for_fit) <= gpu.vram_gb * 1e9 * 0.95,
        ceiling_peak_tok_s=ceiling_tok_s(gpu, model, fmt, ctx, 1.0),
        stream_us=s_us,
        conv_kernels=conventional_kernels_per_token(model, sc),
        conv_overhead_us=conv_us,
        mk_overhead_us=mk_us,
        conv_tok_s=1e6 / (s_us + conv_us),
        mk_tok_s=1e6 / (s_us + mk_us),
    )


# --------------------------------------------------------------------------------------
# Markdown tables (used by tools/perf_model.py and docs/PERF_MODEL.md)
# --------------------------------------------------------------------------------------

LABEL = "*Theoretical estimates from the analytical model, not measurements.*"


def _md(header: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def table_models(ctx_list=(1024, 8192)) -> str:
    header = ["Model", "Params (B)"] + [f"GB/token {f}" for f in FORMATS] + \
             [f"KV MB read @ {c}" for c in ctx_list] + ["KV MB/position"]
    rows = []
    for m in MODELS.values():
        r = [m.name, f"{m.total_params / 1e9:.2f}"]
        r += [f"{m.weight_bytes_per_token(f) / 1e9:.3f}" for f in FORMATS.values()]
        r += [f"{m.kv_read_bytes(c) / 1e6:.0f}" for c in ctx_list]
        r += [f"{m.kv_bytes_per_position() / 1e6:.4f}"]
        rows.append(r)
    return _md(header, rows)


def table_vram(max_ctx: int = 8192) -> str:
    header = ["Model"] + [f"VRAM GB {f} @ {max_ctx} ctx" for f in FORMATS]
    rows = [[m.name] + [f"{m.resident_bytes(f, max_ctx) / 1e9:.2f}" for f in FORMATS.values()]
            for m in MODELS.values()]
    return _md(header, rows)


def table_ceiling(fmt_name: str, ctx: int = DEFAULT_CTX) -> str:
    fmt = FORMATS[fmt_name]
    header = ["GPU (verify)", "arch", "GB/s"] + list(MODELS)
    rows = []
    for g in GPUS.values():
        r = [g.name, g.arch, f"{g.mem_bw_gbs:.0f}"]
        for m in MODELS.values():
            fits = m.resident_bytes(fmt, 8192) <= g.vram_gb * 1e9 * 0.95
            v = ceiling_tok_s(g, m, fmt, ctx)
            r.append(f"{v:,.0f}" if fits else f"({v:,.0f})")
        rows.append(r)
    return _md(header, rows)


def table_overhead(gpu_name: str, ctx: int = DEFAULT_CTX, scenario: str = DEFAULT_SCENARIO,
                   efficiency: float = DEFAULT_EFFICIENCY) -> str:
    header = ["Model", "fmt", "stream µs", "conv kernels", "conv gap µs", "conv % idle",
              "MK overhead µs", "MK % idle", "conv tok/s", "MK tok/s", "MK / conv"]
    rows = []
    for m in MODELS:
        for f in FORMATS:
            e = estimate(gpu_name, m, f, ctx, scenario, efficiency)
            rows.append([m, f, f"{e.stream_us:,.0f}", str(e.conv_kernels), f"{e.conv_overhead_us:,.0f}",
                         f"{100 * e.conv_overhead_frac:.0f}%", f"{e.mk_overhead_us:,.0f}",
                         f"{100 * e.mk_overhead_frac:.0f}%", f"{e.conv_tok_s:,.0f}", f"{e.mk_tok_s:,.0f}",
                         f"{e.speedup:.2f}x"])
    return _md(header, rows)


def table_sensitivity(gpu_name: str, model_name: str, fmt_name: str, ctx: int = DEFAULT_CTX,
                      efficiency: float = DEFAULT_EFFICIENCY) -> str:
    header = ["Scenario", "conv kernels", "conv gap µs", "conv overhead µs", "MK overhead µs",
              "conv tok/s", "MK tok/s", "MK / conv"]
    rows = []
    for s in SCENARIOS:
        e = estimate(gpu_name, model_name, fmt_name, ctx, s, efficiency)
        sc = SCENARIOS[s]
        rows.append([s, str(e.conv_kernels), f"{sc.conv_gap_us:.1f}", f"{e.conv_overhead_us:,.0f}",
                     f"{e.mk_overhead_us:,.0f}", f"{e.conv_tok_s:,.0f}", f"{e.mk_tok_s:,.0f}",
                     f"{e.speedup:.2f}x"])
    return _md(header, rows)


def table_context(gpu_name: str, model_names: List[str], fmt_name: str,
                  ctxs=(128, 1024, 2048, 4096, 8192)) -> str:
    gpu, fmt = GPUS[gpu_name], FORMATS[fmt_name]
    header = ["Model"] + [f"ctx {c}" for c in ctxs]
    rows = [[m] + [f"{ceiling_tok_s(gpu, MODELS[m], fmt, c):,.0f}" for c in ctxs] for m in model_names]
    return _md(header, rows)


def table_scenarios() -> str:
    header = ["Scenario", "conv kernels/layer", "conv extra", "conv gap µs", "conv sample µs",
              "MK launch µs", "MK barrier µs", "MK hop µs", "MK sample µs"]
    rows = [[s.name, str(s.conv_kernels_per_layer), str(s.conv_extra_kernels), f"{s.conv_gap_us:.1f}",
             f"{s.conv_sample_us:.0f}", f"{s.mk_launch_us:.1f}", f"{s.mk_barrier_us:.1f}",
             f"{s.mk_hop_us:.1f}", f"{s.mk_sample_us:.0f}"] for s in SCENARIOS.values()]
    return _md(header, rows)


def generated_doc_sections(gpu_name: str = "RX 7900 XTX") -> Dict[str, str]:
    """Named blocks spliced into docs/PERF_MODEL.md between BEGIN/END markers."""
    return {
        "scenarios": table_scenarios(),
        "models": table_models(),
        "vram": table_vram(),
        "ceiling-fp16": table_ceiling("fp16"),
        "ceiling-int8": table_ceiling("int8"),
        "ceiling-int4": table_ceiling("int4"),
        "overhead": table_overhead(gpu_name),
        "sensitivity": "\n\n".join(
            f"**{m}, {f}, {gpu_name}, ctx {DEFAULT_CTX}**\n\n" + table_sensitivity(gpu_name, m, f)
            for m, f in [("Qwen2.5-1.5B", "int4"), ("Llama-3.2-1B", "fp16")]),
        "context": table_context(gpu_name, ["Qwen2.5-1.5B", "Qwen3-1.7B", "Llama-3.2-1B", "Llama-3.2-3B"], "int4"),
    }
