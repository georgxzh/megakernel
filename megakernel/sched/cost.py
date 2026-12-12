"""Cost model for instructions (standard library only).

Durations here are ESTIMATES used for load balancing and for the simulator's fake work. They
are not measurements. Calibrate them from timeline data once the kernel runs (PERF_MODEL §5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..isa import Instruction, Op
from ..specs import FORMATS, GPUS, GpuSpec, WeightFormat
from .config import ModelDims, ResolvedConfig


@dataclass(frozen=True)
class CostModel:
    gpu: GpuSpec
    fmt: WeightFormat
    num_workers: int
    efficiency: float = 0.85
    ctx: int = 1024  # context length assumed for attention costs
    fixed_ns: float = 400.0  # fetch + decode + norm recompute + signal per instruction (guess)
    sample_fixed_ns: float = 5000.0  # SAMPLE on one worker (guess)
    ring_bytes: int = 48 * 1024  # LDS page ring available for cross-instruction prefetch
    signal_latency_ns: float = 600.0  # producer atomic -> consumer sees it (guess)

    @staticmethod
    def default(num_workers: int, gpu: str = "RX 7900 XTX", fmt: str = "fp16", **kw) -> "CostModel":
        return CostModel(GPUS[gpu], FORMATS[fmt], num_workers, **kw)

    @property
    def worker_bw(self) -> float:
        """Bytes per ns one worker streams when all workers stream together."""
        return self.gpu.mem_bw_gbs * self.efficiency / self.num_workers  # GB/s == bytes/ns

    @property
    def bpw(self) -> float:
        return self.fmt.bits_per_weight / 8.0

    def stream_bytes(self, ins: Instruction, dims: ModelDims, cfg: Optional[ResolvedConfig] = None) -> float:
        """Bytes read from DRAM (weights / KV), i.e. prefetchable bytes."""
        a = ins.args
        D, d = dims.hidden, dims.head_dim
        op = ins.op
        if op == Op.QKV_ROPE:
            return a["row_count"] * D * self.bpw
        if op == Op.ATTN_PARTIAL:
            keys = math.ceil(max(1, self.ctx) / a["n_splits"])
            return keys * 2 * d * 2.0  # K and V rows, fp16
        if op == Op.ATTN_REDUCE:
            return 0.0  # partials come from L2
        if op in (Op.O_PROJ_RESID, Op.DOWN_RESID):
            return a["row_count"] * a["k_count"] * self.bpw
        if op == Op.GATE_UP_SILU:
            return 2 * a["row_count"] * D * self.bpw
        if op == Op.LM_HEAD:
            return a["row_count"] * D * self.bpw
        return 0.0

    def cost_ns(self, ins: Instruction, dims: ModelDims, cfg: Optional[ResolvedConfig] = None) -> float:
        fixed = self.sample_fixed_ns if ins.op == Op.SAMPLE else self.fixed_ns
        return fixed + self.stream_bytes(ins, dims, cfg) / self.worker_bw

    def exec_ns_after_wait(self, ins: Instruction, dims: ModelDims, cfg: Optional[ResolvedConfig],
                           idle_ns: float) -> float:
        """Execution time when the worker had ``idle_ns`` to prefetch this instruction's
        weights into its LDS ring (DESIGN §12) while waiting for its dependencies."""
        b = self.stream_bytes(ins, dims, cfg)
        pre = min(max(0.0, idle_ns) * self.worker_bw, float(self.ring_bytes), b)
        fixed = self.sample_fixed_ns if ins.op == Op.SAMPLE else self.fixed_ns
        return fixed + (b - pre) / self.worker_bw
