"""Benchmark harness: megakernel vs llama.cpp's ``llama-bench`` (standard library only).

WRITTEN, NOT RUN ON A GPU. Method (docs/BENCHMARK.md):

* **Workload**: batch 1, random prompt tokens of each requested length, then ``gen``
  tokens. Stop tokens are disabled, so every run generates the full ``gen``.
* **megakernel numbers**, timed on the host with ``time.perf_counter`` around
  ``Engine.generate``:
  * time to first token (prefill plus the first decode);
  * decode tokens/s over tokens 2..gen;
  * inter-token latency percentiles.
  * Each repeat calls ``Engine.reset()`` first, so no prefix cache is reused. Warm-up runs
    are discarded. Medians are reported along with min/max.
* **llama.cpp numbers**: ``llama-bench -o json``. Its ``pp`` rows measure prompt processing
  and its ``tg`` rows text generation. With ``depth=True``, ``-d`` puts the generation after
  a prompt of each length, like ours **(verify that the installed llama-bench has `-d`)**.
* **Theoretical estimate** from ``megakernel.perf`` for the same GPU spec / model / format,
  labeled as such and never mixed with the measured columns.

The two engines do not measure exactly the same thing. ``llama-bench`` does not sample,
while megakernel samples on the GPU inside the same launch (greedy here). megakernel's
prefill is one decode launch per prompt token (DESIGN D5). The report says so next to the
numbers.
"""

from __future__ import annotations

import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RunStats:
    prompt_len: int
    gen_len: int
    ttft_s: List[float] = field(default_factory=list)
    decode_tok_s: List[float] = field(default_factory=list)
    itl_ms: List[float] = field(default_factory=list)  # inter-token latencies (all repeats)

    def summary(self) -> Dict[str, Any]:
        return {"prompt_len": self.prompt_len, "gen_len": self.gen_len, "repeats": len(self.ttft_s),
                "ttft_s": _dist(self.ttft_s), "decode_tok_s": _dist(self.decode_tok_s),
                "prefill_tok_s_median": (self.prompt_len / statistics.median(self.ttft_s)) if self.ttft_s else None,
                "itl_ms": _pct(self.itl_ms)}


def _dist(xs: Sequence[float]) -> Optional[Dict[str, float]]:
    if not xs:
        return None
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs),
            "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0}


def _pct(xs: Sequence[float]) -> Optional[Dict[str, float]]:
    if not xs:
        return None
    s = sorted(xs)

    def p(q):
        return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]

    return {"p50": p(0.5), "p90": p(0.9), "p99": p(0.99), "max": s[-1]}


def bench_engine(eng, prompt_len: int, gen_len: int, repeats: int = 3, warmup: int = 1, seed: int = 0,
                 clock=time.perf_counter) -> RunStats:
    from .runtime.engine import SamplingParams

    if prompt_len < 1 or gen_len < 2:
        raise ValueError("prompt_len >= 1 and gen_len >= 2")
    if prompt_len + gen_len > eng.cfg.max_ctx:
        raise ValueError(f"prompt {prompt_len} + gen {gen_len} exceeds max_ctx {eng.cfg.max_ctx}")
    rng = random.Random(seed)
    V = eng.mc.dims.vocab
    st = RunStats(prompt_len, gen_len)
    for r in range(warmup + repeats):
        prompt = [rng.randrange(V) for _ in range(prompt_len)]
        eng.reset()
        t0 = clock()
        times = []
        for _ in eng.generate(prompt, gen_len, SamplingParams(greedy=True), stop_ids=[]):
            times.append(clock())
        if len(times) != gen_len:
            raise RuntimeError(f"generated {len(times)} of {gen_len} tokens")
        if r < warmup:
            continue
        st.ttft_s.append(times[0] - t0)
        st.decode_tok_s.append((gen_len - 1) / (times[-1] - times[0]))
        st.itl_ms.extend((b - a) * 1e3 for a, b in zip(times, times[1:]))
    return st


# ---- llama.cpp ---------------------------------------------------------------------------
def llama_bench_command(binary: Sequence[str], model: str, prompt_lens: Sequence[int], gen_len: int,
                        repeats: int, ngl: int = 99, depth: bool = False, extra: Sequence[str] = ()) -> List[str]:
    cmd = list(binary) + ["-m", model, "-ngl", str(ngl), "-r", str(repeats), "-o", "json"]
    if depth:
        cmd += ["-p", "0", "-n", str(gen_len), "-d", ",".join(str(p) for p in prompt_lens)]
    else:
        cmd += ["-p", ",".join(str(p) for p in prompt_lens), "-n", str(gen_len)]
    return cmd + list(extra)


def parse_llama_bench_json(text: str) -> List[Dict[str, Any]]:
    """Rows of ``llama-bench -o json`` as {kind: pp|tg, n_prompt, n_gen, n_depth, avg_ts,
    stddev_ts, ...}. Field names as remembered from llama-bench (verify)."""
    start = text.find("[")
    if start < 0:
        raise ValueError("no JSON array in llama-bench output")
    rows = json.loads(text[start:])
    out = []
    for r in rows:
        n_p, n_g = int(r.get("n_prompt", 0)), int(r.get("n_gen", 0))
        kind = "tg" if n_g > 0 and n_p == 0 else "pp" if n_p > 0 and n_g == 0 else "pg"
        out.append({"kind": kind, "n_prompt": n_p, "n_gen": n_g, "n_depth": int(r.get("n_depth", 0)),
                    "avg_ts": float(r["avg_ts"]), "stddev_ts": float(r.get("stddev_ts", 0.0)),
                    "model_type": r.get("model_type"), "backends": r.get("backends"),
                    "gpu_info": r.get("gpu_info"), "build_commit": r.get("build_commit"),
                    "flash_attn": r.get("flash_attn"), "n_gpu_layers": r.get("n_gpu_layers")})
    return out


def run_llama_bench(cmd: Sequence[str], timeout_s: float = 3600) -> List[Dict[str, Any]]:
    """Run llama-bench (only when the user runs the benchmark; nothing here installs it)."""
    proc = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    return parse_llama_bench_json(proc.stdout)


# ---- context ----------------------------------------------------------------------------
def environment(eng=None) -> Dict[str, Any]:
    env: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                                           text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        env["git_commit"] = None
    if eng is not None:
        caps = eng.dev.caps()
        m = eng.mc.dims
        env.update(device=caps.name, arch=caps.arch, workers=eng.num_workers, max_ctx=eng.cfg.max_ctx,
                   model=dict(family=eng.mc.family, layers=m.n_layers, hidden=m.hidden, vocab=m.vocab),
                   formats=sorted({eng.plan.format_name(k) for k in eng.plan.formats}) or ["fp16"],
                   weight_mib=eng.plan.total_bytes / 2 ** 20)
    return env


def spec_name_for(mc) -> Optional[str]:
    """The perf-model spec with the same shapes, if any."""
    from .sched.config import ModelDims
    from .specs import MODELS

    for name, spec in MODELS.items():
        if ModelDims.from_spec(spec) == mc.dims:
            return name
    return None


def theoretical(mc, gpu: str, fmt: str, ctx: int) -> Optional[Dict[str, Any]]:
    from .perf import estimate

    name = spec_name_for(mc)
    if name is None:
        return None
    e = estimate(gpu, name, fmt, ctx)
    return {"label": "THEORETICAL ESTIMATE (analytical model, not a measurement)", "gpu_spec": gpu, "model_spec": name,
            "fmt": fmt, "ctx": ctx, "megakernel_tok_s": e.mk_tok_s, "conventional_tok_s": e.conv_tok_s,
            "bandwidth_ceiling_tok_s": e.ceiling_peak_tok_s}


def report_markdown(result: Dict[str, Any]) -> str:
    env = result["environment"]
    lines = [f"# Benchmark ({env.get('time')}, commit {env.get('git_commit')})", "",
             f"device: {env.get('device')} ({env.get('arch')}), {env.get('workers')} workers; model "
             f"{env.get('model')}; formats {env.get('formats')}", ""]
    if env.get("arch") == "emu":
        lines += ["**EMULATOR RUN: these numbers measure the Python emulator, not a GPU.**", ""]
    lines += ["| prompt | gen | TTFT s (median) | decode tok/s (median, min-max) | ITL ms p50 / p99 | "
              "llama.cpp pp tok/s | llama.cpp tg tok/s |", "|---|---|---|---|---|---|---|"]
    llama = result.get("llama_cpp") or []
    for r in result["megakernel"]:
        dec, itl = r["decode_tok_s"], r["itl_ms"]
        pp = next((x for x in llama if x["kind"] == "pp" and x["n_prompt"] == r["prompt_len"]), None)
        tg = next((x for x in llama if x["kind"] == "tg" and x["n_gen"] == r["gen_len"]
                   and x["n_depth"] == r["prompt_len"]), None)
        tg_note = ""
        if tg is None:
            tg = next((x for x in llama if x["kind"] == "tg" and x["n_gen"] == r["gen_len"] and x["n_depth"] == 0), None)
            tg_note = " (depth 0)"
        cells = [str(r["prompt_len"]), str(r["gen_len"]), f"{r['ttft_s']['median']:.4f}",
                 f"{dec['median']:.1f} ({dec['min']:.1f}-{dec['max']:.1f})", f"{itl['p50']:.2f} / {itl['p99']:.2f}",
                 f"{pp['avg_ts']:.1f} ± {pp['stddev_ts']:.1f}" if pp else "-",
                 f"{tg['avg_ts']:.1f} ± {tg['stddev_ts']:.1f}{tg_note}" if tg else "-"]
        lines.append("| " + " | ".join(cells) + " |")
    est = result.get("theoretical")
    if est:
        lines += ["", f"{est['label']}: {est['model_spec']} {est['fmt']} on {est['gpu_spec']} at ctx {est['ctx']}: "
                      f"megakernel {est['megakernel_tok_s']:.0f} tok/s, conventional {est['conventional_tok_s']:.0f} "
                      f"tok/s, bandwidth ceiling {est['bandwidth_ceiling_tok_s']:.0f} tok/s"]
    lines += ["", "Notes: llama-bench does not sample; megakernel samples (greedy) on the GPU in the same launch. "
                  "megakernel prefill is one launch per prompt token (DESIGN D5), so TTFT grows linearly with "
                  "the prompt."]
    return "\n".join(lines)


def run_benchmark(eng, prompt_lens: Sequence[int], gen_len: int, repeats: int = 3, warmup: int = 1,
                  llama_cmd: Optional[Sequence[str]] = None, estimate_gpu: Optional[str] = None,
                  estimate_fmt: Optional[str] = None, log=lambda s: None) -> Dict[str, Any]:
    res: Dict[str, Any] = {"environment": environment(eng), "megakernel": [], "llama_cpp": None}
    for P in prompt_lens:
        st = bench_engine(eng, P, gen_len, repeats, warmup, seed=P)
        s = st.summary()
        log(f"megakernel prompt {P}: decode {s['decode_tok_s']['median']:.1f} tok/s (median of {repeats}), "
            f"TTFT {s['ttft_s']['median']:.3f} s")
        res["megakernel"].append(s)
    if llama_cmd:
        log("running: " + " ".join(llama_cmd))
        res["llama_cpp"] = run_llama_bench(llama_cmd)
        res["llama_cmd"] = list(llama_cmd)
    if estimate_gpu:
        res["theoretical"] = theoretical(eng.mc, estimate_gpu, estimate_fmt or "fp16", max(prompt_lens) + gen_len)
    return res


def save(result: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)


__all__ = ["RunStats", "bench_engine", "llama_bench_command", "parse_llama_bench_json", "run_llama_bench",
           "environment", "theoretical", "report_markdown", "run_benchmark", "save", "asdict"]
