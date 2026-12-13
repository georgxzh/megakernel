# Changelog

All notable changes to this project. Dates are YYYY-MM-DD.

## [Unreleased]

### 2026-12-13 — Phase 9: setup guide, README, license, top risks
- docs/SETUP_LATER.md: the complete ordered guide for the first GPU session (platform
  choice, venv, build, bring-up ladder, models and GGUF, HF checks, fp16 range check,
  benchmark, opt-in tests, what to record).
- README: running-on-a-GPU section, license, layout. hip/README points at the ladder.
- LICENSE (MIT).
- STATUS: final ranked list of 12 top risks, each with the check that catches it.
- Windows fixes (untested): `MK_EXPORT` on every C API function; `os.add_dll_directory` for
  the HIP runtime from `HIP_PATH` / `ROCM_PATH`; `find_library` also looks in
  `build/Release/` and `build/RelWithDebInfo/`. Fixed the library path in SETUP_LATER.
- `torch_ref.fp16_range_report`: per-layer maxima of the kernel's fp16 buffers on a real
  model, on a CPU (untested, no torch).
- Tests: `TestHipBindingStatic` (2): every C API function is exported and bound, and the
  DLL directory list. 206 unit tests pass.

### 2026-12-12 — Phase 8: GPU test ladder, diagnostics, benchmark and timeline tools (not run on GPU)
- Added `megakernel/diag.py`: teacher-forced, layer-by-layer comparison of two engines that
  names the first divergent position / layer / stage (k, v, mid, out, logits).
- Added the bring-up ladder: `tests/gpu/ladder.py` (9 steps, from library load to a real
  model), `tests/gpu/test_gpu_ladder.py` (`MK_GPU_TESTS=1`, or `MK_LADDER_DUT=emu`) and
  `tools/gpu_ladder.py`.
- Added `megakernel/timeline.py` and `tools/timeline.py`: RECORD_TIMING capture, JSON dump,
  analysis, and a Chrome/Perfetto trace in the simulator's format.
- Added `megakernel/bench.py` and `tools/bench.py`: TTFT, decode tok/s, inter-token latency
  percentiles; a `llama-bench` runner and parser; a labeled theoretical estimate; JSON and
  markdown output.
- Emulator: synthetic RECORD_TIMING stamps (`SYNTH_TICKS`). The engine clears the timing
  buffer per session. `sim/report.py` takes a label and a trace source.
- Tests: `test_tools.py` (18). 204 unit tests pass.
- docs/BENCHMARK.md; DESIGN §16; SETUP_LATER bring-up order; README tools section.

### 2026-12-12 — Phase 7: text layer, long context, CLI, OpenAI server
- Added `megakernel/text/`:
  - `tokenizer.py`: byte-level BPE from `tokenizer.json` or GGUF metadata; Oniguruma
    patterns translated to Python `re`.
  - `chat.py`: Qwen2.5 / Qwen3 / Llama 3.x chat formats, history fitting.
  - `generate.py`: `TextEngine` with stop strings, streaming text and finish reasons.
- Added `megakernel/server.py` (OpenAI-compatible, SSE, batch 1) and `megakernel/cli.py` /
  `python -m megakernel` (`info`, `tokenize`, `generate`, `chat`, `serve`).
- RoPE: `linear` and `yarn` scaling; the YaRN attention factor is folded into `attn_scale`.
  GGUF `rope.scaling.*` metadata is read.
- Tests: `test_text.py` (24) and `test_serving.py` (20 + 1 opt-in socket test), including
  decode at position 9000. 186 tests pass.
- DESIGN §17a, D15–D18; SETUP_LATER checks for tokenizer and chat templates.

### 2026-12-12 — Phase 6: quantization
- Added `megakernel/quant/`: int8 / int4 formats (groups of 32, fp16 scales; GGUF Q8_0 /
  Q4_0 compatible), llama.cpp reference quantizers, `QuantConfig`, GGUF v2/v3 reader/writer
  and `GgufSource` (HF view of a GGUF model, llama q/k un-permutation, `rope_freqs`).
- HIP (untested): `mk_quant.h`; byte-based tiles with scales in `mk_stream.h`; quantized
  matvec path; `MkBuildInfo` reports `qgroup/qkt/q8_rpt/q4_rpt` (from reserved words).
- Scheduler: `ScheduleConfig.k_align`; generated header gains `MK_SCHED_QGROUP/QKT/Q8_RPT/Q4_RPT`.
- Runtime: quantized packing (separate tied-head copy), emulator int8/int4 matvec,
  `EngineConfig.quant`, `open_engine` accepts `.gguf`; references quantize-dequantize.
- RoPE: `rope_scaling = {"rope_type": "factors"}` for GGUF frequency factors.
- Fix: safetensors reader closes the file when it rejects it.
- Tests: `test_quant.py` (27); 142 total, all passing. DESIGN §7a, §12a, D12–D14.

### 2026-12-12 — Phase 5: host Python package
- Added `megakernel/hf/` (safetensors reader/writer, dtype conversion, HF config parsing),
  `megakernel/runtime/` (weight packing, programs, ctypes structs, `HipDevice` binding
  (untested), `EmuDevice` functional emulator, `Engine`), `megakernel/reference/` (pure-Python
  HF-convention reference; PyTorch reference, untested).
- Kernel: `MkParams._pad1` → `parity` (residual slot chosen by the host, alternating across
  prefill and decode launches); `MkBuildInfo.off_params_parity`. Prefill uses a separate
  program without `LM_HEAD`/`SAMPLE` (resolves D10).
- Scheduler: `build_token_graph/build_schedule(with_head=...)`; `isa.layout_hash()` moved
  into `isa.py`. Simulator: `run_session` for multi-program sessions.
- Tests: `test_hf_loader.py` (9), `test_runtime.py` (22); 115 total, all passing. Test
  scratch files go to `.tmp/` inside the repo.
- README rewritten as a technical overview; DESIGN §14 updated for the two-program session.

### 2026-12-12 — Phase 4: HIP kernels (UNTESTED ON GPU)
- Added `hip/`: persistent interpreter `mk_megakernel`, fp16 fused instructions (QKV+RoPE,
  split attention + reduce, O-proj, gate/up+SiLU, down, LM head, sampling), counter protocol,
  LDS page ring with cross-instruction prefetch, radix-select top-K, Philox4x32-10, host C
  API, CMake + Makefile for gfx1100/gfx1201, `hip/README.md`. Nothing compiled or run.
- Added `tools/gen_isa_header.py` (generates `hip/include/mk_isa.h` from `isa.py`).
- Added `megakernel/kernel_ref.py` (Python mirrors of the device algorithms) and 29 tests
  (`test_isa_header.py`, `test_kernel_logic.py`). 84 total, all passing.
- Scheduler: kernel size limits (≤ 512 rows per instruction, head/group limits, SAMPLE pool),
  SAMPLE takes `block_rows`, `lm_candidates` is auto-sized. Simulated tables regenerated.
- DESIGN.md: deviations D7–D11 (row-major weights, row cap, tie handling, prefill LM head,
  fp16 rounding points), ring rules, revised SAMPLE algorithm.
- Added `docs/SETUP_LATER.md` (stub; completed in Phase 9).

### 2026-12-12 — Phase 3: simulator
- Added `megakernel/isa.py` (instruction format), `megakernel/sched/` (graph, cost model,
  schedulers, validator) and `megakernel/sim/` (interleaving + timed engines, race and
  coverage checkers, reports), `tools/simulate.py`, `docs/SIMULATOR.md`.
- Added 41 tests (isa, scheduler, simulator incl. 11 fault injections). 55 total, all passing.
- Simulator finding: the rank-order scheduler lost ~35% of bandwidth; added the `nondelay`
  policy (now default, 84–91% simulated efficiency on Qwen2.5/Llama).
- Simulator finding: deterministic mode was over-constrained by LDS size; removed (the
  kernel tiles K through the activation region). DESIGN.md §5, §11 and §12 updated.

### 2026-12-12 — Phase 2: performance model
- Added `megakernel/specs.py`, `megakernel/perf.py`, `tools/perf_model.py` (stdlib only).
- Added `docs/PERF_MODEL.md` with generated tables (theoretical estimates only).
- Added `tests/unit/test_perf_model.py` (14 tests, passing).

### 2026-12-11 — Phase 1: design
- Added `docs/DESIGN.md` (architecture, ISA, memory layout, sync protocol, dependency graph,
  hazard analysis, scheduler, LDS page plan, sampling, host loop, risks).
- Added `.gitattributes` to force LF line endings.

### 2026-12-11 — Step 0
- Created repository with .gitignore, README stub, STATUS.md and CHANGELOG.md.
