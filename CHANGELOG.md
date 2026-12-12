# Changelog

All notable changes to this project. Dates are YYYY-MM-DD.

## [Unreleased]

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
