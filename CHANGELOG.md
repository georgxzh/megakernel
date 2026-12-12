# Changelog

All notable changes to this project. Dates are YYYY-MM-DD.

## [Unreleased]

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
