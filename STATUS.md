# STATUS

**Current phase:** Phase 2 (performance model) complete. Next: Phase 3 (simulator).

## What exists
- `docs/DESIGN.md`: architecture (mermaid), NVIDIA→AMD terminology, persistent kernel and
  occupancy conditions, instruction set and 128-byte instruction format, memory layout,
  epoch-counter synchronization (exact fence/atomic pattern), per-layer dependency graph,
  hazard analysis, scheduler + deadlock-freedom proof, LDS page plan, GPU sampling, host loop,
  configuration, debugging, supported model shapes, deviations and risks.
- `docs/PERF_MODEL.md`: bandwidth ceilings (fp16/int8/int4) for 11 Radeon cards × 7 models,
  launch-gap model (conventional vs megakernel) with three assumption scenarios. All numbers
  are theoretical estimates. GPU specs are from memory (verify).
- `megakernel/specs.py` (GPU, model and weight-format specs), `megakernel/perf.py` (model),
  `tools/perf_model.py` (CLI, regenerates the doc tables). Standard library only.
- Repo hygiene: `.gitattributes` (LF line endings), `.gitignore`, README stub, CHANGELOG.

## Tested (pure Python, run locally with `python -m unittest discover -s tests/unit -t .`)
- `tests/unit/test_perf_model.py`: 14 tests, passing on Python 3.14.6. They check parameter
  counts against published sizes, format bit costs, formula consistency, monotonicity, the CLI,
  and doc regeneration. They test the *arithmetic*, not whether the assumptions are true.

## Untested
- The perf model's overhead parameters (gap µs, barrier µs, ...) are guesses. The GPU
  specs are unverified.
- The entire design is unverified on hardware. Every hardware fact marked **(verify)** in
  DESIGN.md comes from memory.

## Environment notes (read-only checks, 2026-12-11)
- git 2.53.0, gh 2.92.0 (logged in), Python 3.14.6 (`python`) / 3.11.9 (`python3`).
- No ROCm, hipcc, PyTorch or GPU tooling checked or installed (by design).
- GitHub remote: `github.com/georgxzh/megakernel` (private). Note: `gh auth status` showed
  `georgexu1118-ctrl` as the active account, but the repo was created under `georgxzh`.

## Open questions
- Which Radeon card is the target? Defaulting to gfx1100 (RX 7900 XTX) until told otherwise.
- Should the repo live under a different GitHub account?

## Design decisions awaiting hardware validation
- Epoch counters instead of per-step resets (DESIGN §8, D2).
- `-mcumode` + cooperative launch for residency (DESIGN §4).
- On-GPU sampling limited to top-64 candidates (DESIGN §13, D1).

## Top risks (first GPU run)
See DESIGN.md §18 (R1–R4); the final list will be expanded in Phase 9.
