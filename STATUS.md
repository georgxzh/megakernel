# STATUS

**Current phase:** Phase 3 (simulator) complete. Next: Phase 4 (HIP kernels).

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
- `megakernel/isa.py`: opcodes, flags, 32-word instruction encoding (single source of truth).
- `megakernel/sched/`: model dims + schedule config, per-token dependency graph, cost model,
  `nondelay` and `rank` list schedulers, static validator. This is the real scheduler the GPU will use.
- `megakernel/sim/`: interpreter simulator (interleaving explorer + timed discrete-event
  engine), vector-clock race checker, dataflow-coverage checker, idle-time report, Chrome
  trace export. `tools/simulate.py` CLI. `docs/SIMULATOR.md` with simulated results.
- Repo hygiene: `.gitattributes` (LF line endings), `.gitignore`, README stub, CHANGELOG.

## Tested (pure Python, run locally with `python -m unittest discover -s tests/unit -t .`)
All 55 unit tests pass on Python 3.14.6 (~12 s). `MK_SLOW_TESTS=1` additionally runs every
real model through the simulator (passes, ~26 s extra).
- `test_perf_model.py` (14): arithmetic of the performance model, not its assumptions.
- `test_isa.py` (9): encode/decode round trips, header layout, rejection of bad values/words.
- `test_scheduler.py` (12): config constraints for all 7 models, graph tiling (every row
  block / k chunk / zero range / vocab block exactly once), static validity for 7 models x 2
  policies and 4 tiny shapes x 6 worker counts, determinism, load balance, validator catches.
- `test_simulator.py` (20): the real scheduler output survives 6 interleaving strategies x
  seeds x 7 configs x 4 tiny shapes x 3 worker counts over 3 tokens (no deadlock, no race,
  dataflow complete), uint32 counter wrap, 7-token parity/zeroing, real-model smoke test,
  timed engine invariants, and **11 fault injections that must be caught (all are)**.

What "tested" means here: the *protocol* (instruction lists, counters, ordering,
buffer reuse, accumulator zeroing) is verified in simulation. The GPU's implementation of
that protocol (fences, cache bits, atomics) is not.

## Untested
- The cost model behind the simulator's timings (fixed ns per instruction, signal latency,
  per-worker bandwidth) is guessed. Simulated efficiencies are not measurements.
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
- Store-or-add rule for split-K partials, and the `nondelay` scheduler policy (DESIGN §5, §11).

## Top risks (first GPU run)
See DESIGN.md §18 (R1–R4); the final list will be expanded in Phase 9.
