# STATUS

**Current phase:** Phase 4 (HIP kernels) complete: written, **never compiled or run**. Next: Phase 5 (host Python package).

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
- `hip/` (Phase 4, **UNTESTED ON GPU**): the persistent interpreter kernel `mk_megakernel`
  and all fused fp16 instructions (`QKV_ROPE`, `ATTN_PARTIAL`, `ATTN_REDUCE`, `O_PROJ_RESID`,
  `GATE_UP_SILU`, `DOWN_RESID`, `LM_HEAD`, `SAMPLE`), the counter protocol with commented
  sync points, the LDS page ring that streams the next instruction's weights while waiting,
  radix-select top-K and Philox sampling, a C host API for ctypes, CMake and Makefile builds
  for gfx1100/gfx1201, `hip/README.md` (file map, ISA inspection checklist).
  `hip/include/mk_isa.h` is generated from `megakernel/isa.py` by `tools/gen_isa_header.py`.
- `megakernel/kernel_ref.py`: pure-Python mirrors of the device algorithms (Philox, radix
  select, block top-K, the SAMPLE pipeline, tile streams, page ring protocol, RoPE layout,
  split attention), used by the tests.

## Tested (pure Python, run locally with `python -m unittest discover -s tests/unit -t .`)
All 84 unit tests pass on Python 3.14.6 (~20 s). `MK_SLOW_TESTS=1` additionally runs every
real model through the simulator (passes).
- `test_perf_model.py` (14): arithmetic of the performance model, not its assumptions.
- `test_isa.py` (9): encode/decode round trips, header layout, rejection of bad values/words.
- `test_scheduler.py` (12): config constraints for all 7 models, graph tiling (every row
  block / k chunk / zero range / vocab block exactly once), static validity for 7 models x 2
  policies and 4 tiny shapes x 6 worker counts, determinism, load balance, validator catches.
- `test_simulator.py` (20): the real scheduler output survives 6 interleaving strategies x
  seeds x 7 configs x 4 tiny shapes x 3 worker counts over 3 tokens (no deadlock, no race,
  dataflow complete), uint32 counter wrap, 7-token parity/zeroing, real-model smoke test,
  timed engine invariants, and **11 fault injections that must be caught (all are)**.
- `test_isa_header.py` (3): the generated HIP header is up to date with `isa.py` and its
  constants/hash are right.
- `test_kernel_logic.py` (26): the *algorithms* of the HIP code through their Python mirrors:
  Philox4x32-10 against the Random123 known-answer vectors; radix select and top-K against
  brute force (with ties, wave 32/64); the SAMPLE pipeline equals the exact top-64 for random,
  adversarial (one block holds all top logits) and tiny vocabularies; the sampling
  distribution equals HF's temperature → top-k → top-p warpers; matvec tile streams cover
  every (row, k) exactly once in consume order; attention splits cover keys `[0, pos]`
  exactly once; the page-ring protocol never overwrites a live page (and two broken variants
  are caught); RoPE on pair-interleaved rows equals HF RoPE; split attention + merge equals
  softmax attention.
- Test findings fixed in Phase 4: SAMPLE could return fewer than 64 tokens when blocks were
  small (now K = min(64, V), and the scheduler sizes K_b so the candidates can hold them);
  the ring model's wait semantics.

What "tested" means here: the *protocol* (instruction lists, counters, ordering,
buffer reuse, accumulator zeroing) is verified in simulation. The GPU's implementation of
that protocol (fences, cache bits, atomics) is not.

## Untested
- **All GPU code in `hip/`.** It has never been compiled: `hipcc` is not installed here
  (by the project rules). Expect compile errors first. The Python mirrors test the
  algorithms, not the HIP code itself: a transcription error between the two is not caught.
- Not mirrored in Python at all: the matvec inner loop and its fp16 dot products, the
  coherent-load / fence / atomic implementation, LDS bank behaviour, the host C API.
- The cost model behind the simulator's timings (fixed ns per instruction, signal latency,
  per-worker bandwidth) is guessed. Simulated efficiencies are not measurements.
- The perf model's overhead parameters (gap µs, barrier µs, ...) are guesses. The GPU
  specs are unverified.
- The entire design is unverified on hardware. Every hardware fact marked **(verify)** in
  DESIGN.md comes from memory.

## Environment notes (read-only checks, 2026-12-11)
- git 2.53.0, gh 2.92.0 (logged in), Python 3.14.6 (`python`) / 3.11.9 (`python3`).
- No ROCm, hipcc, PyTorch or GPU tooling checked or installed (by design).
- 2026-12-12 read-only `where` checks: `hipcc` not found, `make` not found, CMake present
  (`C:\Program Files\CMake`). Recorded in docs/SETUP_LATER.md.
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
See DESIGN.md §18 (R1–R4); the final list will be expanded in Phase 9. Specific to the
Phase 4 code, most likely to break first:
1. **Compile errors** (never compiled): `_Float16`/`__half` mixing, builtin availability
   (`__builtin_amdgcn_fdot2`, `__builtin_amdgcn_fence`, `wall_clock64`), template code.
2. **Coherence of in-kernel data** (R2): the agent-scope relaxed atomic loads must bypass the
   non-coherent L0/GL1 caches; check the ISA (hip/README.md checklist).
3. **LDS over budget or occupancy 0**: `MkLds` is near 64 KB; any growth makes the launch fail
   (the host checks `max_active_blocks_per_cu`).
4. **Register spills** in the ring (two `MkJob`s plus two register stages per thread).
5. **Wave64 build** (`MK_WAVE64`): written for both widths, but only the wave32 path is
   the default; reductions and ballots differ.
6. **SAMPLE edge cases**: many ties at the 64th logit, or `top_p` with NaN logits.

## Phase 5 notes
- Prefill needs a second program without `LM_HEAD`/`SAMPLE` (D10).
- The loader must apply the q/k row permutation (pair interleave), keep weights row-major,
  and pass `block_rows` / `lm_candidates` from the resolved schedule config.
