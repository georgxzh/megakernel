# STATUS

**Current phase:** Phase 1 (design doc) complete. Next: Phase 2 (performance model).

## What exists
- `docs/DESIGN.md`: architecture (mermaid), NVIDIA→AMD terminology, persistent kernel and
  occupancy conditions, instruction set and 128-byte instruction format, memory layout,
  epoch-counter synchronization (exact fence/atomic pattern), per-layer dependency graph,
  hazard analysis, scheduler + deadlock-freedom proof, LDS page plan, GPU sampling, host loop,
  configuration, debugging, supported model shapes, deviations and risks.
- Repo hygiene: `.gitattributes` (LF line endings), `.gitignore`, README stub, CHANGELOG.

## Tested
- Nothing yet (no code exists). The simulator in Phase 3 will be the first tested component.

## Untested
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
