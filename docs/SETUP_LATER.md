# Setup later (nothing here has been installed)

Per the project rules, nothing is installed on the development machine. This file lists what
a later GPU run needs. Phase 9 completes it with exact steps.

## Missing on the development machine (read-only checks, 2026-12-12)

| Tool | Found? | Needed for |
|---|---|---|
| `hipcc` / ROCm (or HIP SDK on Windows) | no | compiling `hip/` |
| `make` | no | `hip/Makefile` (alternatively use CMake) |
| `cmake` | yes (`C:\Program Files\CMake`) | `hip/CMakeLists.txt` |
| Python 3 | yes (3.14.6, 3.11.9) | tools and tests (stdlib only so far) |
| PyTorch, `safetensors` | not checked | reference comparisons (Phases 5, 8) |
| A supported Radeon GPU (gfx1100 / gfx1201) | not checked | running anything in `hip/` |

## First GPU bring-up (order matters)

1. `python tools/gen_isa_header.py --check`
2. Build `hip/` (see hip/README.md) and go through its ISA inspection checklist.
3. `mk_build_info_host` vs `mk_build_info_device`, `mk_device_info` (LDS, occupancy, CU count).
4. Single-op tests against the PyTorch reference, then one layer, then a full token
   (Phase 8 tests).
