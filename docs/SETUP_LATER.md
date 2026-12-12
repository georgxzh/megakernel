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
| PyTorch | not installed (not checked further) | `megakernel/reference/torch_ref.py` (real-model reference, untested) |
| `transformers` | not installed | `torch_ref.compare_with_transformers` only (optional) |
| numpy | optional | faster bf16→fp16 conversion in `hf/safetensors.py` and quantization in `quant/formats.py` (the stdlib paths are used without it; numpy paths untested). Without numpy, quantizing a 1–3B safetensors model on load takes minutes; a Q4_0/Q8_0 GGUF file repacks in seconds. |
| llama.cpp | not installed | the benchmark baseline (Phase 8), `llama-quantize --pure` to make pure Q4_0/Q8_0 GGUF files |
| A real GGUF file (Q4_0 / Q8_0, `--pure`) | no (no downloads) | checking the llama q/k row un-permutation against llama.cpp's converter (DESIGN §7a, verify) |
| A real checkpoint (e.g. Qwen2.5-0.5B-Instruct safetensors) | no (no downloads) | first end-to-end run |
| A supported Radeon GPU (gfx1100 / gfx1201) | not checked | running anything in `hip/` |

## Library location

`megakernel.runtime.hip.find_library()` looks for `$MEGAKERNEL_LIB`, else
`hip/build/libmegakernel.so` (Linux) or `hip/build/megakernel.dll` (Windows HIP SDK). Point
`MEGAKERNEL_LIB` at the built library if it lives elsewhere (set it in your own shell; this
project never changes environment variables).

## First GPU bring-up (order matters)

1. `python tools/gen_isa_header.py --check`
2. Build `hip/` (see hip/README.md) and go through its ISA inspection checklist.
3. `mk_build_info_host` vs `mk_build_info_device`, `mk_device_info` (LDS, occupancy, CU count).
4. Single-op tests against the PyTorch reference, then one layer, then a full token
   (Phase 8 tests).
