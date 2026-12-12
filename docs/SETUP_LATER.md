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
| HF `tokenizers` + real `tokenizer.json` files | no | checking `megakernel/text/tokenizer.py` token-for-token (see below) |
| `transformers` (`apply_chat_template`) | no | checking the built-in chat formats string-for-string (see below) |
| `jinja2` | optional, not installed | rendering chat templates the built-in formats do not recognize (untested path) |
| A supported Radeon GPU (gfx1100 / gfx1201) | not checked | running anything in `hip/` |

## Checks for the text layer (once the tools above exist)

1. Tokenizer: for each target model, encode a few MB of mixed text (code, CJK, emoji, digits,
   whitespace runs, `\r\n`, special-token strings) with HF `tokenizers` and with
   `megakernel.text.Tokenizer.from_dir`. The ids must be equal. Also compare `from_gguf` on a
   llama.cpp-converted file.
2. Chat formats: `tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)`
   vs `ChatFormat.render` for Qwen2.5, Qwen3 (`enable_thinking` both ways, multi-turn with
   reasoning) and Llama 3.2 (pass the same `date_string`).
3. Server over a real socket: `MK_SOCKET_TESTS=1 python -m unittest tests.unit.test_serving`
   binds 127.0.0.1 on a free port. It is off by default; nothing in the default test run
   opens a socket. Then try an OpenAI client against `python -m megakernel serve`.

## Library location

`megakernel.runtime.hip.find_library()` looks for `$MEGAKERNEL_LIB`, else
`hip/build/libmegakernel.so` (Linux) or `hip/build/megakernel.dll` (Windows HIP SDK). Point
`MEGAKERNEL_LIB` at the built library if it lives elsewhere (set it in your own shell; this
project never changes environment variables).

## First GPU bring-up (order matters)

1. `python tools/gen_isa_header.py --check`
2. Build `hip/` (see hip/README.md) and go through its ISA inspection checklist.
3. `mk_build_info_host` vs `mk_build_info_device`, `mk_device_info` (LDS, occupancy, CU count).
4. `python tools/gpu_ladder.py` (docs/BENCHMARK.md): library → one launch → one layer →
   tiny models (fp16/int8/int4) → worker counts → timeout path → determinism → position
   9000 → real model (`MK_MODEL`, needs PyTorch). It stops at the first failing step and
   names the first divergent position / layer / stage. The same steps as unit tests:
   `MK_GPU_TESTS=1 python -m unittest tests.gpu.test_gpu_ladder`.
5. `python tools/timeline.py capture MODEL --out tl/` and check that the trace looks sane
   (no `bad_order` entries; if there are many, `wall_clock64` is not a shared clock).
6. Benchmark: `python tools/bench.py MODEL.gguf --llama-bench PATH ...` needs a llama.cpp
   build with ROCm/HIP (`llama-bench`) and a GGUF of the same model (Q4_0 / Q8_0 / F16).
   Neither is installed or downloaded by this project. Check that `llama-bench` supports
   `-d` (depth) and `-o json` with fields `n_prompt n_gen n_depth avg_ts stddev_ts`.
7. Real-socket server test: `MK_SOCKET_TESTS=1 python -m unittest tests.unit.test_serving`
   (binds 127.0.0.1; may trigger a Windows Firewall prompt).
