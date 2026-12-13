# Setup later (nothing here has been installed)

Under the project rules, nothing was installed, downloaded, compiled or run on a GPU while
this repository was written. This file lists everything a later GPU session needs, in the
order to do it. **Every command below is for you to run when you decide to. None of them has
been run.** Versions and flag names come from memory: each one marked **(verify)** needs
checking against the current documentation first.

## 0. What was found on the development machine (read-only checks, 2026-12-12)

| Tool | Found? | Needed for |
|---|---|---|
| `hipcc` / ROCm (or HIP SDK on Windows) | no | compiling `hip/` |
| `make` | no | `hip/Makefile` (CMake works instead) |
| `cmake` | yes (`C:\Program Files\CMake`) | `hip/CMakeLists.txt` (needs ≥ 3.21 with HIP language support) |
| Python 3 | yes (3.14.6, 3.11.9) | everything in `megakernel/`, `tools/`, `tests/` (standard library only) |
| PyTorch | not installed | `megakernel/reference/torch_ref.py`, ladder step `real_model` |
| `transformers`, `tokenizers` | not installed | checking the loader, tokenizer and chat formats against HF (§6) |
| numpy | not installed (optional) | fast bf16→fp16 conversion and on-load quantization. Without numpy, quantizing a 1–3B safetensors model on load takes minutes; a Q4_0/Q8_0 GGUF repacks in seconds. The numpy paths are untested; `MEGAKERNEL_NO_NUMPY=1` forces the stdlib path. |
| `jinja2` | not installed (optional) | rendering chat templates the four built-in formats do not recognize (untested path) |
| llama.cpp (`llama-bench`, `llama-quantize`, `convert_hf_to_gguf.py`) | not installed | the benchmark baseline; making pure Q4_0/Q8_0 GGUF files |
| Model checkpoints / GGUF files | none (no downloads) | ladder step `real_model`, and every real run |
| A supported Radeon GPU | not checked | running anything in `hip/` |

## 1. Choose a platform

The code targets **Linux + ROCm** first. That is where `hipLaunchCooperativeKernel`,
`wall_clock64` and the cache-control behaviour the synchronization protocol relies on are
best documented.

| | Linux + ROCm (recommended) | Windows + AMD HIP SDK |
|---|---|---|
| Toolchain | ROCm 6.x or newer. Check which release first lists your card **(verify)**: gfx1100 (RX 7900 XTX / XT / GRE) has been supported longest; gfx1201 (RX 9070) needs a recent release | HIP SDK for Windows (ships `hipcc` / clang and the HIP runtime) |
| Build | `make -C hip` or CMake | CMake only. The Makefile assumes a Unix shell and `.so` |
| Library | `build/libmegakernel.so` | `build/megakernel.dll` (`find_library` looks for both names) |
| Cooperative launch | supported | **verify**. If it is missing or refused, ladder step `smoke` fails with a launch error, not a hang |
| PyTorch for the reference | ROCm wheels or CPU | CPU-only works (`device="cpu"`), just slower |
| Watchdog | none by default | WDDM's timeout detection (TDR) resets the GPU if a launch runs for more than about 2 s **(verify)**. A decode launch is far shorter, but a hang that outlives the spin timeout would trigger it |

On both platforms, a display on the same GPU is fine. The occupancy check sets the worker
count from what is actually co-resident.

WSL is excluded by the project rules and was not considered.

### Linux + ROCm, outline (follow AMD's install guide; verify)
1. Install ROCm with AMD's installer for your distribution. Add your user to the `render` and
   `video` groups, then log in again.
2. Check that `rocminfo | grep gfx` lists `gfx1100` or `gfx1201`, and that
   `hipcc --version` runs.
3. In your own shell, if the installer did not do it: `export PATH=/opt/rocm/bin:$PATH`.

### Windows + HIP SDK, outline (follow AMD's HIP SDK page; verify)
1. Install a current Adrenalin driver and the AMD HIP SDK for Windows.
2. Open a new terminal and check that `hipcc --version` runs.
3. Build with CMake (§3). The SDK's CMake integration (`HIP_PATH`, `CMAKE_HIP_COMPILER`, the
   generator to use) differs between releases, so check its docs.

## 2. Python environment

Everything that has run so far uses only the standard library. Put the optional packages
in a virtual environment inside the project so nothing global changes:

```sh
python -m venv .venv                          # .venv/ is git-ignored
. .venv/bin/activate                          # Windows: .venv\Scripts\activate
pip install numpy                             # optional: fast loading and quantization
pip install torch                             # the reference; ROCm wheels: see pytorch.org (verify the index URL)
pip install transformers tokenizers jinja2    # HF comparisons (§6)
```

The numpy paths are untested, so run the suite both ways once numpy is installed:

```sh
python -m unittest discover -s tests/unit -t .
MEGAKERNEL_NO_NUMPY=1 python -m unittest discover -s tests/unit -t .
```

## 3. Build the library

```sh
python tools/gen_isa_header.py --check     # hip/include/mk_isa.h matches megakernel/isa.py
make -C hip                                # Linux: build/libmegakernel.so for gfx1100 + gfx1201
make -C hip ARCHS=gfx1100                  # one target: faster rebuilds while fixing errors
make -C hip isa                            # keep the ISA for the inspection checklist
# or, on either platform:
cmake -S hip -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build -j
```

The output goes to `build/` **at the repository root**, which is where
`megakernel.runtime.hip.find_library()` looks. If it ends up anywhere else, point
`MEGAKERNEL_LIB` at the file from your own shell; this project never sets environment
variables.

Expect compile errors first, because this code has never met a compiler (top risk 1 in
STATUS.md). After fixing them:

- If a fix changes a struct, an op's arguments or a constant the Python side mirrors, rerun
  the unit tests and `tools/gen_isa_header.py --check`.
- The host checks the layout when it loads the library (`check_build_info`), so a mismatch
  fails loudly instead of silently.

Then work through the ISA inspection checklist in [hip/README.md](../hip/README.md):

- coherent loads, and the cache invalidation in the acquire fence;
- hardware fp32 atomics and `v_dot2`;
- no scratch spills;
- `s_waitcnt` placement.

## 4. Bring-up ladder (order matters)

```sh
python tools/gpu_ladder.py --json ladder.json                    # stops at the first failing step
python tools/gpu_ladder.py --only smoke                          # rerun one step while fixing it
MK_GPU_TESTS=1 python -m unittest tests.gpu.test_gpu_ladder      # the same steps as unit tests
```

| Step | Needs | If it fails, look at |
|---|---|---|
| `library` | the built library | `MEGAKERNEL_LIB`; the `check_build_info` mismatch report; occupancy 0 (LDS over budget) |
| `smoke` | — | launch error (cooperative launch); TIMEOUT (residency, R1); the error record; NaN logits |
| `one_layer` | — | the stage `diag` names: `k`/`v` → QKV_ROPE, `mid` → attention / O-projection, `out` → MLP, `logits` → LM head |
| `tiny_models` | — | if only int8/int4 fail: the quantized tile path (`mk_quant.h`) |
| `workers` | — | failing only at high worker counts points at residency or the schedule |
| `errors` | — | the spin-timeout / abort path. A hang here means the timeout never fires |
| `determinism` | — | memory ordering (R2): stale reads show up as rare, non-reproducible differences |
| `long_context` | — | attention split-K at long context, YaRN, KV indexing past 8k |
| `real_model` | `MK_MODEL=<HF dir>`, PyTorch | real shapes (vocab 151936 / 128256, head_dim 64 / 128), bf16→fp16 conversion |

Only once every step passes:

```sh
python tools/timeline.py capture <model> --tokens 16 --out tl/   # expect no bad_order entries
python -m megakernel generate <model> -p "Hello" --max-tokens 32
python -m megakernel chat <model>
```

## 5. Models and GGUF files

Download these from Hugging Face when you decide to. Licenses differ: the Llama models are
gated and need an accepted license and a token.

| Model | Repository (verify the names) |
|---|---|
| Qwen2.5-0.5B / 1.5B / 3B Instruct | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` |
| Qwen3-0.6B / 1.7B | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` |
| Llama-3.2-1B / 3B Instruct | `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` |

Each HF directory needs:

- `config.json`;
- the `*.safetensors` shards, plus the index;
- `tokenizer.json`, `tokenizer_config.json` and `generation_config.json`.

Keep models outside the repository, or under `models/`, which is git-ignored.

GGUF files are used by the benchmark and the GGUF loader. Only F32 / F16 / BF16 / Q8_0 /
Q4_0 tensors are supported, so make **pure** files with llama.cpp:

```sh
python convert_hf_to_gguf.py /path/to/Qwen2.5-1.5B-Instruct --outtype f16 --outfile qwen2.5-1.5b-f16.gguf
llama-quantize --pure qwen2.5-1.5b-f16.gguf qwen2.5-1.5b-q4_0.gguf Q4_0
llama-quantize --pure qwen2.5-1.5b-f16.gguf qwen2.5-1.5b-q8_0.gguf Q8_0
```

To check the q/k row un-permutation without a GPU (DESIGN §7a, verify), convert Llama-3.2-1B
to an **F16** GGUF and compare its tensors with the safetensors directory. Both sources use
HF tensor names. A bf16 → fp16 rounding difference would show up as a mismatch on every
tensor, while a wrong permutation shows up only on `q_proj` / `k_proj`:

```python
from megakernel.hf import Checkpoint
from megakernel.quant.gguf import GgufSource
st, gg = Checkpoint.open("Llama-3.2-1B-Instruct"), GgufSource("llama-3.2-1b-f16.gguf")
bad = [n for n in st.names() if n in gg and st.fp16_bytes(n) != gg.fp16_bytes(n)]
print(bad)   # expected: []
```

The pure-Python emulator is far too slow for 1B-parameter models, so do the end-to-end
checks on the GPU (ladder step `real_model`).

## 6. Checks against Hugging Face (text layer and loader)

1. **Tokenizer.** For each target model, encode a few MB of mixed text with HF `tokenizers`
   and with `megakernel.text.Tokenizer.from_dir`, and check that the ids are equal. Mix in
   code, CJK, emoji, digits, whitespace runs, `\r\n` and special-token strings. Also compare
   `from_gguf` on a llama.cpp-converted file.
2. **Chat formats.** Compare
   `tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)` with
   `ChatFormat.render` for:
   - Qwen2.5;
   - Qwen3, with `enable_thinking` both ways, and multi-turn with reasoning;
   - Llama 3.2, passing the same `date_string`.
3. **Model numerics.** Run
   `megakernel.reference.torch_ref.compare_with_transformers(model_dir, tokens)`. It checks the
   PyTorch reference against `transformers`; that reference is what ladder step
   `real_model` trusts.
4. **YaRN.** Compare `rope_inv_freq` and `attn_scale` with `transformers`' RoPE utilities for
   a YaRN config. HF has changed how the factor is derived across versions **(verify)**.
5. **fp16 range (top risk 6 in STATUS.md), on a CPU, before the first GPU run.** The kernel
   rounds the RMSNorm outputs and SiLU(gate)·up to fp16. Any value above 65504 becomes inf,
   and then the logits become NaN. Check each target model on a few hundred tokens of real
   chat text:

   ```python
   from megakernel.reference.torch_ref import fp16_range_report
   r = fp16_range_report("Qwen2.5-1.5B-Instruct", token_ids)
   print(r["overflow_layers"], r["worst_h"], r["finite_logits"])   # want [], < 65504, True
   ```

   If a model overflows, the kernel needs a wider intermediate before that model can run:
   bf16 `h_buf` with `v_dot2_f32_bf16`, or per-row scaling of `down`. That is a code change,
   not a setting.

## 7. Benchmark against llama.cpp

Build llama.cpp with HIP for the same GPU, for example
`cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100` (flag names verify). Then follow the
method in [BENCHMARK.md](BENCHMARK.md):

```sh
python tools/bench.py qwen2.5-1.5b-q4_0.gguf --prompt-lens 128,1024,4096 --gen 128 \
    --llama-bench /path/to/llama-bench --llama-depth --estimate-gpu "RX 7900 XTX" \
    --json bench.json --md bench.md
```

First check two things about the installed `llama-bench`:

- that it accepts `-d` (depth). If it doesn't, drop `--llama-depth`; the report then marks
  llama.cpp's generation rows as depth 0;
- that its `-o json` output has the fields `n_prompt n_gen n_depth avg_ts stddev_ts`.

## 8. Opt-in tests that have never run

| Command | What it does |
|---|---|
| `MK_SOCKET_TESTS=1 python -m unittest tests.unit.test_serving` | binds 127.0.0.1 on a free port (may trigger a Windows Firewall prompt) |
| `MK_GPU_TESTS=1 [MK_GPU_INDEX=0] [MK_MODEL=dir] python -m unittest tests.gpu.test_gpu_ladder` | the GPU ladder |

`MK_SLOW_TESTS=1 python -m unittest tests.unit.test_simulator` (every real model shape
through the simulator) has run and passes; it is opt-in only because it is slow.

## 9. After the first run

Record the following in STATUS.md:

- the ladder results;
- compiler fixes, and any deviations they forced (in `hip/README.md`);
- every (verify) item that turned out wrong;
- measured numbers, labeled with the GPU, driver, ROCm version, clocks and commit.

Then replace the guessed constants with measured ones: the simulator's cost model, the perf
model's overhead parameters, and the ladder's tolerances.
