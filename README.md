# megakernel

A batch-1 LLM decode engine for AMD Radeon GPUs (RDNA3 `gfx1100`, RDNA4 `gfx1201`; HIP/ROCm).
The whole forward pass of one token (every layer, the LM head and sampling) runs inside **one
persistent kernel launch**. That kernel is an interpreter that executes statically scheduled
instruction queues, one per compute unit.

> **Status: UNTESTED ON GPU.** None of the HIP code has been compiled or run. The protocol and
> the algorithms are verified in pure Python: a race-checking simulator, Python mirrors of the
> device algorithms, and a functional emulator that runs the whole host stack. Exactly what
> is and is not tested is listed in [STATUS.md](STATUS.md). Every performance number below
> is a **theoretical estimate or a simulation**, never a measurement.

## Why a megakernel

At batch 1, decoding is limited by memory bandwidth: each token reads every weight once. A
conventional engine launches ~260–680 kernels per token, and each launch boundary leaves the
GPU partly idle (launch latency, tail effects, cold caches). For small models that idle time is
as large as the useful streaming time. A persistent kernel removes those boundaries. It can
also start streaming the next operation's weights while it waits for that operation's inputs.

Theoretical estimates from [docs/PERF_MODEL.md](docs/PERF_MODEL.md) (RX 7900 XTX, 960 GB/s,
context 1024, "mid" assumption set; *not measurements*):

| Model / weights | bandwidth ceiling | conventional (est.) | megakernel (est.) |
|---|---|---|---|
| Qwen2.5-1.5B fp16 | 308 tok/s | 177 tok/s | 251 tok/s |
| Qwen2.5-1.5B int4 | — | 339 tok/s | 794 tok/s |
| Llama-3.2-1B fp16 | 383 tok/s | 241 tok/s | 316 tok/s |

The scheduler simulator ([docs/SIMULATOR.md](docs/SIMULATOR.md)) estimates schedule
efficiency at 67–91% of the bandwidth-only ideal, depending on the model. These figures come
from a guessed cost model.

## Architecture

```text
 host (Python, stdlib only)                          device: mk_megakernel, grid = #CUs, 256 threads
 ───────────────────────────                         ──────────────────────────────────────────────
 config.json + safetensors ──► WeightPlan            worker w (one workgroup per CU, all co-resident)
   (bf16→fp16, fused QKV,       │  one arena          ┌───────────────────────────────────────────┐
    pair-interleaved q/k rows)  ▼                     │ for ins in queue[w]:                      │
 ModelDims + ScheduleConfig ─► token DAG ─► list      │   fetch 128-B instruction                 │
   scheduler (nondelay) ─► per-worker queues ──────►  │   wait  counters ≥ epoch·count  ◄─ spin,  │
   decode program  (layers + LM head + SAMPLE)        │         while streaming tiles into LDS    │
   prefill program (layers only)                      │   exec  fused op (matvec / attn / ...)    │
 Engine: per launch MkParams{pos, epoch, parity, ..}  │   signal fence + release atomic add       │
   ──► hipLaunchCooperativeKernel ───────────────────►└───────────────────────────────────────────┘
   ◄── async read of token_ring[pos+1], MkState
```

### Instruction set

The format is defined once in [megakernel/isa.py](megakernel/isa.py), and
[tools/gen_isa_header.py](tools/gen_isa_header.py) generates `hip/include/mk_isa.h` from it.
Each instruction is 32 × u32 (128 B): an opcode/flags/layer word, two waits (counter, count),
a signal counter, an id, a cost hint, and up to 24 argument words. The library reports a
layout hash, and the runtime refuses to run if it doesn't match the Python side.

| Op | Fused work | Output |
|---|---|---|
| `QKV_ROPE` | RMSNorm → row block of fused `[q;k;v]` (+bias) → (Qwen3) per-head q/k RMSNorm → RoPE | `q_buf`, KV-cache row `pos` |
| `ATTN_PARTIAL` | one KV head × one key split, online softmax over all q heads of the group | `(o, m, l)` partial |
| `ATTN_REDUCE` | log-sum-exp merge of the splits | `attn_out` (fp16) |
| `O_PROJ_RESID` | O-projection row block × K chunk + residual | `resid.mid` (fp32, split-K atomics) |
| `GATE_UP_SILU` | RMSNorm → gate and up rows → SiLU(g)·u | `h_buf` (fp16) |
| `DOWN_RESID` | down-projection row block × K chunk + residual | `resid.out` (fp32, split-K atomics) |
| `LM_HEAD` | final RMSNorm → vocab row block → logits + block top-K_b | `logits`, `cand` |
| `SAMPLE` | exact global top-64 → temperature → top-k → top-p → Philox draw | `token_ring[pos+1]` |

### Synchronization

- **Epoch counters**: no per-token reset and so no memset bubble. Each counter is a u32 on its own
  128-byte line. A consumer waits until `(int32)(ctr - epoch·count) >= 0`, which is
  wrap-safe. Producer side: every thread fences, the workgroup barriers, then one thread does a
  release/agent-scope `atomic_add`. Consumer side: one thread polls with acquire, then the
  workgroup barriers and every wave fences with acquire. Data produced inside the kernel is
  read with coherent agent-scope loads.
- **Deadlock freedom**: every queue is sorted by one global topological order, and the cooperative
  launch guarantees that all workers are co-resident. A spin timeout (based on `wall_clock64`)
  turns a violation into an error record `{code, worker, instr, counter, observed,
  expected}` and aborts the grid, instead of hanging the GPU.
- **Residual parity**: split-K partials *add* into fp32 residual accumulators, so the
  buffers are doubled (`resid[2][L][mid,out][D]`). During a launch with parity `p`, some
  `QKV_ROPE` instructions zero slices of parity `1-p` for the next launch. The host flips the
  parity on every launch, whichever program runs. The decode and prefill programs have
  separate counter tables and epochs.
- **Store-or-add**: a partial that covers the whole K range stores `base + sum`. All other
  partials atomically add, and the first K chunk also adds the residual base.

### Weight streaming and LDS

RDNA has no asynchronous global→LDS copy, so tiles are staged through VGPRs:
issue global loads → (compute on the previous page) → `ds_write` → barrier. The LDS budget is
64 KB per workgroup in CU mode:

| Region | Size | Use |
|---|---|---|
| page ring | 6 × 8 KB | weight / KV tiles, FIFO, 2 register stages in flight |
| activation | 12 KB | normalized input vector (fp16), q heads (fp32) |
| scratch | 4 KB | reductions, softmax stats, radix histograms, top-K |

A matvec tile is `RPT × KT` of the **row-major** matrix, with `KT = 8·wave` (256 at wave32).
Each tile row is 512 B, so one wave reads it with fully coalesced 16-byte loads. The ring
cursor can run one instruction ahead of the instruction executing. While a worker waits on
instruction `i+1`'s counters, its pages are already filling with `i+1`'s weights; this is the
main mechanism that hides the bubbles. The fp16 inner loop uses `v_dot2_f32_f16`
(`__builtin_amdgcn_fdot2`).

### Quantized weights

| Format | Layout | Bits/weight | GGUF equivalent |
|---|---|---|---|
| `fp16` | row-major | 16 | F16 |
| `int8` | groups of 32 along K, fp16 scale, `x = d·q` | 8.5 | Q8_0 (bit-exact repack) |
| `int4` | groups of 32 along K, fp16 scale, `x = d·(q−8)`, GGUF nibble order | 4.5 | Q4_0 (bit-exact repack) |

- **Per matrix**: the format is chosen per matrix (`QuantConfig`). Quant data and scales are
  two row-major arrays.
- **Tiles**: a quantized tile is 256 K × 30 rows (int8) or × 56 rows (int4), with its scales
  in the same 8 KB LDS page.
- **Dequantization** runs in registers: the fp16 magic number `0x6400 | u` = `1024 + u`, one
  packed subtract, `v_dot2_f32_f16`, then one fp32 scale multiply per 16 or 32 weights.
- **Quantizing on load**: safetensors checkpoints are quantized when loaded, with llama.cpp's
  reference quantizers.
- **GGUF**: F32/F16/BF16/Q8_0/Q4_0 GGUF files are read directly. For llama, the q/k RoPE
  permutation is undone.

### Sampling on the GPU

Each `LM_HEAD` block keeps its top `K_b` (default 16) candidates. `SAMPLE` runs a 4-pass
8-bit radix select over the candidate pool to find the 64th-largest value. Blocks whose kept
candidates all lie above that threshold may hide more of the true top 64, so `SAMPLE` rescans
them from `logits`. The result is the **exact** top-64, sorted by (value desc, index asc).
The sampling chain is HF's warper order (temperature → top-k → top-p), followed by an
inverse-CDF draw with Philox4x32-10 keyed by `(seed, pos)`. On-GPU sampling is limited to the
top 64 tokens (deviation D1).

### Host runtime

[megakernel/runtime](megakernel/runtime) uses only the Python standard library.

- **Loading**: [megakernel/hf](megakernel/hf) has a memory-mapped safetensors reader (sharded or
  single file) and table-driven bf16→fp16 conversion (saturating, with counts). It parses
  `config.json` for `qwen2`, `qwen3` and `llama`, including `llama3` RoPE scaling, and
  refuses unsupported features explicitly.
- **Packing**: fused QKV with pair-interleaved q/k rows, so one instruction holds both halves
  of each RoPE pair. All tensors go into one 256-byte-aligned arena. Tied LM heads alias the
  embedding table.
- **Programs**: a *decode* program and a *prefill* program (no LM head) are built from one
  resolved schedule.
- **Engine**: per-request reset (counters, residuals, state), prefix reuse across requests
  (multi-turn KV reuse), one prefill launch per prompt token, then decode with up to
  `max_inflight` launches queued ahead and asynchronous read-back of each token and of the
  state record. A stop token sets `finished`, and launches already queued exit at once.
- **Verification on load**: the ctypes mirrors of `MkParams`/`MkLayer`/... are compared with
  the sizeof/offsetof values the library reports from both its host and its device
  compilation pass. Kernel constants, wave size, cooperative-launch support, occupancy, LDS
  use and register spills are checked too.

```python
from megakernel.runtime import open_engine, EngineConfig, SamplingParams

eng = open_engine("path/to/Qwen2.5-1.5B-Instruct", config=EngineConfig(max_ctx=8192))  # HipDevice(0)
for tok in eng.generate(prompt_ids, max_new_tokens=128, sampling=SamplingParams(temperature=0.7, top_p=0.9)):
    ...

# int4 weights (int8 LM head), quantized on load; or a Q4_0 GGUF file as it is
from megakernel.quant import QuantConfig
eng = open_engine("path/to/Llama-3.2-1B", config=EngineConfig(quant=QuantConfig.uniform("int4", lm_head="int8")))
eng = open_engine("llama-3.2-1b-q4_0.gguf")
```

### Text, CLI and server

[megakernel/text](megakernel/text) and [megakernel/server.py](megakernel/server.py) are pure Python.

- **Tokenizer**: byte-level BPE from `tokenizer.json` or GGUF metadata (Qwen2.5, Qwen3 and
  Llama 3 all use it). The pre-tokenizer regexes are translated to Python `re`, with Unicode
  classes generated from `unicodedata`.
- **Chat formats**: Qwen2.5 ChatML, Qwen3 (with `enable_thinking`) and Llama 3.x are
  reimplemented from their Jinja templates (no tool calling).
- **Generation**: stop strings, streaming text with UTF-8 and stop-string hold-back,
  finish reasons, context-length checks, history trimming. KV prefix reuse keeps multi-turn
  chats cheap.
- **Long context**: 8k+ contexts, with `linear` and `yarn` RoPE scaling alongside `llama3`.
  Tested at position 9000 on the emulator.
- **Server**: OpenAI-compatible `/v1/chat/completions`, `/v1/completions` and `/v1/models`,
  with SSE streaming, over `http.server`. Batch 1; penalties are not supported (DESIGN D16).

```sh
python -m megakernel info  path/to/Qwen2.5-1.5B-Instruct --quant int4-lm8 --max-ctx 16384
python -m megakernel chat  path/to/Qwen3-1.7B --quant int4-lm8
python -m megakernel generate llama-3.2-1b-q4_0.gguf -p "Write a haiku about GPUs" --max-tokens 64
python -m megakernel serve path/to/Llama-3.2-3B-Instruct --port 8000   # http://127.0.0.1:8000/v1
```

`info` and `tokenize` need no GPU. The other commands use HIP device 0, which is untested;
`--device emu` runs the emulator, usable only for the tiny test models.

## Supported models

| Model | L | D | H / G | d | F | V | specifics |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B / 1.5B / 3B | 24 / 28 / 36 | 896 / 1536 / 2048 | 14/2, 12/2, 16/2 | 64 / 128 / 128 | 4864 / 8960 / 11008 | 151936 | q/k/v bias, tied |
| Qwen3-0.6B / 1.7B | 28 | 1024 / 2048 | 16/8 | 128 | 3072 / 6144 | 151936 | q/k RMSNorm, `H·d ≠ D`, tied |
| Llama-3.2-1B / 3B | 16 / 28 | 2048 / 3072 | 32/8, 24/8 | 64 / 128 | 8192 | 128256 | llama3 RoPE scaling, tied |

Shapes are read from `config.json` at load time. The table is for planning only.

## Repository layout

| Path | Contents |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | full design: ISA, memory layout, sync protocol, hazard analysis, scheduler proof, LDS plan, deviations D1–D18, risks |
| [docs/PERF_MODEL.md](docs/PERF_MODEL.md), [docs/SIMULATOR.md](docs/SIMULATOR.md) | theoretical estimates and simulated schedules |
| [docs/SETUP_LATER.md](docs/SETUP_LATER.md), [docs/BENCHMARK.md](docs/BENCHMARK.md) | everything needed to build and run on a GPU, in order; bring-up ladder and benchmark method |
| [STATUS.md](STATUS.md), [CHANGELOG.md](CHANGELOG.md) | exactly what is tested and untested, top risks, history |
| [hip/](hip/README.md) | the kernel (`src/megakernel.hip`, `include/mk_*.h`), C host API, CMake/Makefile |
| `megakernel/isa.py`, `megakernel/sched/` | instruction format; token DAG, cost model, list schedulers, static validator |
| `megakernel/sim/` | interleaving explorer + timed discrete-event simulator, race/coverage checkers |
| `megakernel/kernel_ref.py` | Python mirrors of device algorithms (Philox, radix select, SAMPLE, tile streams, page ring) |
| `megakernel/hf/`, `megakernel/runtime/` | loader, packing, programs, ctypes binding, engine, functional emulator |
| `megakernel/quant/` | int8/int4 formats and quantizers, GGUF reader/writer |
| `megakernel/text/`, `megakernel/server.py`, `megakernel/cli.py` | tokenizer, chat formats, text generation, OpenAI-compatible server, CLI |
| `megakernel/reference/` | pure-Python HF-convention reference (tiny models), PyTorch reference (real models, untested) |
| `megakernel/diag.py`, `megakernel/timeline.py`, `megakernel/bench.py` | GPU-vs-emulator divergence localization, RECORD_TIMING timelines, benchmark harness |
| `tests/gpu/` | bring-up ladder (opt-in; runs against the emulator in the unit tests) |
| `tools/` | `gen_isa_header.py`, `perf_model.py`, `simulate.py`, `gpu_ladder.py`, `timeline.py`, `bench.py` |

## Running what can run today

Only the Python standard library is needed (developed with CPython 3.14). Nothing here uses a GPU.

```sh
python -m unittest discover -s tests/unit -t .        # 205 tests, ~60 s
MK_SLOW_TESTS=1 python -m unittest tests.unit.test_simulator
python tools/simulate.py --model Qwen2.5-1.5B --fmt int4
python tools/gen_isa_header.py --check
```

The engine tests run the real host code against `EmuDevice`, a functional emulator of the
kernel's instruction semantics. They compare its logits with an independent HF-convention
reference on tiny random Qwen2/Qwen3/Llama checkpoints (relative error ~1e-3, the fp16 level).
The same holds for int8, int4 and mixed formats, against a reference that quantizes and
dequantizes identically, and for GGUF files. A Q8_0/Q4_0 GGUF file gives bit-identical
logits to the same weights quantized from safetensors. Fault injections must all be
detected: wrong RoPE permutation, constant parity, counters not reset, corrupted wait counts,
unsupported weight formats, swapped int4 nibbles and missing scale arrays.

The text stack is tested on the same emulator, with tiny trained BPE tokenizers: the
tokenizer, chat formats, stop strings, streaming, the OpenAI request handler and the CLI.
At position 9000, the engine's decode with an injected KV cache matches the reference.

The bring-up and measurement tools (written for the GPU, so far run only with the emulator
in place of it):

```sh
python tools/gpu_ladder.py                       # ordered GPU-vs-emulator checks, stops at the first failure
python tools/timeline.py capture MODEL --out tl/ # per-CU timeline from RECORD_TIMING, Perfetto trace
python tools/bench.py MODEL.gguf --llama-bench /path/to/llama-bench --estimate-gpu "RX 7900 XTX"
```

Method and caveats are in [docs/BENCHMARK.md](docs/BENCHMARK.md). No benchmark has been
run, and no number in this repository is a measurement.

## Running on a GPU (not done yet)

[docs/SETUP_LATER.md](docs/SETUP_LATER.md) is the complete, ordered guide:

1. Choose a platform: Linux + ROCm (recommended) or the Windows HIP SDK.
2. Set up the optional Python packages.
3. Build `hip/`, then work through the ISA checklist in [hip/README.md](hip/README.md).
4. Run the nine-step bring-up ladder.
5. Fetch the models and make GGUF files.
6. Run the checks against Hugging Face.
7. Benchmark against llama.cpp.

The ranked list of what is most likely to break on the first run is in
[STATUS.md](STATUS.md#top-risks-most-likely-to-break-on-the-first-real-gpu-run). In short:

- compile errors (certain);
- library loading and residency;
- memory ordering of data produced inside the kernel;
- fp16 range on real models.

## Credits

The design is inspired by HazyResearch's
[Megakernels](https://github.com/HazyResearch/Megakernels) and the post
["Look Ma, No Bubbles!"](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles):
an on-GPU instruction interpreter, counter-based synchronization, and prefetching across
instruction boundaries. Their code targets CUDA on NVIDIA GPUs. This repository is an
independent from-scratch implementation of those ideas in HIP for AMD RDNA, including the
scheduler, simulator, sampling and runtime.

## License

MIT, see [LICENSE](LICENSE).
