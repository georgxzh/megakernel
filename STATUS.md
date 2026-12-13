# STATUS

**Current phase:** Phase 9 (setup guide, README, MIT license, final top risks) complete. **All nine phases are done.** GPU code: written, **never compiled or run**. Next: your first GPU session, following docs/SETUP_LATER.md; the top risks are at the end of this file.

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
- Phase 5, host package (standard library only):
  - `megakernel/hf/`: mmap safetensors reader/writer (single, sharded, directory), bf16/f32 →
    fp16 conversion with saturation/flush counts, `config.json` parsing for qwen2/qwen3/llama
    (incl. llama3 RoPE scaling) with explicit refusal of unsupported features.
  - `megakernel/runtime/weights.py`: packs a checkpoint into one arena (fused QKV with
    pair-interleaved q/k rows and bias, q/k norms, tied LM head alias, `inv_freq`).
  - `megakernel/runtime/program.py`: decode + head-less prefill programs from one schedule.
  - `megakernel/runtime/structs.py`: ctypes mirrors of `mk_params.h`; `hip.py`: ctypes binding
    (`HipDevice`, **UNTESTED**); `emulator.py`: `EmuDevice`, a functional emulator of the
    kernel's instruction semantics over host memory (reads the real MkParams/instruction bytes).
  - `megakernel/runtime/engine.py`: the engine (session reset, prefix KV reuse, prefill,
    decode with `max_inflight` lookahead, async token/state read-back, stop tokens, error
    records → `MegakernelError`, logits/residual/timing read-back).
  - `megakernel/reference/pyref.py`: independent HF-convention forward pass (tiny models);
    `torch_ref.py`: PyTorch reference for real models (**UNTESTED**: torch not installed).
  - Kernel change: `MkParams.parity` (was `_pad1`), flipped by the host on every launch
    across both programs; the simulator gained `run_session` for multi-program sessions.
- README rewritten as a technical overview.
- Phase 6, quantization:
  - `megakernel/quant/formats.py`: int8 / int4 formats (groups of 32, fp16 scales,
    GGUF Q8_0 / Q4_0 compatible), llama.cpp reference quantizers, GGUF block repacking,
    `QuantConfig` (format per matrix).
  - `megakernel/quant/gguf.py`: GGUF v2/v3 reader (mmap) and writer; `GgufSource` exposes a
    GGUF model with HF names and conventions (llama q/k un-permutation, `rope_freqs`).
  - HIP (**UNTESTED**): `hip/include/mk_quant.h` (magic-number dequantization, chunk dots),
    quantized tiles in `mk_stream.h` (byte-based tiles, scales staged with the data),
    `mk_matvec_quant_piece` in `mk_matvec.h`, build info reports the quantized geometry.
  - Scheduler: `k_align` (quantized K ranges on 32-element groups; O-chunk fallback).
  - Packing, emulator, engine (`EngineConfig.quant`, `open_engine("x.gguf")`), references
    (`PyReference(quant=...)`, `torch_ref.quant_dequant`, untested).

- Phase 7, text layer and serving (pure Python):
  - `megakernel/text/tokenizer.py`: byte-level BPE from `tokenizer.json` / GGUF metadata,
    pre-tokenizer regexes translated to Python `re`.
  - `megakernel/text/chat.py`: Qwen2.5 / Qwen3 / Llama 3.x chat formats, history fitting.
  - `megakernel/text/generate.py`: `TextEngine` (stop strings, streaming text, finish
    reasons, context checks).
  - `megakernel/server.py`: OpenAI-compatible server (`/v1/chat/completions`,
    `/v1/completions`, `/v1/models`, SSE).
  - `megakernel/cli.py`: `python -m megakernel info|tokenize|generate|chat|serve`.
  - RoPE `linear` and `yarn` scaling (HF config and GGUF metadata).

- Phase 8, bring-up and measurement tools (pure Python; docs/BENCHMARK.md):
  - `megakernel/diag.py`: teacher-forced comparison of two engines (K/V rows, per-layer
    residual halves, logits); names the first divergent position / layer / stage.
  - `tests/gpu/ladder.py`, `tests/gpu/test_gpu_ladder.py`, `tools/gpu_ladder.py`: 9-step
    bring-up ladder (library, smoke, one layer, tiny models × formats, worker counts,
    timeout path, determinism, position 9000, real model vs PyTorch). Opt-in on a GPU
    (`MK_GPU_TESTS=1`).
  - `megakernel/timeline.py`, `tools/timeline.py`: RECORD_TIMING capture → JSON dump →
    analysis (makespan, gaps, busy/wait/tail, per op/layer/worker) → Perfetto trace.
  - `megakernel/bench.py`, `tools/bench.py`: TTFT, decode tok/s and ITL percentiles;
    `llama-bench` runner and JSON parser; labeled theoretical estimate; JSON + markdown.
  - Emulator: synthetic RECORD_TIMING stamps (`SYNTH_TICKS`, 100 MHz, 5 µs launch gap).

## Tested (pure Python, run locally with `python -m unittest discover -s tests/unit -t .`)
All 206 unit tests pass on Python 3.14.6 (~60 s); 1 more (real socket) is opt-in, and the
9 GPU-ladder tests in `tests/gpu/` skip unless `MK_GPU_TESTS=1` or `MK_LADDER_DUT=emu` (all
pass with the emulator as the DUT). `MK_SLOW_TESTS=1` additionally runs every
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
- `test_hf_loader.py` (9): safetensors round trips for every float dtype, sharded index,
  six malformed-file cases, the bf16→fp16 table against `struct` for 3000+ values (exact in
  the normal range, saturation flags), conversion stats, config parsing for all 7 target
  models (shapes reproduce `specs.py`), eos merging, llama3 RoPE, 6 unsupported configs.
- `test_runtime.py` (22): ctypes structs vs a parse of `mk_params.h` (names, types, array
  lengths, order) and header constants; QKV permutation/bias packing against the raw
  tensors; arena layout; programs; `run_session` (alternating parity race-free over 3
  strategies; per-program parity caught); **engine on `EmuDevice` vs the HF-convention
  reference** for qwen2 (bias), qwen3 (q/k norm, `H·d ≠ D`) and llama (llama3 scaling,
  untied head) tiny models at 1/3/4/5 workers, deterministic and multi-split attention:
  per-token logits within 5e-3 relative error; greedy = reference argmax; sampled tokens =
  the kernel_ref mirror; multi-turn prefix reuse; early generator close; stop tokens and
  lookahead; context limit; error records (bad weight format, timeout naming the counter);
  fault injections that must be caught (identity RoPE permutation, constant parity,
  counters not reset).
- `test_quant.py` (27): reference quantizers checked by hand, error bounds, GGUF block round
  trips, bits/weight equal the performance model, tile geometry fits a page; **the kernel's
  dequantization arithmetic through its bit-level mirror** (the magic-number construction is
  exact for all 256 byte values, one-hot activations read back every element in GGUF order,
  random chunk dots vs exact), quantized tile pages + compute reproduce the dequantized
  matvec (ragged K, offset K ranges), quantized tile streams cover every (row, group) once;
  `k_align` schedules for all 7 models, O-chunk fallback; packing (sizes, descriptors, fused
  QKV rows, tied-head copy, unquantizable shapes); GGUF metadata/tensor round trip, malformed
  files, K-quant refusal, llama permutation, F16 GGUF == safetensors bytes for 4 models;
  **engine on the emulator** with int8 / int4 / mixed formats for 3 families at 1 and 4
  workers within 5e-3 of a quantization-aware reference, GGUF Q8_0/Q4_0 files end to end,
  GGUF logits bit-identical to the same weights quantized from safetensors, `open_engine` on
  a `.gguf`, mixed source formats; fault injections (swapped nibbles, missing scales).
- `test_text.py` (24):
  - pre-tokenizer splits checked against hand-derived expectations (backtracking,
    lookahead, `(?i)`, `\r\n`, digit grouping), Unicode classes, full coverage of the
    input;
  - BPE merge order, `ignore_merges`, byte map, UTF-8 across tokens, stream decoding, added
    tokens (strip flags, `split_special=False`), NFC, round trips, HF loading variants and
    errors, GGUF tokenizer == HF tokenizer;
  - chat formats vs hand-written expected strings (ChatML with default system, tools,
    Qwen3 thinking rules, Llama 3 date header and trim), fitting;
  - `TextEngine` on the emulator: stream == complete, stop strings (also spanning tokens),
    stop tokens, context limits, base model without a template.
- `test_serving.py` (20 run + 1 opt-in):
  - the OpenAI handler without sockets: health, models, 404/405, auth, chat and completion
    shapes and usage, prefix-cache accounting, SSE streams equal to the non-streamed text,
    stop strings, seeded sampling, 16 rejected requests (n > 1, logprobs, tools, bad values, ...), context overflow,
    disconnect releasing the engine, concurrent requests serialized;
  - the CLI: `info`, `tokenize`, `generate` (equal to the library output), the `chat` REPL
    with KV reuse across turns, a GGUF model, errors;
  - **long context**: decode at position 9000 with an injected KV cache matches the
    reference (Qwen2 + YaRN, Llama 3 scaling) within 5e-3, while the reference with half
    the cache removed is far off;
  - YaRN values by hand, GGUF YaRN metadata.
- Test findings fixed in Phase 6: `gate`/`up` with different formats reached the kernel (it
  raised `BAD_FORMAT` correctly; the config is now rejected up front); the safetensors
  reader leaked a file handle when it rejected a file.
- Test findings fixed in Phase 5: a parity derived from each program's epoch is wrong with
  two programs (found by the simulator before any engine code existed; now a separate
  `MkParams.parity`). The emulator's strict counter check flags stale counters.
- Test findings fixed in Phase 4: SAMPLE could return fewer than 64 tokens when blocks were
  small (now K = min(64, V), and the scheduler sizes K_b so the candidates can hold them);
  the ring model's wait semantics.

- `test_tools.py` (18), Phase 8 tools on the emulator:
  - diag: two schedules agree; a corrupted `ln1` / `o` / `down` / `ln_f` weight is localized
    to the right layer and stage.
  - ladder: every step passes with the emulator as the DUT; a device that corrupts its
    logits fails at `smoke`; the CLI.
  - timeline: capture shape; each ready time is after its producers' done times; shares sum
    to 1; JSON round trip; missing and out-of-order stamps are counted; the trace structure;
    the CLI.
  - bench: fake-clock statistics, the llama-bench command line and JSON parsing, a fake
    llama-bench run as a subprocess, the markdown report, the labeled estimate, and the CLI
    with `--timeline`.

What "tested" means here: the *protocol* (instruction lists, counters, ordering,
buffer reuse, accumulator zeroing) is verified in simulation. The GPU's implementation of
that protocol (fences, cache bits, atomics) is not.

## Untested
- **`megakernel/runtime/hip.py` (`HipDevice`)**: the ctypes binding to the library has never
  loaded a library. The engine is only tested through `EmuDevice`, which shares all host
  code except this file. The emulator is a *functional* model: it runs instructions in
  `instr_id` order and checks counter values, so it cannot find GPU races, memory-ordering
  bugs or numerics of the real fp16 inner loops.
- `megakernel/reference/torch_ref.py` (no torch here) and the numpy fast paths in
  `hf/safetensors.py` and `quant/formats.py`. No real checkpoint or GGUF file has been
  loaded (no downloads). The GGUF reader is tested only against files written by our own
  writer; the llama q/k permutation follows llama.cpp's converter as remembered (verify).
- Phase 7 against real artifacts:
  - The tokenizer has never seen a real vocabulary. It is not compared with HF `tokenizers`;
    the Unicode tables come from Python's `unicodedata`, not the Rust crate's.
  - The chat formats are not compared with `apply_chat_template`; the expected strings in the
    tests are hand-written from the templates as remembered.
  - YaRN follows HF's formulas as remembered, and HF changed how the factor is derived across
    versions (verify).
  - The `jinja2` fallback has never run.
  - The HTTP adapter has not been exercised over a socket (the opt-in test exists).
- The quantized HIP path (`mk_quant.h`, quantized tiles, `mk_matvec_quant_piece`): only its
  arithmetic and tile order are mirrored in Python; the HIP code itself never compiled.
- **All GPU code in `hip/`.** It has never been compiled: `hipcc` is not installed here
  (by the project rules). Expect compile errors first. The Python mirrors test the
  algorithms, not the HIP code itself: a transcription error between the two is not caught.
- Not mirrored in Python at all: the matvec inner loop and its fp16 dot products, the
  coherent-load / fence / atomic implementation, LDS bank behaviour, the host C API.
- Phase 9 additions:
  - the `MK_EXPORT` macro on the C API, needed for a Windows DLL (never compiled);
  - `os.add_dll_directory` for the HIP runtime DLLs, and the `build/Release/` search path
    (never run on Windows with the HIP SDK; `windows_dll_dirs` is unit-tested);
  - `torch_ref.fp16_range_report` (no torch here).
- Phase 8 tools on hardware:
  - `HipDevice` has never run a ladder step.
  - The timeline has never read a real `wall_clock64` (shared-clock assumption, verify).
  - `tools/bench.py` has never timed a GPU or run a real `llama-bench`; the JSON field
    names are as remembered (verify).
  - The ladder's tolerances (2e-2 relative) are guesses for fp16 GPU vs emulator.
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
- GitHub remote: `github.com/georgxzh/megakernel`. **Visibility: public since creation**
  (GitHub event log: made public at 2026-12-12 04:39:49 UTC, the moment it was created,
  although the instruction was to ask before making it public; found on 2026-12-13). You
  decided on 2026-12-13 to keep it public. Note: `gh auth status` showed
  `georgexu1118-ctrl` as the active account, but the repo was created under `georgxzh`.

## Open questions
- Which Radeon card is the target? Defaulting to gfx1100 (RX 7900 XTX) until told otherwise.
- Should the repo live under a different GitHub account?

## Design decisions awaiting hardware validation
- Epoch counters instead of per-step resets (DESIGN §8, D2).
- `-mcumode` + cooperative launch for residency (DESIGN §4).
- On-GPU sampling limited to top-64 candidates (DESIGN §13, D1).
- Store-or-add rule for split-K partials, and the `nondelay` scheduler policy (DESIGN §5, §11).

## Top risks: most likely to break on the first real GPU run

Ranked by how likely each is to break, and how early it will show up. "Caught by" names
the first ladder step (docs/SETUP_LATER.md §4) or check that shows the problem. DESIGN.md
§18 has the design-level risks R1–R4 these refine.

1. **Compile errors (certain).** Not one line of `hip/` has met a compiler. Likely spots:
   - `_Float16` / `__half` / `half2` mixing, and vector types passed to
     `__builtin_amdgcn_fdot2` (its exact signature);
   - `__builtin_amdgcn_fence(…, "agent")`, `__hip_atomic_*` and `wall_clock64()` availability;
   - templates and lambdas in `mk_matvec.h` / `mk_stream.h`;
   - `MK_WAVE64` code paths;
   - differences in the Windows HIP SDK headers.

   Caught by: the build. Fix in `hip/`, then rerun the unit tests and
   `gen_isa_header --check`.
2. **Loading the library / ABI.**
   - Struct layouts are checked at load (`check_build_info`, from both the host and device
     passes), so a mismatch fails loudly.
   - Never exercised: the ctypes signatures, and pinned-memory and stream handles passed as
     `void*`.
   - On Windows: the `MK_EXPORT` macro (added in Phase 9, never compiled);
     `os.add_dll_directory` for `amdhip64*.dll` (from `HIP_PATH`); the `build/Release/`
     location.

   Caught by: `library`.
3. **Residency and the worker count (R1).** Things that would break it:
   - `hipLaunchCooperativeKernel` may be refused on consumer cards or on Windows;
   - `multiProcessorCount` may count WGPs rather than CUs under `-mcumode`;
   - `MkLds` is close to 64 KB, so any growth gives occupancy 0;
   - a display compositor may hold CUs.

   Symptom: a launch error or TIMEOUT on the first launch. Caught by: `library` and
   `smoke`. Mitigation: `--workers N` lower, and the occupancy check.
4. **Memory ordering and coherence of data produced inside the kernel (R2).** The protocol
   is proven in simulation. The GPU implementation is only as good as these, all unverified:
   - coherent loads that bypass L0 / GL1 (`glc dlc` on gfx11, scope bits on gfx12);
   - the acquire fence emitting the cache invalidations;
   - release ordering of the counter `atomic_add`.

   Symptom: rare, non-reproducible wrong values, not crashes. Caught by: `determinism`
   (3 × 512 tokens bit-identical) and `workers`. First check the ISA checklist in
   hip/README.md.
5. **Split-K fp32 atomics and store-or-add.**
   - `-munsafe-fp-atomics` must give a hardware `global_atomic_add_f32`, not a CAS loop
     (slow) or a non-atomic add (wrong).
   - The parity buffers zeroed in the previous launch must be visible: this relies on
     launch boundaries flushing caches.

   Caught by: `one_layer` (stage `mid` / `out`) and `determinism`.
6. **fp16 range on real models.** The residual stream is fp32, but the RMSNorm outputs and
   SiLU(gate)·up are rounded to fp16 (D11). Qwen2.5 in particular is reported to misbehave
   in fp16 inference **(verify)**. If any activation exceeds 65504, the kernel produces inf,
   then NaN logits.
   - Bf16 weights beyond the fp16 range saturate on load. The loader counts these.
   - The tiny test models cannot show any of this.

   Caught by: `real_model`. It can be checked on a CPU first with
   `torch_ref.fp16_range_report` (SETUP_LATER §6.5). A fix needs a bf16 or scaled
   intermediate (a code change).
7. **The spin timeout itself.**
   - The timeout is computed from `hipDeviceAttributeWallClockRate`. If that rate or
     `wall_clock64`'s behaviour is wrong, the timeout fires falsely (spurious TIMEOUT under
     clock changes or preemption) or never (a real hang).
   - On Windows a real hang becomes a TDR GPU reset.

   Caught by: `errors` (which corrupts a wait count on purpose) and `smoke`.
8. **Host async pipeline.**
   - With `max_inflight=2`, launch *n+1* is queued before token *n* is read back.
   - The asynchronous read-backs into pinned memory, event ordering on a non-blocking
     stream, and the early exit after a stop token are tested only against the emulator,
     which is synchronous.

   Symptom: duplicated, skipped or stale tokens, or a stop token not honoured. Caught by:
   `determinism` (uses `max_inflight=2`) and `tiny_models`.
9. **Register pressure and the LDS ring.**
   - Spills (`scratch_` in the ISA, `local_size_bytes > 0`) in the interpreter loop.
   - A wrong `s_waitcnt` that serializes the two-stage ring (`vmcnt(0)`).
   - Quantized pages that hold 30 / 56 rows (D14).

   These cost speed, not correctness, unless the tile-stream bookkeeping is wrong. A debug
   build (`DEBUG=1`) checks that bookkeeping. Caught by: the ISA checklist and
   `tools/timeline.py`.
10. **SAMPLE and the LM head on real vocabularies.**
    - Tested only through Python mirrors (`kernel_ref.py`): ties at the 64th logit, NaN
      logits, `top_p` edge cases, the saturated-block rescan with 151936 / 128256-row
      vocabularies, Philox bit-exactness.
    - The emulator uses the same algorithms, so a transcription error in HIP is not caught
      before the GPU.

    Caught by: `smoke` (token equals the emulator's), `tiny_models`, `real_model`.
11. **Real artifacts never seen** (not GPU-specific, but they break first contact with real
    models):
    - the tokenizer against HF `tokenizers`;
    - chat formats against `apply_chat_template`;
    - the llama q/k un-permutation in GGUF files;
    - YaRN against `transformers`;
    - `llama-bench` JSON field names.

    Caught by: the SETUP_LATER §5–§7 checks.
12. **Performance below the estimates.** Not a breakage, but likely. The cost model, the
    overhead parameters and the GPU specs are guesses. Other possible causes:
    - RDNA has no async global→LDS copy, and one instruction of lookahead may not hide the
      waits;
    - counter polling and atomics contend;
    - prefill is one launch per prompt token (D5), so TTFT is poor for long prompts.

    Measure with `tools/bench.py` and `tools/timeline.py` before drawing conclusions. No
    number in this repository is a measurement.

## Phase 9 notes
- Done:
  - docs/SETUP_LATER.md rewritten as the complete ordered guide: platform choice, Python
    packages in a project venv, build, ladder, models and GGUF, HF checks, benchmark,
    opt-in tests, what to record afterwards;
  - README pass;
  - MIT LICENSE (copyright "the megakernel contributors": change it if you want your name);
  - final ranked top risks (above).
- Found while reviewing for the first run, and fixed in code (untested):
  - the C API was not exported from a Windows DLL;
  - Python 3.8+ does not search PATH for the DLL's dependencies;
  - SETUP_LATER pointed at `hip/build/`, but the build writes to `build/`.
- Added as a risk: fp16 range of activations on real models (risk 6), with a CPU check.
- Found at the end of Phase 9: the repository has been **public since it was created**,
  not private as these notes said. You decided to keep it public (2026-12-13).

## Phase 8 notes
- Done: divergence diagnostics, GPU ladder (emulator-checkable), timeline capture/analysis/
  trace with synthetic emulator stamps, benchmark harness vs `llama-bench`, docs/BENCHMARK.md.
- Not done:
  - `--compare-sim` (overlaying a simulated schedule on a measured timeline); the trace
    formats already match, so both open side by side in Perfetto;
  - an ASCII timeline view.
- First GPU session: run `tools/gpu_ladder.py` before anything else (docs/SETUP_LATER.md).

## Phase 7 notes
- Done: tokenizer, chat formats, text generation, CLI, OpenAI server, YaRN / linear RoPE,
  long-context checks.
- Not done:
  - penalties (D16), logprobs and tool calling;
  - prefill is still one launch per token, so an 8k prompt costs 8k launches (D5);
  - the server is batch 1 (D18).

## Phase 5 notes
- Done: head-less prefill program (D10 resolved), q/k pair interleave, row-major weights,
  `block_rows` / `lm_candidates` taken from the resolved schedule.
- Not done: torch prefill writing K/V into the cache (only a `kv_rows` helper exists);
  prefill is one launch per prompt token. Tokenizer and chat templates come in Phase 7.
- New risk for the first GPU run: `HipDevice` struct/ABI mismatches are checked at load
  (sizeof/offsetof from host and device passes), but stream/event ordering of the async
  read-backs is untested.
