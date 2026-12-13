# megakernel: design

> **Status: design document. All GPU code is UNTESTED ON GPU.** Hardware numbers are from
> memory and marked **(verify)**. Check them against `rocminfo`, `hipDeviceProp_t` and AMD's
> ISA documents before relying on them.

Contents

1. [Bubbles and megakernels, in plain English](#1-bubbles-and-megakernels-in-plain-english)
2. [NVIDIA → AMD terminology](#2-nvidia--amd-terminology)
3. [Architecture overview](#3-architecture-overview)
4. [The persistent kernel and its occupancy conditions](#4-the-persistent-kernel-and-its-occupancy-conditions)
5. [Instruction set](#5-instruction-set)
6. [Instruction format](#6-instruction-format)
7. [Memory layout](#7-memory-layout)
8. [Counter-based synchronization](#8-counter-based-synchronization)
9. [Dependency graph per layer](#9-dependency-graph-per-layer)
10. [Hazard analysis (why the graph is enough)](#10-hazard-analysis-why-the-graph-is-enough)
11. [Static scheduler and deadlock freedom](#11-static-scheduler-and-deadlock-freedom)
12. [LDS page plan and weight streaming](#12-lds-page-plan-and-weight-streaming)
13. [Sampling on the GPU](#13-sampling-on-the-gpu)
14. [Host loop, prefill and stop tokens](#14-host-loop-prefill-and-stop-tokens)
15. [Configuration: nothing hardware-specific is hardcoded](#15-configuration-nothing-hardware-specific-is-hardcoded)
16. [Debuggability: timeouts, error records, timelines](#16-debuggability-timeouts-error-records-timelines)
17. [Supported models](#17-supported-models)
18. [Known limitations and deliberate deviations](#18-known-limitations-and-deliberate-deviations)

---

## 1. Bubbles and megakernels, in plain English

When a language model generates one token, the GPU runs the whole network once: for every
layer it normalizes a vector, multiplies it by a few big weight matrices, does attention over
the previous tokens, and adds the results back. With batch size 1 each weight is used for
exactly one multiply-add per token. So the work is limited by **how fast the weights can be
read from memory**, not by arithmetic. A 1.5B-parameter model in fp16 is about 3 GB of weights.
On a card with ~960 GB/s, that sets a floor of ~3.2 ms per token, or a ceiling of ~300 tok/s.

A normal inference engine runs each step as a separate **kernel** (GPU program): one for the
norm, one for the QKV matmul, one for RoPE, one for attention, and so on. That comes to about
8–12 kernels per layer and several hundred per token. Between two kernels the GPU does
roughly this:

1. The last workgroups of kernel A finish while most of the GPU already sits idle (the "tail").
2. The GPU has to notice A is done before it can start B, because B depends on A's output.
3. Kernel B is dispatched and its workgroups ramp up. Its first memory loads have to travel all
   the way to DRAM and back (~1 µs) before any useful work starts.

Each of these steps leaves memory bandwidth unused. The idle gaps are called **bubbles**. A gap
of only a few microseconds per kernel, times several hundred kernels, can cost a large fraction
of a token that only takes 1–3 ms. The cost is worst for small, quantized models, where the
useful work per kernel is tiny.

A **megakernel** removes those gaps. We launch **one** kernel per token that stays resident on
every compute unit for the whole forward pass (a *persistent* kernel). Inside it, each compute
unit runs a small **interpreter** that reads a list of *instructions* ("compute rows 512–527
of layer 7's QKV projection"), and does them one after another. Instructions on different
compute units coordinate through **counters** in global memory. "Layer 7 attention for KV
head 1 may start once 9 QKV blocks for that head are done" is just a spin-wait on a number.
Three things make this faster than separate kernels:

- **No launch or drain gap.** A compute unit goes straight from one instruction to the next.
- **Fine-grained dependencies.** Attention for head group 0 can start while the QKV blocks for
  head group 1 are still running. Separate kernels force everyone to wait for everyone.
- **Prefetch across dependencies.** Weights never depend on the current token. A compute unit
  can start loading the *next* instruction's weights while it waits for that instruction's
  inputs, so memory keeps streaming even at synchronization points.

This project reimplements those ideas, introduced by HazyResearch for NVIDIA GPUs (see
[README](../README.md#credits)), from scratch for AMD Radeon GPUs in HIP.

## 2. NVIDIA → AMD terminology

| NVIDIA / CUDA | AMD / HIP (RDNA3/RDNA4) | Notes for this project |
|---|---|---|
| SM (streaming multiprocessor) | CU (compute unit); 2 CUs form a WGP (workgroup processor) | We run one persistent workgroup per CU (compiled with `-mcumode`; see §4). |
| Warp (32 threads) | Wavefront (wave32 or wave64) | RDNA runs wave32 natively; HIP on RDNA defaults to wave32 **(verify per ROCm version)**. Never hardcoded (§15). |
| Thread block / CTA | Workgroup | One workgroup is one "worker" of the interpreter. |
| Grid | Grid (NDRange) | Grid size = number of workers. |
| Shared memory | LDS (local data share) | 64 KB per CU on RDNA3/RDNA4 **(verify)**; queried at runtime. |
| Registers (per SM) | VGPRs (per SIMD) + SGPRs (scalar, per wave) | SGPRs hold wave-uniform values (opcode, pointers): no direct NVIDIA equivalent (closest: uniform registers). |
| Warp scheduler | SIMD32 (2 per CU) | 8 waves per workgroup → 4 waves per SIMD. |
| L1 / texture cache | L0 vector cache (per CU) + GL1 (per shader array, read-only) | Acquire must invalidate L0/GL1 (§8). |
| L2 | L2 | Device-coherent point for atomics. |
| (none) | Infinity Cache (MALL) | Last-level cache in front of DRAM. Helps with re-read activations, not with weights larger than it. |
| `cp.async`, TMA | none on RDNA | Prefetch goes through registers into LDS (§12). |
| Tensor cores (`mma`) | WMMA (RDNA3 AI accelerators) | Not used: batch-1 decode is a matrix-vector product, so WMMA gives nothing. |
| `__shfl_xor_sync` | `__shfl_xor`, DPP, `ds_swizzle` | Wave-level reductions, written for any wave size. |
| `__syncthreads()` | `__syncthreads()` (`s_barrier`) | Same name in HIP. |
| `__threadfence()` | `__threadfence()` (agent-scope fence) | See the exact release pattern in §8. |
| `cuda::thread_scope_device` | `__HIP_MEMORY_SCOPE_AGENT` | "Agent" = the whole GPU. |
| `cudaLaunchCooperativeKernel` | `hipLaunchCooperativeKernel` | Fails if the grid can't be fully resident, so we get an error instead of a deadlock. |
| `%globaltimer` | `wall_clock64()` / `s_memrealtime` | Constant-rate clock used by the timeline tool **(verify frequency via `hipDeviceAttributeWallClockRate`)**. |
| PTX / SASS | AMDGCN ISA (`gfx1100`, `gfx1201`, …) | Inspect with `--save-temps`. |
| nvcc | hipcc / amdclang++ | |
| Nsight Compute | rocprofv3, Radeon GPU Profiler (RGP) | RGP is the better tool on RDNA. |

## 3. Architecture overview

```mermaid
flowchart TB
    subgraph HOST["Host (Python package megakernel/)"]
        CLI["CLI: megakernel chat"] --> ENG
        SRV["OpenAI-compatible server<br/>/v1/chat/completions"] --> ENG
        ENG["Engine<br/>tokenizer, chat template,<br/>stop tokens, streaming"]
        LOAD["Weight loader<br/>safetensors / GGUF<br/>quantize + repack to kernel layout"]
        SCHED["Static scheduler<br/>dependency graph, load balancing,<br/>per-worker instruction lists"]
        SIM["Simulator (pure Python)<br/>checks deps + deadlock freedom"]
        BIND["Binding layer (ctypes → libmegakernel.so)"]
        REF["PyTorch reference<br/>(correctness only)"]
        ENG --> BIND
        LOAD --> BIND
        SCHED --> BIND
        SCHED -. same lists .-> SIM
    end

    subgraph GPU["GPU (one persistent kernel launch per token)"]
        direction TB
        Q["Instruction queues<br/>one per worker, in global memory"]
        subgraph WORKERS["Workers: one workgroup per CU"]
            W0["Worker 0<br/>fetch → wait → load → compute → store → signal"]
            W1["Worker 1"]
            WN["Worker N-1"]
        end
        CTR["Counters<br/>(epoch-based, global memory)"]
        WTS["Weights<br/>fp16 / int8 / int4, row-major"]
        KV["KV cache<br/>[layer][kv_head][pos][head_dim]"]
        ACT["Activations + residual accumulators<br/>(fp32 residual, double-buffered by token parity)"]
        TOK["Token ring + finished flag"]
        Q --> W0 & W1 & WN
        W0 & W1 & WN <--> CTR
        WTS --> W0 & W1 & WN
        W0 & W1 & WN <--> KV
        W0 & W1 & WN <--> ACT
        WN --> TOK
    end

    BIND -- "upload once" --> Q
    BIND -- "upload once" --> WTS
    BIND -- "launch(pos, epoch) per token" --> WORKERS
    TOK -- "async readback" --> ENG
    REF -. compare .- BIND
```

**Data flow per token:** the host queues one launch with `(pos, epoch, parity)`. Every worker
walks its instruction list. The final `SAMPLE` instruction writes the next token id into the
token ring on the device. The next launch reads it from there, so the token never has to go
through the host. The host reads the ring asynchronously, only to detokenize and stream text.

## 4. The persistent kernel and its occupancy conditions

**Shape.** `grid = num_workers` workgroups of `MK_BLOCK_THREADS` threads (default 256, i.e.
8 waves at wave32). `num_workers` defaults to the number of CUs.

**Why one workgroup per CU.** Consumers spin-wait on counters that producers on *other*
workgroups increment. Suppose some workgroup is not resident because it is still waiting for
a free CU, while every resident workgroup spins on a counter that only it can increment. Then
nobody makes progress, and that is a **deadlock**. The design therefore *requires* that all
`num_workers` workgroups are resident at the same time. The kernel must launch exactly when
these conditions hold:

| # | Condition | How it is enforced / checked |
|---|---|---|
| O1 | `num_workers ≤ maxActiveBlocksPerCU × multiProcessorCount` | Host calls `hipOccupancyMaxActiveBlocksPerMultiprocessor(kernel, MK_BLOCK_THREADS, dyn_lds)` and refuses to launch otherwise. |
| O2 | Launch via `hipLaunchCooperativeKernel` | The runtime returns `hipErrorCooperativeLaunchTooLarge` instead of launching a grid that cannot be co-resident. **This is the primary guarantee.** |
| O3 | LDS per workgroup ≤ LDS per CU (64 KB on RDNA3/4 **(verify)**) | `MK_LDS_BYTES` is compile-time; host checks it against `hipDeviceProp_t::sharedMemPerBlock` and `hipFuncGetAttributes(...).sharedSizeBytes`. |
| O4 | VGPRs: `waves_per_SIMD × vgprs_per_wave ≤ VGPR file per SIMD lane` | With 256 threads in CU mode, each SIMD holds 4 waves. Navi31/32: 1536 VGPRs per lane → ≤ 384 per wave, so the 256 cap binds. Navi33 (gfx1102): 1024 → ≤ 256 per wave. **(verify)** Host reads `numRegs` from `hipFuncGetAttributes` and logs it. |
| O5 | `-mcumode` compile flag | In the default WGP mode a workgroup can be spread over both CUs of a WGP, which complicates L0 coherence (§8) and makes "one per CU" ambiguous. CU mode pins each workgroup to one CU. **Verify** what `multiProcessorCount` reports on RDNA (CUs or WGPs); the host sizes the grid from occupancy queries, never from a hardcoded number. |
| O6 | Nothing else occupies the CUs | Other processes, or the desktop compositor when the GPU drives a display, can hold CUs. The cooperative launch should account for this, but **this is risk R1** (§18). The spin-wait timeout (§16) turns a residency failure into an error record, not a hung GPU. |
| O7 | No private-memory spills in hot loops (performance, not correctness) | Host warns if `hipFuncGetAttributes(...).localSizeBytes > 0`. |
| O8 | Environment doesn't mask CUs (`HSA_CU_MASK`, `ROC_GLOBAL_CU_MASK`) | Host prints the effective worker count at startup. |

**Why 256 threads is enough to saturate memory (Little's law).** To sustain bandwidth *B* with
DRAM latency *t*, the GPU needs `B × t` bytes in flight. For 960 GB/s × ~0.7 µs that is
≈ 670 KB **(verify latency)**, or ≈ 7 KB per CU over 96 CUs. 256 threads each holding two
16-byte loads in flight is 8 KB per CU. The LDS ring (§12) gives extra depth across instruction
boundaries.

**The interpreter loop (shape of `hip/src/megakernel.hip`):**

```text
worker_main(params):
    if params.state->finished: return            # a stop token was sampled by an earlier launch
    q = params.queues + params.queue_offset[blockIdx.x]
    streamer.init(q)                              # starts prefetching weight tiles of q[0], q[1], ...
    for i in 0 .. queue_len-1:
        ins = q[i]                                # 128-byte instruction, loaded into SGPRs
        timing_mark(i, T_FETCH)
        wait(ins.wait0); wait(ins.wait1)          # spin on counters (§8); the streamer keeps prefetching
        timing_mark(i, T_READY)
        switch ins.opcode:                        # every op has the same shape:
            case QKV_ROPE:     op_qkv_rope(ins)   #   load activations -> consume weight tiles
            case ATTN_PARTIAL: op_attn_partial(ins)#  from the LDS ring -> compute -> store
            ...
        signal(ins.signal)                        # release + atomic add (§8)
        timing_mark(i, T_DONE)
```

## 5. Instruction set

Six fused operations, as specified, plus two helpers. One is needed for long-context
attention (split + reduce). The other separates the global sampling step from the
parallel LM head.

| Opcode | Name | Fuses | Unit of work (one instruction) |
|---|---|---|---|
| 1 | `QKV_ROPE` | RMSNorm(x) → fused QKV matvec (+ bias for Qwen2.5) → (Qwen3: per-head q/k RMSNorm) → RoPE → write q; append k, v to KV cache at `pos` | A block of rows of the fused `[q; k; v]` weight, inside **one** head |
| 2 | `ATTN_PARTIAL` | GQA decode attention for all q heads of one KV head, over one split of the key range; online softmax | (layer, kv_head, split) |
| 3 | `ATTN_REDUCE` | Merge the split partials (log-sum-exp), normalize, write attention output | (layer, kv_head) |
| 4 | `O_PROJ_RESID` | O-projection over the input slice of one KV head's q heads + atomic add into the residual accumulator | (row block, KV-head input chunk) |
| 5 | `GATE_UP_SILU` | RMSNorm(x) → gate and up matvec (two matrices, same rows) → SiLU(gate)·up | A block of intermediate rows |
| 6 | `DOWN_RESID` | Down-projection over one input chunk + atomic add into the residual accumulator | (row block, input chunk) |
| 7 | `LM_HEAD` | Final RMSNorm → LM-head matvec → logits block → block-local top-K candidates | A block of vocab rows |
| 8 | `SAMPLE` | Merge candidates → temperature → top-k → top-p → draw (Philox) → write token, set `finished` on stop token | 1 instruction, on 1 worker |
| 0 | `NOP` | — | Padding / testing |
| 255 | `END` | Ends a queue | — |

The user-facing list "6 · Final RMSNorm + LM head → logits → on-GPU sampling" is opcodes 7 + 8.
"2 · attention with split + reduction" is opcodes 2 + 3.

**Per-op notes**

- **RMSNorm is recomputed redundantly** by every `QKV_ROPE`, `GATE_UP_SILU` and `LM_HEAD`
  instruction over the full hidden vector (≤ 3072 floats, ≤ 12 KB, served from L2). That costs
  a little L2 traffic and saves a whole synchronization stage.
- **RoPE pairs.** HF models rotate pairs `(i, i + d/2)`. The loader permutes q/k rows within
  each head into *pair-interleaved* order (row `2i` = original `i`, row `2i+1` = original
  `i + d/2`), so any even-sized contiguous row block holds complete pairs. Outputs are written
  back in original order. `inv_freq[d/2]` (including Llama-3 frequency scaling) is computed on
  the host in fp64, stored as fp32.
- **Qwen3 q/k-norm** needs the whole head before RoPE, so for Qwen3 the `q` and `k` row
  blocks are forced to one full head (`row_count = head_dim`). `v` blocks can be smaller. This
  lowers parallelism of the QKV stage for Qwen3. See §18, deviation D3.
- **Attention splits are dynamic in length, static in count.** `ATTN_PARTIAL(g, s)` with
  `S` splits covers keys `[s·⌈(pos+1)/S⌉, (s+1)·⌈(pos+1)/S⌉) ∩ [0, pos]`. Splits with an
  empty range write `m = -inf, l = 0`. The instruction lists stay the same for every token
  while the work stays balanced as the context grows. `S` is a scheduler parameter, chosen so
  that `n_kv_heads × S ≈ num_workers`.
- **Split-K with atomics.** `O_PROJ_RESID` is split along its input by KV head, so it can start
  as soon as that head's attention is reduced. `DOWN_RESID` is split along the intermediate
  dimension, so it can start when the matching `GATE_UP_SILU` blocks are done. Partials are
  added with fp32 `atomicAdd` into the residual accumulator. Floating-point atomics make the
  summation order non-deterministic. `deterministic=True` in the scheduler sets split-K to 1.
- **Store-or-add rule (kernel and simulator agree on it):** a partial with `FIRST_K_CHUNK`
  whose `[k_start, k_start + k_count)` covers the *whole* K range is the sole writer of its
  rows. It **stores** `base + sum`. Every other partial **atomically adds**, and the
  `FIRST_K_CHUNK` one also adds the residual base.

## 6. Instruction format

Every instruction is **32 × uint32 = 128 bytes**, so a worker can fetch one with a single
scalar load burst. `megakernel/isa.py` is the **single source of truth**. A generator script
writes `hip/include/mk_isa.h` from it, and a unit test fails if the two disagree.

### Common header (words 0–7)

| Word | Field | Meaning |
|---|---|---|
| 0 | `opcode[7:0] \| flags[15:8] \| layer[31:16]` | |
| 1 | `wait0_ctr` | Counter index, or `0xFFFFFFFF` = no wait |
| 2 | `wait0_count` | Increments this counter receives per token; consumer waits for `epoch × count` |
| 3 | `wait1_ctr` | Second dependency (currently unused by the model graph; kept for generality) |
| 4 | `wait1_count` | |
| 5 | `signal_ctr` | Counter to increment by 1 when done, or `0xFFFFFFFF` |
| 6 | `instr_id` | Global id (debugging, timeline, error records) |
| 7 | `cost_hint` | Scheduler's cost estimate in ns (kernel ignores it; timeline tool compares) |

**Flags (word 0, bits 8–15)**

| Bit | Name | Meaning |
|---|---|---|
| 0 | `FIRST_K_CHUNK` | This split-K partial also adds the residual *base* (`x_in[r]`) |
| 1 | `EMBED_INPUT` | Layer-0 input: read `embedding[token]` instead of a residual buffer |
| 2 | `ZERO_DUTY` | Also zero a slice of the *other parity's* residual accumulators (§7) |
| 3 | `FINAL_LAYER` | Output feeds the LM head |
| 7 | `RECORD_TIMING` | Write timestamps for this instruction |

### Op-specific words (8–31)

| Opcode | w8 | w9 | w10 | w11 | w12 | w13 | w14–w15 |
|---|---|---|---|---|---|---|---|
| `QKV_ROPE` | row_start (fused, permuted) | row_count | head index (fused) | kind: 0=q 1=k 2=v | — | — | zero-duty element range |
| `ATTN_PARTIAL` | kv_head | split | n_splits | — | — | — | — |
| `ATTN_REDUCE` | kv_head | n_splits | — | — | — | — | — |
| `O_PROJ_RESID` | row_start | row_count | k_start | k_count | — | — | — |
| `GATE_UP_SILU` | row_start | row_count | — | — | — | — | — |
| `DOWN_RESID` | row_start | row_count | k_start | k_count | — | — | — |
| `LM_HEAD` | row_start | row_count | block index | — | — | — | — |
| `SAMPLE` | n_lm_blocks | block_rows (LM_HEAD rows per block, to rescan `logits`) | — | — | — | — | — |

Words 16–31 are reserved (zero). Pointers are **not** stored in instructions. The kernel gets
one `MkParams` struct with device pointers, plus a per-layer `MkLayer` descriptor table. An
instruction names a layer, and the kernel looks up the pointers. That keeps instructions small
and position-independent, so the queue upload never has to be redone when buffers move.

### Queue storage

```text
queue_offset[num_workers + 1]   uint32, instruction index where each worker's list starts
instructions[total][32]         uint32, all lists back-to-back, each ending in END
```

## 7. Memory layout

All buffers are allocated once by the host. Shapes for a model with `L` layers, hidden size
`D`, `H` query heads, `G` KV heads, head dim `d`, intermediate size `F`, vocab `V`, max context
`T`.

### Weights (read-only, row-major; see D7)

| Buffer | Logical shape | Stored as |
|---|---|---|
| `w_qkv[l]` | `[(H+2G)·d, D]` | rows pair-interleaved per q/k head (a row permutation at load time), row-major |
| `b_qkv[l]` | `[(H+2G)·d]` | fp16 (Qwen2.5 only), same row order |
| `q_norm[l]`, `k_norm[l]` | `[d]` | fp16 (Qwen3 only) |
| `w_o[l]` | `[D, H·d]` | row-major |
| `w_gate[l]`, `w_up[l]` | `[F, D]` each | row-major, two separate matrices |
| `w_down[l]` | `[D, F]` | row-major |
| `ln1[l]`, `ln2[l]`, `ln_f` | `[D]` | fp16 |
| `embedding` | `[V, D]` | fp16 (gathered one row per token) |
| `lm_head` | `[V, D]` | row-major. Aliases `embedding` when tied (Qwen2.5 small, Llama-3.2): no copy needed |
| `inv_freq` | `[d/2]` | fp32 |

### 7a. Quantized weights (Phase 6)

Two formats, numerically identical to GGUF's Q8_0 and Q4_0, so a GGUF file repacks
bit-exactly without requantizing:

| Format | Group | Value | Bits/weight | Data row | Scales |
|---|---|---|---|---|---|
| `int8` (`MK_FMT_INT8`) | 32 along K, fp16 `d` | `d · q`, `q` int8 | 8.5 | `K` bytes | `[rows][K/32]` fp16 |
| `int4` (`MK_FMT_INT4`) | 32 along K, fp16 `d` | `d · (q − 8)`, `q` ∈ 0..15 | 4.5 | `K/2` bytes | `[rows][K/32]` fp16 |

- **Two arrays per matrix**: row-major quant data (`MkMatrix.w`) and row-major scales
  (`MkMatrix.scale`). Every group is one (int4) or two (int8) whole 16-byte chunks. Inside an
  int4 group, element `j` is the low nibble of byte `j` and element `j + 16` the high nibble
  (GGUF order): one Q4_0 block's 16 `qs` bytes are exactly one chunk.
- **Per matrix**: `MkMatrix.fmt` selects the format, so formats mix freely (the usual choice is
  int4 everywhere and int8 for the LM head). `gate` and `up` must share a format, because
  one `GATE_UP_SILU` instruction streams both.
- **Fused QKV**: rows are reordered as in §5 (whole rows of data and scales; exact, because
  groups run along K).
- **Embedding**: always fp16 (one row is gathered per token; a quantized GGUF embedding is
  dequantized at load). A *tied* LM head that is quantized gets its own quantized copy
  (deviation D13).
- **K alignment**: every K range an instruction starts must be a multiple of 32. The
  scheduler's `k_align` option enforces this (down-projection chunks; O-projection chunks fall
  back to fewer, larger chunks when `group_size · head_dim` is not a multiple of 32, D12).
- **Quantizers**: llama.cpp's reference `quantize_row_q8_0` / `q4_0` (`megakernel/quant/formats.py`).
- **GGUF**: `megakernel/quant/gguf.py` reads F32/F16/BF16/Q8_0/Q4_0 tensors and refuses
  K-quants (re-quantize with `llama-quantize --pure`). For `llama` files, llama.cpp's
  converter permutes q/k rows into GGML's interleaved-pair RoPE order. That is our §5 order,
  but the loader restores HF order first so a single packing path serves both sources
  **(verify against a real llama.cpp file)**.

**Tiling (revised in Phase 4, deviation D7).** A *tile* is `MK_RPT` rows × `MK_KT` columns
of the plain row-major matrix, filling one 8 KB page: `MK_KT` = wave × 8 halves (256 at
wave32, 512 at wave64), `MK_RPT` = 8192 / (2 · `MK_KT`) (16 or 8). Each row segment is
`MK_KT` × 2 B = 512 B (wave32) contiguous, so one wave loads it with one 16-byte load per
lane: as coalesced as a pre-tiled layout, and the loader does not depend on the build's wave
size. Partial tiles (ragged rows or K) are zero-filled in LDS, and the padding of the
activation vector is zeroed, so no masking is needed in the dot product. The original plan
(contiguous pre-tiled 8 KB blocks, gate/up interleaved) bought nothing measurable on paper and
would have tied the file layout to the kernel build.

### Mutable state

| Buffer | Shape / dtype | Written by | Read by |
|---|---|---|---|
| `k_cache`, `v_cache` | `[L][G][T][d]` fp16 | `QKV_ROPE` (row `pos` only) | `ATTN_PARTIAL` |
| `q_buf` | `[H·d]` fp16 | `QKV_ROPE` | `ATTN_PARTIAL` |
| `attn_part` | `[G][S][H/G][d + 2]` fp32 (o, m, l) | `ATTN_PARTIAL` | `ATTN_REDUCE` |
| `attn_out` | `[H·d]` fp16 | `ATTN_REDUCE` | `O_PROJ_RESID` |
| `h_buf` | `[F]` fp16 | `GATE_UP_SILU` | `DOWN_RESID` |
| `resid` | `[2 parity][L][2: mid, out][D]` fp32 | `O_PROJ_RESID` (mid), `DOWN_RESID` (out) via atomics | next stage |
| `logits` | `[V]` fp32 | `LM_HEAD` | `SAMPLE` (saturated-block rescan), host (debug / exact sampling) |
| `cand` | `[n_lm_blocks][K_b]` {f32 value, i32 index} | `LM_HEAD` | `SAMPLE` |
| `counters` | `[n_counters]` uint32, **each padded to 128 B** | everyone (atomics) | everyone |
| `token_ring` | `[ring_len]` int32 | `SAMPLE` | next launch (embedding gather), host |
| `state` | `{finished, error_code, error_worker, error_instr, ...}` | `SAMPLE`, timeouts | all, host |
| `timing` | `[num_workers][max_instr][3]` uint64 | all (if enabled) | timeline tool |

**Residual accumulators and token parity.** Split-K partials *add* into `resid`, so a buffer
has to be zero before a token starts using it. Rather than paying a memset launch (a bubble),
the buffers are doubled by **token parity** `p = epoch & 1`. During token `p`, nothing touches
parity `1-p`. So `QKV_ROPE` instructions carrying `ZERO_DUTY` zero a slice of the
parity-`(1-p)` accumulators for their layer, ready for the next token. Keeping a separate
`mid`/`out` buffer per layer (≈ 2 × 2 × L × D × 4 B < 2 MB) has a bonus: after a token, every
layer's residual can be read back and compared against the reference, layer by layer.

**Layer-0 input** is `embedding[token_ring[step]]` (flag `EMBED_INPUT`). Launch `step` consumes
`token_ring[step]` and its `SAMPLE` writes `token_ring[step+1]`. The host seeds `token_ring[0]`
with the last prompt token. `QKV_ROPE` for layer 0
reads it for its norm, and `O_PROJ_RESID` with `FIRST_K_CHUNK` adds it as the residual base.
Nothing ever copies the embedding row.

## 8. Counter-based synchronization

**Epoch counters instead of resets.** Each counter only ever increases. In the static graph, a
counter receives exactly `count` increments per token. The host passes `epoch` (1, 2, 3, …)
to each launch, and a consumer waits until `counter ≥ epoch × count`. Nothing has to be reset
between tokens, so there is no memset launch. The comparison is wrap-safe
(`(int32_t)(value - target) >= 0`), so a uint32 counter never needs resetting during a
session. The host resets all counters (one `hipMemsetAsync`) only when it starts a new
generation or after an early-exit launch (§14).

**Producer (end of every instruction that has a `signal_ctr`)**

```cpp
// 1. Every thread makes ITS OWN global stores visible at agent (device) scope.
//    On RDNA a release fence executed by one thread only waits for that wave's stores
//    (s_waitcnt vscnt), so every wave must fence, not just thread 0.
__threadfence();
// 2. Wait until every wave of the workgroup has done step 1.
__syncthreads();
// 3. One thread publishes: release ordering, agent scope.
if (threadIdx.x == 0)
    __hip_atomic_fetch_add(&counters[ins.signal_ctr], 1u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
```

**Consumer (start of every instruction that has a `wait_ctr`)**

```cpp
if (threadIdx.x == 0) {
    const uint32_t target = epoch * ins.wait0_count;
    uint64_t spins = 0;
    while ((int32_t)(__hip_atomic_load(&counters[ins.wait0_ctr],
                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
        __builtin_amdgcn_s_sleep(2);          // back off: fewer L2 polls
        if (++spins > params.spin_limit || params.state->abort) { record_timeout(ins); break; }
    }
}
__syncthreads();
// Every wave invalidates its own view of L0 / GL1, so it cannot read stale activations.
__atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);  // or __builtin_amdgcn_fence
```

**Second safeguard: coherent activation loads.** Data produced inside the kernel
(activations, residuals, `q_buf`, attention partials, KV row `pos`) is read through
`mk_load_coherent()`, which bypasses the non-coherent L0/GL1 caches (`glc`/`dlc` bits via
`__builtin_nontemporal_load` or `__hip_atomic_load(..., RELAXED, AGENT)`). Exact cache-policy
bits differ between gfx11 and gfx12 **(verify)**. Weights never change and use normal
cached loads. Activations are small, so bypassing caches for them costs almost nothing.

**Atomics on residuals** are `atomicAdd(float*)` at agent scope. They are performed at L2,
the coherence point. gfx11 and gfx12 have hardware `global_atomic_add_f32` **(verify)**. If
the compiler falls back to a CAS loop, the result is still correct, just slower.

**Abort path.** If any spin hits `spin_limit`, the worker records the error and sets
`state->abort`. Every spin loop checks `abort`, so the whole grid unwinds and the kernel
returns. The host then reports *which* worker was waiting on *which* counter for *which*
instruction.

```mermaid
sequenceDiagram
    participant P as Producer workgroup (CU 12)
    participant L2 as L2 / counters
    participant C as Consumer workgroup (CU 40)
    C->>C: prefetch next instruction's weight tiles into LDS
    C->>L2: thread 0: acquire-load counter (spin)
    P->>P: compute, store outputs
    P->>P: all threads __threadfence(), __syncthreads()
    P->>L2: thread 0: atomic add (release, agent scope)
    L2-->>C: counter reaches epoch*count
    C->>C: __syncthreads(), acquire fence (all waves)
    C->>L2: coherent loads of P's outputs
```

## 9. Dependency graph per layer

Counters per layer `l` (`g` = KV head index, `c` = down-proj input chunk):

| Counter | Incremented by | Per-token count | Waited on by |
|---|---|---|---|
| `QKV[l][g]` | `QKV_ROPE` blocks belonging to q heads of group `g`, k head `g`, v head `g` | blocks in group `g` | `ATTN_PARTIAL(l, g, *)` |
| `APART[l][g]` | `ATTN_PARTIAL(l, g, s)` | `S` | `ATTN_REDUCE(l, g)` |
| `ADONE[l][g]` | `ATTN_REDUCE(l, g)` | 1 | `O_PROJ_RESID(l, *, g)` |
| `ODONE[l]` | `O_PROJ_RESID(l, r, g)` | `R_o × G` | `GATE_UP_SILU(l, *)` |
| `GU[l][c]` | `GATE_UP_SILU` blocks inside chunk `c` | blocks per chunk | `DOWN_RESID(l, *, c)` |
| `LDONE[l]` | `DOWN_RESID(l, r, c)` | `R_d × C_d` | `QKV_ROPE(l+1, *)` (or `LM_HEAD` if last) |
| `LM` | `LM_HEAD` blocks | `n_lm_blocks` | `SAMPLE` |

Total: `L × (3G + 2 + C_d) + 1` counters. `QKV_ROPE(0, *)` waits on nothing, because the
previous launch finished entirely before this one started (stream order).

```mermaid
flowchart LR
    PREV["LDONE[l-1]<br/>(or token start)"] --> QKV0["QKV_ROPE blocks<br/>group 0"] & QKV1["QKV_ROPE blocks<br/>group 1"]
    QKV0 -->|"QKV[l][0]"| AP0["ATTN_PARTIAL<br/>g=0, s=0..S-1"]
    QKV1 -->|"QKV[l][1]"| AP1["ATTN_PARTIAL<br/>g=1, s=0..S-1"]
    AP0 -->|"APART[l][0]"| AR0["ATTN_REDUCE g=0"]
    AP1 -->|"APART[l][1]"| AR1["ATTN_REDUCE g=1"]
    AR0 -->|"ADONE[l][0]"| O0["O_PROJ_RESID<br/>rows r, input chunk g=0"]
    AR1 -->|"ADONE[l][1]"| O1["O_PROJ_RESID<br/>rows r, input chunk g=1"]
    O0 & O1 -->|"ODONE[l] (full barrier:<br/>RMSNorm needs all of x)"| GU["GATE_UP_SILU<br/>blocks of F"]
    GU -->|"GU[l][c]"| DN["DOWN_RESID<br/>rows r, chunk c"]
    DN -->|"LDONE[l] (full barrier)"| NEXT["QKV_ROPE layer l+1<br/>or LM_HEAD"]
```

Two points in each layer are inherently full barriers: before `GATE_UP_SILU` and before the
next `QKV_ROPE`, because both normalize the *entire* residual vector. At those points the
megakernel gains nothing in parallelism. It still gains (a) no launch gap and (b) weight
prefetch for the waiting instruction (§12), which is where most of the bubble time goes.
Everywhere else consumers start early: attention per KV head, the O-projection per KV head,
and the down-projection per chunk.

## 10. Hazard analysis (why the graph is enough)

Counters encode *read-after-write* dependencies. The design also has to be free of
*write-after-read* (WAR) and *write-after-write* hazards on reused buffers:

| Buffer | Writer | Readers | Why it is safe |
|---|---|---|---|
| `q_buf`, `attn_part`, `attn_out`, `h_buf` (shared by all layers) | stage of layer `l+1` | stage of layer `l` | Every layer-`l+1` writer transitively depends on `LDONE[l]`. That needs all `DOWN_RESID(l)`, which need all `GATE_UP_SILU(l)` → `ODONE[l]` → all `ATTN_REDUCE(l)` → all `ATTN_PARTIAL(l)` → all `QKV_ROPE(l)`. Every layer-`l` reader has therefore finished. |
| `resid[p][l].mid` | `O_PROJ_RESID(l)` | `GATE_UP_SILU(l)`, `DOWN_RESID(l)` with `FIRST_K_CHUNK` | Readers wait on `ODONE[l]` (directly or through `GU`). Nobody writes `mid` after `ODONE[l]` within this token. |
| `resid[p][l].out` | `DOWN_RESID(l)` | `QKV_ROPE(l+1)`, `O_PROJ_RESID(l+1)` first chunk, `LM_HEAD` | Readers wait on `LDONE[l]` (directly or transitively). |
| `resid[1-p][*]` | zeroed by `ZERO_DUTY` during token `p` | used in token `p+1` | Nothing in token `p` reads parity `1-p`. The kernel boundary orders the zeroing before token `p+1`. |
| `k_cache`/`v_cache` row `pos` | `QKV_ROPE(l)` | `ATTN_PARTIAL(l)` | RAW via `QKV[l][g]`. Rows `< pos` were written by earlier launches (kernel boundary), so they may be **prefetched** before the wait. |
| `cand`, `logits` | `LM_HEAD` | `SAMPLE` | RAW via `LM`. Reused next token only after the kernel boundary. |
| `token_ring[step+1]` | `SAMPLE` of launch `step` | launch `step+1` | Kernel boundary. |

The simulator (Phase 3) checks this table mechanically. It tracks the last writer and the
readers of every buffer region, and flags any access not ordered by a counter or by the
token boundary.

## 11. Static scheduler and deadlock freedom

The scheduler (`megakernel/sched/`) runs once per (model, GPU, `KernelLayout`) and produces
the instruction lists that are reused for every token.

1. **Build the DAG** of instructions for one token (§9), with a cost estimate for each:
   `bytes_streamed / per_CU_bandwidth + fixed_overhead_ns`. The cost model is calibrated
   later from timeline measurements.
2. **Global topological rank.** Each instruction gets a rank in a fixed topological order:
   stage by stage, layer by layer.
3. **Non-delay list scheduling** (default, `nondelay_schedule`). Take the earliest-free
   worker. Among instructions whose producers are all assigned (so their ready time is
   estimable), pick the lowest-rank one that is ready by then; if none is, pick the one
   that becomes ready first. Assignment accounts for prefetch-during-wait. Instructions are
   **renumbered in assignment order**, which is itself a topological order, so the theorem
   below still applies. An earlier policy (`rank`: strict rank order to the earliest-free
   worker) lost 35% of bandwidth in the simulator. See [SIMULATOR.md](SIMULATOR.md).
4. **Emit** per-worker lists in id order, append `END`, and encode them with `isa.py`.

**Deadlock-freedom theorem.** *If every worker's list is sorted by one global topological
order, and all workers are co-resident, the program cannot deadlock.*
Proof: consider the unfinished instruction `u` with the lowest global rank. Everything before
`u` in its worker's list has a lower rank, so it is finished, and `u` is at the head of its
worker's list. All of `u`'s dependencies have lower ranks than `u`, so they are finished too.
So `u` can run. By induction every instruction runs. ∎
The simulator checks the precondition (sorted lists) and also searches for deadlocks directly
under many random interleavings, so a scheduler bug that breaks the precondition gets caught.

## 12. LDS page plan and weight streaming

RDNA has no asynchronous global→LDS copy like `cp.async`/TMA. Prefetching means threads issue
global loads into **VGPRs** and later write them to **LDS**. The design hides this behind a
*weight streamer*.

**LDS budget per worker (default, gfx1100/gfx1201, CU mode, 64 KB (verify)):**

| Region | Size | Use |
|---|---|---|
| Page ring | `MK_NUM_PAGES × MK_PAGE_BYTES` = 6 × 8 KB = **48 KB** | Weight tiles (and KV tiles for attention), FIFO |
| Activation region | **12 KB** | Normalized input vector (≤ 3072 fp32) or one down-proj input chunk; attention q heads |
| Scratch | **4 KB** | Cross-wave reductions, softmax stats, top-K candidates, `SAMPLE` metadata |

All three sizes are compile-time constants derived from `MK_LDS_BYTES`. A `static_assert`
checks they fit, and the host checks `MK_LDS_BYTES` against the device query (§15).

**Tile streams.** Every opcode defines a pure function `tile(ins, t) → (address, bytes)` for
`t = 0 .. n_tiles(ins)-1`. It uses only the static instruction words and read-only data
(weights, or KV rows `< pos`). **Prefetching tiles never needs a dependency to be met.**

**Page lifecycle.**

```text
              acquire (streamer)            write (VGPR→LDS)          release (op)
 FREE  ───────────────────────────▶ LOADING ───────────────▶ READY ──────────────▶ FREE
         streamer cursor may run              s_waitcnt vmcnt          op finished reading
         ahead into instruction i+1           then ds_write            this page
```

- The ring is FIFO. Allocation is deterministic and the same for every thread (ring indices
  in SGPRs), so it needs no atomics.
- The **streamer cursor** runs ahead of the **consumer cursor** by up to `MK_NUM_PAGES` tiles.
  When the current instruction's tile stream runs out, the streamer decodes instruction
  `i+1` (lookahead) and keeps going. While a worker spin-waits on `i+1`'s counter, its pages
  are already filling with `i+1`'s weights. **This is the main bubble-hiding mechanism.**
- **"Requested and released per instruction":** at decode time each instruction requests its
  tile sequence from the streamer, and the op releases each page as soon as it has consumed
  it, which frees room for further lookahead.
- **Software pipeline inside an op:** `issue global loads for tile t+D into VGPRs → compute on
  LDS page t → write VGPRs into page t+D's slot → barrier`. `D` (`MK_REG_STAGES`, default 2)
  is the register staging depth. The compiler places `s_waitcnt vmcnt` just before the
  `ds_write`, so loads stay in flight during compute.
- The activation region is **not** prefetched. It is loaded after the wait, through coherent
  loads (§8). If an instruction's input range is longer than the region (for example a
  deterministic-mode down-projection over all of `F`), the op walks it through the region
  in `ACT_FP16_CAPACITY`-sized pieces, accumulating in registers.
- `SAMPLE` reuses the page ring for its candidate pool. It is always followed by `END`, so no
  tiles of a following instruction are in flight.

**Ring rules as implemented (`hip/include/mk_stream.h`, mirrored by `RingModel` in
`megakernel/kernel_ref.py`).**

- Tile sequence number `w` lives in slot `w % P`. A load into register stage may be issued
  only if `issued + 2 <= cons + P`: one page of slack beyond the tile being computed. With the
  kernel's lazy commits (a stage is written to LDS only when it holds the tile about to be
  consumed, or during the wait loop) the slack is not strictly needed; it keeps an eager-commit
  variant safe, and the test suite shows the eager variant breaks without it.
- Each step: issue (advance cursor) → commit the stage holding `cons` → issue again (no
  advance) → barrier → compute on page `cons % P`.
- The issue cursor runs at most **one instruction** ahead of the executing one (it decodes
  `i+1`, never `i+2`), which keeps the per-worker state to two decoded `MkJob`s.
- The wait loop alternates: issue, poll (thread 0, flag broadcast through LDS with a
  double-buffered slot so one barrier per iteration suffices), commit every loaded stage. It
  polls `MK_SPIN_POLLS` times per iteration when nothing is loading, once when loads are in
  flight.
- Attention tiles alternate K and V tiles of `TK = min(PAGE/(2d), 64)` keys over the cached
  keys `[a, min(b, pos))`. Key `pos` is written by this launch's `QKV_ROPE`, so it is not
  prefetched: the split that owns it loads it coherently after the wait.

**Size limits the kernel imposes** (mirrored in `sched/config.py`, emitted into `mk_isa.h`,
checked by `static_assert`): at most 512 output rows per instruction (the LDS result buffer),
`hidden ≤ ACT_FP16_CAPACITY`, `head_dim ≤ 512` and a multiple of 8, `group_size ≤ 16`,
`group_size × head_dim ≤ 1024`, `group_size × TK ≤ 512` (score buffer), at most
`min(64, 512 / group_size)` attention splits, and `n_lm_blocks × K_b ≤ 6144` (SAMPLE pool).

**Matvec inner loop (fp16).** Each wave owns a subset of the block's rows. Lanes stride along
K, multiply with `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`, **verify availability on gfx11/12**)
against the activation vector in LDS, and reduce with cross-lane shuffles (DPP), written for
any wave size. Quantized tiles are described in §12a.

### 12a. Quantized tiles (Phase 6)

A quantized tile is `MK_QKT` = 256 K elements of `rpt` rows, laid out in one page as
`[rpt rows × dchunks data chunks][rpt × 8 fp16 scales]`:

| Format | dchunks (16 B chunks per row) | rpt (rows per tile) | page bytes used |
|---|---|---|---|
| int8 | 16 | 30 | 8160 / 8192 |
| int4 | 8 | 56 | 8064 / 8192 |

- **K extent**: the same for every wave size, which keeps the global layout independent of the
  build. `MK_ACT_PIECE` and `MK_KT` are multiples of 256, so activation pieces and the
  activation zero-padding line up with quantized tiles.
- **Streaming**: data chunks travel global → VGPR → LDS exactly like fp16 tiles. Each thread
  also loads up to two 2-byte scales (`MK_QSC_PER_THREAD`). A commit writes only the data
  chunks and then the scales behind them, so no two threads write the same bytes.
- **Compute**: thread `t` handles chunks `t` and `t + 256` (row = chunk / dchunks). It
  dequantizes with the fp16 magic-number trick: `0x6400 | u` is exactly `1024 + u` in fp16,
  and a packed subtract of `1024 + offset` gives the signed value. It then dots with
  `v_dot2_f32_f16` against 16 or 32 activations and multiplies the chunk's partial sum by its
  group's scale (fp32). The `dchunks` lanes of one row are adjacent lanes of one wave, so a
  segmented shuffle reduction gives each row's sum.
- **Ragged edges**: rows and chunks outside the instruction are zero-filled (data and scales),
  and the activation padding is zero.
- **Validation**: `mk_make_job` returns `MK_JOB_BAD`, and the op raises `BAD_FORMAT`, for an
  unknown format, mixed formats within one instruction, a missing scale array, or a K range
  not aligned to 32.
- **Python mirror**: `kernel_ref.py` mirrors the byte-level arithmetic, the page image and the
  tile order, and the tests check them against a plain dequantized matvec.
- **Known cost**: instruction row counts are not multiples of 30 or 56, so the last row group
  of an instruction often fills its page only partly. This wastes ring slots, not bandwidth
  (D14).

## 13. Sampling on the GPU

1. Each `LM_HEAD` block computes logits for `row_count` vocab rows (fp32). It writes them to
   `logits` and keeps its **top `K_b` candidates** (value desc, index asc) in `cand`, selected
   with the same radix select as below. `K_b` defaults to 16 and is raised automatically when
   the candidates could not otherwise hold `K_cap` values (`lm_candidates_needed`).
2. `SAMPLE` (one worker, waits on `LM`):
   - loads the `n_lm_blocks × K_b` candidates into the page ring as (order-preserving
     uint32 key, index) pairs and finds the `K_cap`-th largest key `thr0` with a 4-pass
     8-bit radix select (one wave owns the 256 histogram bins);
   - **exactness guard:** a block is *saturated* if its last kept candidate is strictly
     above `thr0` and it has more rows than `K_b`. It may then hide further top-`K_cap`
     tokens. At most `(K_cap-1)/K_b` blocks can be saturated (3 with the defaults). The pool
     is compacted in place (order-preserving, ballot + popcount ranks) to the candidates
     `≥ thr0` of unsaturated blocks, then every row `≥ thr0` of each saturated block is
     appended from `logits`. A final radix select + rank sort gives the exact top-`K_cap`,
     sorted by (value desc, index asc). Only exactly equal logits at the `K_cap`-th value can
     be chosen differently from a global sort;
   - applies temperature, then top-k (`k ≤ K_cap`), then softmax over the survivors, then
     top-p (the smallest prefix whose mass reaches `top_p`, as HF), then draws
     `u = (x >> 8) · 2⁻²⁴` from **Philox4x32-10** with counter `(step, 0, 0, 0)` and key
     `(seed_lo, seed_hi)`, and picks by inverse CDF;
   - `temperature == 0` → argmax (exact);
   - writes `token_ring[step+1]`, and sets `state->finished` if the token is a stop token (the
     stop-id list lives in `MkParams`).

Sampling is therefore restricted to the top `K_cap` tokens. That matches the usual practice
(llama.cpp defaults to top-k 40 before top-p), but differs from HF's `top_k=0 = unlimited`.
See deviation D1 (§18). An **exact host-side sampling mode** copies `logits` to the host instead.

## 14. Host loop, prefill and stop tokens

```text
generate(prompt):                                   # prompt = whole conversation so far
    start = min(common_prefix(prompt, cached_tokens), n-1)    # multi-turn KV reuse
    memset both programs' counters, resid, state; epoch[prefill] = epoch[decode] = 0
    launch = 0; token_ring[start:n] = prompt[start:n]          # step == pos throughout
    for pos in start .. n-2:                       # prefill: fills KV rows, no LM head
        epoch[prefill] += 1
        launch prefill program(pos, epoch[prefill], parity = launch & 1); launch += 1
    for pos in n-1 .. :                            # decode
        epoch[decode] += 1
        launch decode program(pos, epoch[decode], parity = launch & 1); launch += 1
        enqueue async copy of token_ring[pos+1] and MkState → pinned slot; record event
        if launches in flight ≥ MAX_INFLIGHT: wait on the oldest event, check the error
            record, yield the token; stop on a stop token, state.finished or max_ctx
```

- **Two programs, one parity sequence (Phase 5).** The decode program is the full graph;
  the prefill program is the same schedule without `LM_HEAD`/`SAMPLE`. Each has its own
  counter table and epoch. The residual **parity is a separate `MkParams.parity` field** that
  the host flips on every launch, whichever program runs: a parity derived from each
  program's own epoch would let two consecutive launches use the same residual slot, which
  the simulator's `run_session` catches as a stale-sum coverage error
  (`tests/unit/test_runtime.py::TestSessionProtocol`).

- **One launch per token** leaves one launch gap per token instead of several hundred. The
  host queues up to `MAX_INFLIGHT` (default 2) launches ahead, so the GPU never waits for
  Python.
- **Stop tokens:** `SAMPLE` sets `finished`. Launches queued after it see `finished` at the
  start and return at once (every worker exits uniformly, so no spin-wait is left orphaned).
  Their counters then lag the epoch, which is why `generate()` resets counters at the start.
- **Prefill.** The megakernel is a decode (one-token) engine. Prefill runs the head-less
  program one token at a time: simple, no extra dependencies, same numerics as decode
  (`EngineConfig(prefill_program=False)` uses the decode program with `sample_mode = SKIP`
  instead). A torch prefill that writes K/V straight into the cache layout
  (`reference/torch_ref.py::kv_rows`) is not wired up yet; batched-GEMM prefill is on the
  roadmap.
- **Roadmap: in-kernel token loop.** Keep the kernel running across tokens with a grid-wide
  barrier between them, which removes even the per-token launch gap.

## 15. Configuration: nothing hardware-specific is hardcoded

| Quantity | Compile time | Runtime check |
|---|---|---|
| Wavefront size | `MK_WAVE_SIZE` from the build (`-mwavefrontsize64` or not; `__AMDGCN_WAVEFRONT_SIZE` / `warpSize`) | Host compares with `hipDeviceProp_t::warpSize` and the kernel's own report (an `mk_query` kernel writes its compiled constants) and refuses on mismatch |
| LDS per workgroup | `MK_LDS_BYTES` (default 65536) → page/activation/scratch split | `sharedMemPerBlock`, `hipFuncGetAttributes().sharedSizeBytes` |
| Threads per workgroup | `MK_BLOCK_THREADS` (default 256) | `maxThreadsPerBlock`, occupancy query |
| Page size / count / reg stages | `MK_PAGE_BYTES`, `MK_NUM_PAGES`, `MK_REG_STAGES` | — |
| Number of workers | — | occupancy × `multiProcessorCount`, overridable for testing |
| Spin limit, max context, ring length | — | `MkParams` |
| Target ISA | `--offload-arch=gfx1100;gfx1201` (and others) | `hipDeviceProp_t::gcnArchName` |

`hip/include/mk_config.h` holds the compile-time constants. `megakernel/config.py` mirrors
them and reads the actual values back from the built library, so the scheduler always plans
with the constants the kernel was really compiled with.

## 16. Debuggability: timeouts, error records, timelines

- **Spin timeout + abort** (§8): a deadlock or residency failure produces
  `error_code = TIMEOUT, worker, instr_id, counter, observed, expected` instead of a hung GPU.
- **Opcode / bounds validation** in debug builds (`MK_DEBUG=1`): unknown opcode, an
  out-of-range counter index, or an out-of-range row block write an error record and abort.
- **Timing records** (`RECORD_TIMING`): `wall_clock64()` at fetch, ready (dependencies met) and
  done for each instruction, in `timing[worker][queue_pos][3]`. `megakernel/timeline.py`
  (CLI: `tools/timeline.py`) captures several decode launches into a JSON dump. It reports
  makespan, launch gaps, and the busy / wait / tail share per worker, op and layer, and
  exports a Chrome / Perfetto trace in the simulator's format: the measured counterpart of
  the simulator's idle report. The emulator writes **synthetic** stamps (fixed ticks per op,
  `SYNTH_TICKS`), so the whole path is testable without a GPU; reports label them.
- **Layer-by-layer comparison** (`megakernel/diag.py`): two engines (GPU and emulator) are
  driven teacher-forced, one decode launch per position. After each launch the K/V rows,
  both per-layer residual halves (`mid` after attention, `out` after the MLP) and the logits
  are compared. The first (position, layer, stage) over tolerance names the op to look at.
- **Bring-up ladder** (`tests/gpu/ladder.py`, `tools/gpu_ladder.py`): ordered steps from
  "library loads" to "real model matches PyTorch". The steps cover worker counts, the
  timeout path, bit-exact determinism over 512 tokens and position 9000. See
  [BENCHMARK.md](BENCHMARK.md). The unit tests run it with the emulator as the device under
  test.

## 17. Supported models

Shapes from the models' `config.json` as remembered. **(verify each against the real
config at load time; the loader reads them from the file, these are only for planning).**

| Model | L | D | H | G | d | F | V | Tied | QKV bias | q/k norm | RoPE θ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 24 | 896 | 14 | 2 | 64 | 4864 | 151936 | yes | yes | no | 1e6 |
| Qwen2.5-1.5B | 28 | 1536 | 12 | 2 | 128 | 8960 | 151936 | yes | yes | no | 1e6 |
| Qwen2.5-3B | 36 | 2048 | 16 | 2 | 128 | 11008 | 151936 | yes | yes | no | 1e6 |
| Qwen3-0.6B | 28 | 1024 | 16 | 8 | 128 | 3072 | 151936 | yes | no | yes | 1e6 |
| Qwen3-1.7B | 28 | 2048 | 16 | 8 | 128 | 6144 | 151936 | yes | no | yes | 1e6 |
| Llama-3.2-1B | 16 | 2048 | 32 | 8 | 64 | 8192 | 128256 | yes | no | no | 5e5 + llama3 scaling |
| Llama-3.2-3B | 28 | 3072 | 24 | 8 | 128 | 8192 | 128256 | yes | no | no | 5e5 + llama3 scaling |

Note that for Qwen3, `H·d ≠ D` (for example 16 × 128 = 2048 vs D = 1024). Nothing in the
design assumes `H·d = D`.

## 17a. Text layer, long context and serving (Phase 7)

Everything here is host-side Python (standard library only). The kernel is unchanged.

- **Tokenizer** (`megakernel/text/tokenizer.py`): byte-level BPE, loaded from
  `tokenizer.json` or GGUF metadata.
  - The pipeline is the same as HF `tokenizers`: split on added tokens, NFC (Qwen),
    regex `Split` (Isolated), GPT-2 byte alphabet, merges by rank, `ignore_merges` (Llama 3).
  - The Oniguruma patterns are translated to Python `re`. `\p{L}` / `\p{N}` come from
    `unicodedata`, and `\s` is Unicode `White_Space`. **(verify against HF `tokenizers` on
    real vocabularies.)**
- **Chat formats** (`megakernel/text/chat.py`): the Jinja templates of Qwen2.5 (ChatML with
  the default system prompt read from the template), Qwen3 (thinking, `enable_thinking`,
  reasoning stripped from earlier turns) and Llama 3.x (date header) are reimplemented in
  Python, without tool calling (D15). An unknown template falls back to `jinja2` when it is
  importable; that path is untested.
- **Text generation** (`megakernel/text/generate.py`):
  - The prompt must leave room for one new token. `max_tokens` is clipped at the end of the
    context, and the finish reason is then `length`.
  - Stop *tokens* stop on the GPU: EOS ids plus the format's end-of-turn token.
  - Stop *strings* are matched in the decoded text. While streaming, text that could still
    become a stop string is held back.
  - Chat histories that do not fit lose their oldest turns (`fit_messages`).
  - The engine's prefix reuse makes follow-up turns prefill only what changed.
- **Long context** (8k+): nothing in the kernel depends on the context length beyond buffer
  sizes.
  - KV indices are `size_t`. Attention splits adapt their key ranges to `pos` (§5). RoPE
    angles are `fp32 pos · inv_freq` plus full-range `sincosf`, the same precision as HF.
  - New RoPE scalings: `linear` and static `yarn`. YaRN's cos/sin factor `m` multiplies q and
    k, i.e. every logit by `m²`, so it is folded into `attn_scale` (D17).
  - Tested at position 9000 on the emulator, with an injected KV cache.
  - The limits are memory and prefill time (D5): an 8k prompt is 8k prefill launches.
- **Server** (`megakernel/server.py`): OpenAI-compatible `/v1/chat/completions`,
  `/v1/completions` and `/v1/models`, with SSE streaming, over `http.server`.
  - Batch 1: requests are serialized by a lock (D18).
  - Penalties are ignored and logged (D16). Unsupported fields (`n` > 1, `logprobs`, tools,
    JSON mode) are rejected with HTTP 400.
  - The default bind is 127.0.0.1, with an optional bearer API key.
- **CLI** (`python -m megakernel`): `info`, `tokenize`, `generate`, `chat`, `serve`.
  `--device emu` runs the emulator (tiny models only).

## 18. Known limitations and deliberate deviations

| Id | What | Why / mitigation |
|---|---|---|
| D1 | On-GPU sampling restricted to top `K_cap` = 64 | Keeps `SAMPLE` cheap and exact within that definition. An exact host-side mode exists. |
| D2 | Epoch counters instead of a per-step reset | Same semantics, no memset bubble (§8). A full reset happens once per `generate()`. |
| D3 | Qwen3 QKV stage uses whole-head q/k blocks | Needed for q/k-norm before RoPE. Roadmap: move q/k-norm + RoPE to the consumer (`ATTN_PARTIAL`) so heads can be split. |
| D4 | Split-K atomics are non-deterministic | `deterministic=True` schedule option. Tests use tolerances. |
| D5 | Prefill via repeated decode (default) | Slow for long prompts. A torch prefill path is provided; a dedicated prefill kernel is on the roadmap. |
| D6 | fp32 residual stream | Slightly *more* accurate than HF fp16/bf16. The reference mirrors it, and HF comparisons use tolerances. |
| D7 | Weights stay row-major (no pre-tiling); gate and up are separate matrices | Each tile row is 512 B contiguous, as coalesced as pre-tiled storage, and the file layout does not depend on the kernel build (§7). |
| D8 | ≤ 512 output rows per instruction | LDS result buffer. More, smaller LM-head blocks for 150k vocabularies (297 blocks). Simulated effect: within ±2% efficiency (docs/SIMULATOR.md). |
| D9 | Ties at the `K_cap`-th logit | May resolve differently from a global (value, index) sort when exactly equal logits straddle a block's `K_b` boundary. |
| D10 | ~~Prefill still runs `LM_HEAD`~~ **Resolved in Phase 5** | Prefill uses a second program without `LM_HEAD`/`SAMPLE`. Prefill is still one launch per prompt token. |
| D11 | RMSNorm output and SiLU(gate)·up are rounded to fp16 before the next matvec | Same as HF fp16 inference; differs from an fp32 reference by fp16 rounding only. |
| D12 | Quantized K ranges start on a 32-element group | `k_align = 32` for quantized models. If `group_size · head_dim` is not a multiple of 32, the O-projection uses fewer, larger split-K chunks (e.g. 1 instead of 2): less overlap of attention and O-projection. None of the 7 target models is affected. |
| D13 | A quantized tied LM head is a separate copy; the embedding stays fp16 | One gathered fp16 row per token is cheap; the LM head is streamed in full every token, so it is quantized. Costs extra memory (e.g. 151936 × 896 × 8.5 bits ≈ 145 MB for Qwen2.5-0.5B at int8). |
| D15 | Chat templates reimplemented in Python, no tool calling | No Jinja engine without installs. The four built-in formats follow the published templates; `jinja2` (if present) renders unknown ones. Must be checked against `apply_chat_template` (SETUP_LATER). |
| D16 | No presence / frequency / repetition penalties | Sampling runs on the GPU over the top-64 candidates; penalties need the token history in `SAMPLE`. The server ignores them with a logged warning. Roadmap: a per-request token bitmap in `SAMPLE`. |
| D17 | YaRN attention factor folded into `attn_scale` | Exact in real arithmetic. The cached keys lack the factor, so their fp16 rounding differs slightly from HF's. |
| D18 | Server is batch 1, one request at a time | The kernel decodes one sequence. Concurrent requests queue on a lock; a streaming client that disconnects frees the engine at once. |
| D14 | Quantized tiles hold 30 / 56 rows | Not a multiple of instruction row counts, so the last row group of an instruction often uses its page only partly (wasted ring slots, not bandwidth). Tuning item: align `*_rows` to these values for quantized models. |

**Design-level risks.** STATUS.md ("Top risks") has the final ranked list of what is most
likely to break on the first GPU run, each with the ladder step that catches it.

- **R1 Residency.** Cooperative launch semantics on consumer RDNA cards driving a display,
  and what `multiProcessorCount` means in CU vs WGP mode. Mitigation: occupancy checks,
  timeout/abort, and a `num_workers` override.
- **R2 Memory model.** Missing invalidations (L0/GL1) or wrong cache-policy bits → stale
  reads, showing up as rare wrong outputs rather than crashes. Mitigation: both a fence and
  coherent loads, plus a stress test that compares per-layer residuals over thousands of tokens.
- **R3 Compiler behavior.** Register spills or bad `s_waitcnt` placement in the streamer,
  which would hurt performance, not correctness.
- **R4 Hardware assumptions marked (verify)** in this document.
