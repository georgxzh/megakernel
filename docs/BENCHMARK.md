# Benchmarking and profiling (written, not run on a GPU)

No benchmark has been run. Everything below describes tools that exist and are tested only
on the Python emulator, whose timings say nothing about GPU performance. The only numbers
in this repository are the **theoretical estimates** in [PERF_MODEL.md](PERF_MODEL.md).

## Bring-up before measuring

Run the ladder first (`python tools/gpu_ladder.py`, [tests/gpu/ladder.py](../tests/gpu/ladder.py)).
A fast kernel that computes the wrong thing is worth nothing. Each step compares the GPU
with the emulator and stops at the first failure:

| # | Step | Passes when |
|---|---|---|
| 0 | `library` | the library loads, host and device build info agree, occupancy ≥ 1 |
| 1 | `smoke` | one launch of a 1-layer model gives a valid token, no error record, logits close to the emulator |
| 2 | `one_layer` | 1-layer Qwen2 / Qwen3 / Llama: every layer stage matches the emulator (teacher-forced) |
| 3 | `tiny_models` | full tiny models in fp16 / int8 / int4 match the emulator |
| 4 | `workers` | 1, 3 and the maximum worker count all match |
| 5 | `errors` | a corrupted wait count raises a timeout (no hang) and the engine recovers |
| 6 | `determinism` | the deterministic schedule gives bit-identical tokens and logits over 3 × 512 tokens (memory-ordering races show up here) |
| 7 | `long_context` | decode at position 9000 with an injected KV cache (YaRN model) matches |
| 8 | `real_model` | `MK_MODEL` checkpoint vs the PyTorch reference, per layer (needs torch) |

When a comparison fails, [megakernel/diag.py](../megakernel/diag.py) names the first
(position, layer, stage) whose relative error is over the tolerance:

- `k`, `v`: the cache rows written by `QKV_ROPE`;
- `mid`: the residual after the attention block;
- `out`: the residual after the MLP;
- `logits`.

The unit tests check that a corrupted weight in a given layer is reported in that layer and
stage.

## tools/bench.py: megakernel vs llama.cpp

```sh
python tools/bench.py qwen2.5-1.5b-instruct-q4_0.gguf --prompt-lens 128,1024,4096 --gen 128 \
    --llama-bench /path/to/llama-bench --estimate-gpu "RX 7900 XTX" --json bench.json --md bench.md
```

Method (megakernel/bench.py):

- **Workload.** Batch 1. For each prompt length P: random prompt token ids (seeded), then
  `--gen` tokens with greedy sampling. Stop tokens are disabled, so each run generates the
  full count. `Engine.reset()` before every repeat, so no prefix cache is reused. One
  warm-up run is discarded, then `--repeats` runs (default 3); medians are reported with
  min/max.
- **megakernel.** Host-side `time.perf_counter` around `Engine.generate`:
  - TTFT: start until the first token. This includes the prefill, which is one launch per
    prompt token (D5), so it grows linearly with P.
  - Decode tok/s: tokens 2..gen divided by their wall time.
  - Inter-token latency p50 / p90 / p99.
- **llama.cpp.** Runs `llama-bench -m GGUF -ngl 99 -r N -o json -p P -n gen`. With
  `--llama-depth`, it runs `-p 0 -n gen -d P` instead, so generation is measured after a
  context of P tokens, as ours is. Check that the installed `llama-bench` has `-d` and that
  its JSON field names match the parser (`n_prompt`, `n_gen`, `n_depth`, `avg_ts`,
  `stddev_ts`).
- **Same weights.** Give both the same GGUF file (Q4_0 / Q8_0 / F16). megakernel uses the
  file's own quantization (`--quant auto`).
- **Not comparable without a note.**
  - `llama-bench` does not sample. megakernel samples (greedy) on the GPU inside the same
    launch.
  - llama.cpp's `pp` measures batched prompt processing, which megakernel does not do yet.
  - `--estimate-gpu` adds the analytical estimate for the same spec. It is labeled
    THEORETICAL in the JSON and in the markdown, and it is never mixed into the measured
    columns.
- **Recorded context.** Git commit, device name and arch, worker count, formats, weight
  size, Python version, platform and the exact llama-bench command.

Before quoting a number:

- fix the GPU clocks or note the power profile;
- close other GPU users (a display compositor counts);
- run llama.cpp and megakernel back to back on the same machine;
- report the medians and the spread.

## tools/timeline.py: where the time goes inside a launch

```sh
python tools/timeline.py capture MODEL --tokens 16 --out tl/   # timing.json, trace.json, report.txt
python tools/timeline.py report tl/timing.json
```

`EngineConfig(timing=True)` sets `RECORD_TIMING`. Each instruction then stores three
`wall_clock64` stamps: fetch, ready (counter waits satisfied) and done. The tool:

- captures several decode launches (with lookahead off, so the next launch cannot overwrite
  the timing buffer before it is read);
- reports per launch:
  - makespan, and the gap to the previous launch;
  - the busy / waiting / idle-after-END share of worker time;
  - busy and wait time per op and per layer;
  - the least-utilized workers;
- writes a Chrome / Perfetto trace (open it at ui.perfetto.dev) in the same format as the
  simulator's (`tools/simulate.py --trace`), so the measured and simulated schedules can be
  compared side by side.

Things to keep in mind:

- The **gap** here includes the timing read-back and host work between launches, because
  lookahead is off. Measure throughput with `tools/bench.py`, not from the timeline.
- `wall_clock64` is assumed to be a constant-rate clock shared by all CUs **(verify)**. If it
  is per-SE or drifts, cross-worker waits will look wrong (negative or inflated). The
  analysis counts entries with fetch > ready or ready > done as `bad_order` rather than
  using them.
- On the emulator the stamps are **synthetic**: fixed per-op ticks (`SYNTH_TICKS` in
  runtime/emulator.py) on a 100 MHz clock with a 5 µs launch gap. They exercise the plumbing
  and show the dependency structure. The report and trace say SYNTHETIC, and the report
  prints no tokens/s for them.
