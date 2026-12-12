# Simulator

The simulator (`megakernel/sim/`, standard library only) is the part of the project that
**can be tested without a GPU**. It runs the *real* scheduler output: the same 32-word
instructions the GPU would receive, decoded back from their binary encoding. Each
instruction does fake work.

> Times reported by the simulator are **simulated**: durations come from the cost model in
> `megakernel/sched/cost.py`, which uses guessed constants. They show how the schedule
> behaves *under those assumptions*. They are not measurements of the kernel.

## What it checks

| Check | How | Catches |
|---|---|---|
| **Static order** (`validate_static`) | Every queue strictly increasing in instruction id, every producer ranked before its consumers, every wait count equal to the number of signallers | Unsorted queues (the precondition of the deadlock-freedom proof, DESIGN §11), wrong wait counts |
| **Deadlock** | Interleaving engine: if no worker can step and some are unfinished, it reports each stuck worker, its instruction and the counter value it waits for | Consumer queued before its producer on the same worker, cycles, non-resident workgroups |
| **Races** (`RaceChecker`) | Vector clocks: a signal is a release, a satisfied wait an acquire, and a token boundary orders everything. Every pair of conflicting accesses to the same elements must be ordered. Concurrent atomic adds are allowed with each other only | Missing waits, waits on the wrong counter, write-after-read hazards on reused buffers (such as `q_buf` across layers), even in interleavings where nothing visibly goes wrong |
| **Dataflow coverage** (`ValueChecker`) | Each produced element is tagged `(token, layer)` and must be written exactly once before it is read. Each residual accumulator must be zeroed, then receive split-K partials that tile its K range exactly, plus exactly one residual base | Missing or duplicated blocks, a missing `FIRST_K_CHUNK` base, missing `ZERO_DUTY` (stale sums from two tokens ago), overlapping QKV blocks |
| **Semantic validity** (`semantics.py`) | Recomputes each opcode's reads and writes from first principles, without using the graph builder | QKV blocks crossing heads, wrong q/k/v kind, odd RoPE blocks, split q/k heads on q/k-norm models, out-of-range rows |
| **uint32 wrap** | Counters start as if ~2³² / count tokens had already run | Non-wrap-safe counter comparisons |

The interleaving engine has six strategies: `random`, `round_robin`, `lowest_first`,
`highest_first`, `starve_one` (one victim worker only runs when nothing else can), and
`bursty` (runs one worker for many steps). With seeds, they give a broad and repeatable search
over orderings.

**Fault injection.** `tests/unit/test_simulator.py::TestFaultInjection` deliberately breaks
programs in 11 ways (missing wait, wrong count, reordered queue, absent worker, dropped
partial, missing zero duty, missing base, overlapping blocks, wrong kind, split q/k-norm head,
WAR hazard) and requires every one to be caught. This tests the checkers themselves.

## How to run

```bash
python -m unittest discover -s tests/unit -t .         # all unit tests (~15 s)
MK_SLOW_TESTS=1 python -m unittest discover -s tests/unit -t .   # + every real model (~45 s)

python tools/simulate.py --model Qwen2.5-1.5B --fmt int4          # report for one model
python tools/simulate.py --tiny --explore 200                     # heavy interleaving search
python tools/simulate.py --model Llama-3.2-1B --trace t.json      # open in ui.perfetto.dev
```

## What the simulator found (and what changed because of it)

1. **The first scheduler policy wasted ~35% of the bandwidth.** The original policy assigned
   instructions in rank order to the earliest-free worker. With stage interleaving, workers
   received down-projection blocks whose inputs weren't ready yet, and then had to wait while
   other gate/up blocks sat unassigned. Simulated efficiency was 60–65% for most models. The
   **non-delay policy** (`nondelay_schedule`) prefers work that is ready when the worker is
   free, and renumbers instructions in assignment order, which keeps a valid global
   topological order. It reaches 84–91% on the Qwen2.5/Llama models. It is now the default,
   with stage interleaving off, since interleaving gives no gain under non-delay.
2. **Deterministic mode was over-constrained.** It required the whole intermediate vector to
   fit in the LDS activation region. The kernel can stream an instruction's K range through
   that region in pieces, so the restriction was removed (DESIGN §12).
3. **Qwen3 is the weakest case,** as predicted by deviation D3 (whole-head q/k blocks for
   q/k-norm): 68–76% efficiency, with 30–47% of worker time waiting. The roadmap fix (move
   q/k-norm + RoPE into `ATTN_PARTIAL`) is now backed by a simulation result.

## Simulated results (RX 7900 XTX specs, 96 workers, context 1024, default schedule)

*Simulated with the guessed cost model, not measured.* "Bandwidth-ideal" = bytes streamed
/ (85% of peak bandwidth). "Efficiency" = ideal / makespan.

| Model | fmt | instructions | makespan µs | bandwidth-ideal µs | efficiency | busy | waiting | tail |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | fp16 | 15,097 | 1,478 | 1,227 | 83% | 73% | 23% | 4% |
| Qwen2.5-0.5B | int4 | 15,097 | 507 | 356 | 70% | 64% | 32% | 4% |
| Qwen2.5-1.5B | fp16 | 22,581 | 4,252 | 3,820 | 90% | 83% | 15% | 3% |
| Qwen2.5-1.5B | int4 | 22,581 | 1,314 | 1,101 | 84% | 79% | 19% | 2% |
| Qwen2.5-3B | fp16 | 26,689 | 8,765 | 7,611 | 87% | 81% | 17% | 2% |
| Qwen2.5-3B | int4 | 26,689 | 2,566 | 2,175 | 85% | 78% | 21% | 2% |
| Qwen3-0.6B | fp16 | 20,425 | 2,299 | 1,606 | 70% | 56% | 41% | 3% |
| Qwen3-0.6B | int4 | 20,425 | 815 | 556 | 68% | 50% | 47% | 3% |
| Qwen3-1.7B | fp16 | 20,425 | 5,854 | 4,362 | 75% | 68% | 29% | 2% |
| Qwen3-1.7B | int4 | 20,425 | 1,743 | 1,331 | 76% | 63% | 35% | 2% |
| Llama-3.2-1B | fp16 | 13,392 | 3,469 | 3,070 | 89% | 83% | 15% | 2% |
| Llama-3.2-1B | int4 | 13,392 | 1,045 | 893 | 85% | 79% | 19% | 2% |
| Llama-3.2-3B | fp16 | 23,220 | 8,854 | 8,019 | 91% | 86% | 13% | 1% |
| Llama-3.2-3B | int4 | 23,220 | 2,592 | 2,360 | 91% | 79% | 20% | 1% |

Read these as "the schedule structure costs roughly 10–30% on top of pure streaming,
*if* the cost model is right". Phase 8's timeline tool records the same fetch/ready/done
timestamps on the GPU and writes the same trace format, so the two can be compared directly.

## Model limitations (what the simulator does not capture)

- **Bandwidth is a fixed per-worker share.** In reality a CU can pull more than `1/N` of the
  bandwidth while others idle. Barrier tails are therefore slightly pessimistic.
- **Instruction fetch, counter polling and L2 contention** are folded into fixed costs.
- **Memory-model details below release/acquire** (cache invalidation bits, `glc`/`dlc`,
  write combining) are *assumed* correct. The simulator checks the protocol, not the
  hardware's implementation of it (risk R2).
- **No real arithmetic.** Numerical correctness is checked against the PyTorch reference in
  Phases 5 and 8, on the GPU.
