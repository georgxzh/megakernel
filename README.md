# megakernel

A megakernel LLM inference engine for AMD Radeon GPUs (RDNA3 / RDNA4, HIP / ROCm).

> **Status: UNTESTED ON GPU.** This repository is being written as a code-and-design project.
> No GPU code has been compiled or run yet. See [STATUS.md](STATUS.md).

The whole per-token forward pass runs inside one persistent GPU kernel launch, so there are no
idle gaps ("bubbles") between kernels. Targets: Qwen2.5 / Qwen3 0.5B–3B and Llama-3.2-1B/3B,
batch size 1, quantized weights.

## Credits

Inspired by HazyResearch's [Megakernels](https://github.com/HazyResearch/Megakernels) and the blog
post ["Look Ma, No Bubbles!"](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles).
Their code targets CUDA / NVIDIA; this project reimplements the ideas from scratch in HIP for AMD.
