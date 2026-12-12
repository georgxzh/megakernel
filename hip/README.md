# hip/: the megakernel (UNTESTED ON GPU)

> **Status: written, never compiled, never run.** This directory is real HIP code meant to
> compile with `hipcc` for `gfx1100` (RDNA3) and `gfx1201` (RDNA4), but in this phase of the
> project no GPU code is built or executed. Expect compile errors and bugs on first contact
> with a real toolchain. The *logic* of the trickier parts is mirrored in pure Python
> (`megakernel/kernel_ref.py`) and tested (`tests/unit/test_kernel_logic.py`); the
> synchronization protocol is verified in the simulator (`docs/SIMULATOR.md`).

## Files

| File | What it holds |
|---|---|
| `include/mk_isa.h` | **Generated** from `megakernel/isa.py` by `tools/gen_isa_header.py` (opcodes, flags, word indices, scheduler limits). A unit test fails if it is stale. |
| `include/mk_config.h` | Compile-time constants (wave size, LDS plan, tiling) and `static_assert`s tying them to the scheduler's limits |
| `include/mk_params.h` | `MkParams` (kernel argument), `MkLayer`, `MkModel`, `MkState`, `MkBuildInfo`, `MkDeviceInfo` |
| `include/mk_sync.h` | Counter protocol: coherent loads, release signal, acquire fence, error records |
| `include/mk_util.h` | LDS layout (`MkLds`), wave/block reductions for any wave size, fp16 dot products, buffer indexing |
| `include/mk_stream.h` | Tile streams of every op, the LDS page ring, and the wait loop that keeps streaming while it spins |
| `include/mk_matvec.h` | Matrix-vector engine: fp16 path, quantized path (`mk_matvec_quant_piece`), activation fills |
| `include/mk_quant.h` | int8 / int4 formats (GGUF Q8_0 / Q4_0 compatible): geometry, magic-number dequantization, chunk dot products, segmented reduction |
| `include/mk_select.h` | Radix select, ordered compaction, deterministic top-K, Philox4x32-10 |
| `include/mk_ops_attn.h` | `QKV_ROPE`, `ATTN_PARTIAL`, `ATTN_REDUCE` |
| `include/mk_ops_mlp.h` | `O_PROJ_RESID`, `GATE_UP_SILU`, `DOWN_RESID` (store-or-add rule) |
| `include/mk_ops_head.h` | `LM_HEAD`, `SAMPLE` |
| `src/megakernel.hip` | The persistent interpreter kernel `mk_megakernel`, the `mk_query` kernel |
| `src/mk_host_api.inc` | C API for ctypes (`mk_launch`, `mk_device_info`, memory helpers); included by `megakernel.hip`, so the library is one translation unit |
| `CMakeLists.txt`, `Makefile` | Two equivalent builds (never run) |

## Building (later, on a machine with ROCm; see docs/SETUP_LATER.md)

```sh
python tools/gen_isa_header.py --check     # header in sync with megakernel/isa.py
make -C hip                                # -> build/libmegakernel.so (gfx1100 + gfx1201)
# or
cmake -S hip -B build -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1201" && cmake --build build
```

Flags that matter: `-mcumode` (one workgroup per CU, DESIGN §4 O5), `-munsafe-fp-atomics`
(hardware fp32 atomic add for split-K), `-mno-wavefrontsize64` / `-mwavefrontsize64`
together with `MK_WAVE_SIZE`. `make -C hip DEBUG=1` adds a device-side check that every op
consumed exactly the tiles its stream announced.

## First things to check on real hardware

1. **It compiles**, for both targets, without warnings about `__AMDGCN_WAVEFRONT_SIZE`.
2. **ISA inspection** (`make -C hip isa`, then read the `.s` files):
   - coherent loads (`mk_ld_*`) carry `glc dlc` (gfx11) / `scope:SCOPE_DEV` (gfx12);
   - the acquire fence emits `buffer_gl0_inv` / `buffer_gl1_inv` (gfx11) or the gfx12 equivalent;
   - `mk_atomic_add_f32` is a single `global_atomic_add_f32`, not a CAS loop;
   - `v_dot2_f32_f16` appears in the matvec loop;
   - no `scratch_` instructions (register spills) in the interpreter loop; `mk_device_info`
     reports `local_size_bytes == 0`;
   - the `s_waitcnt vmcnt(N)` before each page `ds_write` leaves the other stage in flight
     (N > 0), not `vmcnt(0)`;
   - the quantized path: `mk_q_sub` is one `v_pk_add_f16`/`v_pk_sub_f16` per pair, the
     `0x6400` OR-trick is not turned into int→float conversions, and the 2-byte scale loads in
     `mk_tile_load` are `global_load_u16` (not split or serialized).
3. **Build info:** `mk_build_info_host` and `mk_build_info_device` agree, the device wave
   probe matches `MK_WAVE_SIZE`, `static_shared_bytes <= shared_mem_per_block`, and
   `max_active_blocks_per_cu >= 1`.
4. Then the test ladder of docs/SETUP_LATER.md (single op vs PyTorch, one layer, full token).

## Deviations from DESIGN.md made while writing the code

- **No weight pre-tiling** (DESIGN §7 said "tiled at load time"). A tile is `MK_RPT` rows ×
  `MK_KT` columns of the plain row-major matrix. Each row segment is 512 B contiguous (one
  16-byte load per lane of a wave), so loads are as coalesced as with pre-tiled storage and the
  loader does not depend on the build's wave size. Gate and up stay separate matrices.
- **SAMPLE takes `block_rows`** (new instruction word) to find the logits rows of a saturated
  block, and requires the candidates to be able to hold the global top-K_cap; the scheduler
  picks K_b accordingly (`lm_candidates_needed`).
- **At most 512 output rows per instruction** (`MAX_INSTR_ROWS`, the LDS result buffer).
- **Ties at the K_cap-th logit** may be resolved differently from a global (value, index) sort
  when they straddle a block's K_b-th candidate (only exactly equal logits are affected).
- **Phase 5:** the residual parity is no longer `epoch & 1`. It is `MkParams.parity`, set by
  the host and flipped on every launch, because the prefill and decode programs keep separate
  epochs (DESIGN §14). The launch check rejects `parity > 1`.
- **Phase 6:** quantized weights (DESIGN §7a, §12a). `MkTile` is now byte-based
  (`stride`, `row_chunks`) and carries scale information; ring stages remember how many data
  chunks and scales they hold (`stage_data`, `stage_nsc`), so a quantized commit never
  overwrites its own scales. `MkBuildInfo` reports `qgroup`, `qkt`, `q8_rpt` and `q4_rpt`
  (they were reserved words; the struct size is unchanged).
