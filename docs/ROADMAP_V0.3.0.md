# `gfx906-kit` v0.3.0 Architecture & Delivery Plan

Target milestone: **`v0.3.0`** — expand `gfx906-kit` from decode-focused MMVQ + FP16 GEMM epilogues into a complete Layer-1 **Wave64 `v4` Decode + Direct `sdot4` Prefill + Multi-GPU** MI50/MI60 (`gfx906`) hardware toolkit reusable across `strata-gfx906`, `llama-gfx906`, `vllm-gfx906`, and `maya-gfx906`.

See [SPEC_V0.3.0_RUBY_ABSORPTION.md](SPEC_V0.3.0_RUBY_ABSORPTION.md) for the complete `v0.3.0` implementation specification covering `v4` 64-row wave64 weight repacking, `SMEM` scalar-activation `v4_mmvq`, and direct-from-`v4`-`Q8_0` `sdot4` prefill GEMM (`Q8V`), absorbed from MIT-licensed `G0ldd1/ruby-gfx906` v2.0.

---

## 1. Current Baseline (`v0.2.0`) vs Gaps

| Domain | Covered in `v0.2.0` | Remaining Gap for `v0.3.0` |
|---|---|---|
| Core ISA primitives | `sdot4`, `sdot4_zero`, `fdot2`, `v_perm_b32` LUT, wave32-on-64 DPP/swizzle, `ld32_a2` | Explicit global-address-space load helpers (`address_space(1)` to decouple `vmcnt`/`lgkmcnt`), `readfirstlane` uniform pointer helper |
| Dense FP16/BF16 GEMM | `bf16_to_f16_sat`, vectorized + arbitrary-`N` `widen_rows_f16`, Split-K reduce, `rocblas::SolutionTable` + `F16OutDispatcher` + offline `rocblas_f16c_tuner` | Multi-model tuner presets (`llama3`, `qwen3`, `qwen4`, `deepseek`, `gptq`/`awq` shapes), automated `f32` vs `f16` precision/speed advisor |
| Quantized Decode (`T = 1..8`) | `quant/gguf_dot.cuh` (`Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` MMVQ) | `Q4_0`/`Q8_0` 2-byte-aligned `fdot2` path for small-matrix drafters (DFlash2/MTP), `IQ2_XXS`/`IQ2_XS`/`IQ3_S` decode dots |
| Quantized Prefill (`T = 16..8192`) | **None in kit** (still lives inside `strata-gfx906`'s `i8_expert.cuh`) | **P0: Engine-agnostic `quant/gguf_gemm_i8.cuh`** (`128x128` tile-8 & `64x64` tile-4 `sdot4` batched GEMM for `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `IQ4_NL`) |
| Attention / Softmax | None | **P1: `attn/flash_fdot2.cuh`** (wave64-safe FlashAttention-style online softmax + `fdot2` score/value primitives for GQA/QSA without MFMA) |
| Host / Multi-MI50 Runtime | Documented convention only (`taskset`) | **P2: `runtime/cpu_topology.hpp`** (zero-dependency Linux `/sys` physical-core + HT sibling partitioner) + `runtime/pcie_handoff.cuh` (mapped-host dual-GPU pipeline sync helper) |

---

## 2. `v0.3.0` Deliverables by Priority

### P0 — `quant/gguf_gemm_i8.cuh`: Engine-Agnostic Batched K-Quant & Q-Quant `sdot4` GEMM (Highest Impact)

**Motivation (Canonical evidence from `strata-gfx906` on MI50):**
- On MI50 (`gfx906`, 53.6 TOPS INT8 `v_dot4_i32_i8`, 64 KiB LDS, no MFMA matrix cores), K-quant `Q4_K`/`Q5_K`/`Q6_K` batched GEMM using `128x128` tile-8 (`256` threads = 4 wave64s filling all 4 SIMDs per CU, `53,776 B` LDS <= `64 KiB`, `0` VGPR/SGPR spills) saved **`-279 ms`** on 8K Qwen4 MoE prefill (`1,372 -> 1,448 tok/s`) compared to `64x64` tile-4.
- Today, `llama.cpp`, `vLLM`, and `maya` on MI50 either dequantize K-quants to FP16 + call rocBLAS (high memory traffic) or run RDNA/CDNA-tuned MMQ kernels that spill registers or underutilize Vega20's 4 SIMDs.

**Clean Layer-1 API Design (zero engine types):**
1. **`core/mem_loads.h` additions**:
   - `gfx906::GlobalPtr<T>` (`__attribute__((address_space(1)))` on `__HIPCC__`) so global loads track `vmcnt` independently of LDS `lgkmcnt` — critical for overlapping next-stage weight prefetches with LDS `sdot4` loops.
   - `gfx906::uniform_ptr(p)` via `__builtin_amdgcn_readfirstlane` to hoist uniform weight base pointers into SGPRs.
2. **`quant/gguf_gemm_i8.cuh`**:
   - **Standard dense batched GEMM**: `launch_gemm_q8_1<GGUF_TYPE>(const void* W, const Q81Block* A, float* C, int M_tokens, int N_out, int K_in, int ldc, hipStream_t stream)`.
   - **Grouped / MoE batched GEMM** (generic callback/descriptor, zero Strata-specific structs): `struct GroupedTask { const void* const* w_ptrs; const int32_t* row_offsets; const int32_t* token_indices; int n_groups; };` plus optional fused SwiGLU epilogue template policy (`EpilogueStoreF32` vs `EpilogueSwiGluQ81`).
   - **Supported formats in `v0.3.0`**: `Q4_K (12)`, `Q5_K (13)`, `Q6_K (14)`, `Q4_0 (2)`, `Q8_0 (8)`, `IQ4_NL (20)` with exact `s_as` activation-sum staging for min-bearing K-quants (`Q4_K`/`Q5_K`).
   - **Automatic tile selector**: `T >= 64` -> `128x128` Tile-8 (`53.8 KiB` LDS, 4 wave64s); `16 <= T < 64` -> `64x64` Tile-4 (`<= 48 KiB` LDS); `T < 16` -> dispatches directly to `v0.1.0` `gguf::launch_mmvq`.
3. **Verification gates (mandatory before tagging)**:
   - `tests/test_gguf_gemm_i8.hip`: FP64 CPU dequant oracle across all 6 formats, `M in {1, 7, 16, 33, 64, 127, 256, 512}`, `N in {256, 512, 2048}`, `K in {512, 2048}`; `rel_L2 <= 3e-3` (quantized activation error bound) and bitwise equality vs Tile-4 reference.
   - Compile-time + ELF note check (`llvm-readelf --notes`): **`vgpr_spill_count == 0`** and **`sgpr_spill_count == 0`** for every format on `gfx906`.
   - `bench/bench_gguf_gemm_i8.hip`: reports real TOPS & ms across `Q4_K`/`Q5_K`/`Q6_K` vs dequant+rocBLAS `f16c`.

### P1 — `quant/q4_fdot2_gemm.cuh` & `tools/rocblas_f16c_tuner.cpp` Expansion

1. **`quant/q4_fdot2_gemm.cuh`** (extract MI50 `fdot2` small-batch `Q4_0` GEMM proven in DFlash2):
   - Uses `gfx906::u4_pair_to_h2u` + `gfx906::s8_pair_to_h2u_div128` + `gfx906::fdot2` (26.8 TFLOPS FP16→FP32, zero FP16 accumulation overflow).
   - Directly accelerates speculative drafters (DFlash2 / EAGLE / Medusa) and small-`T` (`T = 1..16`) `Q4_0` projections across all engines.
   - Tested against FP64 oracle (`max rel err <= 2e-7`, matching `strata-gfx906`'s `dflash2_q4_parity`).
2. **`tools/rocblas_f16c_tuner.cpp` v0.3 enhancements**:
   - Add `--preset llama3-8b`, `--preset llama3-70b`, `--preset qwen3-32b`, `--preset deepseek-v3`, and `--shapes-from-log FILE` (parses verbose engine GEMM logs directly into a tuning list).
   - Add `--mode auto`: compares `f16c` vs `f16o` per shape and emits `f16o` automatically if `f16c` exceeds FP16 range or fails `rel_l2`, while keeping `f16c` wherever safe and faster.

### P2 — `runtime/cpu_topology.hpp` & Multi-Spoke Integration

1. **`runtime/cpu_topology.hpp`** (header-only Linux `/sys/devices/system/cpu` helper):
   - Parses `(physical_package_id, core_id)` -> disjoint physical-core + HT-sibling groups.
   - Provides `pin_current_process_for_gpu_slot(slot_idx, total_slots)` so any multi-MI50 server (`strata-gfx906`, `llama-gfx906`, `vllm-gfx906`, `maya-gfx906`) gets automatic physical-core isolation without per-repo bash hacks.
2. **Spoke adoption roadmap**:
   - **Spoke 1 (`strata-gfx906`)**: switch `i8_expert.cuh` to consume `gfx906::GlobalPtr`, `gfx906::uniform_ptr`, and `gfx906::rocblas::SolutionTable` directly; shrink Layer-2 fork diff.
   - **Spoke 2 (`llama-gfx906`)**: integrate `gfx906-kit v0.3.0` (`quant/gguf_dot.cuh` + `quant/gguf_gemm_i8.cuh` + `gemm/rocblas_solution_table.hpp` + `bf16_compat.cuh`) into `ggml-cuda` HIP backend behind opt-in `GGML_HIP_GFX906_KIT=ON`.
   - **Spoke 3 (`maya-gfx906`)**: integrate `bf16_compat.cuh` + `rocblas_solution_table.hpp` + `sdot4_zero` into MI50 prefill/decode paths.
   - **Spoke 4 (`vllm-gfx906`)**: integrate `rocblas_solution_table.hpp` (`f16c` Tensile override for AWQ/GPTQ/FP16 dense projections) + `core/wave32_on_64.h` into custom HIP ops.

---

## 3. Execution Sequence & Acceptance Gates for `v0.3.0`

| Phase | Scope | Acceptance Gate (T5810 MI50, ROCm 7.10) |
|---|---|---|
| **3.1** | `core/mem_loads.h` (`GlobalPtr`, `uniform_ptr`) + `quant/gguf_gemm_i8.cuh` (`Q4_K`/`Q5_K`/`Q6_K`/`Q4_0`/`Q8_0`/`IQ4_NL`) | `-Wall -Wextra` 0 warnings; `test_gguf_gemm_i8` PASS vs FP64 oracle; `llvm-readelf --notes` confirms **0 VGPR/SGPR spills**; beats dequant+rocBLAS on MoE sizes |
| **3.2** | `quant/q4_fdot2_gemm.cuh` + `rocblas_f16c_tuner` `--shapes-from-log` / `--mode auto` | `test_q4_fdot2_gemm` PASS (`rel err <= 2e-7`); tuner generates verified mixed `f16c`/`f16o` table |
| **3.3** | `runtime/cpu_topology.hpp` + unit tests | `test_cpu_topology` PASS on mock `/sys` & live T5810 6C/12T topology (verifies disjoint physical cores) |
| **3.4** | Tag `v0.3.0`, fan-out sync via `tools/fanout_sync.sh` | `verify_vendored_kit.py` PASS across `strata-gfx906` and first new spoke (`llama-gfx906` or `maya-gfx906`) |
