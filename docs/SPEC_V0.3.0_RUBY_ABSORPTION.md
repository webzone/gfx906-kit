# `gfx906-kit` v0.3.0 Technical Specification — Wave64 `v4` Layout & Direct `sdot4` Prefill

Target version: **`v0.3.0`** (extends `v0.2.0`, commit `defcbc70243d`).
Scope: Engine-agnostic Layer-1 MI50/MI60 (`gfx906`) primitives, lossless `v4` weight layout, `v4` decode/verify MMVQ, and direct-from-`v4`-`Q8_0` `sdot4` prefill GEMM.

## 1. Benchmark Context & Engineering Motivation [Canonical]

Audit of `G0ldd1/ruby-gfx906` v2.0 (MIT, `2026-12-10`) against `gfx906-kit` v0.2.0 and `strata-gfx906` v0.1.75.2 on 1x MI50 32 GiB (`Qwen4-35B-A3B-UD-Q4_K_XL`) established four Layer-1 performance gaps:

| Workload (1x MI50 32 GiB) | `ruby-gfx906` v2.0 (ROCm 7.14, 190 W) | `strata-gfx906` v0.1.75.2 + `kit` v0.2.0 (ROCm 7.10, 225 W) | Layer-1 Root Cause |
|---|---:|---:|---|
| Plain decode (no spec) | **127.2 tok/s** (`7.86 ms/tok`) | ~45–55 tok/s [Inference from `T=2.8` / `20.2 ms` rounds] | Row-major `TPR=4..8` fragmented loads vs 64-row `v4` 1 KiB `dwordx4` nontemporal loads + `SMEM` scalar activations |
| Speculative decode | **166.8 chat / 191.4 code / 232.2 edit** (MTP d=3) | **111.2 prose / 138.5 code** (DFlash2 `spec=8`) | Decode matvec BW + FP32 HC mixer vs `sdot4` `v4` HC + 3-launch MoE |
| Short/medium cold prefill (`pp512`..`pp4096`) | **1,720.5** (`pp512`), **1,579.3** (`pp4096`) | **1,300.5** (`1.9K`), **1,528.3** (`7.9K`, 1 chunk) | Dense `Q8_0` FP16 dequant + rocBLAS `f16c` (26.8 TFLOPS) vs direct `v4 Q8_0` `sdot4` GEMM (53.6 TOPS, zero temp buffer) |
| Long cold prefill (`8K`..`22.5K`) | Drops to **1,205** (`32K`), **943–980** (`64K`–`262K`) | **1,491.7–1,528.3** flat (`7.9K`–`22.5K`) | Strata's `128x128` tile-8 MoE + `fdot2` QSA scorer wins long prefill; preserve it |

Design rule: keep Layer-1 strictly engine-agnostic. Accept raw pointers, GGUF type enums, and dimensions only. Never import `strata`, `ggml`, or model-specific structs.

## 2. Attribution & Licensing

The `v4` 64-row wave64 `dwordx4` layout, `SMEM` (`address_space(4)`) scalar activation path, and `Q8V` direct-from-`v4`-`Q8_0` `sdot4` GEMM algorithm are adapted from MIT-licensed `G0ldd1/ruby-gfx906` (`Copyright (c) 2026 G0ldd1`) and `llama.cpp`/`ggml` (`Copyright (c) 2023-2026 The ggml authors`). Every adapted header preserves explicit MIT attribution alongside `gfx906-kit`'s Apache-2.0 license.

## 3. Module-by-Module Specification

### 3.1 `core/mem_loads.h` — Explicit Address Spaces & Nontemporal Vector Loads

Add explicit AMDGCN address-space aliases to decouple global HBM `vmcnt` from LDS `lgkmcnt` and route wave-uniform activations through scalar memory (`SMEM` -> SGPRs):

```cpp
namespace gfx906 {
template <typename T>
using GlobalPtr = const T __attribute__((address_space(1))) *;

template <typename T>
using GlobalMutPtr = T __attribute__((address_space(1))) *;

template <typename T>
using ConstScalarPtr = const T __attribute__((address_space(4))) *;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ u32x4 nontemporal_load_u32x4(const void* ptr);
static __device__ __forceinline__ uint32_t nontemporal_load_u32(const void* ptr);
static __device__ __forceinline__ const void* uniform_ptr(const void* p);
static __device__ __forceinline__ void buffer_wbinvl1();
static __device__ __forceinline__ void s_sleep_1();
}
```

Requirements:
- `nontemporal_load_u32x4` casts `ptr` to `GlobalPtr<u32x4>` and calls `__builtin_nontemporal_load` on `__HIPCC__`.
- `nontemporal_load_u32` casts `ptr` to `GlobalPtr<uint32_t>` and calls `__builtin_nontemporal_load` on `__HIPCC__`.
- `uniform_ptr(p)` applies `__builtin_amdgcn_readfirstlane` to both 32-bit halves so LLVM emits `SADDR` scalar-base global loads.
- `buffer_wbinvl1()` emits `__builtin_amdgcn_buffer_wbinvl1()` for cross-CU L1 invalidation after persistent grid barriers.
- `s_sleep_1()` emits `__builtin_amdgcn_s_sleep(1)` for low-contention barrier polling.

### 3.2 `core/wave32_on_64.h` — Fast Wave32/Wave64 DPP Reductions & `q8_1_store8`

Extend `core/wave32_on_64.h` without modifying existing `xor_i32`, `subwarp_sum`, or `wave32_max` signatures:
- `wave32_max_dpp(float v)` and `wave32_sum_i32_dpp(int v)`: 5-instruction zero-bpermute reduction (`quad_perm 0xB1`, `0x4E`, `row_ror 0x124`, `0x128`, `ds_swizzle 0x401F`) guarded by `#if defined(__gfx906__) && !defined(GFX906_KIT_NO_DPP)`.
- `wave64_max_dpp(float v)` and `wave64_sum_f32_dpp(float v)`: row-16 DPP (`0xB1`, `0x4E`, `0x141`, `0x140`) + 4-lane `readlane(0, 16, 32, 48)` reduction (zero LDS, zero `ds_bpermute` chain).
- `block_sum_wave64<BS>(float v, float* sh)` and `block_max_wave64<BS>(float v, float* sh)` for multiples of 64 threads (`BS = 256, 512`).

### 3.3 `quant/v4_layout.h` — Lossless Wave64 `v4` Weight Layout Descriptor

Define host+device `constexpr`/`inline` geometry with zero external dependencies:

- **Superblock grouping:** For a GGUF type with `blck` elements and `bs` bytes per block, choose smallest `g in {1, 2, 4}` such that `(g * bs) % 4 == 0`.
  - `Q8_0 (8)`: `blck=32, bs=34, g=2, W=17` dwords (`Q=4` quads + `R=1` tail word).
  - `Q4_0 (2)`, `IQ4_NL (20)`: `blck=32, bs=18, g=2, W=9` dwords (`Q=2` quads + `R=1` tail word).
  - `Q2_0 (42)`: `blck=64, bs=18, g=2, W=9` dwords (`Q=2` quads + `R=1` tail word).
  - `Q4_K (12)`: `blck=256, bs=144, g=1, W=36` dwords (`Q=9` quads + `R=0`).
  - `Q5_K (13)`: `blck=256, bs=176, g=1, W=44` dwords (`Q=11` quads + `R=0`).
  - `Q6_K (14)`: `blck=256, bs=210, g=2, W=105` dwords (`Q=26` quads + `R=1`).
  - `IQ4_XS (23)`: `blck=256, bs=136, g=1, W=34` dwords (`Q=8` quads + `R=2`).
  - `IQ3_XXS (18)`: `blck=256, bs=98, g=2, W=49` (`Q=12, R=1`).
  - `IQ3_S (21)`: `blck=256, bs=110, g=2, W=55` (`Q=13, R=3`).
  - `IQ2_XXS (16)`: `blck=256, bs=66, g=2, W=33` (`Q=8, R=1`).
  - `IQ2_XS (17)`: `blck=256, bs=74, g=2, W=37` (`Q=9, R=1`).
  - `IQ2_S (22)`: `blck=256, bs=82, g=2, W=41` (`Q=10, R=1`).
- **Row grouping:** Rows are grouped into 64-row blocks (`n_rg = (N + 63) / 64`, `lane = row % 64`). Padded tail rows (`row >= N`) are zero-filled.
- **Word offset inside matrix:**
  - `nsb_full = (K / blck) / g`, `rem = (K / blck) % g`, `W_tail = (rem * bs + 3) / 4`.
  - `rg_bytes = (nsb_full * W + W_tail) * 256`, `mat_bytes = n_rg * rg_bytes`.
  - For full superblock `sb < nsb_full` and word `w < W`, `Q = W / 4`:
    - If `w < 4 * Q`: `base + (w / 4) * 1024 + lane * 16 + (w % 4) * 4` (contiguous 1,024 B wave64 `dwordx4` load).
    - Else: `base + Q * 1024 + (w - 4 * Q) * 256 + lane * 4` (contiguous 256 B wave64 `dword` load).
  - For partial superblock `sb == nsb_full`: `base + w * 256 + lane * 4`.
- **In-place zero-overhead predicate:** `L.is_inplace_compatible()` returns `true` iff `(N % 64) == 0 && L.rem == 0`, guaranteeing `L.mat_bytes == N * row_bytes(type, K)` (`+0 B` VRAM).

### 3.4 `quant/v4_repack.cuh` — Host & On-GPU Lossless `v4` Repack and Unpack

Provide both CPU and GPU converters so callers never store a duplicate `v4` file on disk:
- Host API:
  - `void v4_pack_host(const V4Layout& L, const uint8_t* src_gguf, uint8_t* dst_v4)`
  - `void v4_unpack_host(const V4Layout& L, const uint8_t* src_v4, uint8_t* dst_gguf)`
- GPU API (runs at HBM2 bandwidth ~400–600 GB/s; repacks 20 GiB in `< 50 ms`):
  - `bool launch_v4_pack_gpu(const V4Layout& L, const void* d_src_gguf, void* d_dst_v4, hipStream_t stream)`
  - `bool launch_v4_unpack_gpu(const V4Layout& L, const void* d_src_v4, void* d_dst_gguf, hipStream_t stream)`
  - `bool launch_v4_dequant_q8_0_to_f16(const V4Layout& L, const void* d_src_v4, __half* d_dst_f16, hipStream_t stream)` (fallback bridge when a caller needs FP16 from in-place `v4 Q8_0`).
- Verification contract: `v4_unpack(v4_pack(raw)) == raw` **bit-for-bit** for both host and GPU paths across all supported types, aligned and unaligned `(N, K)`, and `n_mat >= 1`.

### 3.5 `quant/v4_mmvq.cuh` — Wave64 `v4` Decode & Verify Matvec (`T = 1..8`)

Compute `Y[t, row] = dot(W_v4[row], X_q8_1[t])` with 1 wave64 lane per output row:
- **Supported formats in `v0.3.0`:** `Q8_0 (8)`, `Q4_0 (2)`, `IQ4_NL (20)`, `Q4_K (12)`, `Q5_K (13)`, `Q6_K (14)`, `IQ4_XS (23)`.
- **Kernel architecture:**
  - `blockDim.x = 64 * S` (`S in {1, 2, 4, 8}` waves per CTA, splitting `K` across waves; wave 0 reduces `S` partials in LDS `red[T][S][64]`).
  - `gridDim.x = (N + 63) / 64`, `gridDim.y = ks` (optional split-K across CTAs for small `N`, reduced by lightweight `k_v4_splitk_reduce`).
  - Weight loads use `v4_load_sb<W>(sb, lane, wv)` via `nontemporal_load_u32x4` + `nontemporal_load_u32` (1,024 B wave64 transactions, zero L2 pollution).
  - Activation loads cast `x_q8_1` through `ConstScalarPtr<int>` (`address_space(4)`) so uniform reads travel via `SMEM` -> SGPRs (zero LDS staging required for decode!).
  - Quantized decoders use compile-time superblock byte offsets (`rd32`/`rd16`/`rd8` via `alignbyte`), `sdot4_zero`/`sdot4`, and `iq4nl_lut4` (`table16_perm`).
  - For `Q4_K` and `Q5_K`, precompute 32-element activation integer sums `sum_q` using `ds.y / ds.x` or `sdot4(0x01010101, ...)` (strictly matching `Q81Block` `ds = {d, d * sum_q}` contract: `y_d * (-dmin * m) * sum_q = (-dmin * m) * ds.y`!).
    - **Critical precision note:** `Q81Block::ds` stores `(half d, half s)` where `s = d * sum(q)` (or `sum(x)` in Strata's `native_quantize_q8_1`). Using `float(ds.y)` directly avoids computing `sdot4(0x01010101)` in the inner loop and matches `llama.cpp`/`strata` `native_mmvq` `Q4_K`/`Q5_K` exact algebra!
  - Occupancy and spill guard:
    - Single-column (`NCOLS == 1`): `__attribute__((amdgpu_waves_per_eu(4)))` (targets `<= 64 VGPRs`).
    - Multi-column (`NCOLS in {2..8}`): `__attribute__((amdgpu_waves_per_eu(2)))`.
    - Runtime spill guard: query `hipFuncGetAttributes(&attr, kernel)` once per instantiation; if `attr.localSizeBytes > spill_limit` (default `256 B`), automatically split `ncols` into smaller column batches (e.g., `4 + 4` or `1`-col loop) so register spills never silently degrade throughput.
- **Public host API:**
  ```cpp
  namespace gfx906::v4 {
  bool mmvq_supported(int ggml_type) noexcept;
  bool launch_mmvq(int ggml_type, const void* w_v4, const V4Layout& layout,
                   const gguf::Q81Block* x_q8_1, float* y,
                   int ncols, hipStream_t stream,
                   float* splitk_buf = nullptr, std::size_t splitk_bytes = 0);
  // Batched expert pointer-array variant (for Strata grouped or router-id MoE):
  bool launch_mmvq_ids(int ggml_type, const void* w0_v4, const V4Layout& layout,
                       const int32_t* ids, const gguf::Q81Block* x_q8_1,
                       int64_t x_stride_blocks, float* y, int64_t y_stride,
                       int n_items, hipStream_t stream);
  }
  ```

### 3.6 `quant/gguf_gemm_q8v.cuh` — Direct-from-`v4`-`Q8_0` `sdot4` Prefill GEMM (`Q8V`)

Replace FP16 dequantization + rocBLAS `f16c` (26.8 TFLOPS + dequant buffer BW) with direct INT8 `sdot4` (53.6 TOPS, zero weight dequant buffer) for all `v4 Q8_0` dense prefill projections (`K % 128 == 0`, `N % 64 == 0`, `T >= 16`):

- **Activation quantization helper (`k_quant_f16_to_q8_split` / `k_quant_f32_to_q8_split`):**
  - Quantizes FP16 or FP32 activation matrix `X[T, K]` into split `xq[T, K]` (`int8_t`, 16-byte aligned) + `xd[T, K/32]` (`float`, FP32 scale `amax / 127.0f` for full precision).
  - Supports arbitrary source row stride `ldx >= K`.
- **GEMM tile geometry (`k_gemm_q8v`):**
  - Tile: `BN = 128`, `BT = 64`, `KS = 128` (`KB = 4` blocks of 32), `blockDim.x = 256` (4 wave64s = 1 wave per SIMD).
  - Launch attributes: `__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))`.
  - LDS footprint:
    - `lw[128][9]` `int4` (`18,432 B`, +1 pad eliminates 32-bank conflicts)
    - `lx[64][9]` `int4` (`9,216 B`)
    - `lws[4][128]` `float` (`2,048 B`)
    - `lxd[4][64]` `float` (`1,024 B`)
    - Total LDS: **`30,720 B <= 32 KiB`** -> guarantees **2 resident CTAs per CU** on MI50 (`64 KiB` LDS)!
  - Direct `v4 Q8_0` global load stage:
    - Thread `tid` owns row `r = tid % 128` and superblock `s = tid / 128` (`0` or `1`, covering `KS = 128` = 2 superblocks of 64 elements).
    - Reads 4× `int4` (`16 B`) + 1× `uint32_t` directly from `v4 Q8_0` row group `(n0+r)/64`, lane `(n0+r)%64`.
    - Issues all `v4` weight loads AND activation `rx` loads AND `rd` scale loads BEFORE writing to LDS (maximizes `vmcnt` hiding).
    - Extracts block 0 (`alignbyte` shift-2) and block 1 (`w[9..16]`) + FP16 scales (`w[0] & 0xFFFF`, `w[8] >> 16`) into `lw` and `lws`.
  - Compute core:
    - Each thread holds an `8 x 4` FP32 accumulator tile (`rg = tid % 16`, `tg = tid / 16`).
    - Loops `b = 0..3` (32-element blocks): 8× `sdot4` per `(i, j)` pair -> `fmaf(sa * d[j], float(s0), acc[i][j])` (32× `sdot4` per `i` × 8 = 256 `sdot4` per `b` = 1,024 `sdot4` per `KS=128` stage).
  - Grid swizzle & auto Split-K:
    - 1D token-tile-first grid swizzle (`swz = 1`): adjacent CTAs share the same `N`-tile across token tiles so L2 caches `v4` weights across `BT=64` slices.
    - Auto Split-K (`ks in {1, 2, 4, 8}`): activates when `(ceil(N/128) * ceil(T/64)) < 120` (e.g., narrow `N=256..512`, small `T=64..256`), using caller-owned float scratch + `k_gemm_q8v_reduce` (supports `beta == 0.0f` and `beta == 1.0f` plus arbitrary `ldy`).
- **Public host API:**
  ```cpp
  namespace gfx906::gemm {
  struct Q8VWorkspace {
      int8_t* xq = nullptr;          // >= T * K bytes
      float* xd = nullptr;           // >= T * (K / 32) floats
      float* splitk_part = nullptr;  // optional >= ks * T * N floats
      std::size_t splitk_floats = 0;
  };
  void quantize_f16_to_q8_split(const __half* X, int64_t T, int64_t K, int64_t ldx,
                                int8_t* xq, float* xd, hipStream_t stream);
  void quantize_f32_to_q8_split(const float* X, int64_t T, int64_t K, int64_t ldx,
                                int8_t* xq, float* xd, hipStream_t stream);
  bool launch_gemm_q8v(const void* W_v4, const v4::V4Layout& layout,
                       const int8_t* xq, const float* xd,
                       float* Y, int64_t T, int64_t ldy, float beta,
                       float* splitk_part, std::size_t splitk_floats,
                       hipStream_t stream);
  }
  ```

### 3.7 `quant/gguf_q8_fast.cuh` — Fast Wave64 `q8_1_store8` & `q8v4_dot` Primitives

Export reusable device helpers for fused Layer-2 kernels (Hyper-Connections, MoE gate/up/down, GDN):
- `q8_1_store8(const float (&y)[8], Q81Block* dst, int group_idx)`: 4 lanes per 32-element block using `xor_f32<1>`/`<2>` and `xor_i32<1>`/`<2>` (4 total shuffles vs 10 per element).
- `q8_1_store_dpp(float v, Q81Block* dst, int elem_idx)`: 32-lane DPP max + sum quantizer.
- `q8v4_load(const uint8_t* sb, int lane, uint32_t (&w)[17])` and `q8v4_dot(const uint32_t (&w)[17], const int* yb, float& acc)`.

## 4. Verification & Acceptance Gates (MI50 `gfx906`, ROCm 7.10)

Every `v0.3.0` deliverable MUST pass all four gates before tagging and syncing to spokes:

1. **Zero compiler warnings:** `-Wall -Wextra` clean on ROCm 7.10 (`hipcc --offload-arch=gfx906`).
2. **Bit-exact repack & FP64 oracle parity (`ctest`):**
   - `gfx906_test_v4_repack`: CPU & GPU `v4_pack` / `v4_unpack` bit-exact round-trip across all 12 types, odd `N` (`63, 64, 65, 256, 260, 512, 2048`), partial superblocks (`rem > 0`), and `n_mat = 4`; GPU `v4_pack` == CPU `v4_pack` bit-for-bit.
   - `gfx906_test_v4_mmvq`: FP64 CPU dequant oracle across `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` for `ncols in {1, 2, 3, 4, 6, 8}` and `N in {64, 128, 256, 512, 2048}`, `K in {256, 512, 2048}`:
     - `max_rel_L2 <= 3e-3` against FP64 oracle (matching `test_gguf_dot.hip` quantized activation bound).
     - `v4_mmvq` matches existing `gguf::launch_mmvq` (`v0.1.0`) within `1e-5` (FP32 reassociation only) and `ncols > 1` matches `ncols == 1` bit-for-bit per column!
   - `gfx906_test_gemm_q8v`: FP64 CPU dequant oracle across Qwen4 dense shapes `(N, K) in {(256, 8192), (2048, 2048), (6144, 2048), (4096, 2048), (8192, 256), (2048, 512)}` and `T in {16, 33, 64, 128, 512, 1024}`, both `beta = 0.0f` and `beta = 1.0f`, padded `ldx` / `ldy`, and forced Split-K (`ks = 4`): `rel_L2 <= 2e-3`, `0` NaN/Inf.
3. **Zero register spills (`llvm-readelf --notes`):**
   - `vgpr_spill_count == 0` and `sgpr_spill_count == 0` for `k_gemm_q8v`, `k_v4_mmvq<Q8_0, 1..4>`, `k_v4_mmvq<Q4_K, 1..4>`, `k_v4_mmvq<Q5_K, 1..4>`, `k_v4_mmvq<Q6_K, 1..4>`, `k_v4_mmvq<IQ4_XS, 1..4>`.
4. **Measured MI50 microbenchmark win (`bench/bench_v4_gfx906.hip`):**
   - `v4_mmvq` (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) achieves `>= 600 GB/s` effective HBM bandwidth at `T=1` (beating v0.2.0 `gguf::launch_mmvq`).
   - `gemm_q8v` achieves `>= 22 TOPS` on Qwen4 dense shapes at `T=512..4096` (beating dequant+rocBLAS `f16c` wall time).
