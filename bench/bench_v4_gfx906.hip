// bench/bench_v4_gfx906.hip - MI50 (gfx906) microbenchmark: v4_mmvq vs v0.2 gguf_dot AND gemm_q8v TOPS.
#include "gfx906_kit/gfx906_gguf_dot.cuh"
#include "gfx906_kit/gfx906_v4.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CK(expr)                                                                                 \
    do {                                                                                             \
        hipError_t _e = (expr);                                                                      \
        if (_e != hipSuccess) {                                                                      \
            std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,           \
                         hipGetErrorString(_e));                                                     \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

namespace G = gfx906::gguf;
namespace V = gfx906::v4;

template <int TYPE>
static void bench_mmvq_type(const char* name, int N, int K, int ncols) {
    const V::V4Layout L = V::make_layout(TYPE, K, N, 1);
    const std::size_t raw_bytes = static_cast<std::size_t>(N) * L.row_bytes;
    const std::size_t x_bytes = static_cast<std::size_t>(ncols) * static_cast<std::size_t>(K / 32) * sizeof(G::Q81Block);
    const std::size_t y_bytes = static_cast<std::size_t>(ncols) * static_cast<std::size_t>(N) * sizeof(float);

    uint8_t *d_raw = nullptr, *d_v4 = nullptr;
    G::Q81Block* d_x = nullptr;
    float* d_y = nullptr;
    HIP_CK(hipMalloc(&d_raw, raw_bytes));
    HIP_CK(hipMalloc(&d_v4, L.bytes));
    HIP_CK(hipMalloc(&d_x, x_bytes));
    HIP_CK(hipMalloc(&d_y, y_bytes));
    HIP_CK(hipMemset(d_raw, 0x11, raw_bytes));
    HIP_CK(hipMemset(d_v4, 0x11, L.bytes));
    HIP_CK(hipMemset(d_x, 0x01, x_bytes));

    hipEvent_t e0, e1;
    HIP_CK(hipEventCreate(&e0));
    HIP_CK(hipEventCreate(&e1));

    const int iters = 40;
    for (int i = 0; i < 5; ++i) G::launch_mmvq<TYPE>(d_raw, d_x, d_y, K, N, ncols, 240, nullptr);
    HIP_CK(hipDeviceSynchronize());
    HIP_CK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) G::launch_mmvq<TYPE>(d_raw, d_x, d_y, K, N, ncols, 240, nullptr);
    HIP_CK(hipEventRecord(e1));
    HIP_CK(hipEventSynchronize(e1));
    float ms_old = 0.0f;
    HIP_CK(hipEventElapsedTime(&ms_old, e0, e1));
    ms_old /= iters;

    for (int i = 0; i < 5; ++i) V::launch_mmvq(TYPE, d_v4, L, d_x, d_y, ncols, nullptr);
    HIP_CK(hipDeviceSynchronize());
    HIP_CK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) V::launch_mmvq(TYPE, d_v4, L, d_x, d_y, ncols, nullptr);
    HIP_CK(hipEventRecord(e1));
    HIP_CK(hipEventSynchronize(e1));
    float ms_v4 = 0.0f;
    HIP_CK(hipEventElapsedTime(&ms_v4, e0, e1));
    ms_v4 /= iters;

    const double gb = static_cast<double>(L.bytes) / 1e9;
    std::printf("  MMVQ %-6s %5dx%-4d T=%d | v0.2: %6.3f ms (%5.1f GB/s) | v4: %6.3f ms (%5.1f GB/s) | %.2fx\n",
                name, N, K, ncols, ms_old, gb / (ms_old * 1e-3), ms_v4, gb / (ms_v4 * 1e-3), ms_old / ms_v4);

    HIP_CK(hipEventDestroy(e0));
    HIP_CK(hipEventDestroy(e1));
    HIP_CK(hipFree(d_raw));
    HIP_CK(hipFree(d_v4));
    HIP_CK(hipFree(d_x));
    HIP_CK(hipFree(d_y));
}

static void bench_q8v_shape(const char* label, int64_t T, int64_t N, int64_t K) {
    const V::V4Layout L = V::make_layout(G::kTypeQ8_0, K, N, 1);
    uint8_t* d_v4 = nullptr;
    int8_t* d_xq = nullptr;
    float *d_xd = nullptr, *d_y = nullptr, *d_part = nullptr;
    const std::size_t part_floats = static_cast<std::size_t>(8 * T * N);
    HIP_CK(hipMalloc(&d_v4, L.bytes));
    HIP_CK(hipMalloc(&d_xq, static_cast<std::size_t>(T * K)));
    HIP_CK(hipMalloc(&d_xd, static_cast<std::size_t>(T * (K / 32)) * sizeof(float)));
    HIP_CK(hipMalloc(&d_y, static_cast<std::size_t>(T * N) * sizeof(float)));
    HIP_CK(hipMalloc(&d_part, part_floats * sizeof(float)));
    HIP_CK(hipMemset(d_v4, 0x11, L.bytes));
    HIP_CK(hipMemset(d_xq, 0x01, static_cast<std::size_t>(T * K)));
    HIP_CK(hipMemset(d_xd, 0x01, static_cast<std::size_t>(T * (K / 32)) * sizeof(float)));

    hipEvent_t e0, e1;
    HIP_CK(hipEventCreate(&e0));
    HIP_CK(hipEventCreate(&e1));

    const int iters = 20;
    for (int i = 0; i < 3; ++i) gfx906::gemm::launch_gemm_q8v(d_v4, L, d_xq, d_xd, d_y, T, N, 0.0f, d_part, part_floats, nullptr);
    HIP_CK(hipDeviceSynchronize());
    HIP_CK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) gfx906::gemm::launch_gemm_q8v(d_v4, L, d_xq, d_xd, d_y, T, N, 0.0f, d_part, part_floats, nullptr);
    HIP_CK(hipEventRecord(e1));
    HIP_CK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CK(hipEventElapsedTime(&ms, e0, e1));
    ms /= iters;

    const double tops = (2.0 * static_cast<double>(T) * static_cast<double>(N) * static_cast<double>(K)) / (ms * 1e9);
    std::printf("  Q8V  %-12s T=%4lld N=%5lld K=%4lld | %6.3f ms | %5.2f TOPS\n",
                label, (long long) T, (long long) N, (long long) K, ms, tops);

    HIP_CK(hipEventDestroy(e0));
    HIP_CK(hipEventDestroy(e1));
    HIP_CK(hipFree(d_v4));
    HIP_CK(hipFree(d_xq));
    HIP_CK(hipFree(d_xd));
    HIP_CK(hipFree(d_y));
    HIP_CK(hipFree(d_part));
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("bench_v4_gfx906 on %s (%s, %d CUs)\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    std::printf("\n--- Decode / Verify MMVQ (v4 vs v0.2 gguf_dot) ---\n");
    for (int nc : {1, 4, 8}) {
        bench_mmvq_type<G::kTypeQ8_0>("Q8_0",   8192, 2048, nc);
        bench_mmvq_type<G::kTypeQ4_K>("Q4_K",   2048, 2048, nc);
        bench_mmvq_type<G::kTypeQ5_K>("Q5_K",   2048, 2048, nc);
        bench_mmvq_type<G::kTypeQ6_K>("Q6_K",   2048, 2048, nc);
        bench_mmvq_type<G::kTypeIQ4_XS>("IQ4_XS", 2048, 2048, nc);
    }

    std::printf("\n--- Direct-from-v4-Q8_0 Prefill GEMM (Q8V) ---\n");
    for (int64_t T : {512ll, 4096ll}) {
        bench_q8v_shape("attn_qkv", T, 8192, 2048);
        bench_q8v_shape("attn_q",   T, 8192, 2048);
        bench_q8v_shape("ssm_out",  T, 2048, 4096);
        bench_q8v_shape("hc_down",  T, 256,  8192);
        bench_q8v_shape("hc_up",    T, 8192, 256);
    }
    return 0;
}
