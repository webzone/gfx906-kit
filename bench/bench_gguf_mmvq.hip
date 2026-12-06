// bench/bench_gguf_mmvq.hip - Standalone MI50 (gfx906) HBM2 bandwidth microbenchmark for gfx906::gguf::launch_mmvq.
// Synthetic weights rotated across > 64 MiB (exceeds MI50's 8 MiB L2). Report separately from real-model tok/s.
#include "gfx906_kit/gfx906_gguf_dot.cuh"

#include <algorithm>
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

template <int TYPE>
static void bench_one(const char* name, int n_in, int n_out, int max_ctas, int iters) {
    const std::size_t wbytes = static_cast<std::size_t>(n_out) * G::row_bytes(TYPE, n_in);
    const int copies = std::max(2, static_cast<int>((64ull * 1024 * 1024 + wbytes - 1) / wbytes));
    std::vector<uint8_t*> ws(copies, nullptr);
    for (int i = 0; i < copies; ++i) {
        HIP_CK(hipMalloc(&ws[i], wbytes));
        HIP_CK(hipMemset(ws[i], 0x3C, wbytes));
    }
    const std::size_t xbytes = static_cast<std::size_t>(8) * (n_in / 32) * sizeof(G::Q81Block);
    void* d_x = nullptr;
    float* d_y = nullptr;
    HIP_CK(hipMalloc(&d_x, xbytes));
    HIP_CK(hipMalloc(&d_y, static_cast<std::size_t>(8) * n_out * sizeof(float)));
    HIP_CK(hipMemset(d_x, 0x01, xbytes));

    hipEvent_t e0, e1;
    HIP_CK(hipEventCreate(&e0));
    HIP_CK(hipEventCreate(&e1));

    std::printf("%-8s %4d->%-6d (%5.1f MB x %d copies):", name, n_in, n_out,
                static_cast<double>(wbytes) / 1e6, copies);
    for (int nc : {1, 4, 6}) {
        for (int r = 0; r < 10; ++r) G::launch_mmvq<TYPE>(ws[r % copies], d_x, d_y, n_in, n_out, nc, max_ctas, nullptr);
        HIP_CK(hipDeviceSynchronize());
        HIP_CK(hipEventRecord(e0));
        for (int r = 0; r < iters; ++r) G::launch_mmvq<TYPE>(ws[r % copies], d_x, d_y, n_in, n_out, nc, max_ctas, nullptr);
        HIP_CK(hipEventRecord(e1));
        HIP_CK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CK(hipEventElapsedTime(&ms, e0, e1));
        const double us = (ms * 1000.0) / iters;
        const double gbps = (static_cast<double>(wbytes) / 1e9) / (us * 1e-6);
        std::printf("  [%d col: %6.1f us / %5.0f GB/s]", nc, us, gbps);
    }
    std::printf("\n");

    HIP_CK(hipEventDestroy(e0));
    HIP_CK(hipEventDestroy(e1));
    HIP_CK(hipFree(d_x));
    HIP_CK(hipFree(d_y));
    for (auto* p : ws) HIP_CK(hipFree(p));
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    const int max_ctas = prop.multiProcessorCount * 4;
    std::printf("gfx906_bench_gguf_mmvq on %s (%s, %d CUs, max_ctas=%d)\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, max_ctas);
    bench_one<G::kTypeQ8_0>("Q8_0",   2560, 10240, max_ctas, 40);
    bench_one<G::kTypeQ4_0>("Q4_0",   2560, 10240, max_ctas, 40);
    bench_one<G::kTypeIQ4_NL>("IQ4_NL", 2560, 10240, max_ctas, 40);
    bench_one<G::kTypeQ4_K>("Q4_K",   2560, 10240, max_ctas, 40);
    bench_one<G::kTypeQ5_K>("Q5_K",   2560, 10240, max_ctas, 40);
    bench_one<G::kTypeQ6_K>("Q6_K",   2560, 10240, max_ctas, 40);
    bench_one<G::kTypeIQ4_XS>("IQ4_XS", 2560, 10240, max_ctas, 40);
    return 0;
}
