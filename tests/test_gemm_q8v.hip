// tests/test_gemm_q8v.hip - Standalone MI50 (gfx906) FP64 oracle parity for direct-from-v4-Q8_0 sdot4 prefill GEMM.
#include "gfx906_kit/gfx906_v4.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

static int test_shape(int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy, float beta, int forced_ks,
                      bool use_bf16, std::mt19937& rng) {
    const V::V4Layout L = V::make_layout(G::kTypeQ8_0, K, N, 1);
    const int64_t nb = K / 32;
    std::vector<uint8_t> h_raw(static_cast<std::size_t>(N) * L.row_bytes);
    std::uniform_real_distribution<float> sd(0.01f, 0.25f);
    std::uniform_int_distribution<int> sq(-127, 127);
    std::vector<double> w_fp64(static_cast<std::size_t>(N * K));
    for (int64_t r = 0; r < N; ++r) {
        auto* blks = reinterpret_cast<G::Q80Block*>(h_raw.data() + static_cast<std::size_t>(r) * L.row_bytes);
        for (int64_t b = 0; b < nb; ++b) {
            const __half dh = __float2half(sd(rng));
            blks[b].d = dh;
            const double d = static_cast<double>(__half2float(dh));
            for (int i = 0; i < 32; ++i) {
                const int8_t q = static_cast<int8_t>(sq(rng));
                blks[b].qs[i] = q;
                w_fp64[static_cast<std::size_t>(r * K + b * 32 + i)] = d * static_cast<double>(q);
            }
        }
    }

    std::vector<uint8_t> h_v4(L.bytes);
    V::pack_host(L, h_raw.data(), h_v4.data());

    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    std::vector<uint16_t> h_x16(static_cast<std::size_t>(T * ldx), 0u);
    std::vector<double> x_fp64(static_cast<std::size_t>(T * K), 0.0);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t k = 0; k < K; ++k) {
            const float xv = xd(rng);
            if (use_bf16) {
                uint32_t u;
                std::memcpy(&u, &xv, 4);
                const uint16_t bf = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                h_x16[static_cast<std::size_t>(t * ldx + k)] = bf;
                uint32_t back = static_cast<uint32_t>(bf) << 16;
                float xf;
                std::memcpy(&xf, &back, 4);
                x_fp64[static_cast<std::size_t>(t * K + k)] = static_cast<double>(xf);
            } else {
                const __half xh = __float2half(xv);
                h_x16[static_cast<std::size_t>(t * ldx + k)] = __half_as_ushort(xh);
                x_fp64[static_cast<std::size_t>(t * K + k)] = static_cast<double>(__half2float(xh));
            }
        }
    }

    std::vector<float> h_y_init(static_cast<std::size_t>(T * ldy), 0.0f);
    if (beta != 0.0f) {
        for (auto& v : h_y_init) v = xd(rng);
    }

    // Host FP64 oracle (exact dequantized weights * FP16/BF16 input activations + beta * Y_init)
    std::vector<double> ref(static_cast<std::size_t>(T * N), 0.0);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                s += x_fp64[static_cast<std::size_t>(t * K + k)] * w_fp64[static_cast<std::size_t>(n * K + k)];
            }
            ref[static_cast<std::size_t>(t * N + n)] =
                s + static_cast<double>(beta) * static_cast<double>(h_y_init[static_cast<std::size_t>(t * ldy + n)]);
        }
    }

    uint8_t* d_v4 = nullptr;
    uint16_t* d_x16 = nullptr;
    int8_t* d_xq = nullptr;
    float *d_xd = nullptr, *d_y = nullptr, *d_part = nullptr;
    const std::size_t part_floats = static_cast<std::size_t>(8 * T * N);
    HIP_CK(hipMalloc(&d_v4, L.bytes));
    HIP_CK(hipMalloc(&d_x16, h_x16.size() * sizeof(uint16_t)));
    HIP_CK(hipMalloc(&d_xq, static_cast<std::size_t>(T * K)));
    HIP_CK(hipMalloc(&d_xd, static_cast<std::size_t>(T * nb) * sizeof(float)));
    HIP_CK(hipMalloc(&d_y, h_y_init.size() * sizeof(float)));
    HIP_CK(hipMalloc(&d_part, part_floats * sizeof(float)));

    HIP_CK(hipMemcpy(d_v4, h_v4.data(), L.bytes, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(float), hipMemcpyHostToDevice));

    if (use_bf16) gfx906::gemm::quantize_bf16_to_q8_split(d_x16, T, K, ldx, d_xq, d_xd, nullptr);
    else gfx906::gemm::quantize_f16_to_q8_split(d_x16, T, K, ldx, d_xq, d_xd, nullptr);
    const bool ok = gfx906::gemm::launch_gemm_q8v(d_v4, L, d_xq, d_xd, d_y, T, ldy, beta, d_part, part_floats,
                                                  nullptr, forced_ks, true);
    HIP_CK(hipGetLastError());
    HIP_CK(hipDeviceSynchronize());

    std::vector<float> h_y(h_y_init.size());
    HIP_CK(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CK(hipFree(d_v4));
    HIP_CK(hipFree(d_x16));
    HIP_CK(hipFree(d_xq));
    HIP_CK(hipFree(d_xd));
    HIP_CK(hipFree(d_y));
    HIP_CK(hipFree(d_part));

    if (!ok) {
        std::fprintf(stderr, "FAIL T=%lld N=%lld K=%lld: launch_gemm_q8v returned false\n",
                     (long long) T, (long long) N, (long long) K);
        return 1;
    }

    double err_sq = 0.0, ref_sq = 0.0;
    int nonfinite = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            const float got = h_y[static_cast<std::size_t>(t * ldy + n)];
            if (!std::isfinite(got)) ++nonfinite;
            const double diff = static_cast<double>(got) - ref[static_cast<std::size_t>(t * N + n)];
            err_sq += diff * diff;
            ref_sq += ref[static_cast<std::size_t>(t * N + n)] * ref[static_cast<std::size_t>(t * N + n)];
        }
    }
    // Quantized activation Q8 error bound: ~0.002-0.005 rel_L2 for uniform random [-1.5, 1.5]
    const double rel_l2 = std::sqrt(err_sq / std::max(1e-30, ref_sq));
    const int fail = (nonfinite != 0 || !std::isfinite(rel_l2) || rel_l2 > 6e-3) ? 1 : 0;
    std::printf("  %s T=%4lld N=%4lld K=%4lld ldx=%4lld ldy=%4lld beta=%.0f ks=%d | rel_L2=%.3e nf=%d -> %s\n",
                use_bf16 ? "BF16" : "FP16", (long long) T, (long long) N, (long long) K, (long long) ldx,
                (long long) ldy, beta, forced_ks, rel_l2, nonfinite, fail == 0 ? "PASS" : "FAIL");
    return fail;
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("test_gemm_q8v on %s (%s)\n", prop.name, prop.gcnArchName);

    std::mt19937 rng(20261210u);
    int fails = 0;
    fails += test_shape(16,  256,  512,  512,  256,  0.0f, 0, false, rng);
    fails += test_shape(33,  260,  512,  544,  288,  0.0f, 0, false, rng);   // non-multiple T, N, padded ldx/ldy
    fails += test_shape(64,  512,  2048, 2048, 512,  0.0f, 4, false, rng);   // forced Split-K
    fails += test_shape(64,  512,  2048, 2048, 544,  1.0f, 4, false, rng);   // forced Split-K + beta=1 + padded ldy
    fails += test_shape(128, 2048, 2048, 2048, 2048, 0.0f, 0, false, rng);   // Qwen4 ssm_out / attn_output
    fails += test_shape(128, 2048, 2048, 2048, 2048, 1.0f, 1, false, rng);   // direct store beta=1
    fails += test_shape(64,  256,  8192, 8192, 256,  0.0f, 0, true,  rng);   // Qwen4 hc_down BF16 (auto Split-K)
    fails += test_shape(64,  8192, 256,  256,  8192, 0.0f, 0, true,  rng);   // Qwen4 hc_up BF16

    std::printf("test_gemm_q8v: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
