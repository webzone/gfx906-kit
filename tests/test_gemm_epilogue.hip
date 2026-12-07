// tests/test_gemm_epilogue.hip - Standalone MI50 (gfx906) tests for gfx906_kit/gemm/*.cuh.
#include "gfx906_kit/gfx906_gemm_epilogue.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return static_cast<uint16_t>(u >> 16);
}

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("test_gemm_epilogue on %s (%s)\n", prop.name, prop.gcnArchName);

    // 1. Test bf16_to_f16_sat_kernel (normals, +/- overflow clamping, -0, NaN preservation)
    {
        const int64_t n = 4096;
        std::vector<uint16_t> h_src(n);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-50000.0f, 50000.0f);
        for (int64_t i = 0; i < n; ++i) h_src[i] = f32_to_bf16(dist(rng));
        h_src[0] = f32_to_bf16(1.0e10f);
        h_src[1] = f32_to_bf16(-1.0e10f);
        h_src[2] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
        h_src[3] = f32_to_bf16(-0.0f);

        uint16_t* d_src = nullptr;
        __half* d_dst = nullptr;
        HIP_CK(hipMalloc(&d_src, n * sizeof(uint16_t)));
        HIP_CK(hipMalloc(&d_dst, n * sizeof(__half)));
        HIP_CK(hipMemcpy(d_src, h_src.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice));
        gfx906::launch_bf16_to_f16_sat(d_src, d_dst, n, nullptr);
        HIP_CK(hipGetLastError());
        HIP_CK(hipDeviceSynchronize());

        std::vector<__half> h_dst(n);
        HIP_CK(hipMemcpy(h_dst.data(), d_dst, n * sizeof(__half), hipMemcpyDeviceToHost));
        HIP_CK(hipFree(d_src));
        HIP_CK(hipFree(d_dst));

        check(__half2float(h_dst[0]) == 65504.0f, "bf16_to_f16_sat +clamp");
        check(__half2float(h_dst[1]) == -65504.0f, "bf16_to_f16_sat -clamp");
        check(std::isnan(__half2float(h_dst[2])), "bf16_to_f16_sat NaN preserved");
        for (int64_t i = 3; i < n; ++i) {
            const uint32_t u = static_cast<uint32_t>(h_src[i]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            const __half want = __float2half(std::fmin(std::fmax(f, -65504.0f), 65504.0f));
            check(__half2float(h_dst[i]) == __half2float(want), "bf16_to_f16_sat value");
        }
    }

    // 2. Test widen_rows_f16_inplace across N=2560 (blk=256), N=8192 (blk=256), N=12288 (blk=512) + nonfinite counter
    for (int N : {2560, 8192, 12288}) {
        const int T = 7;
        const int ldy = N + 16;
        std::vector<float> h_buf(static_cast<std::size_t>(T) * ldy, 0.0f);
        std::vector<float> h_exp(static_cast<std::size_t>(T) * N, 0.0f);
        std::mt19937 rng(100 + N);
        std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
        for (int r = 0; r < T; ++r) {
            auto* row_h = reinterpret_cast<__half*>(h_buf.data() + static_cast<std::size_t>(r) * ldy);
            for (int c = 0; c < N; ++c) {
                const __half hv = __float2half(dist(rng));
                row_h[c] = hv;
                h_exp[static_cast<std::size_t>(r) * N + c] = __half2float(hv);
            }
        }
        // Inject 2 non-finite values on row 3 to verify nonfinite_counter
        auto* row3_h = reinterpret_cast<__half*>(h_buf.data() + 3u * ldy);
        row3_h[5] = __float2half(std::numeric_limits<float>::infinity());
        row3_h[N - 1] = __float2half(std::numeric_limits<float>::quiet_NaN());

        float* d_y = nullptr;
        unsigned long long* d_nf = nullptr;
        HIP_CK(hipMalloc(&d_y, h_buf.size() * sizeof(float)));
        HIP_CK(hipMalloc(&d_nf, sizeof(unsigned long long)));
        HIP_CK(hipMemcpy(d_y, h_buf.data(), h_buf.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CK(hipMemset(d_nf, 0, sizeof(unsigned long long)));

        check(gfx906::can_widen_rows_f16_inplace(N, ldy, d_y), "can_widen_rows_f16_inplace");
        gfx906::launch_widen_rows_f16_inplace(d_y, T, N, ldy, nullptr, 1, d_nf);
        HIP_CK(hipGetLastError());
        HIP_CK(hipDeviceSynchronize());

        std::vector<float> h_out(h_buf.size());
        unsigned long long h_nf = 0;
        HIP_CK(hipMemcpy(h_out.data(), d_y, h_buf.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(&h_nf, d_nf, sizeof(unsigned long long), hipMemcpyDeviceToHost));
        HIP_CK(hipFree(d_y));
        HIP_CK(hipFree(d_nf));

        check(h_nf == 2ull, "widen_rows_f16_inplace nonfinite counter == 2");
        for (int r = 0; r < T; ++r) {
            for (int c = 0; c < N; ++c) {
                if (r == 3 && (c == 5 || c == N - 1)) continue;
                const float got = h_out[static_cast<std::size_t>(r) * ldy + c];
                const float want = h_exp[static_cast<std::size_t>(r) * N + c];
                if (got != want) {
                    check(false, "widen_rows_f16_inplace mismatch");
                    break;
                }
            }
        }
    }

    // 2b. Test generic reverse-order widen_rows_f16_inplace fallback for narrow / unaligned N & ldy
    for (auto [N, ldy] : std::vector<std::pair<int, int>>{{1, 1}, {4, 4}, {7, 9}, {20, 20}, {32, 33}, {300, 305}}) {
        const int T = 5;
        std::vector<float> h_buf(static_cast<std::size_t>(T) * ldy, -999.0f);
        std::vector<float> h_exp(static_cast<std::size_t>(T) * N, 0.0f);
        std::mt19937 rng(400 + N * 17 + ldy);
        std::uniform_real_distribution<float> dist(-50.0f, 50.0f);
        for (int r = 0; r < T; ++r) {
            auto* row_h = reinterpret_cast<__half*>(h_buf.data() + static_cast<std::size_t>(r) * ldy);
            for (int c = 0; c < N; ++c) {
                const __half hv = __float2half(dist(rng));
                row_h[c] = hv;
                h_exp[static_cast<std::size_t>(r) * N + c] = __half2float(hv);
            }
        }
        auto* row2_h = reinterpret_cast<__half*>(h_buf.data() + 2u * ldy);
        row2_h[N - 1] = __float2half(std::numeric_limits<float>::quiet_NaN());

        float* d_y = nullptr;
        unsigned long long* d_nf = nullptr;
        HIP_CK(hipMalloc(&d_y, h_buf.size() * sizeof(float)));
        HIP_CK(hipMalloc(&d_nf, sizeof(unsigned long long)));
        HIP_CK(hipMemcpy(d_y, h_buf.data(), h_buf.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CK(hipMemset(d_nf, 0, sizeof(unsigned long long)));

        check(!gfx906::can_widen_rows_f16_inplace(N, ldy, d_y), "narrow/unaligned routes to generic widen");
        gfx906::launch_widen_rows_f16_inplace(d_y, T, N, ldy, nullptr, 1, d_nf);
        HIP_CK(hipGetLastError());
        HIP_CK(hipDeviceSynchronize());

        std::vector<float> h_out(h_buf.size());
        unsigned long long h_nf = 0;
        HIP_CK(hipMemcpy(h_out.data(), d_y, h_buf.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(&h_nf, d_nf, sizeof(unsigned long long), hipMemcpyDeviceToHost));
        HIP_CK(hipFree(d_y));
        HIP_CK(hipFree(d_nf));

        check(h_nf == 1ull, "generic widen_rows_f16 nonfinite counter == 1");
        for (int r = 0; r < T; ++r) {
            for (int c = 0; c < N; ++c) {
                if (r == 2 && c == N - 1) continue;
                if (h_out[static_cast<std::size_t>(r) * ldy + c] != h_exp[static_cast<std::size_t>(r) * N + c]) {
                    check(false, "generic widen_rows_f16 value mismatch");
                    break;
                }
            }
        }
    }

    // 3. Test reduce_widen_f16_kernel<S> for S=2, 4, 8
    auto test_splitk = [&](auto tag) {
        constexpr int S = decltype(tag)::value;
        const int T = 5, N = 2560, ldy = 2576;
        const int64_t stride_h = static_cast<int64_t>(T) * N;
        std::vector<__half> h_part(static_cast<std::size_t>(S) * stride_h);
        std::mt19937 rng(700 + S);
        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
        for (auto& x : h_part) x = __float2half(dist(rng));

        __half* d_part = nullptr;
        float* d_y = nullptr;
        unsigned long long* d_nf = nullptr;
        HIP_CK(hipMalloc(&d_part, h_part.size() * sizeof(__half)));
        HIP_CK(hipMalloc(&d_y, static_cast<std::size_t>(T) * ldy * sizeof(float)));
        HIP_CK(hipMalloc(&d_nf, sizeof(unsigned long long)));
        HIP_CK(hipMemcpy(d_part, h_part.data(), h_part.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CK(hipMemset(d_nf, 0, sizeof(unsigned long long)));

        gfx906::launch_reduce_widen_f16<S>(d_part, d_y, T, N, ldy, stride_h, nullptr, 1, d_nf);
        HIP_CK(hipGetLastError());
        HIP_CK(hipDeviceSynchronize());

        std::vector<float> h_out(static_cast<std::size_t>(T) * ldy);
        unsigned long long h_nf = 0;
        HIP_CK(hipMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(&h_nf, d_nf, sizeof(unsigned long long), hipMemcpyDeviceToHost));
        HIP_CK(hipFree(d_part));
        HIP_CK(hipFree(d_y));
        HIP_CK(hipFree(d_nf));

        check(h_nf == 0ull, "reduce_widen_f16 nonfinite == 0");
        for (int r = 0; r < T; ++r) {
            for (int c = 0; c < N; ++c) {
                float ref = 0.0f;
                for (int s = 0; s < S; ++s) {
                    ref += __half2float(h_part[static_cast<std::size_t>(s) * stride_h + static_cast<std::size_t>(r) * N + c]);
                }
                const float got = h_out[static_cast<std::size_t>(r) * ldy + c];
                if (got != ref) {
                    check(false, "reduce_widen_f16 bit-exact mismatch");
                    return;
                }
            }
        }
    };
    test_splitk(std::integral_constant<int, 2>{});
    test_splitk(std::integral_constant<int, 4>{});
    test_splitk(std::integral_constant<int, 8>{});

    std::printf("test_gemm_epilogue: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
