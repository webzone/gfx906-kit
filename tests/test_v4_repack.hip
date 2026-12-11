// tests/test_v4_repack.hip - Standalone MI50 (gfx906) bit-exact round-trip tests for v4 pack/unpack & Q8_0 dequant.
#include "gfx906_kit/gfx906_v4.cuh"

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

static int test_roundtrip(int type, const char* name, int64_t K, int64_t N, int64_t n_mat, std::mt19937& rng) {
    const V::V4Layout L = V::make_layout(type, K, N, n_mat);
    if (!L.valid()) {
        std::fprintf(stderr, "FAIL %s K=%lld N=%lld: invalid layout\n", name, (long long) K, (long long) N);
        return 1;
    }

    const std::size_t raw_bytes = static_cast<std::size_t>(n_mat) * static_cast<std::size_t>(N) * L.row_bytes;
    std::vector<uint8_t> raw(raw_bytes);
    for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);

    // 1) Host pack + host unpack round-trip
    std::vector<uint8_t> v4_host(L.bytes, 0xAAu);
    std::vector<uint8_t> raw_host(raw_bytes, 0x55u);
    if (!V::pack_host(L, raw.data(), v4_host.data()) || !V::unpack_host(L, v4_host.data(), raw_host.data())) {
        std::fprintf(stderr, "FAIL %s: host pack/unpack returned false\n", name);
        return 1;
    }
    if (std::memcmp(raw.data(), raw_host.data(), raw_bytes) != 0) {
        std::fprintf(stderr, "FAIL %s K=%lld N=%lld n_mat=%lld: host round-trip mismatch\n",
                     name, (long long) K, (long long) N, (long long) n_mat);
        return 1;
    }

    // 2) GPU pack matches host pack bit-for-bit, and GPU unpack restores raw bit-for-bit
    uint8_t *d_raw = nullptr, *d_v4 = nullptr, *d_out = nullptr;
    HIP_CK(hipMalloc(&d_raw, raw_bytes));
    HIP_CK(hipMalloc(&d_v4, L.bytes));
    HIP_CK(hipMalloc(&d_out, raw_bytes));
    HIP_CK(hipMemcpy(d_raw, raw.data(), raw_bytes, hipMemcpyHostToDevice));
    HIP_CK(hipMemset(d_v4, 0xCC, L.bytes));
    HIP_CK(hipMemset(d_out, 0xDD, raw_bytes));

    if (!V::launch_pack_gpu(L, d_raw, d_v4, nullptr)) return 1;
    if (!V::launch_unpack_gpu(L, d_v4, d_out, nullptr)) return 1;
    HIP_CK(hipGetLastError());
    HIP_CK(hipDeviceSynchronize());

    std::vector<uint8_t> v4_gpu(L.bytes);
    std::vector<uint8_t> raw_gpu(raw_bytes);
    HIP_CK(hipMemcpy(v4_gpu.data(), d_v4, L.bytes, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(raw_gpu.data(), d_out, raw_bytes, hipMemcpyDeviceToHost));
    HIP_CK(hipFree(d_raw));
    HIP_CK(hipFree(d_v4));
    HIP_CK(hipFree(d_out));

    if (std::memcmp(v4_host.data(), v4_gpu.data(), L.bytes) != 0) {
        std::fprintf(stderr, "FAIL %s K=%lld N=%lld n_mat=%lld: GPU pack != host pack\n",
                     name, (long long) K, (long long) N, (long long) n_mat);
        return 1;
    }
    if (std::memcmp(raw.data(), raw_gpu.data(), raw_bytes) != 0) {
        std::fprintf(stderr, "FAIL %s K=%lld N=%lld n_mat=%lld: GPU unpack != raw\n",
                     name, (long long) K, (long long) N, (long long) n_mat);
        return 1;
    }
    return 0;
}

static int test_q8_dequant_bridges(std::mt19937& rng) {
    int fails = 0;
    for (int64_t K : {96ll, 512ll}) {       // 96 tests rem=1 partial superblock; 512 tests full superblocks
        for (int64_t N : {64ll, 130ll}) {
            const V::V4Layout L = V::make_layout(G::kTypeQ8_0, K, N, 1);
            const int64_t nb = K / 32;
            std::vector<uint8_t> raw(static_cast<std::size_t>(N) * L.row_bytes);
            std::uniform_real_distribution<float> sd(-0.5f, 0.5f);
            std::uniform_int_distribution<int> sq(-127, 127);
            for (int64_t r = 0; r < N; ++r) {
                auto* blks = reinterpret_cast<G::Q80Block*>(raw.data() + static_cast<std::size_t>(r) * L.row_bytes);
                for (int64_t b = 0; b < nb; ++b) {
                    blks[b].d = __float2half(sd(rng));
                    for (int i = 0; i < 32; ++i) blks[b].qs[i] = static_cast<int8_t>(sq(rng));
                }
            }
            std::vector<uint8_t> v4(L.bytes);
            V::pack_host(L, raw.data(), v4.data());

            const int64_t row0 = (N > 64) ? 17 : 0;
            const int64_t nrows = N - row0;
            const int64_t ld = K + 32;

            uint8_t* d_v4 = nullptr;
            uint16_t *d_f16 = nullptr, *d_bf16 = nullptr;
            HIP_CK(hipMalloc(&d_v4, L.bytes));
            HIP_CK(hipMalloc(&d_f16, static_cast<std::size_t>(nrows * ld) * sizeof(uint16_t)));
            HIP_CK(hipMalloc(&d_bf16, static_cast<std::size_t>(nrows * ld) * sizeof(uint16_t)));
            HIP_CK(hipMemcpy(d_v4, v4.data(), L.bytes, hipMemcpyHostToDevice));
            HIP_CK(hipMemset(d_f16, 0, static_cast<std::size_t>(nrows * ld) * sizeof(uint16_t)));
            HIP_CK(hipMemset(d_bf16, 0, static_cast<std::size_t>(nrows * ld) * sizeof(uint16_t)));

            if (!V::launch_dequant_q8_0_to_f16(L, d_v4, row0, nrows, ld, d_f16, nullptr) ||
                !V::launch_dequant_q8_0_to_bf16(L, d_v4, row0, nrows, ld, d_bf16, nullptr)) {
                ++fails;
            }
            HIP_CK(hipGetLastError());
            HIP_CK(hipDeviceSynchronize());

            std::vector<uint16_t> h_f16(static_cast<std::size_t>(nrows * ld));
            std::vector<uint16_t> h_bf16(static_cast<std::size_t>(nrows * ld));
            HIP_CK(hipMemcpy(h_f16.data(), d_f16, h_f16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
            HIP_CK(hipMemcpy(h_bf16.data(), d_bf16, h_bf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
            HIP_CK(hipFree(d_v4));
            HIP_CK(hipFree(d_f16));
            HIP_CK(hipFree(d_bf16));

            int bad_f16 = 0, bad_bf16 = 0;
            for (int64_t r = 0; r < nrows; ++r) {
                const auto* blks = reinterpret_cast<const G::Q80Block*>(
                    raw.data() + static_cast<std::size_t>(row0 + r) * L.row_bytes);
                for (int64_t b = 0; b < nb; ++b) {
                    const float d = __half2float(blks[b].d);
                    for (int i = 0; i < 32; ++i) {
                        const float f = d * static_cast<float>(blks[b].qs[i]);
                        const uint16_t ref_f16 = __half_as_ushort(__float2half(f));
                        uint32_t fu;
                        std::memcpy(&fu, &f, 4);
                        const uint16_t ref_bf16 = static_cast<uint16_t>((fu + 0x7FFFu + ((fu >> 16) & 1u)) >> 16);
                        if (h_f16[static_cast<std::size_t>(r * ld + b * 32 + i)] != ref_f16) ++bad_f16;
                        if (h_bf16[static_cast<std::size_t>(r * ld + b * 32 + i)] != ref_bf16) ++bad_bf16;
                    }
                }
            }
            if (bad_f16 != 0 || bad_bf16 != 0) {
                std::fprintf(stderr, "FAIL q8_dequant K=%lld N=%lld bad_f16=%d bad_bf16=%d\n",
                             (long long) K, (long long) N, bad_f16, bad_bf16);
                ++fails;
            }
        }
    }
    return fails;
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("test_v4_repack on %s (%s)\n", prop.name, prop.gcnArchName);

    std::mt19937 rng(20261210u);
    int fails = 0;
    struct Case { int type; const char* name; int64_t K; int64_t N; int64_t n_mat; };
    const Case cases[] = {
        {G::kTypeQ8_0,    "Q8_0",    96,   63,  1},
        {G::kTypeQ8_0,    "Q8_0",    512,  128, 3},
        {G::kTypeQ8_0,    "Q8_0",    2048, 260, 1},
        {G::kTypeQ4_0,    "Q4_0",    96,   65,  2},
        {G::kTypeQ4_0,    "Q4_0",    512,  128, 1},
        {G::kTypeIQ4_NL,  "IQ4_NL",  96,   64,  2},
        {G::kTypeQ2_0,    "Q2_0",    192,  65,  2},
        {G::kTypeQ4_K,    "Q4_K",    512,  128, 4},
        {G::kTypeQ4_K,    "Q4_K",    768,  131, 1},
        {G::kTypeQ5_K,    "Q5_K",    512,  128, 4},
        {G::kTypeQ6_K,    "Q6_K",    256,  65,  2},   // rem=1 partial superblock for g=2
        {G::kTypeQ6_K,    "Q6_K",    512,  128, 4},
        {G::kTypeIQ4_XS,  "IQ4_XS",  512,  129, 2},
        {G::kTypeIQ3_XXS, "IQ3_XXS", 768,  65,  2},
        {G::kTypeIQ3_S,   "IQ3_S",   768,  64,  2},
        {G::kTypeIQ2_XXS, "IQ2_XXS", 512,  64,  2},
        {G::kTypeIQ2_XS,  "IQ2_XS",  512,  64,  2},
        {G::kTypeIQ2_S,   "IQ2_S",   512,  64,  2},
        {G::kTypeIQ1_M,   "IQ1_M",   512,  64,  2},
        {G::kTypeIQ1_M,   "IQ1_M",   2048, 128, 1},
    };
    for (const auto& c : cases) {
        const int f = test_roundtrip(c.type, c.name, c.K, c.N, c.n_mat, rng);
        fails += f;
        std::printf("  %-8s K=%4lld N=%3lld m=%lld inplace=%d -> %s\n",
                    c.name, (long long) c.K, (long long) c.N, (long long) c.n_mat,
                    V::make_layout(c.type, c.K, c.N, c.n_mat).is_inplace_compatible() ? 1 : 0,
                    f == 0 ? "PASS" : "FAIL");
    }
    const int dq_f = test_q8_dequant_bridges(rng);
    fails += dq_f;
    std::printf("  q8_0 v4->f16/bf16 dequant bridges -> %s\n", dq_f == 0 ? "PASS" : "FAIL");

    std::printf("test_v4_repack: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
