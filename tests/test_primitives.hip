// tests/test_primitives.hip - Standalone MI50 (gfx906) unit tests for gfx906_kit/core/*.h.
#include "gfx906_kit/gfx906_primitives.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct PrimOut {
    int sdot_res;
    int sdot0_res;
    int sdot0_neg;
    float fdot_res;
    float fdot_big;
    uint32_t align_res;
    uint32_t bperm_res;
    uint32_t lut_lo;
    uint32_t lut_hi;
    int iq4nl_vals[4];
    float u4_h2[16];
    float s8_h2[256];
    uint32_t ballot_out[64];
    int xor1_out[64];
    int xor2_out[64];
    int xor4_out[64];
    int xor8_out[64];
    int xor16_out[64];
    float sum4_out[64];
    float sum8_out[64];
    float sum16_out[64];
    float sum32_out[64];
    float max32_out[64];
    float q8_w4_d[64];
    uint32_t q8_w4_q[64];
    float q8_h2_d[64];
    uint32_t q8_h2_q[64];
};

__global__ void test_primitives_kernel(const uint8_t* q8_buf, PrimOut* out) {
    const int tid = static_cast<int>(threadIdx.x);   // 0..63 (one full physical wave64)
    const int lane = tid & 31;
    const int half = tid >> 5;

    if (tid == 0) {
        // 1. sdot4 & sdot4_zero: {-128, 127, -5, 13} . {-128, -1, 10, 7} = 16298 (+ 100 = 16398)
        const uint32_t a = 0x0DFB7F80u;
        const uint32_t b = 0x070AFF80u;
        out->sdot_res = gfx906::sdot4(static_cast<int>(a), static_cast<int>(b), 100);
        out->sdot0_res = gfx906::sdot4_zero(static_cast<int>(a), static_cast<int>(b));
        // Signed negative result: {127, -128, 100, -100} . {-128, 127, -50, 50}
        // = -16256 - 16256 - 5000 - 5000 = -42512
        out->sdot0_neg = gfx906::sdot4_zero(static_cast<int>(0x9C64807Fu), static_cast<int>(0x32CE7F80u));

        // 2. fdot2 & FP32 accumulation beyond FP16 max (65504)
        const __half2 h1 = __floats2half2_rn(3.5f, -2.25f);
        const __half2 h2 = __floats2half2_rn(-4.0f, 8.0f);
        out->fdot_res = gfx906::fdot2_h2(h1, h2, 1.5f);   // -14 - 18 + 1.5 = -30.5
        const __half2 big = __floats2half2_rn(200.0f, 200.0f);
        out->fdot_big = gfx906::fdot2_h2(big, big, 50000.0f);   // 40000 + 40000 + 50000 = 130000 (> 65504)

        // 3. alignbyte & byte_perm & table16_perm_pair & iq4nl_lut4
        out->align_res = gfx906::alignbyte(0xAABBCCDDu, 0x11223344u, 2u);   // 0xCCDD1122
        out->bperm_res = gfx906::byte_perm(0x11223344u, 0xAABBCCDDu, 0x5270u);   // bytes {0->44, 7->AA, 2->22, 5->CC} = 0xCC22AA44
        const uint32_t tbl[4] = {0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu};
        uint32_t lo = 0, hi = 0;
        gfx906::table16_perm_pair(0xF8A3E1C0u, tbl, lo, hi);
        out->lut_lo = lo;   // low nibbles: 0x08030100
        out->lut_hi = hi;   // high nibbles: 0x0F0A0E0C

        const uint32_t iq_nibs[4] = {0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu};
        for (int i = 0; i < 4; ++i) out->iq4nl_vals[i] = gfx906::iq4nl_lut4(iq_nibs[i]);

        // 4. IEEE-754 FP16 bit-packers
        for (int i = 0; i < 8; ++i) {
            const uint32_t pair = static_cast<uint32_t>(2 * i) | (static_cast<uint32_t>(2 * i + 1) << 16);
            const uint32_t h2u = gfx906::u4_pair_to_h2u(pair);
            const float2 f = __half22float2(__builtin_bit_cast(__half2, h2u));
            out->u4_h2[2 * i + 0] = f.x;
            out->u4_h2[2 * i + 1] = f.y;
        }
        for (int i = 0; i < 128; ++i) {
            const uint32_t b0 = static_cast<uint32_t>(2 * i);
            const uint32_t b1 = static_cast<uint32_t>(2 * i + 1);
            const uint32_t h2u = gfx906::s8_pair_to_h2u_div128(b0 | (b1 << 16));
            const float2 f = __half22float2(__builtin_bit_cast(__half2, h2u));
            out->s8_h2[2 * i + 0] = f.x;
            out->s8_h2[2 * i + 1] = f.y;
        }
    }

    // 5. Wave64-safe logical wave32 ballot32: distinct predicates in lower vs upper 32 lanes!
    const int pred = half == 0 ? ((lane % 3) == 0) : ((lane % 5) == 1);
    out->ballot_out[tid] = gfx906::ballot32(pred);

    // 6. Wave64-safe logical wave32 XOR, subwarp_sum, wave32_max
    const int iv = half * 1000 + lane + 1;
    out->xor1_out[tid]  = gfx906::xor_i32<1>(iv);
    out->xor2_out[tid]  = gfx906::xor_i32<2>(iv);
    out->xor4_out[tid]  = gfx906::xor_i32<4>(iv);
    out->xor8_out[tid]  = gfx906::xor_i32<8>(iv);
    out->xor16_out[tid] = gfx906::xor_i32<16>(iv);

    const float fv = static_cast<float>(half * 100 + lane + 1);
    out->sum4_out[tid]  = gfx906::subwarp_sum<4>(fv);
    out->sum8_out[tid]  = gfx906::subwarp_sum<8>(fv);
    out->sum16_out[tid] = gfx906::subwarp_sum<16>(fv);
    out->sum32_out[tid] = gfx906::subwarp_sum<32>(fv);
    out->max32_out[tid] = gfx906::wave32_max(half == 0 ? static_cast<float>(lane * 2 + 3) : static_cast<float>(500 - lane));

    // 7. Coalesced Q8_0 loaders across both halves of physical wave64
    float d4 = 0.0f, d2 = 0.0f;
    uint32_t q4 = 0u, q2 = 0u;
    gfx906::q8_warp_load4(q8_buf + half * 136, lane, d4, q4);
    out->q8_w4_d[tid] = d4;
    out->q8_w4_q[tid] = q4;

    // 2 half-warps per 32-lane logical warp -> 4 independent 68-byte pairs across 64 lanes
    const int hw_idx = half * 2 + (lane >> 4);
    gfx906::q8_hw_load2(q8_buf + hw_idx * 68, lane, d2, q2);
    out->q8_h2_d[tid] = d2;
    out->q8_h2_q[tid] = q2;
}

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // Host arch detection checks
    check(gfx906::is_gfx906_arch("gfx906"), "is_gfx906_arch(gfx906)");
    check(gfx906::is_gfx906_arch("gfx906:sramecc+:xnack-"), "is_gfx906_arch(gfx906:features)");
    check(!gfx906::is_gfx906_arch("gfx906a"), "reject gfx906a");
    check(!gfx906::is_gfx906_arch("gfx908"), "reject gfx908");
    check(!gfx906::is_gfx906_arch(nullptr), "reject nullptr");
    check(gfx906::align_wave64_threads(1) == 64u, "align_wave64_threads(1)");
    check(gfx906::align_wave64_threads(65) == 128u, "align_wave64_threads(65)");
    check(gfx906::align_wave64_threads(1024, 512u) == 512u, "align_wave64_threads clamp");

    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("test_primitives on %s (%s) [NO_DPP=%d]\n", prop.name, prop.gcnArchName,
#ifdef GFX906_KIT_NO_DPP
                1
#else
                0
#endif
    );

    // Prepare 8 contiguous Q8_0 blocks (8 * 34 = 272 bytes) with distinct scales and byte patterns
    std::vector<uint8_t> h_q8(8 * 34, 0);
    std::vector<float> expected_d(8, 0.0f);
    for (int b = 0; b < 8; ++b) {
        const float df = 0.25f * static_cast<float>(b + 1);
        expected_d[b] = df;
        const __half dh = __float2half(df);
        std::memcpy(h_q8.data() + b * 34, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            h_q8[b * 34 + 2 + i] = static_cast<uint8_t>((b * 37 + i * 7 + 13) & 0xFF);
        }
    }

    uint8_t* d_q8 = nullptr;
    PrimOut* d_out = nullptr;
    HIP_CK(hipMalloc(&d_q8, h_q8.size()));
    HIP_CK(hipMalloc(&d_out, sizeof(PrimOut)));
    HIP_CK(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMemset(d_out, 0, sizeof(PrimOut)));

    test_primitives_kernel<<<1, 64>>>(d_q8, d_out);
    HIP_CK(hipGetLastError());
    HIP_CK(hipDeviceSynchronize());

    PrimOut h{};
    HIP_CK(hipMemcpy(&h, d_out, sizeof(PrimOut), hipMemcpyDeviceToHost));
    HIP_CK(hipFree(d_q8));
    HIP_CK(hipFree(d_out));

    check(h.sdot_res == 16398, "sdot4 signed extremes");
    check(h.sdot0_res == 16298, "sdot4_zero matches sdot4(a, b, 0)");
    check(h.sdot0_neg == -42512, "sdot4_zero negative signed extremes");
    check(h.fdot_res == -30.5f, "fdot2_h2 exact");
    check(h.fdot_big == 130000.0f, "fdot2 FP32 accumulation > 65504");
    check(h.align_res == 0xCCDD1122u, "alignbyte(2)");
    check(h.bperm_res == 0xCC22AA44u, "byte_perm");
    check(h.lut_lo == 0x08030100u, "table16_perm_pair lo");
    check(h.lut_hi == 0x0F0A0E0Cu, "table16_perm_pair hi");

    const int8_t k_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int g = 0; g < 4; ++g) {
        int8_t got[4];
        std::memcpy(got, &h.iq4nl_vals[g], 4);
        for (int k = 0; k < 4; ++k) check(got[k] == k_iq4nl[g * 4 + k], "iq4nl_lut4 entry");
    }

    for (int i = 0; i < 16; ++i) {
        check(h.u4_h2[i] == static_cast<float>(i - 8), "u4_pair_to_h2u exact");
    }
    for (int i = 0; i < 256; ++i) {
        const float want = static_cast<float>(i - 128) / 128.0f;
        check(h.s8_h2[i] == want, "s8_pair_to_h2u_div128 exact");
    }

    uint32_t want_b0 = 0u, want_b1 = 0u;
    for (int l = 0; l < 32; ++l) {
        if ((l % 3) == 0) want_b0 |= (1u << l);
        if ((l % 5) == 1) want_b1 |= (1u << l);
    }
    for (int tid = 0; tid < 64; ++tid) {
        const int lane = tid & 31, half = tid >> 5;
        check(h.ballot_out[tid] == (half == 0 ? want_b0 : want_b1), "ballot32 wave64 isolation");
        check(h.xor1_out[tid]  == half * 1000 + (lane ^ 1)  + 1, "xor_i32<1>");
        check(h.xor2_out[tid]  == half * 1000 + (lane ^ 2)  + 1, "xor_i32<2>");
        check(h.xor4_out[tid]  == half * 1000 + (lane ^ 4)  + 1, "xor_i32<4>");
        check(h.xor8_out[tid]  == half * 1000 + (lane ^ 8)  + 1, "xor_i32<8>");
        check(h.xor16_out[tid] == half * 1000 + (lane ^ 16) + 1, "xor_i32<16>");

        auto exp_sum = [&](int W) {
            const int base = lane & ~(W - 1);
            float s = 0.0f;
            for (int k = 0; k < W; ++k) s += static_cast<float>(half * 100 + base + k + 1);
            return s;
        };
        check(h.sum4_out[tid]  == exp_sum(4),  "subwarp_sum<4>");
        check(h.sum8_out[tid]  == exp_sum(8),  "subwarp_sum<8>");
        check(h.sum16_out[tid] == exp_sum(16), "subwarp_sum<16>");
        check(h.sum32_out[tid] == exp_sum(32), "subwarp_sum<32>");
        check(h.max32_out[tid] == (half == 0 ? 65.0f : 500.0f), "wave32_max wave64 isolation");

        // Verify q8_warp_load4
        const int blk4 = half * 4 + (lane >> 3);
        const int sub4 = lane & 7;
        uint32_t exp_q4 = 0u;
        std::memcpy(&exp_q4, h_q8.data() + blk4 * 34 + 2 + sub4 * 4, 4);
        check(h.q8_w4_d[tid] == expected_d[blk4], "q8_warp_load4 d");
        check(h.q8_w4_q[tid] == exp_q4, "q8_warp_load4 q");

        // Verify q8_hw_load2
        const int blk2 = half * 4 + (lane >> 3);
        uint32_t exp_q2 = 0u;
        std::memcpy(&exp_q2, h_q8.data() + blk2 * 34 + 2 + sub4 * 4, 4);
        check(h.q8_h2_d[tid] == expected_d[blk2], "q8_hw_load2 d");
        check(h.q8_h2_q[tid] == exp_q2, "q8_hw_load2 q");
    }

    std::printf("test_primitives: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
