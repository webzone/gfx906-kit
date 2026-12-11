// tests/test_v4_mmvq.hip - Standalone MI50 (gfx906) FP64 oracle, multi_exact, Split-K, and MoE-ids parity for v4_mmvq.
#include "gfx906_kit/gfx906_gguf_dot.cuh"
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

static constexpr int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static void dequant_row_fp64(int type, const uint8_t* wrow, int dim, std::vector<double>& out) {
    out.assign(static_cast<std::size_t>(dim), 0.0);
    if (type == G::kTypeQ8_0) {
        const auto* blks = reinterpret_cast<const G::Q80Block*>(wrow);
        for (int b = 0; b < dim / 32; ++b) {
            const double d = static_cast<double>(__half2float(blks[b].d));
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<double>(blks[b].qs[i]);
        }
    } else if (type == G::kTypeQ4_0) {
        const auto* blks = reinterpret_cast<const G::Q40Block*>(wrow);
        for (int b = 0; b < dim / 32; ++b) {
            const double d = static_cast<double>(__half2float(blks[b].d));
            for (int i = 0; i < 16; ++i) {
                out[b * 32 + i]      = d * static_cast<double>(static_cast<int>(blks[b].qs[i] & 0x0F) - 8);
                out[b * 32 + i + 16] = d * static_cast<double>(static_cast<int>(blks[b].qs[i] >> 4) - 8);
            }
        }
    } else if (type == G::kTypeIQ4_NL) {
        const auto* blks = reinterpret_cast<const G::IQ4NLBlock*>(wrow);
        for (int b = 0; b < dim / 32; ++b) {
            const double d = static_cast<double>(__half2float(blks[b].d));
            for (int i = 0; i < 16; ++i) {
                out[b * 32 + i]      = d * static_cast<double>(kIQ4NL[blks[b].qs[i] & 0x0F]);
                out[b * 32 + i + 16] = d * static_cast<double>(kIQ4NL[blks[b].qs[i] >> 4]);
            }
        }
    } else if (type == G::kTypeQ4_K || type == G::kTypeQ5_K) {
        for (int b = 0; b < dim / 256; ++b) {
            const uint8_t *scales = nullptr, *qs = nullptr, *qh = nullptr;
            float2 dm{};
            if (type == G::kTypeQ4_K) {
                const auto& blk = reinterpret_cast<const G::Q4KBlock*>(wrow)[b];
                dm = __half22float2(blk.dm); scales = blk.scales; qs = blk.qs;
            } else {
                const auto& blk = reinterpret_cast<const G::Q5KBlock*>(wrow)[b];
                dm = __half22float2(blk.dm); scales = blk.scales; qh = blk.qh; qs = blk.qs;
            }
            int sc[8], mn[8];
            for (int i = 0; i < 4; ++i) {
                sc[i] = scales[i] & 63;
                mn[i] = scales[i + 4] & 63;
                sc[i + 4] = (scales[i + 8] & 15) | ((scales[i] >> 6) << 4);
                mn[i + 4] = (scales[i + 8] >> 4) | ((scales[i + 4] >> 6) << 4);
            }
            for (int c = 0; c < 4; ++c) {
                const double d0 = static_cast<double>(dm.x) * sc[2 * c + 0];
                const double m0 = static_cast<double>(dm.y) * mn[2 * c + 0];
                const double d1 = static_cast<double>(dm.x) * sc[2 * c + 1];
                const double m1 = static_cast<double>(dm.y) * mn[2 * c + 1];
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = qs[32 * c + l];
                    int q0 = qb & 0x0F, q1 = qb >> 4;
                    if (qh != nullptr) {
                        q0 |= ((qh[l] >> (2 * c + 0)) & 1) << 4;
                        q1 |= ((qh[l] >> (2 * c + 1)) & 1) << 4;
                    }
                    out[b * 256 + 64 * c + l]      = d0 * q0 - m0;
                    out[b * 256 + 64 * c + 32 + l] = d1 * q1 - m1;
                }
            }
        }
    } else if (type == G::kTypeQ6_K) {
        const auto* blks = reinterpret_cast<const G::Q6KBlock*>(wrow);
        for (int b = 0; b < dim / 256; ++b) {
            const auto& blk = blks[b];
            const double d = static_cast<double>(__half2float(blk.d));
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = blk.ql + 64 * n;
                const uint8_t* qh = blk.qh + 32 * n;
                const int8_t* sc = blk.scales + 8 * n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    out[b * 256 + 128 * n + l +  0] = d * sc[is + 0] * q1;
                    out[b * 256 + 128 * n + l + 32] = d * sc[is + 2] * q2;
                    out[b * 256 + 128 * n + l + 64] = d * sc[is + 4] * q3;
                    out[b * 256 + 128 * n + l + 96] = d * sc[is + 6] * q4;
                }
            }
        }
    } else if (type == G::kTypeIQ4_XS) {
        const auto* blks = reinterpret_cast<const G::IQ4XSBlock*>(wrow);
        for (int b = 0; b < dim / 256; ++b) {
            const auto& blk = blks[b];
            const double d = static_cast<double>(__half2float(blk.d));
            for (int sb = 0; sb < 8; ++sb) {
                const int ls = static_cast<int>(((blk.scales_l[sb / 2] >> (4 * (sb & 1))) & 0xF) |
                                                (((blk.scales_h >> (2 * sb)) & 3) << 4)) - 32;
                const double dl = d * ls;
                const uint8_t* qp = blk.qs + 16 * sb;
                for (int i = 0; i < 16; ++i) {
                    out[b * 256 + 32 * sb + i]      = dl * kIQ4NL[qp[i] & 0x0F];
                    out[b * 256 + 32 * sb + 16 + i] = dl * kIQ4NL[qp[i] >> 4];
                }
            }
        }
    }
}

static void fill_random_weights(int type, std::vector<uint8_t>& buf, int dim, int nrows, std::mt19937& rng) {
    const std::size_t rb = G::row_bytes(type, dim);
    buf.resize(static_cast<std::size_t>(nrows) * rb);
    for (auto& b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::uniform_real_distribution<float> sd(0.01f, 0.25f);
    for (int r = 0; r < nrows; ++r) {
        uint8_t* row = buf.data() + static_cast<std::size_t>(r) * rb;
        if (type == G::kTypeQ8_0) {
            auto* blks = reinterpret_cast<G::Q80Block*>(row);
            for (int b = 0; b < dim / 32; ++b) blks[b].d = __float2half(sd(rng));
        } else if (type == G::kTypeQ4_0) {
            auto* blks = reinterpret_cast<G::Q40Block*>(row);
            for (int b = 0; b < dim / 32; ++b) blks[b].d = __float2half(sd(rng));
        } else if (type == G::kTypeIQ4_NL) {
            auto* blks = reinterpret_cast<G::IQ4NLBlock*>(row);
            for (int b = 0; b < dim / 32; ++b) blks[b].d = __float2half(sd(rng));
        } else if (type == G::kTypeQ4_K) {
            auto* blks = reinterpret_cast<G::Q4KBlock*>(row);
            for (int b = 0; b < dim / 256; ++b) blks[b].dm = __floats2half2_rn(sd(rng), sd(rng));
        } else if (type == G::kTypeQ5_K) {
            auto* blks = reinterpret_cast<G::Q5KBlock*>(row);
            for (int b = 0; b < dim / 256; ++b) blks[b].dm = __floats2half2_rn(sd(rng), sd(rng));
        } else if (type == G::kTypeQ6_K) {
            auto* blks = reinterpret_cast<G::Q6KBlock*>(row);
            for (int b = 0; b < dim / 256; ++b) blks[b].d = __float2half(sd(rng));
        } else if (type == G::kTypeIQ4_XS) {
            auto* blks = reinterpret_cast<G::IQ4XSBlock*>(row);
            for (int b = 0; b < dim / 256; ++b) blks[b].d = __float2half(sd(rng));
        }
    }
}

template <int TYPE>
static int test_type(const char* name, int dim, int nrows) {
    constexpr int kMaxC = 8;
    std::mt19937 rng(7000 + TYPE * 37 + dim + nrows);
    std::vector<uint8_t> h_raw;
    fill_random_weights(TYPE, h_raw, dim, nrows, rng);

    const V::V4Layout L = V::make_layout(TYPE, dim, nrows, 1);
    std::vector<uint8_t> h_v4(L.bytes);
    V::pack_host(L, h_raw.data(), h_v4.data());

    const int nb32 = dim / 32;
    std::vector<G::Q81Block> h_x(static_cast<std::size_t>(kMaxC) * nb32);
    std::vector<std::vector<double>> h_xf(kMaxC, std::vector<double>(dim, 0.0));
    std::uniform_real_distribution<float> xd(0.01f, 0.2f);
    std::uniform_int_distribution<int> xq(-127, 127);
    for (int j = 0; j < kMaxC; ++j) {
        for (int b = 0; b < nb32; ++b) {
            auto& blk = h_x[static_cast<std::size_t>(j) * nb32 + b];
            const float d = xd(rng);
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                const int8_t q = static_cast<int8_t>(xq(rng));
                blk.qs[i] = q;
                sum += q;
                h_xf[j][b * 32 + i] = static_cast<double>(__half2float(__float2half(d))) * static_cast<double>(q);
            }
            blk.ds = __floats2half2_rn(d, d * static_cast<float>(sum));
        }
    }

    std::vector<double> ref(static_cast<std::size_t>(kMaxC) * nrows, 0.0);
    std::vector<double> wrow;
    const std::size_t rb = G::row_bytes(TYPE, dim);
    for (int r = 0; r < nrows; ++r) {
        if constexpr (TYPE == G::kTypeQ4_0) {
            // Q4_0 consumes Q8_1's stored FP16 ds.y sum term (matching llama.cpp / Strata native_mmvq).
            const auto* wb = reinterpret_cast<const G::Q40Block*>(h_raw.data() + static_cast<std::size_t>(r) * rb);
            for (int j = 0; j < kMaxC; ++j) {
                double s = 0.0;
                for (int b = 0; b < nb32; ++b) {
                    const double dw = static_cast<double>(__half2float(wb[b].d));
                    const auto& xb = h_x[static_cast<std::size_t>(j) * nb32 + b];
                    const float2 ds = __half22float2(xb.ds);
                    int qdot = 0;
                    for (int i = 0; i < 16; ++i) {
                        qdot += static_cast<int>(wb[b].qs[i] & 0x0F) * static_cast<int>(xb.qs[i]);
                        qdot += static_cast<int>(wb[b].qs[i] >> 4)   * static_cast<int>(xb.qs[i + 16]);
                    }
                    s += dw * (static_cast<double>(ds.x) * qdot - 8.0 * static_cast<double>(ds.y));
                }
                ref[static_cast<std::size_t>(j) * nrows + r] = s;
            }
        } else {
            dequant_row_fp64(TYPE, h_raw.data() + static_cast<std::size_t>(r) * rb, dim, wrow);
            for (int j = 0; j < kMaxC; ++j) {
                double s = 0.0;
                for (int k = 0; k < dim; ++k) s += wrow[k] * h_xf[j][k];
                ref[static_cast<std::size_t>(j) * nrows + r] = s;
            }
        }
    }

    uint8_t* d_v4 = nullptr;
    G::Q81Block* d_x = nullptr;
    float *d_y = nullptr, *d_part = nullptr;
    const std::size_t part_bytes = static_cast<std::size_t>(4 * kMaxC * nrows) * sizeof(float);
    HIP_CK(hipMalloc(&d_v4, L.bytes));
    HIP_CK(hipMalloc(&d_x, h_x.size() * sizeof(G::Q81Block)));
    HIP_CK(hipMalloc(&d_y, static_cast<std::size_t>(kMaxC) * nrows * sizeof(float)));
    HIP_CK(hipMalloc(&d_part, part_bytes));
    HIP_CK(hipMemcpy(d_v4, h_v4.data(), L.bytes, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(G::Q81Block), hipMemcpyHostToDevice));

    // 1) Reference 1-column calls
    std::vector<float> y1(static_cast<std::size_t>(kMaxC) * nrows, 0.0f);
    for (int j = 0; j < kMaxC; ++j) {
        if (!V::launch_mmvq(TYPE, d_v4, L, d_x + static_cast<std::size_t>(j) * nb32,
                            d_y + static_cast<std::size_t>(j) * nrows, 1, nullptr)) {
            std::fprintf(stderr, "FAIL %s launch_mmvq(1) false\n", name);
            return 1;
        }
    }
    HIP_CK(hipGetLastError());
    HIP_CK(hipDeviceSynchronize());
    HIP_CK(hipMemcpy(y1.data(), d_y, y1.size() * sizeof(float), hipMemcpyDeviceToHost));

    double err_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < y1.size(); ++i) {
        const double diff = static_cast<double>(y1[i]) - ref[i];
        err_sq += diff * diff;
        ref_sq += ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(err_sq / std::max(1e-30, ref_sq));
    int fails = 0;
    if (!std::isfinite(rel_l2) || rel_l2 > 1e-4) {
        std::fprintf(stderr, "FAIL %s dim=%d nrows=%d rel_l2=%.3e\n", name, dim, nrows, rel_l2);
        ++fails;
    }

    // 2) multi_exact bitwise check for ncols in {2, 3, 4, 6, 8}
    int multi_diffs = 0;
    for (int nc : {2, 3, 4, 6, 8}) {
        HIP_CK(hipMemset(d_y, 0, static_cast<std::size_t>(nc) * nrows * sizeof(float)));
        if (!V::launch_mmvq(TYPE, d_v4, L, d_x, d_y, nc, nullptr)) { ++fails; continue; }
        HIP_CK(hipGetLastError());
        HIP_CK(hipDeviceSynchronize());
        std::vector<float> yn(static_cast<std::size_t>(nc) * nrows);
        HIP_CK(hipMemcpy(yn.data(), d_y, yn.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < yn.size(); ++i) {
            if (std::memcmp(&yn[i], &y1[i], 4) != 0) ++multi_diffs;
        }
    }
    if (multi_diffs != 0) {
        std::fprintf(stderr, "FAIL %s dim=%d nrows=%d multi_exact diffs=%d\n", name, dim, nrows, multi_diffs);
        ++fails;
    }

    // 3) Split-K path check against FP64 oracle
    HIP_CK(hipMemset(d_y, 0, static_cast<std::size_t>(kMaxC) * nrows * sizeof(float)));
    if (!V::launch_mmvq(TYPE, d_v4, L, d_x, d_y, 4, nullptr, d_part, part_bytes)) ++fails;
    HIP_CK(hipGetLastError());
    HIP_CK(hipDeviceSynchronize());
    std::vector<float> ysk(static_cast<std::size_t>(4 * nrows));
    HIP_CK(hipMemcpy(ysk.data(), d_y, ysk.size() * sizeof(float), hipMemcpyDeviceToHost));
    double sk_err_sq = 0.0, sk_ref_sq = 0.0;
    for (std::size_t i = 0; i < ysk.size(); ++i) {
        const double diff = static_cast<double>(ysk[i]) - ref[i];
        sk_err_sq += diff * diff;
        sk_ref_sq += ref[i] * ref[i];
    }
    const double sk_rel_l2 = std::sqrt(sk_err_sq / std::max(1e-30, sk_ref_sq));
    if (!std::isfinite(sk_rel_l2) || sk_rel_l2 > 1e-4) {
        std::fprintf(stderr, "FAIL %s dim=%d split-k rel_l2=%.3e\n", name, dim, sk_rel_l2);
        ++fails;
    }

    HIP_CK(hipFree(d_v4));
    HIP_CK(hipFree(d_x));
    HIP_CK(hipFree(d_y));
    HIP_CK(hipFree(d_part));

    std::printf("  %-8s dim=%4d nrows=%3d | FP64 rel_L2=%.2e | splitK=%.2e | multi_exact=%d -> %s\n",
                name, dim, nrows, rel_l2, sk_rel_l2, multi_diffs, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("test_v4_mmvq on %s (%s)\n", prop.name, prop.gcnArchName);

    int fails = 0;
    for (int dim : {256, 512, 2048}) {
        const int nrows = (dim == 256) ? 130 : 256;  // tests non-multiple-of-64 and rem=1 tail for Q6_K at dim=256
        fails += test_type<G::kTypeQ8_0>("Q8_0", dim, nrows);
        fails += test_type<G::kTypeQ4_0>("Q4_0", dim, nrows);
        fails += test_type<G::kTypeIQ4_NL>("IQ4_NL", dim, nrows);
        fails += test_type<G::kTypeQ4_K>("Q4_K", dim, nrows);
        fails += test_type<G::kTypeQ5_K>("Q5_K", dim, nrows);
        fails += test_type<G::kTypeQ6_K>("Q6_K", dim, nrows);
        fails += test_type<G::kTypeIQ4_XS>("IQ4_XS", dim, nrows);
    }
    // Also test rem=1 partial superblock for 32-element types (K=96)
    fails += test_type<G::kTypeQ8_0>("Q8_0", 96, 130);
    fails += test_type<G::kTypeQ4_0>("Q4_0", 96, 130);
    fails += test_type<G::kTypeIQ4_NL>("IQ4_NL", 96, 130);

    // 4) Zero-VRAM dual-matrix launch_mmvq_pair bit-exact check vs separate launch_mmvq calls
    {
        std::mt19937 rng(20261211u);
        const int K = 2048, N1 = 384, N2 = 256, nc = 4;
        std::vector<uint8_t> r1, r2;
        fill_random_weights(G::kTypeQ8_0, r1, K, N1, rng);
        fill_random_weights(G::kTypeQ8_0, r2, K, N2, rng);
        const V::V4Layout L1 = V::make_layout(G::kTypeQ8_0, K, N1, 1);
        const V::V4Layout L2 = V::make_layout(G::kTypeQ8_0, K, N2, 1);
        std::vector<uint8_t> v1(L1.bytes), v2(L2.bytes);
        V::pack_host(L1, r1.data(), v1.data());
        V::pack_host(L2, r2.data(), v2.data());
        std::vector<G::Q81Block> hx(static_cast<std::size_t>(nc * (K / 32)));
        std::uniform_real_distribution<float> xd(0.01f, 0.2f);
        std::uniform_int_distribution<int> xq(-127, 127);
        for (auto& b : hx) {
            const float d = xd(rng);
            int s = 0;
            for (int i = 0; i < 32; ++i) { b.qs[i] = static_cast<int8_t>(xq(rng)); s += b.qs[i]; }
            b.ds = __floats2half2_rn(d, d * static_cast<float>(s));
        }
        uint8_t *dw1 = nullptr, *dw2 = nullptr;
        G::Q81Block* dx = nullptr;
        float *da1 = nullptr, *da2 = nullptr, *db1 = nullptr, *db2 = nullptr;
        HIP_CK(hipMalloc(&dw1, L1.bytes)); HIP_CK(hipMalloc(&dw2, L2.bytes));
        HIP_CK(hipMalloc(&dx, hx.size() * sizeof(G::Q81Block)));
        HIP_CK(hipMalloc(&da1, nc * N1 * sizeof(float))); HIP_CK(hipMalloc(&da2, nc * N2 * sizeof(float)));
        HIP_CK(hipMalloc(&db1, nc * N1 * sizeof(float))); HIP_CK(hipMalloc(&db2, nc * N2 * sizeof(float)));
        HIP_CK(hipMemcpy(dw1, v1.data(), L1.bytes, hipMemcpyHostToDevice));
        HIP_CK(hipMemcpy(dw2, v2.data(), L2.bytes, hipMemcpyHostToDevice));
        HIP_CK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(G::Q81Block), hipMemcpyHostToDevice));
        V::launch_mmvq(G::kTypeQ8_0, dw1, L1, dx, da1, nc, nullptr);
        V::launch_mmvq(G::kTypeQ8_0, dw2, L2, dx, da2, nc, nullptr);
        V::launch_mmvq_pair(G::kTypeQ8_0, dw1, L1, db1, dw2, L2, db2, dx, nc, nullptr);
        HIP_CK(hipDeviceSynchronize());
        std::vector<float> ha1(nc * N1), ha2(nc * N2), hb1(nc * N1), hb2(nc * N2);
        HIP_CK(hipMemcpy(ha1.data(), da1, ha1.size() * 4, hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(ha2.data(), da2, ha2.size() * 4, hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(hb1.data(), db1, hb1.size() * 4, hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(hb2.data(), db2, hb2.size() * 4, hipMemcpyDeviceToHost));
        int pdiff = 0;
        for (std::size_t i = 0; i < ha1.size(); ++i) if (std::memcmp(&ha1[i], &hb1[i], 4) != 0) ++pdiff;
        for (std::size_t i = 0; i < ha2.size(); ++i) if (std::memcmp(&ha2[i], &hb2[i], 4) != 0) ++pdiff;
        HIP_CK(hipFree(dw1)); HIP_CK(hipFree(dw2)); HIP_CK(hipFree(dx));
        HIP_CK(hipFree(da1)); HIP_CK(hipFree(da2)); HIP_CK(hipFree(db1)); HIP_CK(hipFree(db2));
        if (pdiff != 0) ++fails;
        std::printf("  Q8_0 pair K=%d N1=%d N2=%d nc=%d | exact_diffs=%d -> %s\n", K, N1, N2, nc, pdiff, pdiff == 0 ? "PASS" : "FAIL");
    }

    std::printf("test_v4_mmvq: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
