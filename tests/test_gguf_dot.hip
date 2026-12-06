// tests/test_gguf_dot.hip - Standalone MI50 (gfx906) FP64 oracle + multi_exact parity for all 7 GGUF formats.
#include "gfx906_kit/gfx906_gguf_dot.cuh"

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

static constexpr int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Independent host FP64 dequantizer for each GGUF block format.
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
            const uint8_t* scales = nullptr;
            const uint8_t* qs = nullptr;
            const uint8_t* qh = nullptr;
            float2 dm{};
            if (type == G::kTypeQ4_K) {
                const auto& blk = reinterpret_cast<const G::Q4KBlock*>(wrow)[b];
                dm = __half22float2(blk.dm);
                scales = blk.scales;
                qs = blk.qs;
            } else {
                const auto& blk = reinterpret_cast<const G::Q5KBlock*>(wrow)[b];
                dm = __half22float2(blk.dm);
                scales = blk.scales;
                qh = blk.qh;
                qs = blk.qs;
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
                    int q0 = qb & 0x0F;
                    int q1 = qb >> 4;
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
    std::mt19937 rng(1000 + TYPE * 31 + dim);
    std::vector<uint8_t> h_w;
    fill_random_weights(TYPE, h_w, dim, nrows, rng);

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

    // Host FP64 oracle for all (row, col)
    std::vector<double> ref(static_cast<std::size_t>(kMaxC) * nrows, 0.0);
    std::vector<double> wrow;
    const std::size_t rb = G::row_bytes(TYPE, dim);
    for (int r = 0; r < nrows; ++r) {
        dequant_row_fp64(TYPE, h_w.data() + static_cast<std::size_t>(r) * rb, dim, wrow);
        for (int j = 0; j < kMaxC; ++j) {
            double s = 0.0;
            for (int k = 0; k < dim; ++k) s += wrow[k] * h_xf[j][k];
            ref[static_cast<std::size_t>(j) * nrows + r] = s;
        }
    }

    uint8_t* d_w = nullptr;
    G::Q81Block* d_x = nullptr;
    float* d_y = nullptr;
    HIP_CK(hipMalloc(&d_w, h_w.size()));
    HIP_CK(hipMalloc(&d_x, h_x.size() * sizeof(G::Q81Block)));
    HIP_CK(hipMalloc(&d_y, static_cast<std::size_t>(kMaxC) * nrows * sizeof(float)));
    HIP_CK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(G::Q81Block), hipMemcpyHostToDevice));

    // Reference 1-column calls for multi_exact bitwise check
    std::vector<float> y1(static_cast<std::size_t>(kMaxC) * nrows, 0.0f);
    for (int j = 0; j < kMaxC; ++j) {
        const bool ok = G::launch_mmvq<TYPE>(d_w, d_x + static_cast<std::size_t>(j) * nb32,
                                             d_y + static_cast<std::size_t>(j) * nrows, dim, nrows, 1, 240, nullptr);
        if (!ok) { std::fprintf(stderr, "FAIL %s dim=%d launch(1) returned false\n", name, dim); return 1; }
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
        std::fprintf(stderr, "FAIL %s dim=%d rel_l2=%.3e\n", name, dim, rel_l2);
        ++fails;
    }

    int multi_diffs = 0;
    for (int nc : {2, 4, 8}) {
        HIP_CK(hipMemset(d_y, 0, static_cast<std::size_t>(nc) * nrows * sizeof(float)));
        const bool ok = G::launch_mmvq<TYPE>(d_w, d_x, d_y, dim, nrows, nc, 240, nullptr);
        if (!ok) { ++fails; continue; }
        HIP_CK(hipGetLastError());
        HIP_CK(hipDeviceSynchronize());
        std::vector<float> yn(static_cast<std::size_t>(nc) * nrows);
        HIP_CK(hipMemcpy(yn.data(), d_y, yn.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < yn.size(); ++i) {
            if (std::memcmp(&yn[i], &y1[i], 4) != 0) ++multi_diffs;
        }
    }
    if (multi_diffs != 0) {
        std::fprintf(stderr, "FAIL %s dim=%d multi_exact diffs=%d\n", name, dim, multi_diffs);
        ++fails;
    }

    HIP_CK(hipFree(d_w));
    HIP_CK(hipFree(d_x));
    HIP_CK(hipFree(d_y));
    std::printf("  %-8s dim=%4d nrows=%3d | FP64 rel_L2=%.2e | multi_exact diffs=%d -> %s\n",
                name, dim, nrows, rel_l2, multi_diffs, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("test_gguf_dot on %s (%s)\n", prop.name, prop.gcnArchName);

    int fails = 0;
    for (int dim : {512, 2560}) {
        fails += test_type<G::kTypeQ8_0>("Q8_0", dim, 192);
        fails += test_type<G::kTypeQ4_0>("Q4_0", dim, 192);
        fails += test_type<G::kTypeIQ4_NL>("IQ4_NL", dim, 192);
        fails += test_type<G::kTypeQ4_K>("Q4_K", dim, 192);
        fails += test_type<G::kTypeQ5_K>("Q5_K", dim, 192);
        fails += test_type<G::kTypeQ6_K>("Q6_K", dim, 192);
        fails += test_type<G::kTypeIQ4_XS>("IQ4_XS", dim, 192);
    }
    std::printf("test_gguf_dot: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
