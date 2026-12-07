// tests/test_rocblas_table.cpp - Unit tests for gfx906::rocblas::SolutionTable (and optional live GPU dispatch).
#include "gfx906_kit/gfx906_rocblas.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#if defined(GFX906_KIT_WITH_ROCBLAS)
#include <cmath>
#include <vector>
#endif

int main() {
    using namespace gfx906::rocblas;
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // 1. Parse valid mixed f16c + f16o table with GFX906_ROCBLAS_TUNING_V1 header
    {
        const std::string text =
            "# comment\n"
            "GFX906_ROCBLAS_TUNING_V1 gfx906 5.6.0.test\n"
            "f16c 256 2048 256 2048 -605559643   # tuned\n"
            "f16c 256 2048 256 4096 default      # boundary\n"
            "f16c 256 2048 256 8192 -605559597\n"
            "f16o 256 2048 256 2048 -605557544\n";
        std::istringstream ss(text);
        SolutionTable tbl;
        std::string err;
        check(tbl.load_stream(ss, "gfx906", "5.6.0.test", err), "load valid mixed table");
        check(tbl.rows().size() == 4u, "row count == 4");
        check(tbl.tuned_count() == 3u, "tuned_count == 3");

        // Exact & nearest bucket lookup with compute-mode separation
        const auto* r1 = tbl.closest(256, 2048, 256, 2048, ComputeMode::F16);
        check(r1 && r1->tuned && r1->solution == -605559643, "f16c exact 2048");
        const auto* r2 = tbl.closest(256, 2048, 256, 2048, ComputeMode::F32);
        check(r2 && r2->tuned && r2->solution == -605557544, "f16o isolated from f16c");
        // Tie between 2048 and 4096 (t = 3072) picks smaller bucket (2048)
        const auto* r3 = tbl.closest(256, 2048, 256, 3072, ComputeMode::F16);
        check(r3 && r3->t_bucket == 2048 && r3->tuned, "tie picks smaller bucket");
        // Nearest to default boundary (t = 4000) returns tuned == false
        const auto* r4 = tbl.closest(256, 2048, 256, 4000, ComputeMode::F16);
        check(r4 && !r4->tuned && r4->t_bucket == 4096, "default boundary stops neighbors");
        // Nearest to 8192 (t = 7000)
        const auto* r5 = tbl.closest(256, 2048, 256, 7000, ComputeMode::F16);
        check(r5 && r5->tuned && r5->solution == -605559597, "nearest 8192");
        // Missing shape returns nullptr
        check(tbl.closest(512, 2048, 512, 2048, ComputeMode::F16) == nullptr, "unknown shape -> nullptr");
    }

    // 2. Accept STRATA_ROCBLAS_TUNING_V1 header for spoke interoperability
    {
        std::istringstream ss("STRATA_ROCBLAS_TUNING_V1 gfx906 5.6.0.test\nf16c 4 8192 4 4096 -605559573\n");
        SolutionTable tbl;
        std::string err;
        check(tbl.load_stream(ss, "gfx906", "5.6.0.test", err), "accept STRATA_ROCBLAS_TUNING_V1");
        check(tbl.tuned_count() == 1u, "strata header tuned_count == 1");
    }

    // 3. Reject arch mismatch, version mismatch, duplicate key, bad row type
    {
        SolutionTable tbl;
        std::string err;
        std::istringstream s1("GFX906_ROCBLAS_TUNING_V1 gfx1030 5.6.0.test\nf16c 4 8192 4 4096 -1\n");
        check(!tbl.load_stream(s1, "gfx906", "5.6.0.test", err), "reject arch mismatch");

        std::istringstream s2("GFX906_ROCBLAS_TUNING_V1 gfx906 5.5.0.old\nf16c 4 8192 4 4096 -1\n");
        check(!tbl.load_stream(s2, "gfx906", "5.6.0.test", err), "reject version mismatch");

        std::istringstream s3("GFX906_ROCBLAS_TUNING_V1 gfx906 5.6.0.test\nf16c 4 8192 4 4096 -1\nf16c 4 8192 4 4096 -2\n");
        check(!tbl.load_stream(s3, "gfx906", "5.6.0.test", err), "reject duplicate key");

        std::istringstream s4("GFX906_ROCBLAS_TUNING_V1 gfx906 5.6.0.test\nbf16 4 8192 4 4096 -1\n");
        check(!tbl.load_stream(s4, "gfx906", "5.6.0.test", err), "reject unknown row type");
    }

#if defined(GFX906_KIT_WITH_ROCBLAS)
    // 4. Optional live MI50 GPU check: query 1 real f16c solution via rocBLAS, write temp table, run F16OutDispatcher
    {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            std::string arch(prop.gcnArchName);
            if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
            char ver[128] = {0};
            rocblas_handle h = nullptr;
            if (rocblas_create_handle(&h) == rocblas_status_success &&
                rocblas_get_version_string(ver, sizeof ver) == rocblas_status_success) {
                const int N = 64, T = 64, K = 64, ldy = 64, ldc = 128;
                void *da = nullptr, *db = nullptr, *dc = nullptr;
                hipStream_t st = nullptr;
                check(hipStreamCreateWithFlags(&st, hipStreamNonBlocking) == hipSuccess, "hipStreamCreate");
                check(hipMalloc(&da, N * K * 2u) == hipSuccess, "hipMalloc da");
                check(hipMalloc(&db, T * K * 2u) == hipSuccess, "hipMalloc db");
                check(hipMalloc(&dc, T * ldc * 2u) == hipSuccess, "hipMalloc dc");
                check(hipMemset(da, 0, N * K * 2u) == hipSuccess, "hipMemset da");
                check(hipMemset(db, 0, T * K * 2u) == hipSuccess, "hipMemset db");
                check(hipMemset(dc, 0, T * ldc * 2u) == hipSuccess, "hipMemset dc");

                const uint16_t h1 = 0x3C00u, h0 = 0x0000u;
                rocblas_int cnt = 0;
                rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, N, T, K, &h1, da,
                                              rocblas_datatype_f16_r, K, db, rocblas_datatype_f16_r, K, &h0, dc,
                                              rocblas_datatype_f16_r, ldc, dc, rocblas_datatype_f16_r, ldc,
                                              rocblas_datatype_f16_r, rocblas_gemm_algo_solution_index, 0, nullptr, &cnt);
                if (cnt > 0) {
                    std::vector<rocblas_int> ids(static_cast<std::size_t>(cnt));
                    rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, N, T, K, &h1,
                                                  da, rocblas_datatype_f16_r, K, db, rocblas_datatype_f16_r, K, &h0, dc,
                                                  rocblas_datatype_f16_r, ldc, dc, rocblas_datatype_f16_r, ldc,
                                                  rocblas_datatype_f16_r, rocblas_gemm_algo_solution_index, 0,
                                                  ids.data(), &cnt);
                    const std::string tmp = "/tmp/gfx906_kit_test_rocblas.txt";
                    {
                        std::ofstream f(tmp);
                        f << "GFX906_ROCBLAS_TUNING_V1 " << arch << " " << ver << "\n";
                        f << "f16c " << N << " " << K << " " << ldy << " " << T << " " << ids[0] << "\n";
                    }
                    F16OutDispatcher disp;
                    std::string err;
                    check(disp.init(tmp, st, err), "F16OutDispatcher::init live GPU");
                    check(disp.try_gemm_tn(static_cast<const uint16_t*>(db), static_cast<const uint16_t*>(da), dc, T, N,
                                           K, ldy, ComputeMode::F16),
                          "F16OutDispatcher::try_gemm_tn f16c");
                    check(disp.tuned_launches() == 1u && disp.fallbacks() == 0u, "dispatcher stats");
                    check(hipStreamSynchronize(st) == hipSuccess, "hipStreamSynchronize");
                    std::remove(tmp.c_str());
                }
                (void) hipFree(da);
                (void) hipFree(db);
                (void) hipFree(dc);
                (void) hipStreamDestroy(st);
                rocblas_destroy_handle(h);
            }
        }
    }
#endif

    std::printf("test_rocblas_table: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
