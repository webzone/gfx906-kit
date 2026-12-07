// tools/rocblas_f16c_tuner.cpp - Standalone MI50 (gfx906) rocBLAS f16c / f16o solution-table calibrator.
//
// Enumerates rocBLAS Tensile solutions for each TN FP16-in / FP16-out (ldc = 2 * ldy halves) GEMM shape,
// verifies padding canaries, numerical accuracy (rel_l2 / max_abs vs default), and odd smaller-T neighbor
// acceptance, then emits a GFX906_ROCBLAS_TUNING_V1 table readable by gfx906::rocblas::SolutionTable.
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                                                 \
    do {                                                                                                \
        const hipError_t _e = (call);                                                                   \
        if (_e != hipSuccess) {                                                                         \
            std::fprintf(stderr, "HIP %s:%d: %s: %s\n", __FILE__, __LINE__, #call,                      \
                         hipGetErrorString(_e));                                                        \
            std::exit(2);                                                                               \
        }                                                                                               \
    } while (0)

#define RB_CHECK(call)                                                                                  \
    do {                                                                                                \
        const rocblas_status _e = (call);                                                               \
        if (_e != rocblas_status_success) {                                                             \
            std::fprintf(stderr, "rocBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int) _e);\
            std::exit(2);                                                                               \
        }                                                                                               \
    } while (0)

struct Buffer {
    void* p = nullptr;
    explicit Buffer(std::size_t bytes) { if (bytes) HIP_CHECK(hipMalloc(&p, bytes)); }
    ~Buffer() { if (p) (void) hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Shape { int t, n, k, ldy; };
struct Options {
    std::vector<Shape> shapes;
    std::vector<int> tokens{256, 512, 1024, 2048, 4096, 8192, 16384};
    std::string preset = "qwen4";
    std::string tuning_out;
    double min_gain = 1.03;
    bool explicit_shapes = false;
    bool f16_compute = true;   // default f16 on MI50 (26.8 TFLOPS peak); pass --compute f32 for FP32 acc
};

struct Err { double rel_l2 = 0, max_abs = 0; bool finite = true, ok = true; std::size_t padding_writes = 0; };
struct Row { Shape s; bool tuned; int solution; float default_ms, best_ms; };

constexpr int WARMUPS = 2, REPS = 3, TOP = 8;
constexpr uint16_t CANARY = 0x7BFFu;

// Portable IEEE-754 float32 <-> float16 bit conversion (compiles with plain host GCC/Clang as well as hipcc)
uint16_t f16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    mant += 0x00001000u;
    if (mant & 0x00800000u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}
float f16_value(uint16_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x8000u) << 16;
    const uint32_t exp = (b >> 10) & 0x1Fu;
    uint32_t mant = b & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = -14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<std::string> csv(const std::string& s) {
    std::vector<std::string> out;
    std::size_t b = 0;
    for (;;) {
        const std::size_t p = s.find(',', b);
        out.push_back(s.substr(b, p == std::string::npos ? p : p - b));
        if (p == std::string::npos) return out;
        b = p + 1;
    }
}

int positive(const std::string& s, const char* label) {
    char* e = nullptr;
    const long v = std::strtol(s.c_str(), &e, 10);
    if (s.empty() || !e || *e || v < 1 || v > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "invalid %s: %s\n", label, s.c_str());
        std::exit(2);
    }
    return static_cast<int>(v);
}

void usage(const char* prog) {
    std::printf("Usage: %s [--compute f16|f32] [--preset qwen4|qwen38] [--case T,N,K,ldy]... "
                "[--tokens T1,T2,...] [--min-gain 1.03] [--tuning-out PATH]\n", prog);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing option value\n"); std::exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else if (a == "--case") {
            const auto f = csv(next());
            if (f.size() != 4) { std::fprintf(stderr, "--case expects T,N,K,ldy\n"); std::exit(2); }
            const Shape s{positive(f[0], "T"), positive(f[1], "N"), positive(f[2], "K"), positive(f[3], "ldy")};
            if (s.ldy < s.n) { std::fprintf(stderr, "ldy must be >= N\n"); std::exit(2); }
            o.shapes.push_back(s);
            o.explicit_shapes = true;
        } else if (a == "--tokens") {
            o.tokens.clear();
            for (const auto& x : csv(next())) o.tokens.push_back(positive(x, "token bucket"));
        } else if (a == "--preset") {
            o.preset = next();
        } else if (a == "--compute") {
            const std::string c = next();
            if (c == "f16") o.f16_compute = true;
            else if (c == "f32") o.f16_compute = false;
            else { std::fprintf(stderr, "invalid --compute (f16|f32): %s\n", c.c_str()); std::exit(2); }
        } else if (a == "--min-gain") {
            o.min_gain = std::max(1.0, std::atof(next().c_str()));
        } else if (a == "--tuning-out") {
            o.tuning_out = next();
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            usage(argv[0]);
            std::exit(2);
        }
    }
    if (!o.explicit_shapes) {
        if (o.preset == "qwen4") {
            const int nkl[][3] = {{8192, 2048, 8192}, {4096, 2048, 4096}, {2048, 4096, 2048}, {2048, 2048, 2048},
                                  {2048, 512, 2048},  {512, 2048, 512},   {256, 2048, 256},   {128, 2048, 128},
                                  {32, 2048, 64},     {256, 8192, 256},   {8192, 256, 8192},  {4, 8192, 4}};
            for (const auto& p : nkl) {
                for (int t : o.tokens) {
                    if (p[1] == 8192 && t > 4096) continue;
                    o.shapes.push_back({t, p[0], p[1], p[2]});
                }
            }
        } else if (o.preset == "qwen38") {
            const int nkl[][3] = {{10240, 2560, 10240}, {12288, 2560, 12288}, {6144, 2560, 6144}, {2560, 6144, 2560},
                                  {2560, 640, 2560},    {2560, 2560, 2560},   {640, 2560, 640},   {512, 2560, 512},
                                  {128, 2560, 128},     {48, 2560, 96},       {320, 10240, 320},  {10240, 320, 10240},
                                  {4, 10240, 4}};
            for (const auto& p : nkl) for (int t : o.tokens) o.shapes.push_back({t, p[0], p[1], p[2]});
        } else {
            std::fprintf(stderr, "unknown preset (qwen4|qwen38): %s\n", o.preset.c_str());
            std::exit(2);
        }
    }
    return o;
}

float time_ms(hipStream_t stream, hipEvent_t a, hipEvent_t b, const std::function<rocblas_status()>& fn, int reps,
              bool& ok) {
    HIP_CHECK(hipEventRecord(a, stream));
    for (int i = 0; i < reps; ++i) {
        if (fn() != rocblas_status_success) { ok = false; return 0.0f; }
    }
    HIP_CHECK(hipEventRecord(b, stream));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ok = true;
    return ms / reps;
}

Err compare(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, const Shape& s) {
    Err e;
    long double d2 = 0.0L, r2 = 0.0L;
    float max_ref = 0.0f;
    const std::size_t ldc = static_cast<std::size_t>(s.ldy) * 2u;
    for (int col = 0; col < s.t; ++col) {
        for (int row = 0; row < s.n; ++row) {
            const float r = f16_value(ref[col * ldc + row]);
            const float g = f16_value(got[col * ldc + row]);
            if (!std::isfinite(r) || !std::isfinite(g)) { e.finite = false; continue; }
            const double d = static_cast<double>(g) - r;
            d2 += static_cast<long double>(d) * d;
            r2 += static_cast<long double>(r) * r;
            e.max_abs = std::max(e.max_abs, std::abs(d));
            max_ref = std::max(max_ref, std::abs(r));
        }
        for (std::size_t row = static_cast<std::size_t>(s.n); row < ldc; ++row) {
            if (got[col * ldc + row] != CANARY) ++e.padding_writes;
        }
    }
    e.rel_l2 = std::sqrt(static_cast<double>(d2 / std::max(r2, 1e-300L)));
    const float ulp = std::ldexp(1.0f, static_cast<int>(std::floor(std::log2(std::max(max_ref, 1e-30f)))) - 10);
    e.ok = e.finite && e.padding_writes == 0 && e.rel_l2 <= 2e-3 && e.max_abs <= 4.0 * ulp;
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    const Options o = parse_args(argc, argv);
    rocblas_handle h = nullptr;
    RB_CHECK(rocblas_create_handle(&h));
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    RB_CHECK(rocblas_set_stream(h, stream));
    char ver[128] = {0};
    RB_CHECK(rocblas_get_version_string(ver, sizeof ver));
    int dev = 0;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    std::string arch(prop.gcnArchName);
    if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
    std::printf("meta device_arch=%s rocblas_version=%s compute=%s shapes=%zu min_gain=%.3f\n",
                arch.c_str(), ver, o.f16_compute ? "f16c" : "f16o", o.shapes.size(), o.min_gain);

    hipEvent_t ea = nullptr, eb = nullptr;
    HIP_CHECK(hipEventCreate(&ea));
    HIP_CHECK(hipEventCreate(&eb));

    std::vector<Row> rows;
    for (std::size_t ci = 0; ci < o.shapes.size(); ++ci) {
        const Shape& s = o.shapes[ci];
        const std::size_t na = static_cast<std::size_t>(s.n) * s.k;
        const std::size_t nb = static_cast<std::size_t>(s.t) * s.k;
        const std::size_t ldc = static_cast<std::size_t>(s.ldy) * 2u;
        const std::size_t nc = ldc * static_cast<std::size_t>(s.t);
        std::vector<uint16_t> ha(na), hb(nb), canary(nc, CANARY);
        std::mt19937 rng(0x5A17C3u + static_cast<uint32_t>(ci) * 0x10001u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& x : ha) x = f16_bits(dist(rng));
        for (auto& x : hb) x = f16_bits(dist(rng));
        Buffer da(na * 2u), db(nb * 2u), dc(nc * 2u);
        HIP_CHECK(hipMemcpy(da.p, ha.data(), na * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db.p, hb.data(), nb * 2u, hipMemcpyHostToDevice));

        const float f1 = 1.0f, f0 = 0.0f;
        const uint16_t h1 = 0x3C00u, h0 = 0x0000u;
        const void* alpha_p = o.f16_compute ? static_cast<const void*>(&h1) : static_cast<const void*>(&f1);
        const void* beta_p = o.f16_compute ? static_cast<const void*>(&h0) : static_cast<const void*>(&f0);
        const rocblas_datatype cdt = o.f16_compute ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;

        auto gemm = [&](rocblas_gemm_algo algo, int32_t sol) {
            return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k, alpha_p,
                                   da.p, rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k, beta_p, dc.p,
                                   rocblas_datatype_f16_r, static_cast<int>(ldc), dc.p, rocblas_datatype_f16_r,
                                   static_cast<int>(ldc), cdt, algo, sol, 0);
        };
        bool ok = true;
        HIP_CHECK(hipMemcpy(dc.p, canary.data(), nc * 2u, hipMemcpyHostToDevice));
        for (int w = 0; w < WARMUPS; ++w) RB_CHECK(gemm(rocblas_gemm_algo_standard, 0));
        const float def_ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0); }, REPS, ok);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> ref(nc);
        HIP_CHECK(hipMemcpy(ref.data(), dc.p, nc * 2u, hipMemcpyDeviceToHost));

        rocblas_int count = 0;
        auto get_sols = [&](rocblas_int* list, rocblas_int* n) {
            return rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k,
                                                 alpha_p, da.p, rocblas_datatype_f16_r, s.k, db.p,
                                                 rocblas_datatype_f16_r, s.k, beta_p, dc.p, rocblas_datatype_f16_r,
                                                 static_cast<int>(ldc), dc.p, rocblas_datatype_f16_r,
                                                 static_cast<int>(ldc), cdt, rocblas_gemm_algo_solution_index, 0, list,
                                                 n);
        };
        if (get_sols(nullptr, &count) != rocblas_status_success || count <= 0) {
            rows.push_back({s, false, 0, def_ms, def_ms});
            continue;
        }
        std::vector<rocblas_int> ids(static_cast<std::size_t>(count));
        RB_CHECK(get_sols(ids.data(), &count));
        std::vector<std::pair<float, rocblas_int>> quick;
        for (rocblas_int id : ids) {
            if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) continue;
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, 1, ok);
            if (ok) quick.push_back({ms, id});
        }
        std::sort(quick.begin(), quick.end());

        rocblas_int best = 0;
        float best_ms = std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < quick.size() && i < static_cast<std::size_t>(TOP); ++i) {
            const rocblas_int id = quick[i].second;
            HIP_CHECK(hipMemcpy(dc.p, canary.data(), nc * 2u, hipMemcpyHostToDevice));
            ok = true;
            for (int w = 0; w < WARMUPS; ++w) {
                if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) { ok = false; break; }
            }
            if (!ok) continue;
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, REPS, ok);
            if (!ok) continue;
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint16_t> got(nc);
            HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * 2u, hipMemcpyDeviceToHost));
            Err e = compare(ref, got, s);
            bool neighbors_ok = true;
            for (int tn : {s.t - 1, s.t - 37, s.t - 63, s.t / 2 + 1}) {
                if (tn < 1) continue;
                const rocblas_status st = rocblas_gemm_ex(
                    h, rocblas_operation_transpose, rocblas_operation_none, s.n, tn, s.k, alpha_p, da.p,
                    rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k, beta_p, dc.p,
                    rocblas_datatype_f16_r, static_cast<int>(ldc), dc.p, rocblas_datatype_f16_r, static_cast<int>(ldc),
                    cdt, rocblas_gemm_algo_solution_index, id, 0);
                if (st != rocblas_status_success) { neighbors_ok = false; break; }
            }
            HIP_CHECK(hipDeviceSynchronize());
            if (e.ok && neighbors_ok && ms < best_ms) { best = id; best_ms = ms; }
        }
        if (std::isfinite(best_ms) && def_ms / best_ms >= o.min_gain) {
            std::printf("best T=%d N=%d K=%d ldy=%d sol=%d %.4f ms -> %.4f ms (%.2fx)\n",
                        s.t, s.n, s.k, s.ldy, static_cast<int>(best), def_ms, best_ms, def_ms / best_ms);
            rows.push_back({s, true, static_cast<int>(best), def_ms, best_ms});
        } else {
            std::printf("keep_default T=%d N=%d K=%d ldy=%d (%.4f ms)\n", s.t, s.n, s.k, s.ldy, def_ms);
            rows.push_back({s, false, 0, def_ms, best_ms});
        }
    }

    if (!o.tuning_out.empty()) {
        std::ofstream f(o.tuning_out);
        if (!f) { std::fprintf(stderr, "cannot write %s\n", o.tuning_out.c_str()); return 2; }
        const char* rtype = o.f16_compute ? "f16c" : "f16o";
        f << "# gfx906-kit rocBLAS solution table (valid only for this arch and exact rocBLAS build)\n";
        f << "# rows: type N K ldy T solution   (f16c: FP16 compute; f16o: FP32 compute)\n";
        f << "GFX906_ROCBLAS_TUNING_V1 " << arch << " " << ver << "\n";
        std::size_t tuned = 0;
        for (const auto& r : rows) {
            f << rtype << " " << r.s.n << " " << r.s.k << " " << r.s.ldy << " " << r.s.t << " ";
            if (r.tuned) { f << r.solution << "   # " << r.default_ms << " ms -> " << r.best_ms << " ms\n"; ++tuned; }
            else f << "default   # " << r.default_ms << " ms\n";
        }
        std::printf("wrote %zu rows (%zu tuned) to %s\n", rows.size(), tuned, o.tuning_out.c_str());
    }

    HIP_CHECK(hipEventDestroy(ea));
    HIP_CHECK(hipEventDestroy(eb));
    HIP_CHECK(hipStreamDestroy(stream));
    RB_CHECK(rocblas_destroy_handle(h));
    return 0;
}
