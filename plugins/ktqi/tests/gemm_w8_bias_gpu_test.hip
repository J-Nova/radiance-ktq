// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* gemm_w8_bias_gpu_test.hip -- ktq_gemm_nt_w8_bias's device row (gemm_w8_bias.hip) at the Qwen3.8 vision tower's shapes.
 *
 *   gemm_w8_bias_gpu_test [--libr4d PATH/libr4d.so] [--bench]
 *
 * The device row gets the scratch its hook (gemm_w8_bias_scratch) asks for at each shape.
 * Check, each shape at group 0 (a scale a row) and 128, with and without the residual, several M (both tiles, M and K
 * tails): random codes in [-127, 127], bf16 scales, activation, bias and residual;
 *   1. up to 200 rows (the host row's time), the device row against the host row (gemm_w8_bias.cpp: the same decoded
 *      weight, k ascending in f32): every output within 2 bf16 ulps plus 1e-3 of its scale (|y|, plus |res| with the
 *      residual; the device sums in WMMA order);
 *   2. with --libr4d: the device row against libr4d's gemm_nt_bias row gemm_bf16_nt_bias_tiled (radiance's own tower
 *      GEMM) over the decoded bf16 weight, bit for bit. Below 65 rows radiance selects gemm_bf16_nt_bias_m64 instead,
 *      so those M are compared against the tiled row only (what this row reproduces).
 * --bench: mean of 50 launches after 5, int8 row vs libr4d's tiled bf16 row, at M = 256 .. 4096 (hipEvent timing). */
#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "gemm_w8_bias.h"
#include "rad_plugin.h"

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

namespace {

int failures = 0, checks = 0;

RadTensor tensor(void* data, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    int64_t acc = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = acc; acc *= t.shape[k]; }
    return t;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    HIPCHECK(hipMalloc(&d, h.size() * sizeof(T) + 64));
    HIPCHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

typedef int (*CountFn)(void);
typedef const RadKernelInfo* (*AtFn)(int);
const RadKernelInfo* g_r4d_tiled = nullptr;
void* g_scratch = nullptr;   /* the op's scratch, sized by its hook for the largest shape */
int64_t g_scratch_bytes = 0;

struct Shape { const char* name; int64_t N, K; const char* act; bool res; };

/* One launch of a row: the int8 op (w, ws) or libr4d's gemm_nt_bias (w only: the decoded bf16 weight). */
int run(RadLaunchFn fn, bool w8, int64_t M, int64_t N, int64_t K, int64_t group, const char* act, void* a, void* w,
        void* ws, void* bias, void* res, void* y, hipStream_t st) {
    RadParam p[6];
    int np = 0;
    p[np++] = RAD_INT("M", M);
    p[np++] = RAD_INT("N", N);
    p[np++] = RAD_INT("K", K);
    if (w8) p[np++] = RAD_INT("group", group);
    p[np++] = RAD_STR("dtype", "bf16");
    p[np++] = RAD_STR("act", act);
    RadTensor t[GW8_N_OPD];
    std::memset(t, 0, sizeof t);
    int i = 0;
    t[i++] = tensor(a, RAD_BF16, { M, K });
    if (w8) {
        t[i++] = tensor(w, RAD_I8, { N, K });
        const int64_t G = group ? (K + group - 1) / group : 1;
        t[i++] = tensor(ws, RAD_BF16, { N, G });
    } else {
        t[i++] = tensor(w, RAD_BF16, { N, K });
    }
    t[i++] = tensor(bias, RAD_BF16, { N });
    if (res) t[i] = tensor(res, RAD_BF16, { M, N });
    ++i;
    t[i++] = tensor(y, RAD_BF16, { M, N });
    RadArgs args{};
    args.t = t;
    args.n_t = i;
    args.p = p;
    args.n_p = np;
    if (w8) {
        const int64_t need = gemm_w8_bias_scratch(&args);
        if (need > g_scratch_bytes) { std::printf("scratch %lld > %lld\n", (long long)need, (long long)g_scratch_bytes); return RAD_E_INVAL; }
        args.scratch = need ? g_scratch : nullptr;
        args.scratch_bytes = need;
    }
    return fn(&args, (RadStream)st);
}

void check_shape(const Shape& s, int64_t M, int64_t group, std::mt19937& rng, hipStream_t st) {
    const int64_t N = s.N, K = s.K, G = group ? (K + group - 1) / group : 1;
    std::uniform_int_distribution<int> code(-127, 127);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> w((size_t)(N * K));
    std::vector<uint16_t> ws((size_t)(N * G)), a((size_t)(M * K)), bias((size_t)N), res((size_t)(M * N)), wd((size_t)(N * K));
    for (auto& v : w) v = (int8_t)code(rng);
    for (auto& v : ws) v = f2bf(0.02f * (0.5f + std::fabs(nd(rng))) / 127.f);
    for (auto& v : a) v = f2bf(nd(rng));
    for (auto& v : bias) v = f2bf(0.1f * nd(rng));
    for (auto& v : res) v = f2bf(nd(rng));
    const int64_t gs = group ? group : K;
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            wd[(size_t)(n * K + k)] = f2bf((float)w[(size_t)(n * K + k)] * bf2f(ws[(size_t)(n * G + k / gs)]));
    int8_t* dw = dev(w);
    uint16_t *dws = dev(ws), *da = dev(a), *db = dev(bias), *dwd = dev(wd);
    uint16_t* dres = s.res ? dev(res) : nullptr;
    uint16_t *y8 = nullptr, *yr = nullptr;
    HIPCHECK(hipMalloc(&y8, (size_t)(M * N) * 2));
    HIPCHECK(hipMalloc(&yr, (size_t)(M * N) * 2));
    /* the residual case writes in place, as the tower does (res == y): y starts as the residual */
    uint16_t* y8in = y8;
    if (s.res) {
        HIPCHECK(hipMemcpy(y8, res.data(), (size_t)(M * N) * 2, hipMemcpyHostToDevice));
        HIPCHECK(hipMemcpy(yr, res.data(), (size_t)(M * N) * 2, hipMemcpyHostToDevice));
    }
    int rc = run(gemm_w8_bias_device_launch, true, M, N, K, group, s.act, da, dw, dws, db, s.res ? y8in : nullptr, y8, st);
    HIPCHECK(hipStreamSynchronize(st));
    std::vector<uint16_t> hy((size_t)(M * N)), hr((size_t)(M * N)), hl((size_t)(M * N));
    HIPCHECK(hipMemcpy(hy.data(), y8, hy.size() * 2, hipMemcpyDeviceToHost));
    /* host row on host copies (in place over the residual too) */
    std::vector<uint16_t> hres = res;
    const bool host = M <= 200;
    if (host) {
        RadParam p[6] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", group),
                          RAD_STR("dtype", "bf16"), RAD_STR("act", s.act) };
        RadTensor t[GW8_N_OPD];
        std::memset(t, 0, sizeof t);
        t[GW8_A] = tensor(a.data(), RAD_BF16, { M, K });
        t[GW8_W] = tensor(w.data(), RAD_I8, { N, K });
        t[GW8_WS] = tensor(ws.data(), RAD_BF16, { N, G });
        t[GW8_BIAS] = tensor(bias.data(), RAD_BF16, { N });
        if (s.res) t[GW8_RES] = tensor(hres.data(), RAD_BF16, { M, N });
        t[GW8_Y] = tensor(s.res ? hres.data() : hr.data(), RAD_BF16, { M, N });
        RadArgs args{};
        args.t = t; args.n_t = GW8_N_OPD; args.p = p; args.n_p = 6;
        if (gemm_w8_bias_host_launch(&args, nullptr) != RAD_OK) { std::printf("FAIL host launch\n"); ++failures; }
        if (s.res) hr = hres;
    }
    double max_rel = 0;
    int64_t bad = host ? 0 : -1;
    for (size_t i = 0; host && i < hy.size(); ++i) {
        /* the scale is the output's and, with the residual, the residual's: res + act(.) can cancel to near zero,
         * leaving the one-ulp rounding differences of the larger terms */
        const float d = bf2f(hy[i]), r = bf2f(hr[i]), m = std::fabs(r) + (s.res ? std::fabs(bf2f(res[i])) : 0.f);
        const float tol = 2.f * m / 128.f + 1e-3f * (1.f + m);
        if (!(std::fabs(d - r) <= tol)) ++bad;
        max_rel = std::fmax(max_rel, std::fabs(d - r) / (std::fabs(r) + 1e-3));
    }
    checks += host;
    const bool ok1 = rc == RAD_OK && bad <= 0;
    if (!ok1) ++failures;
    bool ok2 = true;
    int64_t diff = -1;
    if (g_r4d_tiled) {
        const int rc2 = run(g_r4d_tiled->launch, false, M, N, K, 0, s.act, da, dwd, nullptr, db, s.res ? yr : nullptr, yr, st);
        HIPCHECK(hipStreamSynchronize(st));
        HIPCHECK(hipMemcpy(hl.data(), yr, hl.size() * 2, hipMemcpyDeviceToHost));
        diff = 0;
        for (size_t i = 0; i < hl.size(); ++i) diff += hl[i] != hy[i];
        ok2 = rc2 == RAD_OK && diff == 0;
        ++checks;
        if (!ok2) ++failures;
    }
    std::printf("%s %-12s M %5lld N %5lld K %5lld group %3lld %-9s res %d: vs host %lld out of tol (max rel %.2e)%s; vs libr4d tiled %lld differ  %s\n",
                ok1 && ok2 ? "ok  " : "FAIL", s.name, (long long)M, (long long)N, (long long)K, (long long)group, s.act,
                (int)s.res, (long long)bad, max_rel, rc == RAD_OK ? "" : " (launch refused)", (long long)diff,
                g_r4d_tiled ? "" : "(no --libr4d)");
    (void)hipFree(dw); (void)hipFree(dws); (void)hipFree(da); (void)hipFree(db); (void)hipFree(dwd);
    if (dres) (void)hipFree(dres);
    (void)hipFree(y8); (void)hipFree(yr);
}

void bench(const Shape& s, int64_t M, int64_t group, hipStream_t st) {
    const int64_t N = s.N, K = s.K, G = group ? (K + group - 1) / group : 1;
    std::vector<int8_t> w((size_t)(N * K), 3);
    std::vector<uint16_t> ws((size_t)(N * G), f2bf(1e-3f)), a((size_t)(M * K), f2bf(0.5f)), bias((size_t)N, 0),
        wd((size_t)(N * K), f2bf(3e-3f)), y((size_t)(M * N), 0);
    int8_t* dw = dev(w);
    uint16_t *dws = dev(ws), *da = dev(a), *db = dev(bias), *dwd = dev(wd), *dy = dev(y);
    hipEvent_t e0, e1;
    HIPCHECK(hipEventCreate(&e0));
    HIPCHECK(hipEventCreate(&e1));
    float ms[2] = { 0, 0 };
    for (int pass = 0; pass < 2; ++pass) {
        const bool w8 = pass == 0;
        if (!w8 && !g_r4d_tiled) break;
        RadLaunchFn fn = w8 ? gemm_w8_bias_device_launch : g_r4d_tiled->launch;
        for (int i = 0; i < 5; ++i) run(fn, w8, M, N, K, group, s.act, da, w8 ? (void*)dw : (void*)dwd, dws, db, s.res ? dy : nullptr, dy, st);
        HIPCHECK(hipEventRecord(e0, st));
        for (int i = 0; i < 50; ++i) run(fn, w8, M, N, K, group, s.act, da, w8 ? (void*)dw : (void*)dwd, dws, db, s.res ? dy : nullptr, dy, st);
        HIPCHECK(hipEventRecord(e1, st));
        HIPCHECK(hipEventSynchronize(e1));
        HIPCHECK(hipEventElapsedTime(&ms[pass], e0, e1));
        ms[pass] /= 50;
    }
    std::printf("bench %-12s M %5lld N %5lld K %5lld group %3lld: int8 %.4f ms, libr4d bf16 %.4f ms, ratio %.3f\n", s.name,
                (long long)M, (long long)N, (long long)K, (long long)group, ms[0], ms[1], ms[1] > 0 ? ms[0] / ms[1] : 0.0);
    (void)hipFree(dw); (void)hipFree(dws); (void)hipFree(da); (void)hipFree(db); (void)hipFree(dwd); (void)hipFree(dy);
}

}  // namespace

int main(int argc, char** argv) {
    const char* r4d = nullptr;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--libr4d") && i + 1 < argc) r4d = argv[++i];
        else if (!std::strcmp(argv[i], "--bench")) do_bench = true;
    }
    if (r4d) {
        void* h = dlopen(r4d, RTLD_NOW | RTLD_LOCAL);
        if (!h) { std::printf("cannot load %s: %s\n", r4d, dlerror()); return 2; }
        auto cnt = (CountFn)dlsym(h, "rad_kernel_count");
        auto at = (AtFn)dlsym(h, "rad_kernel_at");
        typedef int (*OpenFn)(void);
        auto open = (OpenFn)dlsym(h, "rad_plugin_open");
        if (open && open() != RAD_OK) { std::printf("%s: rad_plugin_open refused\n", r4d); return 2; }
        for (int i = 0; cnt && at && i < cnt(); ++i)
            if (!std::strcmp(at(i)->name, "gemm_bf16_nt_bias_tiled")) g_r4d_tiled = at(i);
        if (!g_r4d_tiled) { std::printf("%s has no gemm_bf16_nt_bias_tiled row\n", r4d); return 2; }
    }
    hipStream_t st;
    HIPCHECK(hipStreamCreate(&st));
    g_scratch_bytes = 5120LL * 4608 * 2;
    HIPCHECK(hipMalloc(&g_scratch, (size_t)g_scratch_bytes));
    /* Qwen3.8's tower: width 1152, ff 4304, patch 3 x 2 x 16 x 16 = 1536, merger 4 x 1152 = 4608 -> 5120 */
    const Shape shapes[] = {
        { "patch",      1152, 1536, "none",      false },
        { "qkv",        3456, 1152, "none",      false },
        { "proj",       1152, 1152, "none",      true },
        { "fc1",        4304, 1152, "gelu_tanh", false },
        { "fc2",        1152, 4304, "none",      true },
        { "merger.fc1", 4608, 4608, "gelu",      false },
        { "merger.fc2", 5120, 4608, "none",      false },
    };
    std::mt19937 rng(371);
    const int64_t Ms[] = { 1, 37, 64, 200, 1000, 4096 };
    for (const Shape& s : shapes)
        for (int64_t M : Ms)
            for (int64_t group : { (int64_t)0, (int64_t)128 }) {
                check_shape(s, M, group, rng, st);
            }
    if (do_bench)
        for (const Shape& s : shapes)
            for (int64_t M : { (int64_t)256, (int64_t)1024, (int64_t)4096 })
                for (int64_t group : { (int64_t)0, (int64_t)128 }) bench(s, s.name[0] == 'm' ? M / 4 : M, group, st);
    std::printf("%s: %d checks, %d failures\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
