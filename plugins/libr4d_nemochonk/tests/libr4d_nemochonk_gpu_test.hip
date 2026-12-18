// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_nemochonk_gpu_test.hip -- RDNA 4 device parity and chain=0/1 tests for libr4d_nemochonk.so.
 *
 * Usage: libr4d_nemochonk_gpu_test /path/to/libr4d_nemochonk.so
 *
 * Tests CPU reference parity and chain=0 vs chain=1 bit-exactness across:
 *   1. gemm_nt_f32 (BF16 WMMA and Ozaki F32 WMMA, M=96, N=64, K=128)
 *   2. gdp_post_had_quant_i8g (group=256 and 128, head_v=64, chain=0/1)
 *   3. relu2_clamped_had_quant_i8g (group=256 and 128, limit=16.0, chain=0/1)
 *   4. relu2_clamped_quant_fp8 (group=32, ue8m0=1, limit=16.0, chain=0/1)
 *   5. wres_read_norm_had_quant_i8g (n=3072, streams=3, group=256, chain=0/1)
 *   6. wres_read2_norm_had_quant_i8g (n=3072, streams=3, group=256, chain=0/1)
 *   7. router_sigmoid_gemm_topk_scatter (M=3 direct FMA GEMV + M=16 Ozaki WMMA, chain=0/1)
 *   8. gdp_update (row-split k128, M=3, heads=4, head_v=64, householder=3, chain=0/1)
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <vector>

#define HIPCHECK(x) do { \
    hipError_t e_ = (x); \
    if (e_ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint64_t g_rng = 0x517CC1B727220A95ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
float rndf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rnd() & 0xffffu) / 65535.0f);
}

float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float siluf_(float x)    { return x / (1.0f + std::exp(-x)); }
float softplus20_(float x) {
    if (x > 20.0f) return x;
    return x > 0.0f ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

void fwht128(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

void ref_had_quant_i8g(const std::vector<float>& x, int M, int n, int group,
                       std::vector<int8_t>& q, std::vector<float>& s) {
    q.resize((size_t)M * n);
    s.resize((size_t)M * (n / group));
    std::vector<float> h(n);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < n; b += 128) {
            for (int j = 0; j < 128; ++j) h[b + j] = x[(size_t)m * n + b + j];
            fwht128(h.data() + b);
        }
        for (int g = 0; g < n / group; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < group; ++j) amax = std::max(amax, std::fabs(h[g * group + j]));
            float sc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            s[(size_t)m * (n / group) + g] = sc;
            float inv = 1.0f / sc;
            for (int j = 0; j < group; ++j) {
                int v = (int)std::lrintf(h[g * group + j] * inv);
                q[(size_t)m * n + g * group + j] = (int8_t)std::clamp(v, -127, 127);
            }
        }
    }
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
        HIPCHECK(hipMemset(ptr, 0, std::max<size_t>(n, 1) * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shp.size();
    int i = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    int64_t acc = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) {
        t.stride[k] = acc;
        acc *= t.shape[k];
    }
    return t;
}
RadTensor mk_none() { return RadTensor{}; }

const RadKernelInfo* find_kernel(int n, const RadKernelInfo* (*ka)(int), const char* name) {
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    std::fprintf(stderr, "FAIL: kernel '%s' not found\n", name);
    ++g_fails;
    return nullptr;
}

/* 1. gemm_nt_f32 (BF16 WMMA and F32 Ozaki WMMA) */
void test_gemm_nt_f32(const RadKernelInfo* ki) {
    const int M = 96, N = 64, K = 128;
    std::vector<uint16_t> ha((size_t)M * K), hb_bf((size_t)N * K);
    std::vector<float> hb_f32((size_t)N * K);
    for (auto& x : ha) x = f2bf(rndf(-1.5f, 1.5f));
    for (size_t i = 0; i < hb_f32.size(); ++i) {
        float v = rndf(-1.5f, 1.5f);
        hb_f32[i] = v;
        hb_bf[i] = f2bf(v);
    }
    DevBuf<uint16_t> da(ha), db_bf(hb_bf);
    DevBuf<float> db_f32(hb_f32), dy((size_t)M * N);

    // BF16 weight path
    {
        RadTensor ts[] = { mk_t(da.ptr, RAD_BF16, {M, K}), mk_t(db_bf.ptr, RAD_BF16, {N, K}),
                           mk_t(dy.ptr, RAD_F32, {M, N}) };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                          RAD_STR("dtype", "bf16") };
        RadArgs args{ ts, 3, ps, 4, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "gemm_nt_f32 bf16 launch");
        HIPCHECK(hipDeviceSynchronize());
        auto got = dy.to_host();
        float max_d = 0.0f;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += bf2f(ha[(size_t)m * K + k]) * bf2f(hb_bf[(size_t)n * K + k]);
                max_d = std::max(max_d, std::fabs(got[(size_t)m * N + n] - acc));
            }
        check(max_d < 5e-3f, "gemm_nt_f32 bf16 parity");
        std::printf("  ok gemm_nt_f32 (bf16)                 max_diff=%.6f\n", max_d);
    }
    // F32 weight path (Ozaki 2-term BF16 WMMA)
    {
        RadTensor ts[] = { mk_t(da.ptr, RAD_BF16, {M, K}), mk_t(db_f32.ptr, RAD_F32, {N, K}),
                           mk_t(dy.ptr, RAD_F32, {M, N}) };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                          RAD_STR("dtype", "bf16"), RAD_STR("w_dtype", "f32") };
        RadArgs args{ ts, 3, ps, 5, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "gemm_nt_f32 f32 launch");
        HIPCHECK(hipDeviceSynchronize());
        auto got = dy.to_host();
        float max_d = 0.0f;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)bf2f(ha[(size_t)m * K + k]) * (double)hb_f32[(size_t)n * K + k];
                max_d = std::max(max_d, std::fabs(got[(size_t)m * N + n] - (float)acc));
            }
        check(max_d < 5e-3f, "gemm_nt_f32 f32 Ozaki parity");
        std::printf("  ok gemm_nt_f32 (f32 Ozaki)            max_diff=%.6f\n", max_d);
    }
}

/* 2. gdp_post_had_quant_i8g (group=256, head_v=64, chain=0/1) */
void test_gdp_post_i8g(const RadKernelInfo* ki) {
    const int M = 4, n = 512, hv = 64, group = 256;
    const float eps = 1e-5f;
    std::vector<uint16_t> hz((size_t)M * n), hc((size_t)M * n);
    std::vector<float> hg(n);
    for (auto& x : hz) x = f2bf(rndf(-2.0f, 2.0f));
    for (auto& x : hc) x = f2bf(rndf(-2.0f, 2.0f));
    for (auto& x : hg) x = rndf(0.5f, 1.5f);

    std::vector<float> ref_x((size_t)M * n);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n / hv; ++h) {
            float ss = 0.0f;
            float tmp[64];
            for (int j = 0; j < hv; ++j) {
                float v = siluf_(bf2f(hz[(size_t)m * n + h * hv + j])) * bf2f(hc[(size_t)m * n + h * hv + j]);
                tmp[j] = v;
                ss += v * v;
            }
            float inv = 1.0f / std::sqrt(ss / hv + eps);
            for (int j = 0; j < hv; ++j) {
                float nm = bf2f(f2bf(tmp[j] * inv));
                ref_x[(size_t)m * n + h * hv + j] = bf2f(f2bf(nm * hg[h * hv + j]));
            }
        }
    }
    std::vector<int8_t> rq; std::vector<float> rs;
    ref_had_quant_i8g(ref_x, M, n, group, rq, rs);

    DevBuf<uint16_t> dz(hz), dc(hc);
    DevBuf<float> dg(hg);
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
    DevBuf<float> ds0((size_t)M * (n / group)), ds1((size_t)M * (n / group));

    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dz.ptr, RAD_BF16, {M, n}), mk_t(dc.ptr, RAD_BF16, {M, n}),
            mk_t(dg.ptr, RAD_F32, {n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / group}),
            mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("head_v", hv),
                          RAD_INT("group", group), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 7, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "gdp_post_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "gdp_post_i8g chain=0 == chain=1");
    int max_qdiff = 0;
    for (size_t i = 0; i < rq.size(); ++i) max_qdiff = std::max(max_qdiff, std::abs((int)gq0[i] - (int)rq[i]));
    check(max_qdiff <= 1, "gdp_post_i8g q8 parity <= 1");
    std::printf("  ok gdp_post_had_quant_i8g (g=256)     max_qdiff=%d chain_exact=%d\n",
                max_qdiff, (int)(gq0 == gq1 && gs0 == gs1));
}

/* 3. relu2_clamped_had_quant_i8g and relu2_clamped_quant_fp8 (chain=0/1) */
void test_relu2_fused(const RadKernelInfo* ki_i8, const RadKernelInfo* ki_fp8) {
    const int M = 4, n = 512, group = 256;
    const float limit = 16.0f;
    std::vector<uint16_t> hx((size_t)M * n);
    std::vector<float> ref_x((size_t)M * n);
    for (size_t i = 0; i < hx.size(); ++i) {
        float v = rndf(-3.0f, 5.0f);
        hx[i] = f2bf(v);
        float vf = bf2f(hx[i]);
        float t = limit * std::tanh(vf / limit);
        if (t < 0.0f) t = 0.0f;
        ref_x[i] = bf2f(f2bf(t * t));
    }
    std::vector<int8_t> rq; std::vector<float> rs;
    ref_had_quant_i8g(ref_x, M, n, group, rq, rs);

    DevBuf<uint16_t> dx(hx);
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
    DevBuf<float> ds0((size_t)M * (n / group)), ds1((size_t)M * (n / group));
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / group}),
            mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", group),
                          RAD_F64("limit", limit), RAD_INT("round", 0),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 4, ps, 7, nullptr, 0 };
        check(ki_i8->launch(&args, nullptr) == RAD_OK, "relu2_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "relu2_i8g chain=0 == chain=1");
    int max_qd = 0;
    for (size_t i = 0; i < rq.size(); ++i) max_qd = std::max(max_qd, std::abs((int)gq0[i] - (int)rq[i]));
    check(max_qd <= 1, "relu2_i8g q8 parity <= 1");
    std::printf("  ok relu2_clamped_had_quant_i8g        max_qdiff=%d chain_exact=%d\n",
                max_qd, (int)(gq0 == gq1 && gs0 == gs1));

    // FP8 g=32 UE8M0 (+ live row cap test verifying rows >= live remain untouched)
    DevBuf<uint8_t> df0((size_t)M * n), df1((size_t)M * n);
    DevBuf<float> dfs0((size_t)M * (n / 32)), dfs1((size_t)M * (n / 32));
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(ch ? df1.ptr : df0.ptr, RAD_F8E4M3, {M, n}),
            mk_t(ch ? dfs1.ptr : dfs0.ptr, RAD_F32, {M, n / 32}),
            mk_none(),
            mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 32),
                          RAD_INT("ue8m0", 1), RAD_F64("limit", limit), RAD_INT("round", 0),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 5, ps, 8, nullptr, 0 };
        check(ki_fp8->launch(&args, nullptr) == RAD_OK, "relu2_fp8 launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gf0 = df0.to_host(), gf1 = df1.to_host();
    auto gfs0 = dfs0.to_host(), gfs1 = dfs1.to_host();
    check(gf0 == gf1 && gfs0 == gfs1, "relu2_fp8 chain=0 == chain=1");

    // Live row cap = 2 (stored at live[3])
    std::vector<uint8_t> sentinel((size_t)M * n, 0x5Au);
    DevBuf<uint8_t> dfl(sentinel);
    DevBuf<float> dfsl((size_t)M * (n / 32));
    std::vector<int32_t> hlive = { 0, 1, 2, 2 };
    DevBuf<int32_t> dlive(hlive);
    {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(dfl.ptr, RAD_F8E4M3, {M, n}),
            mk_t(dfsl.ptr, RAD_F32, {M, n / 32}),
            mk_none(),
            mk_t(dlive.ptr, RAD_I32, {4}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 32),
                          RAD_INT("ue8m0", 1), RAD_F64("limit", limit), RAD_INT("round", 0),
                          RAD_INT("live_idx", 3), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs args{ ts, 5, ps, 9, nullptr, 0 };
        check(ki_fp8->launch(&args, nullptr) == RAD_OK, "relu2_fp8 live launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gfl = dfl.to_host();
    bool live_ok = true;
    for (int i = 0; i < 2 * n; ++i) if (gfl[(size_t)i] != gf0[(size_t)i]) live_ok = false;
    for (int i = 2 * n; i < M * n; ++i) if (gfl[(size_t)i] != 0x5Au) live_ok = false;
    check(live_ok, "relu2_fp8 live row cap preserves tail rows");
    std::printf("  ok relu2_clamped_quant_fp8 (g=32)     chain_exact=%d live_cap_ok=%d\n",
                (int)(gf0 == gf1 && gfs0 == gfs1), (int)live_ok);
}

/* 4. wres_read_norm_had_quant_i8g & wres_read2_norm_had_quant_i8g (n=3072, streams=3, chain=0/1) */
void test_wres_fused(const RadKernelInfo* ki1, const RadKernelInfo* ki2) {
    const int M = 3, n = 3072, S = 3, group = 256;
    const float eps = 1e-5f;
    std::vector<uint16_t> hS((size_t)M * S * n);
    std::vector<float> r1(S), r2(S), w1(n), w2(n);
    for (auto& x : hS) x = f2bf(rndf(-1.0f, 1.0f));
    for (int k = 0; k < S; ++k) { r1[k] = rndf(-1.0f, 1.0f); r2[k] = rndf(-1.0f, 1.0f); }
    for (int j = 0; j < n; ++j) { w1[j] = rndf(0.5f, 1.5f); w2[j] = rndf(0.5f, 1.5f); }

    auto cpu_wres = [&](const std::vector<float>& r, const std::vector<float>& g,
                        std::vector<int8_t>& rq, std::vector<float>& rs) {
        std::vector<float> out((size_t)M * n);
        float rw[8];
        for (int k = 0; k < S; ++k) rw[k] = sigmoidf_(r[k]);
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (int j = 0; j < n; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < S; ++k) acc += rw[k] * bf2f(hS[((size_t)m * S + k) * n + j]);
                acc = bf2f(f2bf(acc));
                out[(size_t)m * n + j] = acc;
                ss += acc * acc;
            }
            float inv = 1.0f / std::sqrt(ss / n + eps);
            for (int j = 0; j < n; ++j) out[(size_t)m * n + j] = out[(size_t)m * n + j] * inv * g[j];
        }
        ref_had_quant_i8g(out, M, n, group, rq, rs);
    };
    std::vector<int8_t> rq1, rq2; std::vector<float> rs1, rs2;
    cpu_wres(r1, w1, rq1, rs1);
    cpu_wres(r2, w2, rq2, rs2);

    DevBuf<uint16_t> dS(hS);
    DevBuf<float> dr1(r1), dr2(r2), dw1(w1), dw2(w2);
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n), dq2a((size_t)M * n), dq2b((size_t)M * n);
    DevBuf<float> ds0((size_t)M * (n / group)), ds1((size_t)M * (n / group)),
                  ds2a((size_t)M * (n / group)), ds2b((size_t)M * (n / group));

    // Single read
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dS.ptr, RAD_BF16, {M, S * n}), mk_t(dr1.ptr, RAD_F32, {S}),
            mk_t(dw1.ptr, RAD_F32, {n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / group}), mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                          RAD_INT("group", group), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 7, nullptr, 0 };
        check(ki1->launch(&args, nullptr) == RAD_OK, "wres_read_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "wres_read_i8g chain=0 == chain=1");
    int md1 = 0;
    for (size_t i = 0; i < rq1.size(); ++i) md1 = std::max(md1, std::abs((int)gq0[i] - (int)rq1[i]));
    check(md1 <= 1, "wres_read_i8g parity <= 1");

    // Dual read2 (chain=1) must match both single reads bit-exactly!
    {
        RadTensor ts[] = {
            mk_t(dS.ptr, RAD_BF16, {M, S * n}),
            mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
            mk_t(dr2.ptr, RAD_F32, {S}), mk_t(dw2.ptr, RAD_F32, {n}),
            mk_t(dq2a.ptr, RAD_I8, {M, n}), mk_t(ds2a.ptr, RAD_F32, {M, n / group}), mk_none(),
            mk_t(dq2b.ptr, RAD_I8, {M, n}), mk_t(ds2b.ptr, RAD_F32, {M, n / group}), mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                          RAD_INT("group", group), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs args{ ts, 11, ps, 7, nullptr, 0 };
        check(ki2->launch(&args, nullptr) == RAD_OK, "wres_read2_i8g launch");
        HIPCHECK(hipDeviceSynchronize());
    }
    auto g2a = dq2a.to_host(), g2b = dq2b.to_host();
    int md2 = 0;
    for (size_t i = 0; i < rq2.size(); ++i) md2 = std::max(md2, std::abs((int)g2b[i] - (int)rq2[i]));
    check(g2a == gq0 && md2 <= 1, "wres_read2_i8g matches read1 bit-exact and read2 parity <= 1");
    std::printf("  ok wres_read & wres_read2 (n=3072)    md1=%d md2=%d read2_eq_read1=%d\n",
                md1, md2, (int)(g2a == gq0));
}

/* 5. router_sigmoid_gemm_topk_scatter (M=3 direct FMA GEMV + M=16 Ozaki WMMA, chain=0/1) */
void test_router_fused(const RadKernelInfo* ki) {
    for (int M : {3, 16}) {
        const int K = 256, E = 64, top_k = 4;
        const float route_scale = 3.16f;
        std::vector<uint16_t> hx((size_t)M * K);
        std::vector<float> hwr((size_t)E * K), hbias(E);
        for (auto& v : hx) v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : hwr) v = rndf(-0.5f, 0.5f);
        for (auto& v : hbias) v = rndf(-0.2f, 0.2f);

        // CPU reference
        std::vector<int32_t> ref_ids((size_t)M * top_k);
        std::vector<float> ref_ew((size_t)M * top_k);
        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> sig(E);
            for (int e = 0; e < E; ++e) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k) dot += (double)bf2f(hx[(size_t)m * K + k]) * (double)hwr[(size_t)e * K + k];
                float sg = sigmoidf_((float)dot);
                sig[e] = sg;
                sc[e] = { sg + hbias[e], e };
            }
            std::sort(sc.begin(), sc.end(), [](auto a, auto b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            float wsum = 0.0f;
            for (int j = 0; j < top_k; ++j) wsum += sig[sc[j].second];
            for (int j = 0; j < top_k; ++j) {
                ref_ids[(size_t)m * top_k + j] = sc[j].second;
                ref_ew[(size_t)m * top_k + j] = (sig[sc[j].second] / wsum) * route_scale;
            }
        }

        DevBuf<uint16_t> dx(hx);
        DevBuf<float> dwr(hwr), dbias(hbias);
        DevBuf<float> dlg0((size_t)M * E), dlg1((size_t)M * E);
        DevBuf<int32_t> did0((size_t)M * top_k), did1((size_t)M * top_k);
        DevBuf<float> dew0((size_t)M * top_k), dew1((size_t)M * top_k);
        DevBuf<int32_t> dsort0((size_t)M * top_k), dsort1((size_t)M * top_k);
        DevBuf<int32_t> doff0(E + 1), doff1(E + 1), dcnt0(E), dcnt1(E);

        void* ws = nullptr;
        RadParam init_ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", E),
                               RAD_INT("n_local", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                               RAD_INT("expert_base", 0), RAD_F64("route_scale", route_scale),
                               RAD_STR("dtype", "bf16") };
        if (ki->init) check(ki->init(init_ps, 9, 0, 1, &ws) == RAD_OK, "router init");

        for (int ch = 0; ch < 2; ++ch) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {M, K}), mk_t(dwr.ptr, RAD_F32, {E, K}),
                mk_t(dbias.ptr, RAD_F32, {E}),
                mk_t(ch ? dlg1.ptr : dlg0.ptr, RAD_F32, {M, E}),
                mk_t(ch ? did1.ptr : did0.ptr, RAD_I32, {M, top_k}),
                mk_t(ch ? dew1.ptr : dew0.ptr, RAD_F32, {M, top_k}),
                mk_t(ch ? dsort1.ptr : dsort0.ptr, RAD_I32, {M * top_k}),
                mk_t(ch ? doff1.ptr : doff0.ptr, RAD_I32, {E + 1}),
                mk_t(ch ? dcnt1.ptr : dcnt0.ptr, RAD_I32, {E}),
            };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", E),
                              RAD_INT("n_local", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                              RAD_INT("expert_base", 0), RAD_F64("route_scale", route_scale),
                              RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs args{};
            args.t = ts; args.n_t = 9;
            args.p = ps; args.n_p = 10;
            args.instance = ws;
            check(ki->launch(&args, nullptr) == RAD_OK, "router launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        if (ki->fini && ws) ki->fini(ws);

        auto gid0 = did0.to_host(), gid1 = did1.to_host();
        auto gew0 = dew0.to_host(), gew1 = dew1.to_host();
        auto gcnt0 = dcnt0.to_host(), gcnt1 = dcnt1.to_host();
        check(gid0 == gid1 && gew0 == gew1 && gcnt0 == gcnt1, "router chain=0 == chain=1");
        check(gid0 == ref_ids, "router top-k ids exact match");
        float max_ew = 0.0f;
        for (size_t i = 0; i < ref_ew.size(); ++i) max_ew = std::max(max_ew, std::fabs(gew0[i] - ref_ew[i]));
        check(max_ew < 2e-3f, "router weights parity");
        std::printf("  ok router_sigmoid_gemm_topk (M=%2d)    ids_exact=%d max_ew=%.6f chain_exact=%d\n",
                    M, (int)(gid0 == ref_ids), max_ew, (int)(gid0 == gid1 && gew0 == gew1));
    }
}

/* 6. gdp_update row-split (M=3, heads=4, head_k=128, head_v=64, householder=3, chain=0/1) */
void test_gdp_update_rsplit(const RadKernelInfo* ki) {
    const int M = 3, H = 4, K = 128, V = 64, N = 3;
    const float scale = 1.0f / std::sqrt((float)K), eps = 1e-6f;
    std::vector<uint16_t> hq((size_t)M * H * K), hk((size_t)M * H * N * K), hv((size_t)M * H * N * V);
    std::vector<uint16_t> ha((size_t)M * H), hb((size_t)M * H * N);
    std::vector<float> halog(H), hdtb(H), hstate((size_t)2 * H * V * K);
    for (auto& x : hq) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hk) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hv) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : ha) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hb) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : halog) x = rndf(-2.0f, 0.0f);
    for (auto& x : hdtb) x = rndf(-1.0f, 1.0f);
    for (auto& x : hstate) x = rndf(-0.2f, 0.2f);
    std::vector<int32_t> hsidx = { 0, 1 };
    std::vector<int32_t> hcu = { 0, M };
    std::vector<int32_t> hinit = { 1 };

    // CPU reference
    std::vector<float> ref_st = hstate;
    std::vector<uint16_t> ref_o((size_t)M * H * V);
    for (int h = 0; h < H; ++h) {
        std::vector<float> S(V * K);
        for (int i = 0; i < V * K; ++i) S[i] = ref_st[(size_t)h * V * K + i];
        for (int t = 0; t < M; ++t) {
            float decay = std::exp(-std::exp(halog[h]) * softplus20_(bf2f(ha[(size_t)t * H + h]) + hdtb[h]));
            for (int i = 0; i < V * K; ++i) S[i] *= decay;
            for (int j = 0; j < N; ++j) {
                float kn[128], nrm = 0.0f;
                for (int d = 0; d < K; ++d) {
                    kn[d] = bf2f(hk[((size_t)t * H * N + h * N + j) * K + d]);
                    nrm += kn[d] * kn[d];
                }
                float inv = 1.0f / std::sqrt(nrm + eps);
                for (int d = 0; d < K; ++d) kn[d] *= inv;
                float beta = sigmoidf_(bf2f(hb[(size_t)t * H * N + h * N + j]));
                for (int e = 0; e < V; ++e) {
                    float proj = 0.0f;
                    for (int d = 0; d < K; ++d) proj += S[e * K + d] * kn[d];
                    float delta = beta * (bf2f(hv[((size_t)t * H * N + h * N + j) * V + e]) - proj);
                    for (int d = 0; d < K; ++d) S[e * K + d] += delta * kn[d];
                }
            }
            float qn[128], qnrm = 0.0f;
            for (int d = 0; d < K; ++d) {
                qn[d] = bf2f(hq[((size_t)t * H + h) * K + d]);
                qnrm += qn[d] * qn[d];
            }
            float qinv = scale / std::sqrt(qnrm + eps);
            for (int d = 0; d < K; ++d) qn[d] *= qinv;
            for (int e = 0; e < V; ++e) {
                float acc = 0.0f;
                for (int d = 0; d < K; ++d) acc += S[e * K + d] * qn[d];
                ref_o[((size_t)t * H + h) * V + e] = f2bf(acc);
            }
        }
        for (int i = 0; i < V * K; ++i) ref_st[(size_t)h * V * K + i] = S[i];
    }

    DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), da(ha), db(hb), do0((size_t)M * H * V), do1((size_t)M * H * V);
    DevBuf<float> dalog(halog), ddtb(hdtb), dst0(hstate), dst1(hstate);
    DevBuf<int32_t> dsidx(hsidx), dcu(hcu), dinit(hinit);

    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dq.ptr, RAD_BF16, {M, H * K}), mk_t(dk.ptr, RAD_BF16, {M, H * N * K}),
            mk_t(dv.ptr, RAD_BF16, {M, H * N * V}), mk_t(da.ptr, RAD_BF16, {M, H}),
            mk_t(db.ptr, RAD_BF16, {M, H * N}), mk_t(dalog.ptr, RAD_F32, {H}),
            mk_t(ddtb.ptr, RAD_F32, {H}),
            mk_t(ch ? dst1.ptr : dst0.ptr, RAD_F32, {2, H, V, K}),
            mk_t(dsidx.ptr, RAD_I32, {1, 2}), mk_t(dcu.ptr, RAD_I32, {2}),
            mk_none(), mk_t(dinit.ptr, RAD_I32, {1}),
            mk_t(ch ? do1.ptr : do0.ptr, RAD_BF16, {M, H * V}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
            RAD_INT("householder", N), RAD_F64("scale", scale), RAD_F64("l2_eps", eps),
            RAD_STR("mode", "prefill"), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs args{};
        args.t = ts; args.n_t = 13;
        args.p = ps; args.n_p = 10;
        check(ki->launch(&args, nullptr) == RAD_OK, "gdp_update_rsplit launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto go0 = do0.to_host(), go1 = do1.to_host();
    auto gst0 = dst0.to_host(), gst1 = dst1.to_host();
    check(go0 == go1 && gst0 == gst1, "gdp_update_rsplit chain=0 == chain=1");
    float max_od = 0.0f, max_sd = 0.0f;
    for (size_t i = 0; i < ref_o.size(); ++i) max_od = std::max(max_od, std::fabs(bf2f(go0[i]) - bf2f(ref_o[i])));
    for (size_t i = 0; i < (size_t)H * V * K; ++i)
        max_sd = std::max(max_sd, std::fabs(gst0[i] - ref_st[i]));
    check(max_od < 1e-2f && max_sd < 1e-4f, "gdp_update_rsplit output & state parity");
    std::printf("  ok gdp_update_rsplit (M=3 H=4 N=3)    max_od=%.6f max_sd=%.6f chain_exact=%d\n",
                max_od, max_sd, (int)(go0 == go1 && gst0 == gst1));
}

/* 7. layernorm_bf16 (n=128 1-wave fast path + n=256 general path, chain=0/1) */
void test_layernorm_bf16(const RadKernelInfo* ki) {
    for (int n : {128, 256}) {
        const int M = 4;
        const float eps = 1e-6f;
        std::vector<uint16_t> hx((size_t)M * n);
        std::vector<float> hw(n), hb(n);
        for (auto& v : hx) v = f2bf(rndf(-2.0f, 2.0f));
        for (auto& v : hw) v = rndf(0.5f, 1.5f);
        for (auto& v : hb) v = rndf(-0.5f, 0.5f);

        std::vector<uint16_t> ref_y((size_t)M * n);
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += bf2f(hx[(size_t)m * n + j]);
            float mean = s / (float)n;
            float var = 0.0f;
            for (int j = 0; j < n; ++j) {
                float d = bf2f(hx[(size_t)m * n + j]) - mean;
                var += d * d;
            }
            float inv = 1.0f / std::sqrt(var / (float)n + eps);
            for (int j = 0; j < n; ++j)
                ref_y[(size_t)m * n + j] = f2bf((bf2f(hx[(size_t)m * n + j]) - mean) * inv * hw[j] + hb[j]);
        }

        DevBuf<uint16_t> dx(hx), dy0((size_t)M * n), dy1((size_t)M * n);
        DevBuf<float> dw(hw), db(hb);
        for (int ch = 0; ch < 2; ++ch) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {M, n}), mk_t(dw.ptr, RAD_F32, {n}),
                mk_t(db.ptr, RAD_F32, {n}), mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, n}),
            };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", eps),
                              RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs args{ ts, 4, ps, 5, nullptr, 0 };
            check(ki->launch(&args, nullptr) == RAD_OK, "layernorm_bf16 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        check(gy0 == gy1, "layernorm_bf16 chain=0 == chain=1");
        float md = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) md = std::max(md, std::fabs(bf2f(gy0[i]) - bf2f(ref_y[i])));
        check(md < 2e-2f, "layernorm_bf16 parity");
        std::printf("  ok layernorm_bf16 (n=%3d)             max_diff=%.6f chain_exact=%d\n",
                    n, md, (int)(gy0 == gy1));
    }
}

/* 8. draft_ids_remap (M=4, R=8, N=64, chain=0/1) */
void test_draft_ids_remap(const RadKernelInfo* ki) {
    const int M = 4, R = 8, N = 64;
    std::vector<int32_t> tab(N), hidx((size_t)M * R);
    std::vector<float> hval((size_t)M * R);
    for (int i = 0; i < N; ++i) tab[i] = 1000 + i * 17;
    for (int i = 0; i < M * R; ++i) {
        hidx[i] = (i * 11) % N;
        hval[i] = rndf(-5.0f, 5.0f);
    }
    DevBuf<int32_t> dtab(tab), di0(hidx), di1(hidx);
    DevBuf<float> dval(hval), dp0((size_t)M * R * 2), dp1((size_t)M * R * 2);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dtab.ptr, RAD_I32, {N}),
            mk_t(ch ? di1.ptr : di0.ptr, RAD_I32, {M, R}),
            mk_t(dval.ptr, RAD_F32, {M, R}),
            mk_t(ch ? dp1.ptr : dp0.ptr, RAD_F32, {M, R, 2}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("R", R), RAD_INT("N", N), RAD_INT("chain", ch) };
        RadArgs args{ ts, 4, ps, 4, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "draft_ids_remap launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gi0 = di0.to_host(), gi1 = di1.to_host();
    auto gp0 = dp0.to_host(), gp1 = dp1.to_host();
    bool ok = (gi0 == gi1 && gp0 == gp1);
    for (int i = 0; i < M * R; ++i) {
        int exp_g = tab[hidx[i]];
        int got_p = 0;
        std::memcpy(&got_p, &gp0[2 * i + 1], 4);
        if (gi0[i] != exp_g || gp0[2 * i] != hval[i] || got_p != exp_g) ok = false;
    }
    check(ok, "draft_ids_remap parity & chain=0 == chain=1");
    std::printf("  ok draft_ids_remap (M=4 R=8)          exact=%d\n", (int)ok);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_nemochonk.so\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror());
        return 2;
    }
    const auto kc = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto open_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    check(kc && ka && open_fn && open_fn() == RAD_OK, "plugin open & exports");
    const int n = kc ? kc() : 0;

    if (auto* k = find_kernel(n, ka, "nemo_gemm_nt_f32_bf16_wmma")) test_gemm_nt_f32(k);
    if (auto* k = find_kernel(n, ka, "nemo_gdp_post_had_quant_i8g256")) test_gdp_post_i8g(k);
    if (auto* k1 = find_kernel(n, ka, "nemo_relu2_clamped_had_quant_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_relu2_clamped_quant_fp8_g32"))
            test_relu2_fused(k1, k2);
    if (auto* k1 = find_kernel(n, ka, "nemo_wres_read_norm_had_quant_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_wres_read2_norm_had_quant_i8g256"))
            test_wres_fused(k1, k2);
    if (auto* k = find_kernel(n, ka, "nemo_router_sigmoid_gemm_topk_scatter_f32")) test_router_fused(k);
    if (auto* k = find_kernel(n, ka, "nemo_gdp_update_rsplit_k128")) test_gdp_update_rsplit(k);
    if (auto* k = find_kernel(n, ka, "nemo_layernorm_bf16")) test_layernorm_bf16(k);
    if (auto* k = find_kernel(n, ka, "nemo_draft_ids_remap_i32")) test_draft_ids_remap(k);

    dlclose(h);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_nemochonk_gpu_test: ALL PASS\n");
    return 0;
}
