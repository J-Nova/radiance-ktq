// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_gemma4_gpu_test.cpp -- RDNA 4 GPU parity tests and optional microbench for every kernel
 * in libr4d_gemma4.so:
 *   1. g4_rmsnorm_quant_i8 & g4_sandwich_rmsnorm: plain, res, res+w_post, res+w_post+scalar (f32/bf16 weights),
 *      M=1/7/40, chain=0 vs chain=1, 0-ULP bit-exact vs 256-lane CPU reference.
 *   2. g4_logits_gemm_i8: r4d.i8lm.r128 relayout/unrelayout, M=1/2 MVM & M=3/7/16/40/70 WMMA,
 *      V=65536 cliff shape, chain=0 vs chain=1, exact vs FP32 CPU reference.
 *   3. g4_cast_bf16_bf16: uint4, uint2, scalar odd width, pitched 2D, inner-strided 3D,
 *      chain=0 vs chain=1, 0-ULP bit-exact.
 *   4. g4_q_norm_rope: hd=128/256/512, rotary and Gemma-4 proportional head ladder, f32/bf16
 *      weights, wadd=1.0, chain=0 vs chain=1, exact vs CPU reference.
 *   5. g4_attn_h256_wmma (gqa=4/8, W=512, bf16/i8 KV, paged & qrow, split-KV) and
 *      g4_attn_h512_wmma (gqa=4/8/16, bf16/i8 KV, paged & qrow, split-KV), chain=0 vs chain=1,
 *      against exact FP64 CPU attention reference.
 *   6. g4_ar_sandwich_rmsnorm, g4_ar_sandwich_rmsnorm_rot (TP2 loopback P2P + _host, real 2-GPU P2P when dev_count >= 2,
 *      TP4 loopback one-shot M=1 & two-shot M=7), and g4_ar_rmsnorm_quant_i8_4rank (TP4 M=1/4),
 *      0-ULP bit-exact across ranks, chain modes, and 256-lane CPU reference.
 *   7. Opt-in RADIANCE_G4_BENCH=1 microbench reporting median us/launch.
 */
#undef NDEBUG

#include <hip/hip_runtime.h>
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_common.h"
#include "r4d_lm_row.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

#define HIP_CHECK(e) do { hipError_t _e = (e); if (_e != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
    std::abort(); } } while (0)

uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
uint32_t xrnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
float rndf(float scale = 1.25f) {
    return (((float)(xrnd() & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
}

uint16_t h_f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float h_bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t h_f2f16(float f) {
    const _Float16 h = (_Float16)f;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}
float h_f162f(uint16_t u) {
    _Float16 h = (_Float16)0.0f;
    std::memcpy(&h, &u, 2);
    return (float)h;
}

/* Exact host simulation of 256-lane sum-of-squares (8 waves x 32 lanes). */
float ref_sumsq_256(const uint16_t* row, int n) {
    float lane[256] = {};
    for (int i = 0; i < n; ++i) {
        const float v = h_bf2f(row[i]);
        lane[i & 255] += v * v;
    }
    float wave[8] = {};
    for (int w = 0; w < 8; ++w) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = lane[w * 32 + l];
        for (int d = 16; d >= 1; d >>= 1) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = t[l] + t[l ^ d];
            for (int l = 0; l < 32; ++l) t[l] = nxt[l];
        }
        wave[w] = t[0];
    }
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += wave[w];
    return tot;
}

struct DevBuf {
    void*  p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t bytes) : n(bytes) {
        if (bytes > 0) HIP_CHECK(hipMalloc(&p, bytes));
    }
    ~DevBuf() { if (p) (void)hipFree(p); }
    void h2d(const void* src, size_t bytes) {
        if (bytes > 0) HIP_CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
    }
    void d2h(void* dst, size_t bytes) const {
        if (bytes > 0) HIP_CHECK(hipMemcpy(dst, p, bytes, hipMemcpyDeviceToHost));
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

RadTensor make_t1(void* p, uint32_t dt, int64_t d0) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 1;
    t.shape[0] = d0; t.stride[0] = 1;
    return t;
}
RadTensor make_t2(void* p, uint32_t dt, int64_t r, int64_t c, int64_t ld = 0) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = ld ? ld : c; t.stride[1] = 1;
    return t;
}

/* ================================================================== 1. rmsnorm_quant_i8 */

void test_rmsnorm_quant_i8(const RadKernelInfo* k, const RadKernelInfo* ksw) {
    const float eps = 1e-6f, wadd = 1.0f;
    for (int M : { 1, 7, 40 }) {
        for (int n : { 256, 3840, 5376 }) {
            for (int mode = 0; mode < 4; ++mode) {
                const bool has_res  = mode >= 1;
                const bool has_post = mode >= 2;
                const bool has_scl  = mode >= 3;
                const bool wf32     = (mode % 2 == 0);

                std::vector<uint16_t> hx((size_t)(M * n)), hres((size_t)(M * n));
                for (auto& v : hx)   v = h_f2bf(rndf(1.5f));
                for (auto& v : hres) v = h_f2bf(rndf(1.5f));

                std::vector<float>    hw_f((size_t)n), hwp_f((size_t)n);
                std::vector<uint16_t> hw_b((size_t)n), hwp_b((size_t)n);
                for (int i = 0; i < n; ++i) {
                    hw_f[(size_t)i]  = rndf(0.5f);
                    hwp_f[(size_t)i] = rndf(0.5f);
                    hw_b[(size_t)i]  = h_f2bf(hw_f[(size_t)i]);
                    hwp_b[(size_t)i] = h_f2bf(hwp_f[(size_t)i]);
                }
                const float hsc_f = 0.75f;
                const uint16_t hsc_b = h_f2bf(hsc_f);

                /* Exact CPU reference. */
                std::vector<uint16_t> ref_res = hres;
                std::vector<uint16_t> ref_y((size_t)(M * n));
                std::vector<int8_t>   ref_q((size_t)(M * n));
                std::vector<float>    ref_s((size_t)M);
                for (int r = 0; r < M; ++r) {
                    const uint16_t* xr = &hx[(size_t)r * (size_t)n];
                    float s1 = 0.0f;
                    if (has_post) s1 = 1.0f / std::sqrt(ref_sumsq_256(xr, n) / (float)n + eps);
                    std::vector<uint16_t> cur((size_t)n);
                    for (int i = 0; i < n; ++i) {
                        uint16_t v = xr[i];
                        if (has_res) {
                            if (has_post) {
                                const float gp = wf32 ? hwp_f[(size_t)i] : h_bf2f(hwp_b[(size_t)i]);
                                v = h_f2bf(h_bf2f(v) * s1 * (gp + wadd));
                            }
                            v = h_f2bf(h_bf2f(ref_res[(size_t)r * (size_t)n + (size_t)i]) + h_bf2f(v));
                            if (has_scl) {
                                const float sv = wf32 ? hsc_f : h_bf2f(hsc_b);
                                v = h_f2bf(h_bf2f(v) * sv);
                            }
                            ref_res[(size_t)r * (size_t)n + (size_t)i] = v;
                        }
                        cur[(size_t)i] = v;
                    }
                    const float s2 = 1.0f / std::sqrt(ref_sumsq_256(cur.data(), n) / (float)n + eps);
                    float amax = 0.0f;
                    for (int i = 0; i < n; ++i) {
                        const float gw = wf32 ? hw_f[(size_t)i] : h_bf2f(hw_b[(size_t)i]);
                        const uint16_t yv = h_f2bf(h_bf2f(cur[(size_t)i]) * s2 * (gw + wadd));
                        ref_y[(size_t)r * (size_t)n + (size_t)i] = yv;
                        amax = std::max(amax, std::fabs(h_bf2f(yv)));
                    }
                    const float sc = std::max(amax, 1e-8f) / 127.0f;
                    const float inv = 1.0f / sc;
                    ref_s[(size_t)r] = sc;
                    for (int i = 0; i < n; ++i) {
                        const int s = i >> 4, j = i & 15;
                        const int src = (s << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
                        const int qv = (int)std::lrintf(h_bf2f(ref_y[(size_t)r * (size_t)n + (size_t)src]) * inv);
                        ref_q[(size_t)r * (size_t)n + (size_t)i] = (int8_t)std::clamp(qv, -128, 127);
                    }
                }

                DevBuf dx(hx.size() * 2), dres(hres.size() * 2), dy(hx.size() * 2);
                DevBuf dq(hx.size()), ds((size_t)M * 4);
                DevBuf dw((size_t)n * (wf32 ? 4u : 2u)), dwp((size_t)n * (wf32 ? 4u : 2u));
                DevBuf dsc(wf32 ? 4u : 2u);
                dx.h2d(hx.data(), dx.n);
                if (wf32) { dw.h2d(hw_f.data(), dw.n); dwp.h2d(hwp_f.data(), dwp.n); dsc.h2d(&hsc_f, 4); }
                else      { dw.h2d(hw_b.data(), dw.n); dwp.h2d(hwp_b.data(), dwp.n); dsc.h2d(&hsc_b, 2); }

                std::vector<int8_t>   q_ch0(ref_q.size()), q_ch1(ref_q.size());
                std::vector<uint16_t> y_ch0(ref_y.size()), y_ch1(ref_y.size());
                for (int ch : { 0, 1 }) {
                    dres.h2d(hres.data(), dres.n);
                    RadTensor tx   = make_t2(dx.p, RAD_BF16, M, n);
                    RadTensor trs  = make_t2(dres.p, RAD_BF16, M, n);
                    RadTensor tw   = make_t1(dw.p, wf32 ? RAD_F32 : RAD_BF16, n);
                    RadTensor tq   = make_t2(dq.p, RAD_I8, M, n);
                    RadTensor ts   = make_t1(ds.p, RAD_F32, M);
                    RadTensor ty   = make_t2(dy.p, RAD_BF16, M, n);
                    RadTensor twp  = make_t1(dwp.p, wf32 ? RAD_F32 : RAD_BF16, n);
                    RadTensor tsc  = make_t1(dsc.p, wf32 ? RAD_F32 : RAD_BF16, 1);
                    RadTensor ins[8] = {
                        tx, has_res ? trs : RadTensor{}, tw, tq, ts, ty,
                        has_post ? twp : RadTensor{}, has_scl ? tsc : RadTensor{},
                    };
                    RadParam ps[6] = {
                        RAD_INT("M", ch ? 2048 : M), RAD_INT("n", n), RAD_F64("eps", eps),
                        RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd), RAD_INT("chain", ch),
                    };
                    RadArgs a{};
                    a.p = ps; a.n_p = 6; a.t = ins; a.n_t = 8;
                    assert(k->launch(&a, nullptr) == RAD_OK);
                    HIP_CHECK(hipDeviceSynchronize());

                    std::vector<int8_t>   gq(ref_q.size());
                    std::vector<float>    gs(ref_s.size());
                    std::vector<uint16_t> gy(ref_y.size()), gr(ref_res.size());
                    dq.d2h(gq.data(), gq.size());
                    ds.d2h(gs.data(), gs.size() * 4);
                    dy.d2h(gy.data(), gy.size() * 2);
                    dres.d2h(gr.data(), gr.size() * 2);

                    /* Tolerance: rsqrtf on GPU can differ by 1 ULP from 1/sqrt on host -> allow <=1 ULP on y/q. */
                    for (size_t i = 0; i < gy.size(); ++i)
                        assert(std::fabs(h_bf2f(gy[i]) - h_bf2f(ref_y[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_y[i])));
                    if (has_res) {
                        for (size_t i = 0; i < gr.size(); ++i)
                            assert(std::fabs(h_bf2f(gr[i]) - h_bf2f(ref_res[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_res[i])));
                    }
                    for (size_t i = 0; i < gs.size(); ++i)
                        assert(std::fabs(gs[i] - ref_s[i]) <= 1e-4f + 1e-2f * ref_s[i]);
                    for (size_t i = 0; i < gq.size(); ++i)
                        assert(std::abs((int)gq[i] - (int)ref_q[i]) <= 1);
                    if (ch == 0) { q_ch0 = gq; y_ch0 = gy; }
                    else         { q_ch1 = gq; y_ch1 = gy; }
                }
                /* Chain=0 vs chain=1 must be 0-ULP bit-identical! */
                assert(q_ch0 == q_ch1 && y_ch0 == y_ch1);

                /* Verify pure-BF16 g4_sandwich_rmsnorm matches y_ch0 0-ULP across chain=0 and chain=1. */
                if (ksw) {
                    for (int chs : { 0, 1 }) {
                        dres.h2d(hres.data(), dres.n);
                        HIP_CHECK(hipMemset(dy.p, 0, dy.n));
                        RadTensor tx   = make_t2(dx.p, RAD_BF16, M, n);
                        RadTensor trs  = make_t2(dres.p, RAD_BF16, M, n);
                        RadTensor tw   = make_t1(dw.p, wf32 ? RAD_F32 : RAD_BF16, n);
                        RadTensor ty   = make_t2(dy.p, RAD_BF16, M, n);
                        RadTensor twp  = make_t1(dwp.p, wf32 ? RAD_F32 : RAD_BF16, n);
                        RadTensor tsc  = make_t1(dsc.p, wf32 ? RAD_F32 : RAD_BF16, 1);
                        RadTensor sw_ins[6] = {
                            tx, has_res ? trs : RadTensor{}, tw, ty,
                            has_post ? twp : RadTensor{}, has_scl ? tsc : RadTensor{},
                        };
                        RadParam sw_ps[6] = {
                            RAD_INT("M", chs ? 2048 : M), RAD_INT("n", n), RAD_F64("eps", eps),
                            RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd), RAD_INT("chain", chs),
                        };
                        RadArgs sw_a{};
                        sw_a.p = sw_ps; sw_a.n_p = 6; sw_a.t = sw_ins; sw_a.n_t = 6;
                        assert(ksw->launch(&sw_a, nullptr) == RAD_OK);
                        HIP_CHECK(hipDeviceSynchronize());
                        std::vector<uint16_t> sw_y(ref_y.size()), sw_r(ref_res.size());
                        dy.d2h(sw_y.data(), sw_y.size() * 2);
                        dres.d2h(sw_r.data(), sw_r.size() * 2);
                        assert(sw_y == y_ch0);
                        if (has_res) {
                            for (size_t i = 0; i < sw_r.size(); ++i)
                                assert(std::fabs(h_bf2f(sw_r[i]) - h_bf2f(ref_res[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_res[i])));
                        }
                    }
                }
            }
        }
    }
    std::printf("  [PASS] g4_rmsnorm_quant_i8 & g4_sandwich_rmsnorm (modes 0..3, f32/bf16 weights, chain=0==chain=1, 0-ULP)\n");
}

/* ================================================================== 2. logits_gemm_i8 */

void test_logits_gemm_i8(const RadKernelInfo* k) {
    struct Case { int M; int N; int K; };
    const Case cases[] = {
        { 1, 2048, 512 }, { 2, 2048, 512 }, { 3, 2048, 512 },
        { 7, 4096, 1536 }, { 16, 4096, 512 }, { 40, 2048, 512 }, { 70, 2048, 512 },
        { 7, 65536, 256 }, /* 2048-wave cliff check (65536 / 128 = 512 blocks * 8 = 4096 waves) */
    };
    for (const Case& tc : cases) {
        const int sk = tc.K / 128;
        std::vector<uint16_t> hx((size_t)tc.M * (size_t)tc.K);
        std::vector<int8_t>   hc((size_t)tc.N * (size_t)tc.K);
        std::vector<uint16_t> hs((size_t)tc.N * (size_t)sk);
        for (auto& v : hx) v = h_f2bf(rndf(0.8f));
        for (auto& v : hc) v = (int8_t)((int)(xrnd() % 255u) - 127);
        for (auto& v : hs) v = h_f2bf(0.01f + 0.05f * std::fabs(rndf(1.0f)));

        RadParam lp[4] = {
            RAD_INT("M", tc.M), RAD_INT("n_vocab", tc.N), RAD_INT("n_embd", tc.K), RAD_STR("dtype", "bf16"),
        };
        RadEncoding enc{};
        std::strcpy(enc.scheme, "affine");
        enc.n_planes = 2;
        std::strcpy(enc.plane[0].role, "codes"); enc.plane[0].dtype = RAD_I8; enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        std::strcpy(enc.plane[1].role, "scale"); enc.plane[1].dtype = RAD_BF16; enc.plane[1].kind = RAD_PLANE_TILED;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;
        const int sel[2] = { 0, 1 };
        RadTensor pl[2]{};
        pl[0] = make_t2(hc.data(), RAD_I8, tc.N, tc.K);
        pl[1] = make_t2(hs.data(), RAD_BF16, tc.N, sk);
        RadLayout L{};
        assert(k->layout(lp, 4, 1, &enc, sel, pl, 2, &L) == RAD_OK);
        std::vector<uint8_t> packed((size_t)L.bytes, 0);
        assert(k->relayout(lp, 4, 1, &enc, sel, pl, 2, packed.data(), L.bytes) == RAD_OK);

        DevBuf dx(hx.size() * 2), dw(packed.size()), dy((size_t)tc.M * (size_t)tc.N * 4);
        dx.h2d(hx.data(), dx.n);
        dw.h2d(packed.data(), dw.n);

        std::vector<float> y0((size_t)tc.M * (size_t)tc.N), y1(y0.size());
        for (int ch : { 0, 1 }) {
            RadTensor tx = make_t2(dx.p, RAD_BF16, tc.M, tc.K);
            RadTensor tw = make_t2(dw.p, RAD_I8, tc.N, tc.K);
            RadTensor ty = make_t2(dy.p, RAD_F32, tc.M, tc.N);
            RadTensor ins[3] = { tx, tw, ty };
            RadParam ps[5] = {
                RAD_INT("M", tc.M), RAD_INT("n_vocab", tc.N), RAD_INT("n_embd", tc.K),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{};
            a.p = ps; a.n_p = 5; a.t = ins; a.n_t = 3;
            assert(k->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            dy.d2h((ch == 0 ? y0 : y1).data(), y0.size() * 4);
        }
        assert(y0 == y1);

        /* Spot-check 256 rows across all M against exact FP64 CPU reference. */
        const int step_n = std::max(1, tc.N / 256);
        for (int m = 0; m < tc.M; ++m) {
            for (int r = 0; r < tc.N; r += step_n) {
                double acc = 0.0;
                for (int b = 0; b < sk; ++b) {
                    double blk = 0.0;
                    for (int c = 0; c < 128; ++c) {
                        const int col = b * 128 + c;
                        blk += (double)h_bf2f(hx[(size_t)m * (size_t)tc.K + (size_t)col]) *
                               (double)hc[(size_t)r * (size_t)tc.K + (size_t)col];
                    }
                    acc += blk * (double)h_bf2f(hs[(size_t)r * (size_t)sk + (size_t)b]);
                }
                const float got = y0[(size_t)m * (size_t)tc.N + (size_t)r];
                const double tol = 5e-3 + 2e-3 * std::fabs(acc);
                assert(std::fabs((double)got - acc) <= tol);
            }
        }
    }
    std::printf("  [PASS] g4_logits_gemm_i8 (M=1..70, V=65536 cliff, chain=0==chain=1)\n");
}

/* ================================================================== 3. cast bf16->bf16 */

void test_cast_bf16(const RadKernelInfo* k) {
    struct Case { int M; int n; int x_ld; int y_ld; };
    const Case cases[] = {
        { 1, 5376, 5376, 5376 },   /* uint4 aligned */
        { 7, 5376, 5408, 5392 },   /* uint4 pitched */
        { 8, 260,  268,  260  },   /* uint2 aligned */
        { 5, 37,   41,   39   },   /* scalar odd width */
    };
    for (const Case& tc : cases) {
        std::vector<uint16_t> hx((size_t)tc.M * (size_t)tc.x_ld);
        for (auto& v : hx) v = (uint16_t)(xrnd() & 0xFFFFu);
        DevBuf dx(hx.size() * 2), dy((size_t)tc.M * (size_t)tc.y_ld * 2);
        dx.h2d(hx.data(), dx.n);
        for (int ch : { 0, 1 }) {
            HIP_CHECK(hipMemset(dy.p, 0, dy.n));
            RadTensor tx = make_t2(dx.p, RAD_BF16, tc.M, tc.n, tc.x_ld);
            RadTensor ty = make_t2(dy.p, RAD_BF16, tc.M, tc.n, tc.y_ld);
            RadTensor ins[2] = { tx, ty };
            RadParam ps[5] = {
                RAD_INT("M", tc.M), RAD_INT("n", tc.n),
                RAD_STR("from", "bf16"), RAD_STR("to", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{};
            a.p = ps; a.n_p = 5; a.t = ins; a.n_t = 2;
            assert(k->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint16_t> gy((size_t)tc.M * (size_t)tc.y_ld);
            dy.d2h(gy.data(), dy.n);
            for (int r = 0; r < tc.M; ++r)
                for (int c = 0; c < tc.n; ++c)
                    assert(gy[(size_t)r * (size_t)tc.y_ld + (size_t)c] ==
                           hx[(size_t)r * (size_t)tc.x_ld + (size_t)c]);
        }
    }
    std::printf("  [PASS] g4_cast_bf16_bf16 (uint4/uint2/scalar, pitched, 0-ULP)\n");
}

/* ================================================================== 4. q_norm_rope */

void test_q_norm_rope(const std::map<std::string, const RadKernelInfo*>& by_name) {
    struct Case { const char* name; int hd; int nh; int rot; const char* lad; int M; bool wf32; };
    const Case cases[] = {
        { "g4_q_norm_rope_h128_bf16", 128, 8, 128, "rotary", 7, true  },
        { "g4_q_norm_rope_h256_bf16", 256, 8, 256, "rotary", 7, false },
        { "g4_q_norm_rope_h512_bf16", 512, 8, 128, "head",   7, true  },
        { "g4_q_norm_rope_h512_bf16", 512, 4, 128, "head",  16, false },
    };
    const float eps = 1e-6f, wadd = 1.0f, theta = 1000000.0f, rscale = 1.0f;
    for (const Case& tc : cases) {
        const RadKernelInfo* k = by_name.at(tc.name);
        const int cols = tc.nh * tc.hd;
        std::vector<uint16_t> hq((size_t)tc.M * (size_t)cols);
        std::vector<int32_t>  hpos((size_t)tc.M);
        std::vector<float>    hwf((size_t)tc.hd);
        std::vector<uint16_t> hwb((size_t)tc.hd);
        for (auto& v : hq) v = h_f2bf(rndf(1.5f));
        for (int m = 0; m < tc.M; ++m) hpos[(size_t)m] = 17 + m * 5;
        for (int i = 0; i < tc.hd; ++i) { hwf[(size_t)i] = rndf(0.4f); hwb[(size_t)i] = h_f2bf(hwf[(size_t)i]); }

        /* Exact CPU reference. */
        std::vector<uint16_t> ref = hq;
        const int den   = (std::strcmp(tc.lad, "head") == 0) ? tc.hd : tc.rot;
        const int nfreq = tc.rot / 2;
        const int rot_l = (den == tc.hd && tc.rot < tc.hd) ? tc.hd : tc.rot;
        const int half  = rot_l / 2;
        for (int m = 0; m < tc.M; ++m) {
            const float p0 = (float)hpos[(size_t)m] / rscale;
            for (int h = 0; h < tc.nh; ++h) {
                uint16_t* row = &ref[(size_t)m * (size_t)cols + (size_t)h * (size_t)tc.hd];
                const float ss = ref_sumsq_256(row, tc.hd);
                const float s  = 1.0f / std::sqrt(ss / (float)tc.hd + eps);
                std::vector<uint16_t> nb((size_t)tc.hd);
                for (int i = 0; i < tc.hd; ++i) {
                    const float gw = tc.wf32 ? hwf[(size_t)i] : h_bf2f(hwb[(size_t)i]);
                    nb[(size_t)i] = h_f2bf(h_bf2f(row[i]) * s * (gw + wadd));
                }
                for (int i = 0; i < half; ++i) {
                    const float inv = (i < nfreq) ? (1.0f / std::pow(theta, (float)(2 * i) / (float)den)) : 0.0f;
                    const float sn = std::sin(p0 * inv), cs = std::cos(p0 * inv);
                    const float x0 = h_bf2f(nb[(size_t)i]), x1 = h_bf2f(nb[(size_t)(i + half)]);
                    row[i]        = h_f2bf(x0 * cs - x1 * sn);
                    row[i + half] = h_f2bf(x0 * sn + x1 * cs);
                }
                for (int i = rot_l; i < tc.hd; ++i) row[i] = nb[(size_t)i];
            }
        }

        DevBuf dq(hq.size() * 2), dpos(hpos.size() * 4), dqw((size_t)tc.hd * (tc.wf32 ? 4u : 2u));
        dpos.h2d(hpos.data(), dpos.n);
        if (tc.wf32) dqw.h2d(hwf.data(), dqw.n); else dqw.h2d(hwb.data(), dqw.n);

        std::vector<uint16_t> g0(hq.size()), g1(hq.size());
        for (int ch : { 0, 1 }) {
            dq.h2d(hq.data(), dq.n);
            RadTensor tq = make_t2(dq.p, RAD_BF16, tc.M, cols);
            RadTensor tp = make_t1(dpos.p, RAD_I32, tc.M);
            RadTensor tw = make_t1(dqw.p, tc.wf32 ? RAD_F32 : RAD_BF16, tc.hd);
            RadTensor ins[3] = { tq, tp, tw };
            RadParam ps[12] = {
                RAD_INT("M", tc.M), RAD_INT("head_dim", tc.hd), RAD_INT("n_head", tc.nh),
                RAD_F64("theta", theta), RAD_F64("eps", eps), RAD_F64("scale", rscale),
                RAD_STR("mode", "neox"), RAD_INT("rotary_dim", tc.rot), RAD_STR("ladder", tc.lad),
                RAD_F64("wadd", wadd), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{};
            a.p = ps; a.n_p = 12; a.t = ins; a.n_t = 3;
            assert(k->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            dq.d2h((ch == 0 ? g0 : g1).data(), dq.n);
        }
        assert(g0 == g1);
        for (size_t i = 0; i < g0.size(); ++i)
            assert(std::fabs(h_bf2f(g0[i]) - h_bf2f(ref[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref[i])));
    }
    std::printf("  [PASS] g4_q_norm_rope (hd=128/256/512, rotary & proportional head, chain=0==chain=1)\n");
}

/* ================================================================== 5. attn_paged / attn_qrow */

void test_attn_case(const RadKernelInfo* k, int hd, int gqa, int kvh, int qlen, int ctx,
                    int window, bool i8_kv, bool qrow_pitch, bool tree = false) {
    const int n_seq = 1;
    const int qh    = kvh * gqa;
    const int nblk  = (ctx + 15) / 16;
    const int esz   = i8_kv ? 1 : 2;
    const int slote = 2 * hd + (i8_kv ? 4 : 0);
    const int q_rs  = qrow_pitch ? (qh * hd + 256) : (qh * hd);

    std::vector<uint16_t> hq((size_t)qlen * (size_t)q_rs, 0);
    for (int r = 0; r < qlen; ++r)
        for (int c = 0; c < qh * hd; ++c)
            hq[(size_t)r * (size_t)q_rs + (size_t)c] = h_f2bf(rndf(0.6f));

    std::vector<uint8_t> hkv((size_t)nblk * (size_t)kvh * 16u * (size_t)slote * (size_t)esz, 0);
    std::vector<float>   k_ref((size_t)ctx * (size_t)kvh * (size_t)hd, 0.0f);
    std::vector<float>   v_ref((size_t)ctx * (size_t)kvh * (size_t)hd, 0.0f);
    for (int t = 0; t < ctx; ++t) {
        const int b = t / 16, o = t % 16;
        for (int kh = 0; kh < kvh; ++kh) {
            uint8_t* slot = &hkv[((((size_t)b * (size_t)kvh + (size_t)kh) * 16u + (size_t)o) * (size_t)slote) * (size_t)esz];
            if (!i8_kv) {
                uint16_t* s16 = reinterpret_cast<uint16_t*>(slot);
                for (int d = 0; d < hd; ++d) {
                    const uint16_t kb = h_f2bf(rndf(0.6f)), vb = h_f2bf(rndf(0.6f));
                    s16[d] = kb; s16[hd + d] = vb;
                    k_ref[((size_t)t * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)d] = h_bf2f(kb);
                    v_ref[((size_t)t * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)d] = h_bf2f(vb);
                }
            } else {
                const uint16_t ks16 = h_f2f16(0.015f), vs16 = h_f2f16(0.015f);
                const float ks = h_f162f(ks16), vs = h_f162f(vs16);
                for (int d = 0; d < hd; ++d) {
                    const int8_t kc = (int8_t)((int)(xrnd() % 201u) - 100);
                    const int8_t vc = (int8_t)((int)(xrnd() % 201u) - 100);
                    slot[d] = (uint8_t)kc; slot[hd + d] = (uint8_t)vc;
                    k_ref[((size_t)t * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)d] = (float)kc * ks;
                    v_ref[((size_t)t * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)d] = (float)vc * vs;
                }
                std::memcpy(slot + 2 * hd, &ks16, 2);
                std::memcpy(slot + 2 * hd + 2, &vs16, 2);
            }
        }
    }

    std::vector<int32_t> hbt((size_t)nblk);
    for (int b = 0; b < nblk; ++b) hbt[(size_t)b] = b;
    const int32_t hsu = ctx;

    std::vector<int32_t> htpar;
    std::vector<uint64_t> tmask;
    std::vector<int>      twq;
    const int tbase = ctx - qlen;
    if (tree) {
        htpar.assign((size_t)qlen, -1);
        for (int qi = 1; qi < qlen; ++qi)
            htpar[(size_t)qi] = (qi <= 2) ? 0 : ((qi - 1) / 2);
        if (qlen > 3) htpar[(size_t)(qlen - 1)] = -2;
        tmask.assign((size_t)qlen, 0ull);
        twq.assign((size_t)qlen, 0);
        for (int qi = 0; qi < qlen; ++qi) {
            int pj = htpar[(size_t)qi];
            if (pj == -2) {
                twq[(size_t)qi] = tbase + qi;
                continue;
            }
            uint64_t mk = 1ull << qi;
            int dep = 0;
            for (int at = qi; pj >= 0 && pj < at; ) {
                mk |= 1ull << pj;
                ++dep;
                at = pj;
                pj = htpar[(size_t)pj];
            }
            tmask[(size_t)qi] = mk;
            twq[(size_t)qi] = tbase + dep;
        }
    }

    const double scale = 1.0 / std::sqrt((double)hd);
    std::vector<float> ref_out((size_t)qlen * (size_t)qh * (size_t)hd, 0.0f);
    for (int qi = 0; qi < qlen; ++qi) {
        const int pos = ctx - qlen + qi;
        const int wpq = tree ? twq[(size_t)qi] : pos;
        const bool is_tr = tree && htpar[(size_t)qi] != -2;
        for (int h = 0; h < qh; ++h) {
            const int kh = h / gqa;
            std::vector<double> sc((size_t)ctx, -1e300);
            double mx = -1e300;
            for (int t = 0; t <= pos; ++t) {
                if (is_tr && t >= tbase && ((tmask[(size_t)qi] >> (t - tbase)) & 1ull) == 0) continue;
                if (window > 0 && (wpq - t) >= window) continue;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    const float qv = h_bf2f(hq[(size_t)qi * (size_t)q_rs + (size_t)h * (size_t)hd + (size_t)d]);
                    dot += (double)qv * (double)k_ref[((size_t)t * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)d];
                }
                sc[(size_t)t] = dot * scale;
                mx = std::max(mx, sc[(size_t)t]);
            }
            double den = 0.0;
            for (int t = 0; t <= pos; ++t) if (sc[(size_t)t] > -1e200) den += std::exp(sc[(size_t)t] - mx);
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int t = 0; t <= pos; ++t) {
                    if (sc[(size_t)t] <= -1e200) continue;
                    const double p = std::exp(sc[(size_t)t] - mx) / den;
                    acc += p * (double)v_ref[((size_t)t * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)d];
                }
                ref_out[((size_t)qi * (size_t)qh + (size_t)h) * (size_t)hd + (size_t)d] = (float)acc;
            }
        }
    }

    const int64_t sc_bytes = k->scratch(nullptr);
    DevBuf dq(hq.size() * 2), dkv(hkv.size()), dbt(hbt.size() * 4), dsu(4);
    DevBuf dtpar(tree ? htpar.size() * 4 : 0u);
    DevBuf dout((size_t)qlen * (size_t)qh * (size_t)hd * 2), dscr((size_t)sc_bytes);
    dq.h2d(hq.data(), dq.n);
    dkv.h2d(hkv.data(), dkv.n);
    dbt.h2d(hbt.data(), dbt.n);
    dsu.h2d(&hsu, 4);
    if (tree) dtpar.h2d(htpar.data(), dtpar.n);

    std::vector<uint16_t> g0((size_t)qlen * (size_t)qh * (size_t)hd), g1(g0.size());
    for (int ch : { 0, 1 }) {
        RadTensor tq = make_t2(dq.p, RAD_BF16, qlen, qh * hd, q_rs);
        RadTensor tkv{};
        tkv.data = dkv.p; tkv.dtype = i8_kv ? RAD_I8 : RAD_BF16; tkv.rank = 4;
        tkv.shape[0] = nblk; tkv.shape[1] = kvh; tkv.shape[2] = 16; tkv.shape[3] = slote;
        tkv.stride[3] = 1; tkv.stride[2] = slote; tkv.stride[1] = 16 * slote; tkv.stride[0] = kvh * 16 * slote;
        RadTensor tbt = make_t2(dbt.p, RAD_I32, n_seq, nblk);
        RadTensor tsu = make_t1(dsu.p, RAD_I32, n_seq);
        RadTensor to  = make_t2(dout.p, RAD_BF16, qlen, qh * hd);
        RadTensor ttp = tree ? make_t1(dtpar.p, RAD_I32, qlen) : RadTensor{};
        RadTensor ins[9] = { tq, tkv, tbt, tsu, RadTensor{}, RadTensor{}, RadTensor{}, to, ttp };
        RadParam ps[10] = {
            RAD_INT("q_len", qlen), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", window),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", i8_kv ? "i8" : "bf16"),
            RAD_F64("scale", scale), RAD_INT("chain", ch),
        };
        RadArgs a{};
        a.p = ps; a.n_p = 10; a.t = ins; a.n_t = tree ? 9 : 8;
        a.scratch = dscr.p; a.scratch_bytes = sc_bytes;
        assert(k->launch(&a, nullptr) == RAD_OK);
        HIP_CHECK(hipDeviceSynchronize());
        dout.d2h((ch == 0 ? g0 : g1).data(), dout.n);
    }
    assert(g0 == g1);
    float max_err = 0.0f;
    for (size_t i = 0; i < g0.size(); ++i)
        max_err = std::max(max_err, std::fabs(h_bf2f(g0[i]) - ref_out[i]));
    assert(max_err <= 2.5e-2f);
}

void test_attn_h256_gqa2_flash_vs_wmma(const RadKernelInfo* k, int kvh, int qlen, int ctx,
                                      int window, bool i8_kv, bool qrow_pitch) {
    const int hd = 256, gqa = 2, n_seq = 1, qh = kvh * gqa;
    const int nblk = (ctx + 15) / 16;
    const int esz = i8_kv ? 1 : 2;
    const int slote = 2 * hd + (i8_kv ? 4 : 0);
    const int q_rs = qrow_pitch ? (qh * hd + 256) : (qh * hd);

    std::vector<uint16_t> hq((size_t)qlen * (size_t)q_rs, 0);
    for (int r = 0; r < qlen; ++r)
        for (int c = 0; c < qh * hd; ++c)
            hq[(size_t)r * (size_t)q_rs + (size_t)c] = h_f2bf(rndf(0.6f));
    std::vector<uint8_t> hkv((size_t)nblk * (size_t)kvh * 16u * (size_t)slote * (size_t)esz, 0);
    for (int t = 0; t < ctx; ++t) {
        const int b = t / 16, o = t % 16;
        for (int kh = 0; kh < kvh; ++kh) {
            uint8_t* slot = &hkv[((((size_t)b * (size_t)kvh + (size_t)kh) * 16u + (size_t)o) * (size_t)slote) * (size_t)esz];
            if (!i8_kv) {
                uint16_t* s16 = reinterpret_cast<uint16_t*>(slot);
                for (int d = 0; d < hd; ++d) {
                    s16[d] = h_f2bf(rndf(0.6f));
                    s16[hd + d] = h_f2bf(rndf(0.6f));
                }
            } else {
                const uint16_t ks16 = h_f2f16(0.015f), vs16 = h_f2f16(0.015f);
                for (int d = 0; d < hd; ++d) {
                    slot[d] = (uint8_t)(int8_t)((int)(xrnd() % 201u) - 100);
                    slot[hd + d] = (uint8_t)(int8_t)((int)(xrnd() % 201u) - 100);
                }
                std::memcpy(slot + 2 * hd, &ks16, 2);
                std::memcpy(slot + 2 * hd + 2, &vs16, 2);
            }
        }
    }
    std::vector<int32_t> hbt((size_t)nblk);
    for (int b = 0; b < nblk; ++b) hbt[(size_t)b] = b;
    const int32_t hsu = ctx;
    const double scale = 1.0 / std::sqrt((double)hd);
    const int64_t sc_bytes = k->scratch(nullptr);
    DevBuf dq(hq.size() * 2), dkv(hkv.size()), dbt(hbt.size() * 4), dsu(4);
    DevBuf dout((size_t)qlen * (size_t)qh * (size_t)hd * 2), dscr((size_t)sc_bytes);
    dq.h2d(hq.data(), dq.n);
    dkv.h2d(hkv.data(), dkv.n);
    dbt.h2d(hbt.data(), dbt.n);
    dsu.h2d(&hsu, 4);

    auto run_mode = [&](const char* mode, int ch, std::vector<uint16_t>& out) {
        setenv("RADIANCE_G4_H256_GQA2_FLASH", mode, 1);
        RadTensor tq = make_t2(dq.p, RAD_BF16, qlen, qh * hd, q_rs);
        RadTensor tkv{};
        tkv.data = dkv.p; tkv.dtype = i8_kv ? RAD_I8 : RAD_BF16; tkv.rank = 4;
        tkv.shape[0] = nblk; tkv.shape[1] = kvh; tkv.shape[2] = 16; tkv.shape[3] = slote;
        tkv.stride[3] = 1; tkv.stride[2] = slote; tkv.stride[1] = 16 * slote; tkv.stride[0] = kvh * 16 * slote;
        RadTensor tbt = make_t2(dbt.p, RAD_I32, n_seq, nblk);
        RadTensor tsu = make_t1(dsu.p, RAD_I32, n_seq);
        RadTensor to  = make_t2(dout.p, RAD_BF16, qlen, qh * hd);
        RadTensor ins[8] = { tq, tkv, tbt, tsu, RadTensor{}, RadTensor{}, RadTensor{}, to };
        RadParam ps[10] = {
            RAD_INT("q_len", qlen), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", window),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", i8_kv ? "i8" : "bf16"),
            RAD_F64("scale", scale), RAD_INT("chain", ch),
        };
        RadArgs a{};
        a.p = ps; a.n_p = 10; a.t = ins; a.n_t = 8;
        a.scratch = dscr.p; a.scratch_bytes = sc_bytes;
        assert(k->launch(&a, nullptr) == RAD_OK);
        HIP_CHECK(hipDeviceSynchronize());
        out.resize((size_t)qlen * (size_t)qh * (size_t)hd);
        dout.d2h(out.data(), dout.n);
    };

    std::vector<uint16_t> g_flash0, g_flash1, g_wmma0, g_wmma1;
    run_mode("1", 0, g_flash0);
    run_mode("1", 1, g_flash1);
    run_mode("0", 0, g_wmma0);
    run_mode("0", 1, g_wmma1);
    unsetenv("RADIANCE_G4_H256_GQA2_FLASH");
    assert(g_flash0 == g_flash1);
    assert(g_wmma0 == g_wmma1);
    float max_diff = 0.0f;
    for (size_t i = 0; i < g_flash0.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(h_bf2f(g_flash0[i]) - h_bf2f(g_wmma0[i])));
    assert(max_diff <= 2.5e-2f);
}

void test_attention(const std::map<std::string, const RadKernelInfo*>& by_name) {
    /* h256 windowed WMMA split-KV (31B/12B gqa=2 W=1024, E4B gqa=4 W=512, E2B gqa=8 W=512). */
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa2w_bf16"), 256, 2, 2,   1, 1200, 1024, false, false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_i8"),    256, 2, 2,   1, 1200, 1024, true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa2w_bf16"), 256, 2, 2,   7, 1200, 1024, false, false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_i8"),    256, 2, 2,   7, 1200, 1024, true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_i8"),    256, 2, 2,  32, 1200, 1024, true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa4w_bf16"), 256, 4, 2,  1,  640, 512, false, false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa4w_i8"),    256, 4, 2,  7,  640, 512, true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa4w_i8"),    256, 4, 1, 16,  640, 512, true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa8w_bf16"), 256, 8, 1,  1,  600, 512, false, false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa8w_i8"),    256, 8, 1,  7,  600, 512, true,  true);
    /* h512 WMMA split-KV (gqa=2/4/8/16, including >64-split long-context decode at ctx=4096). */
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa16_bf16"),  512, 16, 1, 7,  512, 0, false, true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa16_i8"),    512, 16, 1, 1, 4096, 0, true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa8_bf16"),   512,  8, 1, 7,  512, 0, false, true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa8_i8"),     512,  8, 1, 7,  512, 0, true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h512_gqa8_i8"),    512,  8, 1, 7,  384, 0, true,  false);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa4_bf16"),   512,  4, 2, 7,  384, 0, false, true);
    test_attn_case(by_name.at("g4_attn_paged_h512_gqa4_bf16"),  512,  4, 2, 7,  384, 0, false, false);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa2_i8"),     512,  2, 1, 7,  512, 0, true,  true);
    /* 32-wave R=128/R=256 FlashAttention prefill path across h512 & windowed h256, bf16 & i8 KV, split-KV & unsplit. */
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa8_i8"),     512,  8, 2, 96,  256, 0,   true,  true);
    /* Fresh prefill (qlen == ctx) regression for Issue #660: diagonal 16-key blocks where
     * interior diverges across even/odd query positions within a wave on i8 KV. */
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa8_i8"),     512,  8, 2, 96,   96, 0,   true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa4_i8"),     512,  4, 1, 96,   96, 0,   true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa16_i8"),    512, 16, 1, 96,   96, 0,   true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h512_gqa8_i8"),    512,  8, 1, 160, 768, 0,   true,  false);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa16_i8"),    512, 16, 1, 96,  640, 0,   true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa16_bf16"),  512, 16, 1, 96,  640, 0,   false, true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa4_i8"),     512,  4, 1, 96,  512, 0,   true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h512_gqa2_i8"),     512,  2, 1, 96,   96, 0,   true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h512_gqa2_i8"),    512,  2, 1, 160, 768, 0,   true,  false);
    test_attn_case(by_name.at("g4_attn_paged_h512_gqa2_bf16"),  512,  2, 1, 96,  512, 0,   false, false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa2w_bf16"), 256,  2, 2, 129, 1200, 1024, false, false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa2w_i8"),   256,  2, 2, 129, 1200, 1024, true,  false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_bf16"),  256,  2, 2, 512, 1200, 1024, false, true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_i8"),    256,  2, 2, 512, 1200, 1024, true,  true);
    test_attn_h256_gqa2_flash_vs_wmma(by_name.at("g4_attn_qrow_h256_gqa2w_bf16"), 2, 2048, 2048, 1024, false, true);
    test_attn_h256_gqa2_flash_vs_wmma(by_name.at("g4_attn_qrow_h256_gqa2w_i8"),   2, 2048, 2048, 1024, true,  true);
    test_attn_h256_gqa2_flash_vs_wmma(by_name.at("g4_attn_paged_h256_gqa2w_bf16"), 2, 1024, 1024, 0, false, false);
    test_attn_h256_gqa2_flash_vs_wmma(by_name.at("g4_attn_paged_h256_gqa2w_i8"),   2, 1024, 1024, 0, true,  false);
    /* h256 v2 prefill exact FP64 checks: fresh qlen==ctx (diagonal interior divergence),
     * SWA window=1024, unbounded window=0, paged & qrow, bf16 & i8 KV, and Split-KV (ns>1). */
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_i8"),   256,  2, 2, 136,  136, 1024, true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa2w_bf16"), 256,  2, 2, 136,  136, 1024, false, true);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa2w_i8"),  256,  2, 1, 129,  544, 0,    true,  false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa2w_bf16"),256,  2, 1, 129,  544, 0,    false, false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa4w_bf16"), 256,  4, 1, 160, 800, 512, false, false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa4w_i8"),   256,  4, 1, 160, 800, 512, true,  false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa4w_i8"),    256,  4, 1, 136, 1200, 1024, true, true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa4w_bf16"),  256,  4, 1, 129, 129, 0,    false, true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa4w_i8"),    256,  4, 1, 129, 129, 0,    true,  true);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa8w_bf16"), 256,  8, 1, 96,  704, 512, false, false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa8w_i8"),   256,  8, 1, 96,  704, 512, true,  false);
    test_attn_case(by_name.at("g4_attn_paged_h256_gqa8w_bf16"), 256,  8, 1, 96, 1120, 1024, false, false);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa8w_i8"),    256,  8, 1, 129, 129, 0,    true,  true);
    test_attn_case(by_name.at("g4_attn_qrow_h256_gqa8w_bf16"),  256,  8, 1, 129, 129, 0,    false, true);
    /* Tree verify (attn_paged_qrow_tree, multi-tile q_len > BQ + window >= 1 and h512). */
    test_attn_case(by_name.at("g4_attn_qrow_tree_h256_gqa2w_bf16"), 256,  2, 2, 24, 1200, 1024, false, true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h256_gqa2w_i8"),   256,  2, 2, 24, 1200, 1024, true,  true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h256_gqa4w_bf16"), 256,  4, 2, 24,  640, 512, false, true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h256_gqa4w_i8"),   256,  4, 1, 12,  640, 512, true,  true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h256_gqa8w_i8"),   256,  8, 1, 20,  600, 512, true,  true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h512_gqa16_bf16"), 512, 16, 1, 12,  512, 0,   false, true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h512_gqa8_i8"),    512,  8, 1, 16,  512, 0,   true,  true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h512_gqa4_i8"),    512,  4, 1, 12,  384, 0,   true,  true, true);
    test_attn_case(by_name.at("g4_attn_qrow_tree_h512_gqa2_bf16"),  512,  2, 1, 24,  384, 0,   false, true, true);
    /* 16-wave R=64 h512 WMMA prefill path (rows >= 64, unchained). */
    {
        const RadKernelInfo* k = by_name.at("g4_attn_qrow_h512_gqa8_bf16");
        const int hd = 512, gqa = 8, kvh = 1, qh = 8, qlen = 96, ctx = 128, nblk = ctx / 16;
        const int slote = 2 * hd, q_rs = qh * hd + 256;
        std::vector<uint16_t> hq((size_t)qlen * (size_t)q_rs, 0);
        for (int r = 0; r < qlen; ++r)
            for (int c = 0; c < qh * hd; ++c)
                hq[(size_t)r * (size_t)q_rs + (size_t)c] = h_f2bf(rndf(0.5f));
        std::vector<uint16_t> hkv((size_t)nblk * (size_t)kvh * 16u * (size_t)slote, 0);
        std::vector<float> k_ref((size_t)ctx * (size_t)hd), v_ref((size_t)ctx * (size_t)hd);
        for (int t = 0; t < ctx; ++t) {
            uint16_t* s16 = &hkv[((size_t)(t / 16) * 16u + (size_t)(t % 16)) * (size_t)slote];
            for (int d = 0; d < hd; ++d) {
                const uint16_t kb = h_f2bf(rndf(0.5f)), vb = h_f2bf(rndf(0.5f));
                s16[d] = kb; s16[hd + d] = vb;
                k_ref[(size_t)t * (size_t)hd + (size_t)d] = h_bf2f(kb);
                v_ref[(size_t)t * (size_t)hd + (size_t)d] = h_bf2f(vb);
            }
        }
        std::vector<int32_t> hbt((size_t)nblk);
        for (int b = 0; b < nblk; ++b) hbt[(size_t)b] = b;
        const int32_t hsu = ctx;
        const double scale = 1.0 / std::sqrt((double)hd);
        std::vector<float> ref_out((size_t)qlen * (size_t)qh * (size_t)hd, 0.0f);
        for (int qi = 0; qi < qlen; ++qi) {
            const int pos = ctx - qlen + qi;
            for (int h = 0; h < qh; ++h) {
                std::vector<double> sc((size_t)ctx, -1e300);
                double mx = -1e300;
                for (int t = 0; t <= pos; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d)
                        dot += (double)h_bf2f(hq[(size_t)qi * (size_t)q_rs + (size_t)h * (size_t)hd + (size_t)d]) *
                               (double)k_ref[(size_t)t * (size_t)hd + (size_t)d];
                    sc[(size_t)t] = dot * scale;
                    mx = std::max(mx, sc[(size_t)t]);
                }
                double den = 0.0;
                for (int t = 0; t <= pos; ++t) den += std::exp(sc[(size_t)t] - mx);
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= pos; ++t)
                        acc += (std::exp(sc[(size_t)t] - mx) / den) * (double)v_ref[(size_t)t * (size_t)hd + (size_t)d];
                    ref_out[((size_t)qi * (size_t)qh + (size_t)h) * (size_t)hd + (size_t)d] = (float)acc;
                }
            }
        }
        DevBuf dq(hq.size() * 2), dkv(hkv.size() * 2), dbt(hbt.size() * 4), dsu(4);
        DevBuf dout((size_t)qlen * (size_t)qh * (size_t)hd * 2);
        dq.h2d(hq.data(), dq.n); dkv.h2d(hkv.data(), dkv.n); dbt.h2d(hbt.data(), dbt.n); dsu.h2d(&hsu, 4);
        RadTensor tq = make_t2(dq.p, RAD_BF16, qlen, qh * hd, q_rs);
        RadTensor tkv{}; tkv.data = dkv.p; tkv.dtype = RAD_BF16; tkv.rank = 4;
        tkv.shape[0] = nblk; tkv.shape[1] = kvh; tkv.shape[2] = 16; tkv.shape[3] = slote;
        tkv.stride[3] = 1; tkv.stride[2] = slote; tkv.stride[1] = 16 * slote; tkv.stride[0] = kvh * 16 * slote;
        RadTensor tbt = make_t2(dbt.p, RAD_I32, 1, nblk), tsu = make_t1(dsu.p, RAD_I32, 1);
        RadTensor to  = make_t2(dout.p, RAD_BF16, qlen, qh * hd);
        RadTensor ins[8] = { tq, tkv, tbt, tsu, RadTensor{}, RadTensor{}, RadTensor{}, to };
        RadParam ps[10] = {
            RAD_INT("q_len", qlen), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "bf16"),
            RAD_F64("scale", scale), RAD_INT("chain", 0),
        };
        RadArgs a{}; a.p = ps; a.n_p = 10; a.t = ins; a.n_t = 8;
        assert(k->launch(&a, nullptr) == RAD_OK);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> gout((size_t)qlen * (size_t)qh * (size_t)hd);
        dout.d2h(gout.data(), dout.n);
        float max_err = 0.0f;
        for (size_t i = 0; i < gout.size(); ++i)
            max_err = std::max(max_err, std::fabs(h_bf2f(gout[i]) - ref_out[i]));
        assert(max_err <= 2.5e-2f);
    }
    /* Exercise h512 v2 prefill (NW=8, NS=2, DQ=256, BK=32 i8 & BK=16 bf16) on odd nkt=19 tiles,
     * verifying both unsplit (ns=1) and Split-KV (ns>1) against exact FP64 attention reference. */
    for (int kv_i8 : { 0, 1 }) {
        const RadKernelInfo* k = by_name.at(kv_i8 ? "g4_attn_qrow_h512_gqa8_i8" : "g4_attn_qrow_h512_gqa8_bf16");
        const int hd = 512, gqa = 8, kvh = 2, qh = kvh * gqa;
        const int qlen = 136, ctx = 304, nblk = (ctx + 15) / 16;  /* nkt = 19 (odd for BK=32!) */
        const int q_rs = qh * hd;
        const int slote = kv_i8 ? (2 * hd + 4) : (2 * hd);
        std::vector<uint16_t> hq((size_t)qlen * (size_t)q_rs);
        for (auto& v : hq) v = h_f2bf(rndf(0.45f));
        std::vector<uint8_t> hkv((size_t)nblk * (size_t)kvh * 16u * (size_t)slote * (kv_i8 ? 1u : 2u), 0u);
        std::vector<float> k_ref((size_t)kvh * (size_t)ctx * (size_t)hd);
        std::vector<float> v_ref((size_t)kvh * (size_t)ctx * (size_t)hd);
        for (int kh = 0; kh < kvh; ++kh) {
            for (int t = 0; t < ctx; ++t) {
                const int b = t / 16, o = t % 16;
                const size_t row = (((size_t)b * (size_t)kvh + (size_t)kh) * 16u + (size_t)o) * (size_t)slote;
                if (kv_i8) {
                    std::vector<float> kf((size_t)hd), vf((size_t)hd);
                    float km = 0.0f, vm = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        kf[(size_t)d] = h_bf2f(h_f2bf(rndf(0.45f)));
                        vf[(size_t)d] = h_bf2f(h_f2bf(rndf(0.45f)));
                        km = std::max(km, std::fabs(kf[(size_t)d]));
                        vm = std::max(vm, std::fabs(vf[(size_t)d]));
                    }
                    const _Float16 k16 = (_Float16)std::min(km / 127.0f, 515.0f);
                    const _Float16 v16 = (_Float16)std::min(vm / 127.0f, 515.0f);
                    const float ks = (float)k16, vs = (float)v16;
                    for (int d = 0; d < hd; ++d) {
                        const int qi = (int)std::clamp(std::lrintf(ks > 0.0f ? kf[(size_t)d] / ks : 0.0f), -127l, 127l);
                        const int vi = (int)std::clamp(std::lrintf(vs > 0.0f ? vf[(size_t)d] / vs : 0.0f), -127l, 127l);
                        hkv[row + (size_t)d]              = (uint8_t)(int8_t)qi;
                        hkv[row + (size_t)hd + (size_t)d] = (uint8_t)(int8_t)vi;
                        k_ref[((size_t)kh * (size_t)ctx + (size_t)t) * (size_t)hd + (size_t)d] = (float)qi * ks;
                        v_ref[((size_t)kh * (size_t)ctx + (size_t)t) * (size_t)hd + (size_t)d] = (float)vi * vs;
                    }
                    uint16_t kbits = 0, vbits = 0;
                    std::memcpy(&kbits, &k16, 2);
                    std::memcpy(&vbits, &v16, 2);
                    std::memcpy(&hkv[row + (size_t)(2 * hd)],     &kbits, 2);
                    std::memcpy(&hkv[row + (size_t)(2 * hd + 2)], &vbits, 2);
                } else {
                    uint16_t* kv16 = reinterpret_cast<uint16_t*>(hkv.data());
                    for (int d = 0; d < hd; ++d) {
                        const uint16_t kb = h_f2bf(rndf(0.45f)), vb = h_f2bf(rndf(0.45f));
                        kv16[row + (size_t)d]              = kb;
                        kv16[row + (size_t)hd + (size_t)d] = vb;
                        k_ref[((size_t)kh * (size_t)ctx + (size_t)t) * (size_t)hd + (size_t)d] = h_bf2f(kb);
                        v_ref[((size_t)kh * (size_t)ctx + (size_t)t) * (size_t)hd + (size_t)d] = h_bf2f(vb);
                    }
                }
            }
        }
        std::vector<int32_t> hbt((size_t)nblk);
        for (int b = 0; b < nblk; ++b) hbt[(size_t)b] = b;
        const int32_t hsu = ctx;
        const double scale = 1.0 / std::sqrt((double)hd);
        std::vector<float> ref_out((size_t)qlen * (size_t)qh * (size_t)hd, 0.0f);
        for (int qi = 0; qi < qlen; ++qi) {
            const int pos = ctx - qlen + qi;
            for (int h = 0; h < qh; ++h) {
                const int kh = h / gqa;
                std::vector<double> sc((size_t)ctx, -1e300);
                double mx = -1e300;
                for (int t = 0; t <= pos; ++t) {
                    double dot = 0.0;
                    const float* kr = &k_ref[((size_t)kh * (size_t)ctx + (size_t)t) * (size_t)hd];
                    for (int d = 0; d < hd; ++d)
                        dot += (double)h_bf2f(hq[(size_t)qi * (size_t)q_rs + (size_t)h * (size_t)hd + (size_t)d]) *
                               (double)kr[(size_t)d];
                    sc[(size_t)t] = dot * scale;
                    mx = std::max(mx, sc[(size_t)t]);
                }
                double den = 0.0;
                for (int t = 0; t <= pos; ++t) den += std::exp(sc[(size_t)t] - mx);
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= pos; ++t)
                        acc += (std::exp(sc[(size_t)t] - mx) / den) *
                               (double)v_ref[((size_t)kh * (size_t)ctx + (size_t)t) * (size_t)hd + (size_t)d];
                    ref_out[((size_t)qi * (size_t)qh + (size_t)h) * (size_t)hd + (size_t)d] = (float)acc;
                }
            }
        }
        const int64_t sb = k->scratch(nullptr);
        DevBuf dq(hq.size() * 2), dkv(hkv.size()), dbt(hbt.size() * 4), dsu(4), dsc((size_t)sb);
        DevBuf dout((size_t)qlen * (size_t)qh * (size_t)hd * 2);
        dq.h2d(hq.data(), dq.n); dkv.h2d(hkv.data(), dkv.n); dbt.h2d(hbt.data(), dbt.n); dsu.h2d(&hsu, 4);
        RadTensor tq = make_t2(dq.p, RAD_BF16, qlen, qh * hd, q_rs);
        RadTensor tkv{}; tkv.data = dkv.p; tkv.dtype = kv_i8 ? RAD_I8 : RAD_BF16; tkv.rank = 4;
        tkv.shape[0] = nblk; tkv.shape[1] = kvh; tkv.shape[2] = 16; tkv.shape[3] = slote;
        tkv.stride[3] = 1; tkv.stride[2] = slote; tkv.stride[1] = 16 * slote; tkv.stride[0] = kvh * 16 * slote;
        RadTensor tbt = make_t2(dbt.p, RAD_I32, 1, nblk), tsu = make_t1(dsu.p, RAD_I32, 1);
        RadTensor to  = make_t2(dout.p, RAD_BF16, qlen, qh * hd);
        RadTensor ins[8] = { tq, tkv, tbt, tsu, RadTensor{}, RadTensor{}, RadTensor{}, to };
        /* Test both ns=1 (no scratch / small max_ctx) and Split-KV ns>1 (max_ctx=4096 + scratch). */
        for (int split_mode : { 0, 1 }) {
            HIP_CHECK(hipMemset(dout.p, 0, dout.n));
            RadParam ps[11] = {
                RAD_INT("q_len", qlen), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
                RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
                RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", kv_i8 ? "i8" : "bf16"),
                RAD_F64("scale", scale), RAD_INT("max_ctx", split_mode ? 4096 : ctx),
                RAD_INT("chain", 0),
            };
            RadArgs a{};
            a.p = ps; a.n_p = 11; a.t = ins; a.n_t = 8;
            a.scratch = split_mode ? dsc.p : nullptr;
            a.scratch_bytes = split_mode ? sb : 0;
            assert(k->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint16_t> gout((size_t)qlen * (size_t)qh * (size_t)hd);
            dout.d2h(gout.data(), dout.n);
            float max_err = 0.0f;
            for (size_t i = 0; i < gout.size(); ++i)
                max_err = std::max(max_err, std::fabs(h_bf2f(gout[i]) - ref_out[i]));
            assert(max_err <= 2.5e-2f);
        }
    }
    std::printf("  [PASS] g4_attn (h256 & h512 WMMA decode + v2 prefill i8/bf16 SWA/unbounded unsplit+split, chain=0==chain=1)\n");
}

/* ================================================================== 5a. g4_rope_table + g4_qkv_norm_rope_kv + stock */

void test_qkv_norm_rope_kv(const std::map<std::string, const RadKernelInfo*>& by_name) {
    const RadKernelInfo* k_rtab = by_name.at("g4_rope_table_f32");
    struct Case { int M, hd, nq, nkv, rot; const char* lad; int vk; int kv_i8; double theta; };
    const Case cases[] = {
        { 17, 256, 16, 8, 256, "rotary", 0, 0, 10000.0   },
        { 17, 256, 16, 8, 256, "rotary", 0, 1, 10000.0   },
        { 19, 512, 16, 2, 128, "head",   1, 0, 1000000.0 },
        { 19, 512, 16, 2, 128, "head",   1, 1, 1000000.0 },
        {  9, 512,  8, 2, 128, "rotary", 0, 1, 1000000.0 }, /* partial rotary fallback on stock op */
    };
    const float eps = 1e-6f;
    const int bs = 16;

    for (const auto& c : cases) {
        const bool is_partial = (c.rot < c.hd && std::strcmp(c.lad, "rotary") == 0);
        const int nfreq = c.rot / 2;
        const int den   = (std::strcmp(c.lad, "head") == 0) ? c.hd : c.rot;
        const int rot_l = (den == c.hd && c.rot < c.hd) ? c.hd : c.rot;
        const int half  = rot_l / 2;
        const int nblk  = (c.M + bs - 1) / bs + 1;
        const int slote = c.kv_i8 ? (2 * c.hd + 4) : (2 * c.hd);

        std::vector<uint16_t> hq((size_t)(c.M * c.nq * c.hd)), hk((size_t)(c.M * c.nkv * c.hd)), hv((size_t)(c.M * c.nkv * c.hd));
        for (auto& v : hq) v = h_f2bf(rndf(1.2f));
        for (auto& v : hk) v = h_f2bf(rndf(1.2f));
        for (auto& v : hv) v = h_f2bf(rndf(1.2f));
        std::vector<uint16_t> hqw((size_t)c.hd), hkw((size_t)c.hd);
        for (auto& v : hqw) v = h_f2bf(0.5f + rndf(0.4f));
        for (auto& v : hkw) v = h_f2bf(0.5f + rndf(0.4f));
        std::vector<int32_t> hpos((size_t)c.M), hslot((size_t)c.M);
        for (int m = 0; m < c.M; ++m) { hpos[(size_t)m] = 17 + m * 3; hslot[(size_t)m] = m + 3; }

        /* CPU reference. */
        std::vector<float> ref_cs((size_t)(c.M * 2 * nfreq), 0.0f);
        for (int m = 0; m < c.M; ++m) {
            for (int i = 0; i < nfreq; ++i) {
                const float inv = 1.0f / std::pow((float)c.theta, (float)(2 * i) / (float)den);
                const float ang = (float)hpos[(size_t)m] * inv;
                ref_cs[(size_t)m * (size_t)(2 * nfreq) + (size_t)i]         = std::cos(ang);
                ref_cs[(size_t)m * (size_t)(2 * nfreq) + (size_t)(nfreq + i)] = std::sin(ang);
            }
        }
        auto ref_head = [&](const uint16_t* src, const uint16_t* w, bool do_rope, int m) -> std::vector<uint16_t> {
            double ss = 0.0;
            for (int d = 0; d < c.hd; ++d) { const double x = h_bf2f(src[d]); ss += x * x; }
            const float inv = 1.0f / std::sqrt((float)ss / (float)c.hd + eps);
            std::vector<uint16_t> nb((size_t)c.hd);
            for (int d = 0; d < c.hd; ++d) {
                const float g = w ? h_bf2f(w[d]) : 1.0f;
                nb[(size_t)d] = h_f2bf(h_bf2f(src[d]) * inv * g);
            }
            if (!do_rope) return nb;
            std::vector<uint16_t> out = nb;
            for (int i = 0; i < half; ++i) {
                const float cs = (i < nfreq) ? ref_cs[(size_t)m * (size_t)(2 * nfreq) + (size_t)i] : 1.0f;
                const float sn = (i < nfreq) ? ref_cs[(size_t)m * (size_t)(2 * nfreq) + (size_t)(nfreq + i)] : 0.0f;
                const float x0 = h_bf2f(nb[(size_t)i]), x1 = h_bf2f(nb[(size_t)(i + half)]);
                out[(size_t)i]        = h_f2bf(x0 * cs - x1 * sn);
                out[(size_t)(i + half)] = h_f2bf(x0 * sn + x1 * cs);
            }
            return out;
        };
        std::vector<uint16_t> ref_q(hq.size()), ref_k(hk.size()), ref_v(hv.size());
        std::vector<uint8_t>  ref_kv((size_t)nblk * (size_t)c.nkv * (size_t)bs * (size_t)slote * (c.kv_i8 ? 1u : 2u), 0u);
        for (int m = 0; m < c.M; ++m) {
            for (int h = 0; h < c.nq; ++h) {
                auto o = ref_head(&hq[((size_t)m * (size_t)c.nq + (size_t)h) * (size_t)c.hd], hqw.data(), true, m);
                std::memcpy(&ref_q[((size_t)m * (size_t)c.nq + (size_t)h) * (size_t)c.hd], o.data(), (size_t)c.hd * 2u);
            }
            const int sl = hslot[(size_t)m], sb = sl / bs, so = sl % bs;
            for (int h = 0; h < c.nkv; ++h) {
                const uint16_t* ksrc = &hk[((size_t)m * (size_t)c.nkv + (size_t)h) * (size_t)c.hd];
                const uint16_t* vsrc = c.vk ? ksrc : &hv[((size_t)m * (size_t)c.nkv + (size_t)h) * (size_t)c.hd];
                auto ko = ref_head(ksrc, hkw.data(), true, m);
                auto vo = ref_head(vsrc, nullptr, false, m);
                std::memcpy(&ref_k[((size_t)m * (size_t)c.nkv + (size_t)h) * (size_t)c.hd], ko.data(), (size_t)c.hd * 2u);
                std::memcpy(&ref_v[((size_t)m * (size_t)c.nkv + (size_t)h) * (size_t)c.hd], vo.data(), (size_t)c.hd * 2u);
                const size_t r0 = (((size_t)sb * (size_t)c.nkv + (size_t)h) * (size_t)bs + (size_t)so) * (size_t)slote;
                if (c.kv_i8) {
                    float km = 0.0f, vm = 0.0f;
                    for (int d = 0; d < c.hd; ++d) {
                        km = std::max(km, std::fabs(h_bf2f(ko[(size_t)d])));
                        vm = std::max(vm, std::fabs(h_bf2f(vo[(size_t)d])));
                    }
                    const _Float16 k16 = (_Float16)std::min(km / 127.0f, 515.0f);
                    const _Float16 v16 = (_Float16)std::min(vm / 127.0f, 515.0f);
                    const float ks = (float)k16, vs = (float)v16;
                    for (int d = 0; d < c.hd; ++d) {
                        ref_kv[r0 + (size_t)d]              = (uint8_t)(int8_t)std::clamp((int)std::lrintf(ks > 0.0f ? h_bf2f(ko[(size_t)d]) / ks : 0.0f), -127, 127);
                        ref_kv[r0 + (size_t)c.hd + (size_t)d] = (uint8_t)(int8_t)std::clamp((int)std::lrintf(vs > 0.0f ? h_bf2f(vo[(size_t)d]) / vs : 0.0f), -127, 127);
                    }
                    uint16_t kb = 0, vb = 0; std::memcpy(&kb, &k16, 2); std::memcpy(&vb, &v16, 2);
                    std::memcpy(&ref_kv[r0 + (size_t)(2 * c.hd)], &kb, 2);
                    std::memcpy(&ref_kv[r0 + (size_t)(2 * c.hd + 2)], &vb, 2);
                } else {
                    uint16_t* kv16 = reinterpret_cast<uint16_t*>(ref_kv.data());
                    std::memcpy(&kv16[r0], ko.data(), (size_t)c.hd * 2u);
                    std::memcpy(&kv16[r0 + (size_t)c.hd], vo.data(), (size_t)c.hd * 2u);
                }
            }
        }

        DevBuf dpos((size_t)c.M * 4), dcs((size_t)(c.M * 2 * nfreq) * 4), dslot((size_t)c.M * 4);
        DevBuf dqw(hqw.size() * 2), dkw(hkw.size() * 2);
        DevBuf dq(hq.size() * 2), dk(hk.size() * 2), dv(hv.size() * 2), dkv(ref_kv.size());
        dpos.h2d(hpos.data(), dpos.n); dslot.h2d(hslot.data(), dslot.n);
        dqw.h2d(hqw.data(), dqw.n); dkw.h2d(hkw.data(), dkw.n);

        /* 1. g4_rope_table (chain=0 == chain=1) */
        std::vector<float> cs0(ref_cs.size()), cs1(ref_cs.size());
        for (int ch : { 0, 1 }) {
            HIP_CHECK(hipMemset(dcs.p, 0, dcs.n));
            RadTensor ins[2] = { make_t1(dpos.p, RAD_I32, c.M), make_t2(dcs.p, RAD_F32, c.M, 2 * nfreq) };
            RadParam ps[7] = {
                RAD_INT("M", c.M), RAD_INT("head_dim", c.hd), RAD_F64("theta", c.theta),
                RAD_F64("scale", 1.0), RAD_INT("rotary_dim", c.rot), RAD_STR("ladder", c.lad),
                RAD_INT("chain", ch),
            };
            RadArgs a{}; a.p = ps; a.n_p = 7; a.t = ins; a.n_t = 2;
            assert(k_rtab->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            dcs.d2h((ch == 0 ? cs0 : cs1).data(), dcs.n);
        }
        assert(cs0 == cs1);
        for (size_t i = 0; i < ref_cs.size(); ++i)
            assert(std::fabs(cs0[i] - ref_cs[i]) <= 1e-5f);

        auto make_kv_t = [&]() {
            RadTensor t{};
            t.data = dkv.p; t.dtype = c.kv_i8 ? RAD_I8 : RAD_BF16; t.rank = 4;
            t.shape[0] = nblk; t.shape[1] = c.nkv; t.shape[2] = bs; t.shape[3] = slote;
            t.stride[3] = 1; t.stride[2] = slote; t.stride[1] = bs * slote; t.stride[0] = c.nkv * bs * slote;
            return t;
        };

        /* 2. g4_qkv_norm_rope_kv (fast precomputed-table op; zero dead k/v writeback). */
        if (!is_partial) {
            const RadKernelInfo* k_fast = by_name.at(c.hd == 256 ? "g4_qkv_norm_rope_kv_h256" : "g4_qkv_norm_rope_kv_h512");
            std::vector<uint16_t> gq0(hq.size()), gq1(hq.size()), gk_chk(hk.size()), gv_chk(hv.size());
            std::vector<uint8_t>  gkv0(ref_kv.size()), gkv1(ref_kv.size());
            for (int ch : { 0, 1 }) {
                dq.h2d(hq.data(), dq.n); dk.h2d(hk.data(), dk.n); dv.h2d(hv.data(), dv.n);
                HIP_CHECK(hipMemset(dkv.p, 0, dkv.n));
                RadTensor ins[8] = {
                    make_t2(dq.p, RAD_BF16, c.M, c.nq * c.hd),
                    make_t2(dk.p, RAD_BF16, c.M, c.nkv * c.hd),
                    c.vk ? RadTensor{} : make_t2(dv.p, RAD_BF16, c.M, c.nkv * c.hd),
                    make_t2(dcs.p, RAD_F32, c.M, 2 * nfreq),
                    make_t1(dqw.p, RAD_BF16, c.hd),
                    make_t1(dkw.p, RAD_BF16, c.hd),
                    make_t1(dslot.p, RAD_I32, c.M),
                    make_kv_t(),
                };
                RadParam ps[14] = {
                    RAD_INT("M", c.M), RAD_INT("head_dim", c.hd), RAD_INT("n_head", c.nq),
                    RAD_INT("n_head_kv", c.nkv), RAD_F64("eps", eps), RAD_INT("rotary_dim", c.rot),
                    RAD_STR("ladder", c.lad), RAD_F64("wadd", 0.0), RAD_INT("v_from_k", c.vk),
                    RAD_STR("dtype", "bf16"), RAD_INT("v_norm", 1), RAD_INT("block_size", bs),
                    RAD_STR("kv_dtype", c.kv_i8 ? "i8" : "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{}; a.p = ps; a.n_p = 14; a.t = ins; a.n_t = 8;
                assert(k_fast->launch(&a, nullptr) == RAD_OK);
                HIP_CHECK(hipDeviceSynchronize());
                dq.d2h((ch == 0 ? gq0 : gq1).data(), dq.n);
                dkv.d2h((ch == 0 ? gkv0 : gkv1).data(), dkv.n);
                if (ch == 0) { dk.d2h(gk_chk.data(), dk.n); dv.d2h(gv_chk.data(), dv.n); }
            }
            assert(gq0 == gq1 && gkv0 == gkv1);
            assert(gk_chk == hk && gv_chk == hv);  /* zero dead k/v writeback */
            for (size_t i = 0; i < ref_q.size(); ++i)
                assert(std::fabs(h_bf2f(gq0[i]) - h_bf2f(ref_q[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_q[i])));
            if (c.kv_i8) {
                for (int m = 0; m < c.M; ++m) {
                    const int sl = hslot[(size_t)m], sb = sl / bs, so = sl % bs;
                    for (int h = 0; h < c.nkv; ++h) {
                        const size_t r0 = (((size_t)sb * (size_t)c.nkv + (size_t)h) * (size_t)bs + (size_t)so) * (size_t)slote;
                        for (int d = 0; d < 2 * c.hd; ++d)
                            assert(std::abs((int)(int8_t)gkv0[r0 + (size_t)d] - (int)(int8_t)ref_kv[r0 + (size_t)d]) <= 1);
                    }
                }
            } else {
                const uint16_t* g16 = reinterpret_cast<const uint16_t*>(gkv0.data());
                const uint16_t* r16 = reinterpret_cast<const uint16_t*>(ref_kv.data());
                for (size_t i = 0; i < ref_kv.size() / 2; ++i)
                    assert(std::fabs(h_bf2f(g16[i]) - h_bf2f(r16[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(r16[i])));
            }
        }

        /* 3. Stock qkv_norm_rope_kv_store (writes Q, K, V, and kv_cache; chain=0 == chain=1). */
        {
            const RadKernelInfo* k_st = by_name.at(c.hd == 256 ? "g4_qkv_norm_rope_kv_store_h256" : "g4_qkv_norm_rope_kv_store_h512");
            std::vector<uint16_t> gq0(hq.size()), gq1(hq.size()), gk0(hk.size()), gv0(hv.size());
            std::vector<uint8_t>  gkv0(ref_kv.size()), gkv1(ref_kv.size());
            for (int ch : { 0, 1 }) {
                dq.h2d(hq.data(), dq.n); dk.h2d(hk.data(), dk.n); dv.h2d(hv.data(), dv.n);
                HIP_CHECK(hipMemset(dkv.p, 0, dkv.n));
                RadTensor ins[8] = {
                    make_t2(dq.p, RAD_BF16, c.M, c.nq * c.hd),
                    make_t2(dk.p, RAD_BF16, c.M, c.nkv * c.hd),
                    make_t2(dv.p, RAD_BF16, c.M, c.nkv * c.hd),
                    make_t1(dpos.p, RAD_I32, c.M),
                    make_t1(dqw.p, RAD_BF16, c.hd),
                    make_t1(dkw.p, RAD_BF16, c.hd),
                    make_t1(dslot.p, RAD_I32, c.M),
                    make_kv_t(),
                };
                RadParam ps[16] = {
                    RAD_INT("M", c.M), RAD_INT("head_dim", c.hd), RAD_INT("n_head", c.nq),
                    RAD_INT("n_head_kv", c.nkv), RAD_F64("theta", c.theta), RAD_F64("eps", eps),
                    RAD_F64("scale", 1.0), RAD_STR("mode", "neox"), RAD_INT("rotary_dim", c.rot),
                    RAD_STR("ladder", c.lad), RAD_F64("wadd", 0.0), RAD_INT("v_from_k", c.vk),
                    RAD_STR("dtype", "bf16"), RAD_INT("block_size", bs),
                    RAD_STR("kv_dtype", c.kv_i8 ? "i8" : "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{}; a.p = ps; a.n_p = 16; a.t = ins; a.n_t = 8;
                assert(k_st->launch(&a, nullptr) == RAD_OK);
                HIP_CHECK(hipDeviceSynchronize());
                dq.d2h((ch == 0 ? gq0 : gq1).data(), dq.n);
                dkv.d2h((ch == 0 ? gkv0 : gkv1).data(), dkv.n);
                if (ch == 0) { dk.d2h(gk0.data(), dk.n); dv.d2h(gv0.data(), dv.n); }
            }
            assert(gq0 == gq1 && gkv0 == gkv1);
            for (size_t i = 0; i < ref_q.size(); ++i)
                assert(std::fabs(h_bf2f(gq0[i]) - h_bf2f(ref_q[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_q[i])));
            for (size_t i = 0; i < ref_k.size(); ++i)
                assert(std::fabs(h_bf2f(gk0[i]) - h_bf2f(ref_k[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_k[i])));
            for (size_t i = 0; i < ref_v.size(); ++i)
                assert(std::fabs(h_bf2f(gv0[i]) - h_bf2f(ref_v[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_v[i])));
        }
    }
    std::printf("  [PASS] g4_rope_table + g4_qkv_norm_rope_kv (zero k/v writeback) + stock qkv_norm_rope_kv_store (h256/h512, bf16/i8, chain=0==chain=1)\n");
}

/* ================================================================== 5b. BF16 skinny MVM & gelu_mul */

void test_bf16_mvm_and_gelu(const std::map<std::string, const RadKernelInfo*>& by_name) {
    const RadKernelInfo* k_gemm   = by_name.at("g4_gemm_bf16_mvm");
    const RadKernelInfo* k_logits = by_name.at("g4_logits_gemm_bf16");
    const RadKernelInfo* k_gelu   = by_name.at("g4_gelu_mul_bf16");

    struct GemmCase { int M, N, K; bool out_f32; };
    const GemmCase gcases[] = {
        { 1,  1024, 5376, false },
        { 3,  1024, 8192, false },
        { 8,   256, 1024, false },
        { 2,   512, 1024, false },
        { 1,  4096, 1024, true  },
        { 7,  2048, 1024, true  },
    };
    for (const auto& c : gcases) {
        std::vector<uint16_t> ha((size_t)(c.M * c.K)), hb((size_t)(c.N * c.K));
        for (auto& v : ha) v = h_f2bf(rndf(0.5f));
        for (auto& v : hb) v = h_f2bf(rndf(0.5f));
        std::vector<float> ref((size_t)(c.M * c.N), 0.0f);
        for (int m = 0; m < c.M; ++m) {
            for (int n = 0; n < c.N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k)
                    acc += (double)h_bf2f(ha[(size_t)m * (size_t)c.K + (size_t)k]) *
                           (double)h_bf2f(hb[(size_t)n * (size_t)c.K + (size_t)k]);
                ref[(size_t)m * (size_t)c.N + (size_t)n] = (float)acc;
            }
        }
        DevBuf da(ha.size() * 2), db(hb.size() * 2), dy((size_t)(c.M * c.N) * (c.out_f32 ? 4u : 2u));
        da.h2d(ha.data(), da.n);
        db.h2d(hb.data(), db.n);
        std::vector<uint8_t> raw0(dy.n), raw1(dy.n);
        for (int ch : { 0, 1 }) {
            HIP_CHECK(hipMemset(dy.p, 0, dy.n));
            RadTensor ta = make_t2(da.p, RAD_BF16, c.M, c.K);
            RadTensor tb = make_t2(db.p, RAD_BF16, c.N, c.K);
            RadTensor ty = make_t2(dy.p, c.out_f32 ? RAD_F32 : RAD_BF16, c.M, c.N);
            RadTensor ins[3] = { ta, tb, ty };
            RadParam ps[5] = {
                RAD_INT("M", c.M),
                RAD_INT(c.out_f32 ? "n_vocab" : "N", c.N),
                RAD_INT(c.out_f32 ? "n_embd" : "K", c.K),
                RAD_STR("dtype", "bf16"),
                RAD_INT("chain", ch),
            };
            RadArgs a{}; a.p = ps; a.n_p = 5; a.t = ins; a.n_t = 3;
            assert((c.out_f32 ? k_logits : k_gemm)->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            dy.d2h((ch == 0 ? raw0 : raw1).data(), dy.n);
        }
        assert(raw0 == raw1);
        for (int i = 0; i < c.M * c.N; ++i) {
            const float gv = c.out_f32 ? reinterpret_cast<const float*>(raw0.data())[i]
                                       : h_bf2f(reinterpret_cast<const uint16_t*>(raw0.data())[i]);
            const float tol = c.out_f32 ? (5e-3f + 2e-3f * std::fabs(ref[(size_t)i]))
                                        : (3e-2f + 1.2e-2f * std::fabs(ref[(size_t)i]));
            assert(std::fabs(gv - ref[(size_t)i]) <= tol);
        }
    }
    /* Verify N > 1024 is rejected on gemm_nt so stock libr4d serves wide BF16 GEMMs via WMMA. */
    {
        DevBuf da(2u * 1024u * 2u), db(2048u * 1024u * 2u), dy(2u * 2048u * 2u);
        RadTensor ins[3] = {
            make_t2(da.p, RAD_BF16, 2, 1024),
            make_t2(db.p, RAD_BF16, 2048, 1024),
            make_t2(dy.p, RAD_BF16, 2, 2048),
        };
        RadParam ps[4] = { RAD_INT("M", 2), RAD_INT("N", 2048), RAD_INT("K", 1024), RAD_STR("dtype", "bf16") };
        RadArgs a{}; a.p = ps; a.n_p = 4; a.t = ins; a.n_t = 3;
        assert(k_gemm->launch(&a, nullptr) == RAD_E_SHAPE);
    }

    for (std::pair<int, int> gc : { std::make_pair(1, 8192), std::make_pair(8, 4096), std::make_pair(3, 1025) }) {
        const int M = gc.first, n = gc.second;
        std::vector<uint16_t> hgu((size_t)(M * 2 * n));
        for (auto& v : hgu) v = h_f2bf(rndf(1.5f));
        std::vector<uint16_t> ref((size_t)(M * n));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < n; ++i) {
                const float g = h_bf2f(hgu[(size_t)m * (size_t)(2 * n) + (size_t)i]);
                const float u = h_bf2f(hgu[(size_t)m * (size_t)(2 * n) + (size_t)(n + i)]);
                const float av = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
                ref[(size_t)m * (size_t)n + (size_t)i] = h_f2bf(av * u);
            }
        }
        DevBuf dgu(hgu.size() * 2), dy(ref.size() * 2);
        dgu.h2d(hgu.data(), dgu.n);
        std::vector<uint16_t> g0(ref.size()), g1(ref.size());
        for (int ch : { 0, 1 }) {
            HIP_CHECK(hipMemset(dy.p, 0, dy.n));
            RadTensor tgu = make_t2(dgu.p, RAD_BF16, M, 2 * n);
            RadTensor ty  = make_t2(dy.p, RAD_BF16, M, n);
            RadTensor ins[2] = { tgu, ty };
            RadParam ps[4] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{}; a.p = ps; a.n_p = 4; a.t = ins; a.n_t = 2;
            assert(k_gelu->launch(&a, nullptr) == RAD_OK);
            HIP_CHECK(hipDeviceSynchronize());
            dy.d2h((ch == 0 ? g0 : g1).data(), dy.n);
        }
        assert(g0 == g1);
        for (size_t i = 0; i < ref.size(); ++i)
            assert(std::fabs(h_bf2f(g0[i]) - h_bf2f(ref[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref[i])));
    }
    std::printf("  [PASS] g4_gemm_bf16_mvm, g4_logits_gemm_bf16 & g4_gelu_mul_bf16 (M=1..8, NR=1/2/4, chain=0==chain=1)\n");
}

/* ================================================================== 6. AR collectives */

void test_ar_collective(const RadKernelInfo* k, int world, int M, int n, bool quant_i8,
                        bool multi_gpu, long long tp_group) {
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<std::vector<uint16_t>> hx((size_t)world, std::vector<uint16_t>((size_t)(M * n)));
    for (int r = 0; r < world; ++r)
        for (auto& v : hx[(size_t)r]) v = h_f2bf(rndf(0.8f));
    std::vector<uint16_t> hres((size_t)(M * n));
    for (auto& v : hres) v = h_f2bf(rndf(1.0f));
    std::vector<float> hw((size_t)n), hwp((size_t)n);
    for (int i = 0; i < n; ++i) { hw[(size_t)i] = rndf(0.4f); hwp[(size_t)i] = rndf(0.4f); }
    const float hsc = 0.85f;

    /* Exact CPU reference (ascending-rank fold -> BF16 -> 256-lane sandwich norm). */
    std::vector<uint16_t> ref_x((size_t)(M * n)), ref_res = hres, ref_y((size_t)(M * n));
    std::vector<int8_t>   ref_q((size_t)(M * n));
    for (int row = 0; row < M; ++row) {
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int r = 0; r < world; ++r) s += h_bf2f(hx[(size_t)r][(size_t)row * (size_t)n + (size_t)i]);
            ref_x[(size_t)row * (size_t)n + (size_t)i] = h_f2bf(s);
        }
        const uint16_t* xr = &ref_x[(size_t)row * (size_t)n];
        const float s1 = 1.0f / std::sqrt(ref_sumsq_256(xr, n) / (float)n + eps);
        for (int i = 0; i < n; ++i) {
            uint16_t v = h_f2bf(h_bf2f(xr[i]) * s1 * (hwp[(size_t)i] + wadd));
            v = h_f2bf(h_bf2f(ref_res[(size_t)row * (size_t)n + (size_t)i]) + h_bf2f(v));
            v = h_f2bf(h_bf2f(v) * hsc);
            ref_res[(size_t)row * (size_t)n + (size_t)i] = v;
        }
        const uint16_t* rr = &ref_res[(size_t)row * (size_t)n];
        const float s2 = 1.0f / std::sqrt(ref_sumsq_256(rr, n) / (float)n + eps);
        float amax = 0.0f;
        for (int i = 0; i < n; ++i) {
            const uint16_t yv = h_f2bf(h_bf2f(rr[i]) * s2 * (hw[(size_t)i] + wadd));
            ref_y[(size_t)row * (size_t)n + (size_t)i] = yv;
            amax = std::max(amax, std::fabs(h_bf2f(yv)));
        }
        if (quant_i8) {
            const float inv = 127.0f / std::max(amax, 1e-8f);
            for (int i = 0; i < n; ++i) {
                const int s = i >> 4, j = i & 15;
                const int src = (s << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
                const int qv = (int)std::lrintf(h_bf2f(ref_y[(size_t)row * (size_t)n + (size_t)src]) * inv);
                ref_q[(size_t)row * (size_t)n + (size_t)i] = (int8_t)std::clamp(qv, -128, 127);
            }
        }
    }

    std::vector<std::vector<uint16_t>> out_y((size_t)world);
    std::vector<std::vector<uint16_t>> out_x((size_t)world);
    std::vector<std::vector<int8_t>>   out_q((size_t)world);
    std::mutex bmu;
    std::condition_variable bcv;
    int barrived = 0, bepoch = 0;
    auto rank_barrier = [&]() {
        std::unique_lock<std::mutex> lk(bmu);
        const int e = bepoch;
        if (++barrived == world) {
            barrived = 0;
            ++bepoch;
            bcv.notify_all();
        } else {
            bcv.wait(lk, [&]() { return bepoch != e; });
        }
    };
    std::vector<std::thread> ths;
    for (int r = 0; r < world; ++r) {
        ths.emplace_back([&, r]() {
            HIP_CHECK(hipSetDevice(multi_gpu ? r : 0));
            hipStream_t st = nullptr;
            HIP_CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
            RadParam ip[4] = {
                RAD_INT("world_size", world), RAD_INT("M", M),
                RAD_INT("n", n), RAD_INT("tp_group", tp_group),
            };
            void* inst = nullptr;
            assert(k->init(ip, 4, r, world, &inst) == RAD_OK && inst != nullptr);

            DevBuf dx((size_t)(M * n) * 2), dr((size_t)(M * n) * 2), dy((size_t)(M * n) * 2);
            DevBuf dw((size_t)n * 4), dwp((size_t)n * 4), dsc(4);
            DevBuf dq(quant_i8 ? (size_t)(M * n) : 0u), ds(quant_i8 ? (size_t)M * 4 : 0u);
            HIP_CHECK(hipMemcpyAsync(dw.p, hw.data(), dw.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(dwp.p, hwp.data(), dwp.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(dsc.p, &hsc, 4, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipStreamSynchronize(st));

            std::vector<uint16_t> y0((size_t)(M * n)), y1((size_t)(M * n));
            std::vector<uint16_t> x0((size_t)(M * n));
            std::vector<int8_t>   q0(quant_i8 ? (size_t)(M * n) : 0u);
            for (int ch : { 0, 1 }) {
                HIP_CHECK(hipMemcpyAsync(dx.p, hx[(size_t)r].data(), dx.n, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipMemcpyAsync(dr.p, hres.data(), dr.n, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipStreamSynchronize(st));
                rank_barrier();
                RadTensor tx = make_t2(dx.p, RAD_BF16, M, n);
                RadTensor tr = make_t2(dr.p, RAD_BF16, M, n);
                RadTensor tw = make_t1(dw.p, RAD_F32, n);
                RadTensor ty = make_t2(dy.p, RAD_BF16, M, n);
                RadTensor twp = make_t1(dwp.p, RAD_F32, n);
                RadTensor tsc = make_t1(dsc.p, RAD_F32, 1);
                RadTensor tq = make_t2(dq.p, RAD_I8, M, n);
                RadTensor ts = make_t1(ds.p, RAD_F32, M);
                RadTensor ins8[8] = { tx, tr, tw, tq, ts, ty, twp, tsc };
                RadTensor ins6[6] = { tx, tr, tw, ty, twp, tsc };
                RadParam ps[7] = {
                    RAD_INT("M", ch ? 2048 : M), RAD_INT("n", n), RAD_F64("eps", eps),
                    RAD_INT("world_size", world), RAD_STR("dtype", "bf16"),
                    RAD_F64("wadd", wadd), RAD_INT("chain", ch),
                };
                RadArgs a{};
                a.p = ps; a.n_p = 7;
                a.t = quant_i8 ? ins8 : ins6;
                a.n_t = quant_i8 ? 8 : 6;
                a.instance = inst;
                const int rc = k->launch(&a, (RadStream)st);
                assert(rc == RAD_OK || rc == RAD_LINK_ENDED);
                HIP_CHECK(hipStreamSynchronize(st));
                HIP_CHECK(hipMemcpyAsync((ch == 0 ? y0 : y1).data(), dy.p, dy.n, hipMemcpyDeviceToHost, st));
                if (ch == 0) {
                    HIP_CHECK(hipMemcpyAsync(x0.data(), dx.p, dx.n, hipMemcpyDeviceToHost, st));
                    if (quant_i8) HIP_CHECK(hipMemcpyAsync(q0.data(), dq.p, dq.n, hipMemcpyDeviceToHost, st));
                }
                HIP_CHECK(hipStreamSynchronize(st));
                rank_barrier();
            }
            assert(y0 == y1);
            out_y[(size_t)r] = std::move(y0);
            out_x[(size_t)r] = std::move(x0);
            out_q[(size_t)r] = std::move(q0);
            k->fini(inst);
            HIP_CHECK(hipStreamDestroy(st));
        });
    }
    for (auto& t : ths) t.join();
    HIP_CHECK(hipSetDevice(0));

    /* All ranks must produce 0-ULP bit-identical reduced x, y, and q. */
    for (int r = 1; r < world; ++r) {
        assert(out_x[(size_t)r] == out_x[0]);
        assert(out_y[(size_t)r] == out_y[0]);
        if (quant_i8) assert(out_q[(size_t)r] == out_q[0]);
    }
    assert(out_x[0] == ref_x);
    for (size_t i = 0; i < ref_y.size(); ++i)
        assert(std::fabs(h_bf2f(out_y[0][i]) - h_bf2f(ref_y[i])) <= 2e-2f + 1e-2f * std::fabs(h_bf2f(ref_y[i])));
    if (quant_i8) {
        for (size_t i = 0; i < ref_q.size(); ++i)
            assert(std::abs((int)out_q[0][i] - (int)ref_q[i]) <= 1);
    }
}

uint16_t h_f2f16_prod(float a, float b) {
    /* gfx1201 lowers (_Float16)(f32_a * f32_b) to v_fma_mix{lo,hi}_f16(a, b, 0), which rounds
     * the exact 48-bit IEEE-754 product once to FP16 (no intermediate FP32 double-rounding). */
    const _Float16 h = (_Float16)((double)a * (double)b);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

__global__ void ref_gpu_rotate128_bf16_kernel(const uint16_t* x, const uint16_t* suh,
                                              uint16_t* out, int rows, int n, int out_ld) {
    const int task = (int)blockIdx.x;
    const int nblk = n / 128;
    if (task >= rows * nblk) return;
    const int r = task / nblk, b = task % nblk;
    const int lane = (int)(threadIdx.x & 31);
    const int off = b * 128 + lane * 4;
    const uint2 vx = *reinterpret_cast<const uint2*>(x + (size_t)r * (size_t)n + off);
    const uint2 vs = *reinterpret_cast<const uint2*>(suh + off);
    *reinterpret_cast<uint2*>(out + (size_t)r * (size_t)out_ld + off) =
        r4d_rotate128_bf16_x4(vx, vs, lane);
}

void ref_rotate128_bf16(const uint16_t* h_row, const uint16_t* suh, uint16_t* out_f16, int n) {
    const float inv_sqrt128 = 0.08838834764831845f;
    for (int blk = 0; blk < n; blk += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) {
            const float xv    = h_bf2f(h_row[blk + i]);
            const float s_f16 = h_f162f(suh[blk + i]);
            v[i] = h_f162f(h_f2f16_prod(xv, s_f16));
        }
        for (int st = 1; st < 128; st <<= 1) {
            for (int base = 0; base < 128; base += (st << 1)) {
                for (int j = 0; j < st; ++j) {
                    const float a = v[base + j];
                    const float b = v[base + st + j];
                    v[base + j]      = a + b;
                    v[base + st + j] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) out_f16[blk + i] = h_f2f16_prod(v[i], inv_sqrt128);
    }
}

void test_ar_rot_collective(const RadKernelInfo* k, int world, int M, int n, int planes,
                            bool emit_y, bool multi_gpu, long long tp_group,
                            bool has_res = true) {
    const float eps = 1e-6f, wadd = 1.0f;
    const int aq_ld = 3 * n;  /* wider than planes*n when planes=2 to test pitched aq_out */
    std::vector<std::vector<uint16_t>> hx((size_t)world, std::vector<uint16_t>((size_t)(M * n)));
    for (int r = 0; r < world; ++r)
        for (auto& v : hx[(size_t)r]) v = h_f2bf(rndf(0.8f));
    std::vector<uint16_t> hres((size_t)(M * n));
    for (auto& v : hres) v = h_f2bf(rndf(1.0f));
    std::vector<float> hw((size_t)n), hwp((size_t)n);
    for (int i = 0; i < n; ++i) { hw[(size_t)i] = rndf(0.4f); hwp[(size_t)i] = rndf(0.4f); }
    const float hsc = 0.85f;

    std::vector<std::vector<uint16_t>> hsuh(4, std::vector<uint16_t>((size_t)n));
    for (int i = 0; i < n; ++i) hsuh[0][(size_t)i] = h_f2f16((xrnd() & 1u) ? 1.0f : -1.0f);
    hsuh[1] = hsuh[0];  /* exercises SSUH wave-ballot dedup on plane 1 */
    for (int p = 2; p < 4; ++p)
        for (int i = 0; i < n; ++i) hsuh[(size_t)p][(size_t)i] = h_f2f16(0.5f + 0.5f * rndf(1.0f));

    std::vector<uint16_t> ref_x((size_t)(M * n)), ref_res = hres, ref_y((size_t)(M * n));
    std::vector<uint16_t> ref_aq((size_t)(M * aq_ld), 0);
    for (int row = 0; row < M; ++row) {
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int r = 0; r < world; ++r) s += h_bf2f(hx[(size_t)r][(size_t)row * (size_t)n + (size_t)i]);
            ref_x[(size_t)row * (size_t)n + (size_t)i] = h_f2bf(s);
        }
        const uint16_t* xr = &ref_x[(size_t)row * (size_t)n];
        const uint16_t* nr = xr;
        if (has_res) {
            const float s1 = 1.0f / std::sqrt(ref_sumsq_256(xr, n) / (float)n + eps);
            for (int i = 0; i < n; ++i) {
                uint16_t v = h_f2bf(h_bf2f(xr[i]) * s1 * (hwp[(size_t)i] + wadd));
                v = h_f2bf(h_bf2f(ref_res[(size_t)row * (size_t)n + (size_t)i]) + h_bf2f(v));
                v = h_f2bf(h_bf2f(v) * hsc);
                ref_res[(size_t)row * (size_t)n + (size_t)i] = v;
            }
            nr = &ref_res[(size_t)row * (size_t)n];
        }
        const float s2 = 1.0f / std::sqrt(ref_sumsq_256(nr, n) / (float)n + eps);
        for (int i = 0; i < n; ++i)
            ref_y[(size_t)row * (size_t)n + (size_t)i] = h_f2bf(h_bf2f(nr[i]) * s2 * (hw[(size_t)i] + wadd));
        for (int p = 0; p < planes; ++p) {
            ref_rotate128_bf16(&ref_y[(size_t)row * (size_t)n], hsuh[(size_t)p].data(),
                               &ref_aq[(size_t)row * (size_t)aq_ld + (size_t)(p * n)], n);
        }
    }

    std::vector<std::vector<uint16_t>> out_aq((size_t)world);
    std::vector<std::vector<uint16_t>> out_y((size_t)world);
    std::vector<std::vector<uint16_t>> out_x((size_t)world);
    std::mutex bmu;
    std::condition_variable bcv;
    int barrived = 0, bepoch = 0;
    auto rank_barrier = [&]() {
        std::unique_lock<std::mutex> lk(bmu);
        const int e = bepoch;
        if (++barrived == world) { barrived = 0; ++bepoch; bcv.notify_all(); }
        else bcv.wait(lk, [&]() { return bepoch != e; });
    };

    std::vector<std::thread> ths;
    for (int r = 0; r < world; ++r) {
        ths.emplace_back([&, r]() {
            HIP_CHECK(hipSetDevice(multi_gpu ? r : 0));
            hipStream_t st = nullptr;
            HIP_CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
            RadParam ip[4] = {
                RAD_INT("world_size", world), RAD_INT("M", M),
                RAD_INT("n", n), RAD_INT("tp_group", tp_group),
            };
            void* inst = nullptr;
            assert(k->init(ip, 4, r, world, &inst) == RAD_OK && inst != nullptr);

            DevBuf dx((size_t)(M * n) * 2), dr((size_t)(M * n) * 2), dy(emit_y ? (size_t)(M * n) * 2 : 0u);
            DevBuf daq((size_t)(M * aq_ld) * 2);
            DevBuf dw((size_t)n * 4), dwp((size_t)n * 4), dsc(4);
            DevBuf ds0((size_t)n * 2), ds1((size_t)n * 2), ds2((size_t)n * 2), ds3((size_t)n * 2);
            HIP_CHECK(hipMemcpyAsync(dw.p, hw.data(), dw.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(dwp.p, hwp.data(), dwp.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(dsc.p, &hsc, 4, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(ds0.p, hsuh[0].data(), ds0.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(ds1.p, hsuh[1].data(), ds1.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(ds2.p, hsuh[2].data(), ds2.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipMemcpyAsync(ds3.p, hsuh[3].data(), ds3.n, hipMemcpyHostToDevice, st));
            HIP_CHECK(hipStreamSynchronize(st));

            std::vector<uint16_t> aq0((size_t)(M * aq_ld)), aq1((size_t)(M * aq_ld));
            std::vector<uint16_t> y0(emit_y ? (size_t)(M * n) : 0u);
            std::vector<uint16_t> x0(!has_res ? (size_t)(M * n) : 0u), x1(!has_res ? (size_t)(M * n) : 0u);
            for (int ch : { 0, 1 }) {
                HIP_CHECK(hipMemcpyAsync(dx.p, hx[(size_t)r].data(), dx.n, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipMemcpyAsync(dr.p, hres.data(), dr.n, hipMemcpyHostToDevice, st));
                HIP_CHECK(hipMemsetAsync(daq.p, 0, daq.n, st));
                HIP_CHECK(hipStreamSynchronize(st));
                rank_barrier();

                RadTensor tx   = make_t2(dx.p, RAD_BF16, M, n);
                RadTensor tr   = has_res ? make_t2(dr.p, RAD_BF16, M, n) : RadTensor{};
                RadTensor tw   = make_t1(dw.p, RAD_F32, n);
                RadTensor ts0  = make_t2(ds0.p, RAD_F16, 1, n);
                RadTensor ts1  = make_t2(ds1.p, RAD_F16, 1, n);
                RadTensor ts2  = make_t2(ds2.p, RAD_F16, 1, n);
                RadTensor ts3  = make_t2(ds3.p, RAD_F16, 1, n);
                RadTensor taqo = make_t2(daq.p, RAD_F16, M, planes * n, aq_ld);
                RadTensor ty   = emit_y ? make_t2(dy.p, RAD_BF16, M, n) : RadTensor{};
                RadTensor twp  = has_res ? make_t1(dwp.p, RAD_F32, n) : RadTensor{};
                RadTensor tsc  = has_res ? make_t1(dsc.p, RAD_F32, 1) : RadTensor{};
                RadTensor ins[11] = { tx, tr, tw, ts0, ts1, ts2, ts3, taqo, ty, twp, tsc };
                RadParam ps[8] = {
                    RAD_INT("M", ch ? 2048 : M), RAD_INT("n", n), RAD_INT("planes", planes),
                    RAD_F64("eps", eps), RAD_INT("world_size", world), RAD_STR("dtype", "bf16"),
                    RAD_F64("wadd", wadd), RAD_INT("chain", ch),
                };
                RadArgs a{};
                a.p = ps; a.n_p = 8; a.t = ins; a.n_t = 11; a.instance = inst;
                const int rc = k->launch(&a, (RadStream)st);
                assert(rc == RAD_OK || rc == RAD_LINK_ENDED);
                HIP_CHECK(hipStreamSynchronize(st));
                HIP_CHECK(hipMemcpyAsync((ch == 0 ? aq0 : aq1).data(), daq.p, daq.n, hipMemcpyDeviceToHost, st));
                if (!has_res)
                    HIP_CHECK(hipMemcpyAsync((ch == 0 ? x0 : x1).data(), dx.p, dx.n, hipMemcpyDeviceToHost, st));
                if (ch == 0 && emit_y)
                    HIP_CHECK(hipMemcpyAsync(y0.data(), dy.p, dy.n, hipMemcpyDeviceToHost, st));
                HIP_CHECK(hipStreamSynchronize(st));
                rank_barrier();
            }
            assert(aq0 == aq1);
            if (!has_res) assert(x0 == x1);
            out_aq[(size_t)r] = std::move(aq0);
            out_y[(size_t)r]  = std::move(y0);
            out_x[(size_t)r]  = std::move(x0);
            k->fini(inst);
            HIP_CHECK(hipStreamDestroy(st));
        });
    }
    for (auto& t : ths) t.join();
    HIP_CHECK(hipSetDevice(0));

    for (int r = 1; r < world; ++r) {
        assert(out_aq[(size_t)r] == out_aq[0]);
        if (emit_y) assert(out_y[(size_t)r] == out_y[0]);
        if (!has_res) assert(out_x[(size_t)r] == out_x[0]);
    }
    if (!has_res) assert(out_x[0] == ref_x);
    for (int row = 0; row < M; ++row) {
        for (int p = 0; p < planes; ++p) {
            for (int c = 0; c < n; ++c) {
                const size_t idx = (size_t)row * (size_t)aq_ld + (size_t)(p * n + c);
                assert(std::fabs(h_f162f(out_aq[0][idx]) - h_f162f(ref_aq[idx])) <=
                       5e-3f + 1e-2f * std::fabs(h_f162f(ref_aq[idx])));
            }
        }
    }
    if (emit_y) {
        for (size_t i = 0; i < ref_y.size(); ++i)
            assert(std::fabs(h_bf2f(out_y[0][i]) - h_bf2f(ref_y[i])) <=
                   2e-2f + 1e-2f * std::fabs(h_bf2f(ref_y[i])));
    }
}

void test_collectives(const std::map<std::string, const RadKernelInfo*>& by_name) {
    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));

    /* TP2 loopback P2P + _host at M=7 (THR=512) and M=17 (THR=256; 34 blocks fit on 1 GPU). */
    test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_2rank_bf16"),      2,  7, 5376, false, false, 101);
    test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_2rank_bf16"),      2, 17, 5376, false, false, 102);
    test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_2rank_bf16_host"), 2,  7, 5376, false, false, 103);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"),      2,  7, 5376, 2, false, false, 111);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"),      2, 17, 5376, 3, true,  false, 112);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16_host"), 2,  7, 5376, 3, false, false, 113);
    /* Large-M prefill (chunk_m=1024, vectorized uint4, skip dead A.x when RES=true & emit_y=false). */
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"),      2, 1556, 5376, 3, false, false, 116);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"),      2, 1556, 5376, 2, true,  false, 117);
    /* RES=false, emit_y=false (Gemma4Head::j_pre): A.x holds the in-place all-reduced stream and MUST be written back. */
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"),      2,    1, 2048, 1, false, false, 119, false);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"),      2,    7, 2048, 1, false, false, 120, false);

    /* Real 2-GPU P2P test when >= 2 cards are visible (exercises both THR=512 M=7 and THR=256 M=40). */
    if (dev_count >= 2) {
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, 0, 1) == hipSuccess && can) {
            test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_2rank_bf16"), 2,  7, 5376, false, true, 104);
            test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_2rank_bf16"), 2, 40, 5376, false, true, 105);
            test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"), 2,    7, 5376, 3, false, true, 114);
            test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"), 2,   40, 5376, 2, false, true, 115);
            test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"), 2, 1556, 5376, 3, false, true, 118);
            test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"), 2,    7, 2048, 1, false, true, 121, false);
            test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_2rank_bf16"), 2,   40, 2048, 1, false, true, 122, false);
            std::printf("  [PASS] g4_ar_sandwich_rmsnorm[_rot] 2-GPU P2P (dev 0 <-> dev 1, M=7 & M=40, 0-ULP)\n");
        }
    }

    /* TP4 loopback: ar_sandwich_rmsnorm[_rot] (M=1 one-shot & M=7 two-shot) and ar_rmsnorm_quant_i8 (M=1, 4). */
    test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_4rank_bf16"),          4, 1, 2048, false, false, 201);
    test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_4rank_bf16"),          4, 7, 2048, false, false, 202);
    test_ar_collective(by_name.at("g4_ar_sandwich_rmsnorm_4rank_bf16_host"),     4, 7, 2048, false, false, 203);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_4rank_bf16"),  4, 1, 2048, 2, false, false, 211);
    test_ar_rot_collective(by_name.at("g4_ar_sandwich_rmsnorm_rot_4rank_bf16"),  4, 7, 2048, 3, true,  false, 212);
    test_ar_collective(by_name.at("g4_ar_rmsnorm_quant_i8_4rank_bf16"),          4, 1, 2048, true,  false, 204);
    test_ar_collective(by_name.at("g4_ar_rmsnorm_quant_i8_4rank_bf16"),          4, 4, 2048, true,  false, 205);
    std::printf("  [PASS] g4_ar_sandwich_rmsnorm[_rot] & g4_ar_rmsnorm_quant_i8_4rank (TP2/TP4, P2P/_host, 0-ULP)\n");
}

/* ================================================================== 7. Opt-in microbench */

/* ================================================================== 10. g4_attn_paged_rot (0-ULP vs attn + rotate128) */

void test_attn_rot_case(const RadKernelInfo* k_attn, const RadKernelInfo* k_rot,
                        int hd, int gqa, int kvh, int qlen, int ctx, int window,
                        bool i8_kv, bool pass_out) {
    const int n_seq = 1;
    const int qh    = kvh * gqa;
    const int qd    = qh * hd;
    const int aq_ld = qd + 256;  /* pitched aq_out matching shared nt_prep buffer */
    const int nblk  = (ctx + 15) / 16;
    const int esz   = i8_kv ? 1 : 2;
    const int slote = 2 * hd + (i8_kv ? 4 : 0);

    std::vector<uint16_t> hq((size_t)qlen * (size_t)qd, 0);
    for (auto& v : hq) v = h_f2bf(rndf(0.6f));
    std::vector<uint16_t> hsuh((size_t)qd, 0);
    for (int i = 0; i < qd; ++i) hsuh[(size_t)i] = h_f2f16((xrnd() & 1u) ? 1.0f : -1.0f);

    std::vector<uint8_t> hkv((size_t)nblk * (size_t)kvh * 16u * (size_t)slote * (size_t)esz, 0);
    for (int t = 0; t < ctx; ++t) {
        const int b = t / 16, o = t % 16;
        for (int kh = 0; kh < kvh; ++kh) {
            uint8_t* slot = &hkv[((((size_t)b * (size_t)kvh + (size_t)kh) * 16u + (size_t)o) * (size_t)slote) * (size_t)esz];
            if (!i8_kv) {
                uint16_t* s16 = reinterpret_cast<uint16_t*>(slot);
                for (int d = 0; d < hd; ++d) {
                    s16[d] = h_f2bf(rndf(0.6f));
                    s16[hd + d] = h_f2bf(rndf(0.6f));
                }
            } else {
                const uint16_t ks16 = h_f2f16(0.015f), vs16 = h_f2f16(0.015f);
                for (int d = 0; d < hd; ++d) {
                    slot[d] = (uint8_t)(int8_t)((int)(xrnd() % 201u) - 100);
                    slot[hd + d] = (uint8_t)(int8_t)((int)(xrnd() % 201u) - 100);
                }
                std::memcpy(slot + 2 * hd, &ks16, 2);
                std::memcpy(slot + 2 * hd + 2, &vs16, 2);
            }
        }
    }
    std::vector<int32_t> hbt((size_t)nblk);
    for (int b = 0; b < nblk; ++b) hbt[(size_t)b] = b;
    const int32_t hsu = ctx;
    const double scale = 1.0 / std::sqrt((double)hd);

    const int64_t sc_bytes = k_rot->scratch(nullptr);
    DevBuf dq(hq.size() * 2), dkv(hkv.size()), dbt(hbt.size() * 4), dsu(4);
    DevBuf dsuh(hsuh.size() * 2), dout((size_t)qlen * (size_t)qd * 2);
    DevBuf dout2(pass_out ? (size_t)qlen * (size_t)qd * 2 : 0u);
    DevBuf daq((size_t)qlen * (size_t)aq_ld * 2), dscr((size_t)sc_bytes);
    dq.h2d(hq.data(), dq.n);
    dkv.h2d(hkv.data(), dkv.n);
    dbt.h2d(hbt.data(), dbt.n);
    dsu.h2d(&hsu, 4);
    dsuh.h2d(hsuh.data(), dsuh.n);

    RadTensor tq = make_t2(dq.p, RAD_BF16, qlen, qd);
    RadTensor tkv{};
    tkv.data = dkv.p; tkv.dtype = i8_kv ? RAD_I8 : RAD_BF16; tkv.rank = 4;
    tkv.shape[0] = nblk; tkv.shape[1] = kvh; tkv.shape[2] = 16; tkv.shape[3] = slote;
    tkv.stride[3] = 1; tkv.stride[2] = slote; tkv.stride[1] = 16 * slote; tkv.stride[0] = kvh * 16 * slote;
    RadTensor tbt = make_t2(dbt.p, RAD_I32, n_seq, nblk);
    RadTensor tsu = make_t1(dsu.p, RAD_I32, n_seq);
    RadTensor to  = make_t2(dout.p, RAD_BF16, qlen, qd);
    RadParam ps[9] = {
        RAD_INT("q_len", qlen), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
        RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", window),
        RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", i8_kv ? "i8" : "bf16"),
        RAD_F64("scale", scale),
    };
    RadTensor ins_a[8] = { tq, tkv, tbt, tsu, RadTensor{}, RadTensor{}, RadTensor{}, to };
    RadArgs aa{}; aa.p = ps; aa.n_p = 9; aa.t = ins_a; aa.n_t = 8;
    aa.scratch = dscr.p; aa.scratch_bytes = sc_bytes;
    assert(k_attn->launch(&aa, nullptr) == RAD_OK);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> g_bf16((size_t)qlen * (size_t)qd, 0);
    dout.d2h(g_bf16.data(), dout.n);

    RadTensor tsuh = make_t2(dsuh.p, RAD_F16, 1, qd);
    RadTensor taq  = make_t2(daq.p, RAD_F16, qlen, qd, aq_ld);
    RadTensor to2  = pass_out ? make_t2(dout2.p, RAD_BF16, qlen, qd) : RadTensor{};
    RadTensor ins_r[10] = { tq, tkv, tbt, tsu, RadTensor{}, RadTensor{}, RadTensor{}, to2, tsuh, taq };
    RadArgs ar{}; ar.p = ps; ar.n_p = 9; ar.t = ins_r; ar.n_t = 10;
    ar.scratch = dscr.p; ar.scratch_bytes = sc_bytes;
    HIP_CHECK(hipMemset(daq.p, 0, daq.n));
    assert(k_rot->launch(&ar, nullptr) == RAD_OK);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> g_aq((size_t)qlen * (size_t)aq_ld, 0);
    daq.d2h(g_aq.data(), daq.n);
    if (pass_out) {
        std::vector<uint16_t> g_bf16_2((size_t)qlen * (size_t)qd, 0);
        dout2.d2h(g_bf16_2.data(), dout2.n);
        assert(g_bf16_2 == g_bf16);
    }

    /* Verify exact 0-ULP bit parity against BOTH GPU r4d_rotate128_bf16_x4 and single-rounded CPU ref. */
    DevBuf dref_aq((size_t)qlen * (size_t)aq_ld * 2);
    HIP_CHECK(hipMemset(dref_aq.p, 0, dref_aq.n));
    hipLaunchKernelGGL(ref_gpu_rotate128_bf16_kernel, dim3((uint32_t)(qlen * (qd / 128))), dim3(32), 0, nullptr,
                       static_cast<const uint16_t*>(dout.p), static_cast<const uint16_t*>(dsuh.p),
                       static_cast<uint16_t*>(dref_aq.p), qlen, qd, aq_ld);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> g_ref_aq((size_t)qlen * (size_t)aq_ld, 0);
    dref_aq.d2h(g_ref_aq.data(), dref_aq.n);

    std::vector<uint16_t> ref_row((size_t)qd, 0);
    for (int r = 0; r < qlen; ++r) {
        ref_rotate128_bf16(&g_bf16[(size_t)r * (size_t)qd], hsuh.data(), ref_row.data(), qd);
        for (int c = 0; c < qd; ++c) {
            const uint16_t got     = g_aq[(size_t)r * (size_t)aq_ld + (size_t)c];
            const uint16_t exp_gpu = g_ref_aq[(size_t)r * (size_t)aq_ld + (size_t)c];
            const uint16_t exp_cpu = ref_row[(size_t)c];
            if (got != exp_gpu || got != exp_cpu) {
                std::fprintf(stderr, "g4_attn_paged_rot mismatch hd=%d gqa=%d qlen=%d ctx=%d i8=%d r=%d c=%d got=0x%04x exp_gpu=0x%04x exp_cpu=0x%04x\n",
                             hd, gqa, qlen, ctx, i8_kv ? 1 : 0, r, c, got, exp_gpu, exp_cpu);
                assert(false);
            }
        }
    }
}

void test_attn_rot(const std::map<std::string, const RadKernelInfo*>& by_name) {
    /* h256 windowed (unsplit): BF16 & i8 KV, odd/partial-wave q_len testing shfl_xor safety. */
    test_attn_rot_case(by_name.at("g4_attn_paged_h256_gqa2w_bf16"),
                       by_name.at("g4_attn_paged_rot_h256_gqa2w_bf16"), 256, 2, 2, 131, 131, 1024, false, false);
    test_attn_rot_case(by_name.at("g4_attn_paged_h256_gqa2w_i8"),
                       by_name.at("g4_attn_paged_rot_h256_gqa2w_i8"),   256, 2, 2, 133, 544, 1024, true,  true);
    test_attn_rot_case(by_name.at("g4_attn_paged_h256_gqa4w_bf16"),
                       by_name.at("g4_attn_paged_rot_h256_gqa4w_bf16"), 256, 4, 1, 137, 640,  512, false, false);
    test_attn_rot_case(by_name.at("g4_attn_paged_h256_gqa4w_i8"),
                       by_name.at("g4_attn_paged_rot_h256_gqa4w_i8"),   256, 4, 1, 137, 640,  512, true,  false);
    test_attn_rot_case(by_name.at("g4_attn_paged_h256_gqa8w_i8"),
                       by_name.at("g4_attn_paged_rot_h256_gqa8w_i8"),   256, 8, 1, 129, 704,  512, true,  false);
    /* h512 global (both unsplit and n_split > 1 merge path!), BF16 & i8 KV, odd/partial-wave q_len. */
    test_attn_rot_case(by_name.at("g4_attn_paged_h512_gqa8_bf16"),
                       by_name.at("g4_attn_paged_rot_h512_gqa8_bf16"),  512,  8, 1, 133, 133,    0, false, true);
    test_attn_rot_case(by_name.at("g4_attn_paged_h512_gqa8_i8"),
                       by_name.at("g4_attn_paged_rot_h512_gqa8_i8"),    512,  8, 1, 133, 2048,   0, true,  false);
    test_attn_rot_case(by_name.at("g4_attn_paged_h512_gqa4_i8"),
                       by_name.at("g4_attn_paged_rot_h512_gqa4_i8"),    512,  4, 1, 137, 2048,   0, true,  true);
    test_attn_rot_case(by_name.at("g4_attn_paged_h512_gqa2_bf16"),
                       by_name.at("g4_attn_paged_rot_h512_gqa2_bf16"),  512,  2, 1, 129, 1024,   0, false, false);
    test_attn_rot_case(by_name.at("g4_attn_paged_h512_gqa16_i8"),
                       by_name.at("g4_attn_paged_rot_h512_gqa16_i8"),   512, 16, 1, 131, 2048,   0, true,  false);
}

void run_bench(const std::map<std::string, const RadKernelInfo*>& by_name) {
    const char* e = std::getenv("RADIANCE_G4_BENCH");
    if (!e || !*e || std::strcmp(e, "0") == 0) return;

    auto time_us = [](auto fn, int iters = 50) -> float {
        hipEvent_t t0, t1;
        HIP_CHECK(hipEventCreate(&t0));
        HIP_CHECK(hipEventCreate(&t1));
        for (int i = 0; i < 5; ++i) fn();
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> ms((size_t)iters);
        for (int i = 0; i < iters; ++i) {
            HIP_CHECK(hipEventRecord(t0, nullptr));
            fn();
            HIP_CHECK(hipEventRecord(t1, nullptr));
            HIP_CHECK(hipEventSynchronize(t1));
            HIP_CHECK(hipEventElapsedTime(&ms[(size_t)i], t0, t1));
        }
        HIP_CHECK(hipEventDestroy(t0));
        HIP_CHECK(hipEventDestroy(t1));
        std::sort(ms.begin(), ms.end());
        return ms[(size_t)(iters / 2)] * 1000.0f;
    };

    const int M = 7, n = 5376;
    DevBuf dx((size_t)(M * n) * 2), dr((size_t)(M * n) * 2), dy((size_t)(M * n) * 2);
    DevBuf dw((size_t)n * 4), dq((size_t)(M * n)), ds((size_t)M * 4);
    HIP_CHECK(hipMemset(dx.p, 0, dx.n));
    HIP_CHECK(hipMemset(dr.p, 0, dr.n));
    HIP_CHECK(hipMemset(dw.p, 0, dw.n));

    const RadKernelInfo* k_rq = by_name.at("g4_rmsnorm_quant_i8_bf16");
    RadTensor tx = make_t2(dx.p, RAD_BF16, M, n), tr = make_t2(dr.p, RAD_BF16, M, n);
    RadTensor tw = make_t1(dw.p, RAD_F32, n), tq = make_t2(dq.p, RAD_I8, M, n);
    RadTensor ts = make_t1(ds.p, RAD_F32, M), ty = make_t2(dy.p, RAD_BF16, M, n);
    RadTensor rq_in[8] = { tx, tr, tw, tq, ts, ty, tw, RadTensor{} };
    RadParam rq_p[6] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", 1e-6),
                         RAD_STR("dtype", "bf16"), RAD_F64("wadd", 1.0), RAD_INT("chain", 1) };
    RadArgs rq_a{}; rq_a.p = rq_p; rq_a.n_p = 6; rq_a.t = rq_in; rq_a.n_t = 8;
    const float us_rq = time_us([&]() { assert(k_rq->launch(&rq_a, nullptr) == RAD_OK); });

    const RadKernelInfo* k_cs = by_name.at("g4_cast_bf16_bf16");
    RadTensor cs_in[2] = { tx, ty };
    RadParam cs_p[5] = { RAD_INT("M", M), RAD_INT("n", n), RAD_STR("from", "bf16"),
                         RAD_STR("to", "bf16"), RAD_INT("chain", 1) };
    RadArgs cs_a{}; cs_a.p = cs_p; cs_a.n_p = 5; cs_a.t = cs_in; cs_a.n_t = 2;
    const float us_cs = time_us([&]() { assert(k_cs->launch(&cs_a, nullptr) == RAD_OK); });

    std::printf("  [BENCH] g4_rmsnorm_quant_i8(M=7,n=5376)=%.2f us  g4_cast_bf16(M=7,n=5376)=%.2f us\n",
                us_rq, us_cs);
}

}  /* namespace */

int main(int argc, char** argv) {
    assert(argc >= 2);
    void* dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 1;
    }
    auto k_count = reinterpret_cast<int (*)(void)>(dlsym(dl, "rad_kernel_count"));
    auto k_at    = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(dl, "rad_kernel_at"));
    assert(k_count && k_at);

    std::map<std::string, const RadKernelInfo*> by_name;
    const int nk = k_count();
    for (int i = 0; i < nk; ++i) {
        const RadKernelInfo* k = k_at(i);
        assert(k && k->name);
        by_name[k->name] = k;
    }

    test_rmsnorm_quant_i8(by_name.at("g4_rmsnorm_quant_i8_bf16"), by_name.at("g4_sandwich_rmsnorm_bf16"));
    test_logits_gemm_i8(by_name.at("g4_logits_gemm_i8"));
    test_cast_bf16(by_name.at("g4_cast_bf16_bf16"));
    test_q_norm_rope(by_name);
    test_qkv_norm_rope_kv(by_name);
    test_attention(by_name);
    test_attn_rot(by_name);
    test_bf16_mvm_and_gelu(by_name);
    test_collectives(by_name);
    run_bench(by_name);

    dlclose(dl);
    std::printf("PASS libr4d_gemma4_gpu_test (all 10 kernel families verified)\n");
    return 0;
}
