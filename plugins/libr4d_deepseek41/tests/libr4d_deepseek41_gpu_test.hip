// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_deepseek41_gpu_test.hip -- end-to-end RDNA4 GPU verification for all 14 ops (24 rows)
 * in libr4d_deepseek41.so, covering both plain (chain=0) and chained (chain=1) instantiations
 * plus an 8-rank multi-thread host-mailbox collective test across available GPUs. */

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rad_abi.h>

#include "lq_ggml_planes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void fail(const char* what) {
    ++g_fails;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

void check(bool ok, const char* what) {
    if (!ok) fail(what);
}

#define HIP_OK(e)                                                                                  \
    do {                                                                                           \
        hipError_t _err = (e);                                                                     \
        if (_err != hipSuccess) {                                                                  \
            std::fprintf(stderr, "HIP ERROR at %s:%d: %s\n", __FILE__, __LINE__,                   \
                         hipGetErrorString(_err));                                                 \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

struct Plugin {
    void* h = nullptr;
    int (*kc)() = nullptr;
    const RadKernelInfo* (*ka)(int) = nullptr;

    const RadKernelInfo* find(const char* name) const {
        const int n = kc();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = ka(i);
            if (k && k->name && std::strcmp(k->name, name) == 0) return k;
        }
        std::fprintf(stderr, "missing kernel row: %s\n", name);
        std::exit(2);
    }
};

uint16_t h_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float h_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float h_fp16_to_f32(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return __half2float(hh);
}

uint16_t h_f32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t h = 0;
    std::memcpy(&h, &hh, 2);
    return h;
}

/* Host FP8 E4M3FN conversion (matches OCP E4M3FN / libref). */
uint8_t h_f32_to_fp8_e4m3(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 24) & 0x80u;
    float ax = std::fabs(x);
    if (std::isnan(x)) return (uint8_t)(sign | 0x7fu);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eu);
    /* Pick exact nearest E4M3FN code by table search (127 values -> instant and exact). */
    static float lut[127];
    static bool init = false;
    if (!init) {
        for (int c = 0; c < 127; ++c) {
            int e = (c >> 3) & 15;
            int m = c & 7;
            if (e == 0) lut[c] = std::ldexp((float)m, -9);
            else        lut[c] = std::ldexp(1.0f + (float)m / 8.0f, e - 7);
        }
        init = true;
    }
    int best = 0;
    float best_d = std::fabs(ax - lut[0]);
    for (int c = 1; c < 127; ++c) {
        float d = std::fabs(ax - lut[c]);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best = c;
        }
    }
    return (uint8_t)(sign | (uint32_t)best);
}

float h_fp8_e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    float v = (e == 0) ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    return sign ? -v : v;
}

float h_fp4_e2m1_to_f32(uint8_t nib) {
    static const float kLut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

uint8_t h_f32_to_fp4_e2m1(float x) {
    static const float kLut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const uint8_t s = x < 0.0f ? 8u : 0u;
    const float ax = std::fabs(x);
    int best = 0;
    float best_d = std::fabs(ax - kLut[0]);
    for (int i = 1; i < 8; ++i) {
        float d = std::fabs(ax - kLut[i]);
        if (d < best_d || (d == best_d && (i & 1) == 0)) {
            best_d = d;
            best = i;
        }
    }
    return (uint8_t)(s | (uint8_t)best);
}

uint8_t h_ue8m0_from_f32(float s) {
    if (s <= 0.0f) return 0;
    uint32_t u = 0;
    std::memcpy(&u, &s, 4);
    int e = (int)((u >> 23) & 0xffu);
    if (u & 0x7fffffu) ++e;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return (uint8_t)e;
}

float h_ue8m0_to_f32(uint8_t e) {
    if (e == 0) return std::ldexp(1.0f, -127);
    uint32_t u = (uint32_t)e << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

RadTensor make_t1(void* p, uint32_t dt, int64_t d0) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = d0;
    t.stride[0] = 1;
    return t;
}

RadTensor make_t2(void* p, uint32_t dt, int64_t d0, int64_t d1, int64_t s0 = -1) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[0] = s0 > 0 ? s0 : d1;
    t.stride[1] = 1;
    return t;
}

RadTensor make_t3(void* p, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 3;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.shape[2] = d2;
    t.stride[0] = d1 * d2;
    t.stride[1] = d2;
    t.stride[2] = 1;
    return t;
}

RadTensor make_t4(void* p, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 4;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.shape[2] = d2;
    t.shape[3] = d3;
    t.stride[0] = d1 * d2 * d3;
    t.stride[1] = d2 * d3;
    t.stride[2] = d3;
    t.stride[3] = 1;
    return t;
}

RadTensor make_wtab(void* p, uint32_t dt, int64_t experts, int64_t n, int64_t k) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 3;
    t.shape[0] = experts;
    t.shape[1] = n;
    t.shape[2] = k;
    t.stride[0] = 0; /* pointer table: data is device array of experts pointers */
    t.stride[1] = k;
    t.stride[2] = 1;
    return t;
}

struct HostBarrier {
    std::mutex              m;
    std::condition_variable cv;
    int                     total = 0;
    int                     count = 0;
    int                     gen   = 0;
    explicit HostBarrier(int n) : total(n) {}
    void wait() {
        std::unique_lock<std::mutex> lk(m);
        const int g = gen;
        if (++count == total) {
            count = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != g; });
        }
    }
};

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count = 0) : n(count) {
        if (count > 0) HIP_OK(hipMalloc(&ptr, count * sizeof(T)));
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& v) {
        HIP_OK(hipMemcpy(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void zero() {
        if (ptr && n) {
            HIP_OK(hipMemset(ptr, 0, n * sizeof(T)));
            HIP_OK(hipStreamSynchronize(nullptr));
        }
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        if (n) HIP_OK(hipMemcpy(v.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

uint32_t rng_next(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rng_f32(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    const float u = (float)(rng_next(s) & 0x00ffffffu) / (float)0x01000000u;
    return lo + u * (hi - lo);
}

/* ============================================================================ 1. Router scatter */
void test_router(const Plugin& pl, hipStream_t stream) {
    const RadKernelInfo* k = pl.find("ds41_router_scored_topk_scatter");
    const char* modes[3] = { "sqrtsoftplus", "sigmoid", "softmax" };
    for (int m_idx = 0; m_idx < 3; ++m_idx) {
        for (int chain = 0; chain <= 1; ++chain) {
            const int M = 12, ne = 64, nloc = 16, base = 16, topk = 8;
            const double rscale = 2.5;
            uint32_t seed = 1001u + (uint32_t)m_idx * 17u + (uint32_t)chain;
            std::vector<float> h_logits((size_t)M * ne), h_bias((size_t)ne);
            for (float& v : h_logits) v = rng_f32(seed, -3.0f, 3.0f);
            for (float& v : h_bias) v = rng_f32(seed, -0.5f, 0.5f);

            /* CPU reference */
            std::vector<int32_t> ref_ids((size_t)M * topk);
            std::vector<float>   ref_ew((size_t)M * topk);
            std::vector<int32_t> ref_cnt((size_t)nloc, 0), ref_off((size_t)nloc + 1, 0);
            for (int r = 0; r < M; ++r) {
                std::vector<double> sc(ne);
                if (m_idx == 2) {
                    double mx = -1e30;
                    for (int e = 0; e < ne; ++e) mx = std::max(mx, (double)h_logits[(size_t)r * ne + e]);
                    double sum = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        sc[e] = std::exp((double)h_logits[(size_t)r * ne + e] - mx);
                        sum += sc[e];
                    }
                    for (int e = 0; e < ne; ++e) sc[e] /= sum;
                } else if (m_idx == 1) {
                    for (int e = 0; e < ne; ++e)
                        sc[e] = 1.0 / (1.0 + std::exp(-(double)h_logits[(size_t)r * ne + e]));
                } else {
                    for (int e = 0; e < ne; ++e) {
                        double x = (double)h_logits[(size_t)r * ne + e];
                        double sp = x > 20.0 ? x : std::log1p(std::exp(x));
                        sc[e] = std::sqrt(sp);
                    }
                }
                std::vector<int> idx(ne);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) {
                    double sa = sc[a] + (double)h_bias[a], sb = sc[b] + (double)h_bias[b];
                    if (sa != sb) return sa > sb;
                    return a < b;
                });
                double sum = 0.0;
                for (int j = 0; j < topk; ++j) sum += sc[idx[j]];
                double invs = sum > 0.0 ? rscale / sum : 0.0;
                for (int j = 0; j < topk; ++j) {
                    ref_ids[(size_t)r * topk + j] = idx[j];
                    ref_ew[(size_t)r * topk + j]  = (float)(sc[idx[j]] * invs);
                    int loc = idx[j] - base;
                    if (loc >= 0 && loc < nloc) ++ref_cnt[loc];
                }
            }
            for (int e = 0; e < nloc; ++e) ref_off[e + 1] = ref_off[e] + ref_cnt[e];
            std::vector<int32_t> cur = ref_off;
            std::vector<int32_t> ref_sorted((size_t)M * topk, -1), ref_inv((size_t)M * topk, -1);
            for (int slot = 0; slot < M * topk; ++slot) {
                int loc = ref_ids[slot] - base;
                if (loc >= 0 && loc < nloc) {
                    int p = cur[loc]++;
                    ref_sorted[p] = slot;
                    ref_inv[slot] = p;
                }
            }

            DevBuf<float>    d_logits(h_logits.size()), d_bias(h_bias.size()), d_ew((size_t)M * topk);
            DevBuf<int32_t>  d_ids((size_t)M * topk), d_sorted((size_t)M * topk), d_off((size_t)nloc + 1),
                             d_cnt((size_t)nloc), d_inv((size_t)M * topk);
            DevBuf<uint16_t> d_gate((size_t)M);
            d_logits.upload(h_logits);
            d_bias.upload(h_bias);
            d_sorted.zero();
            d_inv.zero();
            d_gate.zero();

            RadTensor ts[9] = {
                make_t2(d_logits.ptr, RAD_F32, M, ne),
                make_t1(d_bias.ptr, RAD_F32, ne),
                make_t2(d_ids.ptr, RAD_I32, M, topk),
                make_t2(d_ew.ptr, RAD_F32, M, topk),
                make_t1(d_sorted.ptr, RAD_I32, M * topk),
                make_t1(d_off.ptr, RAD_I32, nloc + 1),
                make_t1(d_cnt.ptr, RAD_I32, nloc),
                make_t2(d_gate.ptr, RAD_BF16, M, 1),
                make_t1(d_inv.ptr, RAD_I32, M * topk),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n_expert", ne), RAD_INT("n_local", nloc),
                RAD_INT("top_k", topk), RAD_INT("norm", 1), RAD_F64("route_scale", rscale),
                RAD_STR("dtype", "f32"), RAD_INT("expert_base", base),
                RAD_STR("score", modes[m_idx]), RAD_INT("chain", chain),
            };
            RadArgs args{};
            args.t = ts; args.n_t = 9;
            args.p = ps; args.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
            check(k->launch(&args, stream) == RAD_OK, "router launch ok");
            HIP_OK(hipStreamSynchronize(stream));

            auto got_ids = d_ids.download();
            auto got_ew  = d_ew.download();
            auto got_off = d_off.download();
            auto got_cnt = d_cnt.download();
            auto got_srt = d_sorted.download();
            auto got_inv = d_inv.download();
            auto got_gt  = d_gate.download();
            bool ok = (got_ids == ref_ids) && (got_off == ref_off) && (got_cnt == ref_cnt);
            for (int p = 0; p < ref_off[nloc]; ++p) ok = ok && (got_srt[p] == ref_sorted[p]);
            for (int slot = 0; slot < M * topk; ++slot) {
                if (std::fabs(got_ew[slot] - ref_ew[slot]) > 1e-5f) ok = false;
                if (ref_inv[slot] >= 0 && got_inv[slot] != ref_inv[slot]) ok = false;
            }
            for (int r = 0; r < M; ++r)
                if (got_gt[r] != 0x3f80u) ok = false;
            check(ok, "router_scored_topk_scatter matches CPU");
        }
    }
    std::printf("  [PASS] router_scored_topk_scatter (sqrtsoftplus/sigmoid/softmax, chain 0/1)\n");
}

/* ============================================================================ 2. Q8_0 paired GEMM */
void test_ggml_pair(const Plugin& pl, hipStream_t stream) {
    const RadKernelInfo* k = pl.find("ds41_gemm_nt_ggml_pair_q8_0");
    const int M_max = 48, N = 64, N2 = 32, K = 256;
    const int nb = K / 32;
    const RadEncoding enc = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const lq::ggml::PlaneKind* pk = lq::ggml::plane_kind(lq::ggml::GGML_TYPE_Q8_0);
    check(pk != nullptr, "Q8_0 PlaneKind available");

    uint32_t seed = 2002u;
    auto build_q8 = [&](int rows, std::vector<int8_t>& qs, std::vector<uint16_t>& ds,
                        std::vector<uint8_t>& packed, int opd) {
        qs.resize((size_t)rows * K);
        ds.resize((size_t)rows * nb);
        for (int8_t& q : qs) q = (int8_t)((int)(rng_next(seed) % 251u) - 125);
        for (uint16_t& d : ds) d = h_f32_to_fp16(rng_f32(seed, 0.002f, 0.02f));
        RadTensor planes[2] = {
            make_t2(qs.data(), RAD_I8, rows, K),
            make_t2(ds.data(), RAD_F16, rows, nb),
        };
        int sel[2] = { 0, 1 };
        RadParam ps[] = {
            RAD_INT("M", M_max), RAD_INT("N", N), RAD_INT("N2", N2), RAD_INT("K", K),
            RAD_STR("type", "q8_0"), RAD_STR("dtype", "bf16"),
        };
        RadLayout lay{};
        check(k->layout(ps, 6, opd, &enc, sel, planes, 2, &lay) == RAD_OK, "ggml_pair layout ok");
        check(lay.tag && std::strcmp(lay.tag, "ggml_q8_0") == 0, "ggml_pair tag == ggml_q8_0");
        packed.resize((size_t)lay.bytes);
        check(k->relayout(ps, 6, opd, &enc, sel, planes, 2, packed.data(), lay.bytes) == RAD_OK,
              "ggml_pair relayout ok");
        /* Verify unrelayout round-trip */
        std::vector<int8_t> qs2(qs.size());
        std::vector<uint16_t> ds2(ds.size());
        RadTensor p2[2] = {
            make_t2(qs2.data(), RAD_I8, rows, K),
            make_t2(ds2.data(), RAD_F16, rows, nb),
        };
        check(k->unrelayout(ps, 6, opd, &enc, sel, packed.data(), lay.bytes, p2, 2) == RAD_OK,
              "ggml_pair unrelayout ok");
        check(qs2 == qs && ds2 == ds, "ggml_pair unrelayout bit-exact");
    };

    std::vector<int8_t> qa, qb;
    std::vector<uint16_t> da, db;
    std::vector<uint8_t> pa, pb;
    build_q8(N, qa, da, pa, 1);
    build_q8(N2, qb, db, pb, 2);

    std::vector<uint16_t> hx((size_t)M_max * K);
    for (uint16_t& v : hx) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));

    auto ref_mm = [&](int rows, const std::vector<int8_t>& qs, const std::vector<uint16_t>& ds) {
        std::vector<float> y((size_t)M_max * rows, 0.0f);
        for (int m = 0; m < M_max; ++m) {
            for (int r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    const float sc = h_fp16_to_f32(ds[(size_t)r * nb + b]);
                    float bsum = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const int col = b * 32 + j;
                        const float x = h_bf16_to_f32(hx[(size_t)m * K + col]);
                        bsum += x * (float)qs[(size_t)r * K + col];
                    }
                    acc += bsum * sc;
                }
                y[(size_t)m * rows + r] = acc;
            }
        }
        return y;
    };
    const auto ref_a = ref_mm(N, qa, da);
    const auto ref_b = ref_mm(N2, qb, db);

    DevBuf<uint16_t> dx(hx.size()), dya((size_t)M_max * N), dyb((size_t)M_max * N2);
    DevBuf<uint8_t>  dwa(pa.size()), dwb(pb.size());
    dx.upload(hx); dwa.upload(pa); dwb.upload(pb);

    const int64_t rb = (int64_t)nb * 34;
    /* Sweep all decode/short-prefill heights inside band M<=48 across both logical [N, K]
     * (Radiance runtime descriptor) and packed [N, rb] weight tensor shapes. */
    for (int M : { 1, 2, 7, 16, 32, 36, 43, 48 }) {
        for (int logical_w = 0; logical_w <= 1; ++logical_w) {
            const int64_t w_col = logical_w ? (int64_t)K : rb;
            for (int chain = 0; chain <= 1; ++chain) {
                dya.zero(); dyb.zero();
                RadTensor ts[5] = {
                    make_t2(dx.ptr, RAD_BF16, M, K),
                    make_t2(dwa.ptr, RAD_U8, N, w_col),
                    make_t2(dwb.ptr, RAD_U8, N2, w_col),
                    make_t2(dya.ptr, RAD_BF16, M, N),
                    make_t2(dyb.ptr, RAD_BF16, M, N2),
                };
                RadParam ps[] = {
                    RAD_INT("M", M_max), RAD_INT("N", N), RAD_INT("N2", N2), RAD_INT("K", K),
                    RAD_STR("type", "q8_0"), RAD_STR("dtype", "bf16"), RAD_INT("chain", chain),
                };
                RadArgs args{}; args.t = ts; args.n_t = 5; args.p = ps; args.n_p = 7;
                check(k->launch(&args, stream) == RAD_OK, "ggml_pair launch ok");
                HIP_OK(hipStreamSynchronize(stream));
                auto got_a = dya.download(), got_b = dyb.download();
                float max_ea = 0.0f, max_eb = 0.0f;
                bool ok_a = true, ok_b = true;
                for (int i = 0; i < M * N; ++i) {
                    const float e = std::fabs(h_bf16_to_f32(got_a[(size_t)i]) - ref_a[(size_t)i]);
                    max_ea = std::max(max_ea, e);
                    if (e > std::max(0.05f, std::fabs(ref_a[(size_t)i]) * 0.015f)) ok_a = false;
                }
                for (int i = 0; i < M * N2; ++i) {
                    const float e = std::fabs(h_bf16_to_f32(got_b[(size_t)i]) - ref_b[(size_t)i]);
                    max_eb = std::max(max_eb, e);
                    if (e > std::max(0.05f, std::fabs(ref_b[(size_t)i]) * 0.015f)) ok_b = false;
                }
                if (!ok_a || !ok_b)
                    std::fprintf(stderr, "  ggml_pair M=%d logical=%d chain=%d: max_ea=%.6f max_eb=%.6f\n",
                                 M, logical_w, chain, max_ea, max_eb);
                check(ok_a && ok_b, "ggml_pair matches CPU ref");
            }
        }
    }
    /* Smoke-verify exact DeepSeek-V4.1 q_a+kv_g geometry (N=1280, N2=512, K=5120, u8[N,K]) at M=36, 43. */
    {
        const int LN = 1280, LN2 = 512, LK = 5120, LRB = (LK / 32) * 34;
        DevBuf<uint16_t> lx((size_t)43 * LK), lya((size_t)43 * LN), lyb((size_t)43 * LN2);
        DevBuf<uint8_t>  lwa((size_t)LN * LRB), lwb((size_t)LN2 * LRB);
        lx.zero(); lwa.zero(); lwb.zero();
        for (int M : { 36, 43 }) {
            RadTensor ts[5] = {
                make_t2(lx.ptr, RAD_BF16, M, LK),
                make_t2(lwa.ptr, RAD_U8, LN, LK),
                make_t2(lwb.ptr, RAD_U8, LN2, LK),
                make_t2(lya.ptr, RAD_BF16, M, LN),
                make_t2(lyb.ptr, RAD_BF16, M, LN2),
            };
            RadParam ps[] = {
                RAD_INT("M", 48), RAD_INT("N", LN), RAD_INT("N2", LN2), RAD_INT("K", LK),
                RAD_STR("type", "q8_0"), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
            };
            RadArgs args{}; args.t = ts; args.n_t = 5; args.p = ps; args.n_p = 7;
            check(k->launch(&args, stream) == RAD_OK, "ggml_pair DS41 live geometry (M=36/43, u8[N,K]) ok");
            HIP_OK(hipStreamSynchronize(stream));
        }
    }
    std::printf("  [PASS] gemm_nt_ggml_pair Q8_0 (M=1..48, logical u8[N,K] + packed u8[N,rb], DS41 1280/512x5120, chain 0/1)\n");
    std::fflush(stdout);
}

/* ============================================================================ 3. KV fused */
void test_kv_fused(const Plugin& pl, hipStream_t stream) {
    const RadKernelInfo* k = pl.find("ds41_rmsnorm_rope_rt_kv_store");
    const int M = 6, n = 512, rot = 64, off = 448, blk = 32, bsz = 16, nblk = 4;
    const double eps = 1e-6;
    uint32_t seed = 3003u;
    std::vector<uint16_t> hx((size_t)M * n);
    std::vector<float> hw(n), hcs((size_t)M * rot);
    std::vector<int32_t> hpos(M), hslot(M);
    for (uint16_t& v : hx) v = h_f32_to_bf16(rng_f32(seed, -2.0f, 2.0f));
    for (float& v : hw) v = rng_f32(seed, 0.5f, 1.5f);
    for (int m = 0; m < M; ++m) {
        hpos[m] = m;
        hslot[m] = (m == 3) ? -1 : (m * 5 + 2);
        for (int p = 0; p < rot / 2; ++p) {
            float ang = 0.07f * (float)(m + 1) * (float)(p + 1);
            hcs[(size_t)m * rot + p] = std::cos(ang);
            hcs[(size_t)m * rot + rot / 2 + p] = std::sin(ang);
        }
    }

    std::vector<uint16_t> ref_kv((size_t)nblk * bsz * n, 0x1234u);
    for (int m = 0; m < M; ++m) {
        if (hslot[m] < 0) continue;
        std::vector<float> row(n);
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            float v = h_bf16_to_f32(hx[(size_t)m * n + i]);
            ss += (double)v * v;
        }
        float inv = 1.0f / std::sqrt((float)(ss / n) + (float)eps);
        for (int i = 0; i < n; ++i)
            row[i] = h_bf16_to_f32(h_f32_to_bf16(h_bf16_to_f32(hx[(size_t)m * n + i]) * inv * hw[i]));
        for (int p = 0; p < rot / 2; ++p) {
            int i0 = off + 2 * p, i1 = i0 + 1;
            float c = hcs[(size_t)m * rot + p], s = hcs[(size_t)m * rot + rot / 2 + p];
            float x0 = row[i0], x1 = row[i1];
            row[i0] = h_bf16_to_f32(h_f32_to_bf16(x0 * c - x1 * s));
            row[i1] = h_bf16_to_f32(h_f32_to_bf16(x0 * s + x1 * c));
        }
        for (int b0 = 0; b0 < n; b0 += blk) {
            float amax = 0.0f;
            for (int j = 0; j < blk; ++j) amax = std::max(amax, std::fabs(row[b0 + j]));
            float sc = amax > 0.0f ? h_ue8m0_to_f32(h_ue8m0_from_f32(amax / 448.0f)) : 1.0f;
            for (int j = 0; j < blk; ++j) {
                uint8_t q = h_f32_to_fp8_e4m3(row[b0 + j] / sc);
                row[b0 + j] = h_bf16_to_f32(h_f32_to_bf16(h_fp8_e4m3_to_f32(q) * sc));
            }
        }
        const int bi = hslot[m] / bsz, bo = hslot[m] % bsz;
        for (int i = 0; i < n; ++i)
            ref_kv[((size_t)bi * bsz + bo) * n + i] = h_f32_to_bf16(row[i]);
    }

    DevBuf<uint16_t> dx(hx.size()), dkv(ref_kv.size());
    DevBuf<float>    dw(hw.size()), dcs(hcs.size());
    DevBuf<int32_t>  dpos(hpos.size()), dslot(hslot.size());
    dx.upload(hx); dw.upload(hw); dcs.upload(hcs); dpos.upload(hpos); dslot.upload(hslot);

    for (int chain = 0; chain <= 1; ++chain) {
        std::vector<uint16_t> init_kv(ref_kv.size(), 0x1234u);
        dkv.upload(init_kv);
        RadTensor ts[6] = {
            make_t2(dx.ptr, RAD_BF16, M, n),
            make_t1(dw.ptr, RAD_F32, n),
            make_t2(dcs.ptr, RAD_F32, M, rot),
            make_t1(dpos.ptr, RAD_I32, M),
            make_t1(dslot.ptr, RAD_I32, M),
            make_t4(dkv.ptr, RAD_BF16, nblk, 1, bsz, n),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", eps), RAD_INT("n_head", 1),
            RAD_INT("head_dim", n), RAD_INT("rot", rot), RAD_INT("off", off),
            RAD_STR("mode", "gptj"), RAD_INT("inverse", 0), RAD_INT("block", blk),
            RAD_STR("format", "fp8_e4m3"), RAD_STR("scale", "ue8m0"), RAD_STR("dtype", "bf16"),
            RAD_INT("block_size", bsz), RAD_STR("kv_dtype", "bf16"), RAD_INT("chain", chain),
        };
        RadArgs args{}; args.t = ts; args.n_t = 6; args.p = ps; args.n_p = 16;
        check(k->launch(&args, stream) == RAD_OK, "kv_fused launch ok");
        HIP_OK(hipStreamSynchronize(stream));
        auto got = dkv.download();
        int bad = 0;
        for (size_t i = 0; i < ref_kv.size(); ++i) {
            if (ref_kv[i] == 0x1234u) {
                if (got[i] != 0x1234u) ++bad;
            } else if (std::fabs(h_bf16_to_f32(got[i]) - h_bf16_to_f32(ref_kv[i])) > 0.04f) {
                ++bad;
            }
        }
        check(bad == 0, "rmsnorm_rope_roundtrip_kv_store matches CPU");
    }
    std::printf("  [PASS] rmsnorm_rope_roundtrip_kv_store (chain 0/1)\n");
}

/* ============================================================================ 4. Index score + topk */
void test_sparse(const Plugin& pl, hipStream_t stream) {
    const RadKernelInfo* ks = pl.find("ds41_index_score_fp8_fast");
    const RadKernelInfo* kt = pl.find("ds41_index_topk_512_fast");

    /* 4a: index_score FP8 (S=2, M=6, ratio=2, cbs=16, H=32, D=128) */
    {
        const int M = 6, H = 32, D = 128, ratio = 2, width = 256, cbs = 16, nblk = 36, max_b = 32;
        const double wscale = 1.0 / std::sqrt((double)(H * D));
        /* rad_kvf_bytes(RAD_KVF_E4M3_UE8M0_32, 128) = ((128 + 4 + 15) / 16) * 16 = 144 bytes */
        const int eb = ((D + D / 32 + 15) / 16) * 16;
        const int slot = eb / ratio; /* 72 bytes per token slot when ratio=2 */
        const int kpb = cbs / ratio; /* 8 compressed keys per block */
        uint32_t seed = 4004u;

        std::vector<uint16_t> hq((size_t)M * H * D), hw((size_t)M * H);
        for (uint16_t& v : hq) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));
        for (uint16_t& v : hw) v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));
        std::vector<uint8_t> hcache((size_t)nblk * cbs * slot);
        for (int b = 0; b < nblk; ++b) {
            for (int o = 0; o < kpb; ++o) {
                uint8_t* p = &hcache[((size_t)b * cbs + (size_t)o * ratio) * slot];
                for (int d = 0; d < D; ++d) p[d] = h_f32_to_fp8_e4m3(rng_f32(seed, -2.0f, 2.0f));
                for (int g = 0; g < 4; ++g) p[D + g] = (uint8_t)(124 + (rng_next(seed) % 6u));
            }
        }
        std::vector<int32_t> hbt((size_t)2 * max_b, 0);
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < max_b; ++i) hbt[(size_t)s * max_b + i] = (s * 16 + i) % nblk;
        std::vector<int32_t> hpos = { 10, 21, 95, 14, 63, 211 };
        std::vector<int32_t> hcu  = { 0, 3, 6 };

        std::vector<float> ref((size_t)M * width, -std::numeric_limits<float>::infinity());
        for (int m = 0; m < M; ++m) {
            const int seq = m < 3 ? 0 : 1;
            const int lim = (hpos[m] + 1) / ratio;
            for (int j = 0; j < std::min(lim, width); ++j) {
                const int blk = hbt[(size_t)seq * max_b + (j * ratio) / cbs];
                const int off = (j * ratio) % cbs;
                const uint8_t* p = &hcache[((size_t)blk * cbs + off) * slot];
                float kv[D];
                for (int g = 0; g < 4; ++g) {
                    const float sc = h_ue8m0_to_f32(p[D + g]);
                    for (int t = 0; t < 32; ++t) kv[g * 32 + t] = h_fp8_e4m3_to_f32(p[g * 32 + t]) * sc;
                }
                float total = 0.0f;
                for (int h = 0; h < H; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d)
                        dot += h_bf16_to_f32(hq[((size_t)m * H + h) * D + d]) * kv[d];
                    if (dot > 0.0f) total += dot * h_bf16_to_f32(hw[(size_t)m * H + h]);
                }
                ref[(size_t)m * width + j] = h_bf16_to_f32(h_f32_to_bf16(total * (float)wscale));
            }
        }

        DevBuf<uint16_t> dq(hq.size()), dw(hw.size());
        DevBuf<uint8_t>  dc(hcache.size());
        DevBuf<int32_t>  dbt(hbt.size()), dpos(hpos.size()), dcu(hcu.size());
        DevBuf<float>    dsc((size_t)M * width);
        dq.upload(hq); dw.upload(hw); dc.upload(hcache); dbt.upload(hbt); dpos.upload(hpos); dcu.upload(hcu);

        for (int chain = 0; chain <= 1; ++chain) {
            dsc.zero();
            RadTensor ts[7] = {
                make_t2(dq.ptr, RAD_BF16, M, H * D),
                make_t2(dw.ptr, RAD_BF16, M, H),
                make_t4(dc.ptr, RAD_F8E4M3, nblk, 1, cbs, slot),
                make_t2(dbt.ptr, RAD_I32, 2, max_b),
                make_t1(dpos.ptr, RAD_I32, M),
                make_t1(dcu.ptr, RAD_I32, 3),
                make_t2(dsc.ptr, RAD_F32, M, width),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("dim", D), RAD_INT("ratio", ratio),
                RAD_INT("width", width), RAD_F64("wscale", wscale), RAD_STR("dtype", "bf16"),
                RAD_INT("row_part", 0), RAD_STR("key_format", "e4m3_ue8m0_32"), RAD_INT("chain", chain),
            };
            RadArgs args{}; args.t = ts; args.n_t = 7; args.p = ps; args.n_p = 10;
            const int rc = ks->launch(&args, stream);
            if (rc != RAD_OK) std::fprintf(stderr, "  index_score rc=%d\n", rc);
            check(rc == RAD_OK, "index_score launch ok");
            HIP_OK(hipStreamSynchronize(stream));
            auto got = dsc.download();
            float max_e = 0.0f;
            bool inf_ok = true;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (std::isinf(ref[i])) {
                    if (!(std::isinf(got[i]) && got[i] < 0.0f)) inf_ok = false;
                } else {
                    max_e = std::max(max_e, std::fabs(got[i] - ref[i]));
                }
            }
            if (!inf_ok || max_e >= 0.05f)
                std::fprintf(stderr, "  index_score detail: inf_ok=%d max_e=%.6f\n", (int)inf_ok, max_e);
            check(inf_ok && max_e < 0.05f, "index_score_fp8 matches CPU");
        }
        std::printf("  [PASS] index_score FP8 streamed 8-key (S=2, ratio=2, cbs=16, chain 0/1)\n");
        std::fflush(stdout);
    }

    /* 4b: index_topk 512 across C=1024 (small), C=8191 (register-held), C=24577 (split-chunk) */
    const int widths[3] = { 1024, 8191, 24577 };
    for (int wi = 0; wi < 3; ++wi) {
        const int M = 3, W = widths[wi], topk = 512, ratio = 1, blk = 64;
        const int nwords = ((W + blk - 1) / blk + 31) / 32;
        uint32_t seed = 4100u + (uint32_t)wi * 31u;
        std::vector<float> hsc((size_t)M * W);
        std::vector<int32_t> hpos(M), hkeep((size_t)M * nwords, 0);
        for (int m = 0; m < M; ++m) {
            hpos[m] = (m == 0) ? (W - 1) : (m == 1 ? std::min(W - 1, 700) : (W - 5));
            for (int j = 0; j < W; ++j) {
                /* Inject ties and -inf to test tie-breaking and sentinels. */
                if ((j % 97) == 0) hsc[(size_t)m * W + j] = 0.5f;
                else if ((j % 251) == 0) hsc[(size_t)m * W + j] = -std::numeric_limits<float>::infinity();
                else hsc[(size_t)m * W + j] = rng_f32(seed, -5.0f, 5.0f);
            }
            for (int w = 0; w < nwords; ++w) hkeep[(size_t)m * nwords + w] = (int32_t)0x55555555u;
            hkeep[(size_t)m * nwords + 0] |= 0x0000ffff;
        }

        std::vector<int32_t> ref_sel((size_t)M * topk, -1);
        for (int m = 0; m < M; ++m) {
            const int lim = std::min((hpos[m] + 1) / ratio, W);
            std::vector<int32_t> cands;
            for (int j = 0; j < lim; ++j) {
                const int b = j / blk;
                const uint32_t word = (uint32_t)hkeep[(size_t)m * nwords + (b >> 5)];
                if ((word >> (b & 31)) & 1u) {
                    const float v = hsc[(size_t)m * W + j];
                    if (!std::isnan(v) && !(std::isinf(v) && v < 0.0f)) cands.push_back(j);
                }
            }
            auto cmp = [&](int32_t a, int32_t b) {
                float va = hsc[(size_t)m * W + a], vb = hsc[(size_t)m * W + b];
                if (va != vb) return va > vb;
                return a < b;
            };
            const int take = std::min((int)cands.size(), topk);
            std::partial_sort(cands.begin(), cands.begin() + take, cands.end(), cmp);
            std::sort(cands.begin(), cands.begin() + take);
            for (int i = 0; i < take; ++i) ref_sel[(size_t)m * topk + i] = cands[i];
        }

        DevBuf<float>   dsc(hsc.size());
        DevBuf<int32_t> dkeep(hkeep.size()), dpos(hpos.size()), dsel((size_t)M * topk);
        dsc.upload(hsc); dkeep.upload(hkeep); dpos.upload(hpos);

        for (int chain = 0; chain <= 1; ++chain) {
            dsel.zero();
            RadTensor ts[4] = {
                make_t2(dsc.ptr, RAD_F32, M, W),
                make_t2(dkeep.ptr, RAD_I32, M, nwords),
                make_t1(dpos.ptr, RAD_I32, M),
                make_t2(dsel.ptr, RAD_I32, M, topk),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("width", W), RAD_INT("topk", topk),
                RAD_INT("ratio", ratio), RAD_INT("block", blk), RAD_INT("chain", chain),
            };
            RadArgs args{}; args.t = ts; args.n_t = 4; args.p = ps; args.n_p = 6;
            const int64_t sb = kt->scratch(&args);
            DevBuf<uint8_t> dscratch(sb > 0 ? (size_t)sb : 64u);
            args.scratch = dscratch.ptr;
            args.scratch_bytes = sb > 0 ? sb : 64;
            check(kt->launch(&args, stream) == RAD_OK, "index_topk launch ok");
            HIP_OK(hipStreamSynchronize(stream));
            auto got = dsel.download();
            check(got == ref_sel, "index_topk_512 bit-exact with CPU stable_sort");
        }
    }
    std::printf("  [PASS] index_topk top-512 (C=1024/8191/24577, ties + keep + -inf, chain 0/1)\n");

    /* 4c: 33K long-context regression (C=33267, M=6, ratio=1, cbs=16, nblk=2100, chain=1).
     * Exercises index_score_fp8_fast -> index_topk_512_fast back-to-back at 33K DSpark verify
     * height where chaining would otherwise exceed 32 WGPs across split stage 1 + stage 2. */
    {
        const int M = 6, H = 32, D = 128, ratio = 1, W = 33267, cbs = 16, nblk = 2100, max_b = 2080;
        const int topk = 512, blk = 64;
        const int nwords = ((W + blk - 1) / blk + 31) / 32;
        const double wscale = 1.0 / std::sqrt((double)(H * D));
        const int eb = ((D + D / 32 + 15) / 16) * 16; /* 144 bytes */
        uint32_t seed = 433267u;

        std::vector<uint16_t> hq((size_t)M * H * D), hw((size_t)M * H);
        for (uint16_t& v : hq) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));
        for (uint16_t& v : hw) v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));
        std::vector<uint8_t> hcache((size_t)nblk * cbs * eb);
        for (int b = 0; b < nblk; ++b) {
            for (int o = 0; o < cbs; ++o) {
                uint8_t* p = &hcache[((size_t)b * cbs + o) * eb];
                const uint32_t tag = (uint32_t)(b * cbs + o);
                for (int d = 0; d < D; ++d)
                    p[d] = (uint8_t)(((tag * 13u + (uint32_t)d * 7u) & 0x3fu) | 0x20u);
                for (int g = 0; g < 4; ++g) p[D + g] = (uint8_t)(124 + ((tag + (uint32_t)g) % 4u));
            }
        }
        std::vector<int32_t> hbt((size_t)max_b);
        for (int i = 0; i < max_b; ++i) hbt[i] = (i * 17 + 5) % nblk;
        std::vector<int32_t> hpos(M);
        for (int m = 0; m < M; ++m) hpos[m] = W - M + m; /* 33261..33266 */
        std::vector<int32_t> hcu = { 0, M };
        std::vector<int32_t> hkeep((size_t)M * nwords, (int32_t)0xffffffffu);

        DevBuf<uint16_t> dq(hq.size()), dw(hw.size());
        DevBuf<uint8_t>  dc(hcache.size());
        DevBuf<int32_t>  dbt(hbt.size()), dpos(hpos.size()), dcu(hcu.size());
        DevBuf<int32_t>  dkeep(hkeep.size()), dsel((size_t)M * topk);
        DevBuf<float>    dsc((size_t)M * W);
        dq.upload(hq); dw.upload(hw); dc.upload(hcache); dbt.upload(hbt);
        dpos.upload(hpos); dcu.upload(hcu); dkeep.upload(hkeep);

        RadTensor ts_s[7] = {
            make_t2(dq.ptr, RAD_BF16, M, H * D),
            make_t2(dw.ptr, RAD_BF16, M, H),
            make_t4(dc.ptr, RAD_F8E4M3, nblk, 1, cbs, eb),
            make_t2(dbt.ptr, RAD_I32, 1, max_b),
            make_t1(dpos.ptr, RAD_I32, M),
            make_t1(dcu.ptr, RAD_I32, 2),
            make_t2(dsc.ptr, RAD_F32, M, W),
        };
        RadParam ps_s[] = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("dim", D), RAD_INT("ratio", ratio),
            RAD_INT("width", W), RAD_F64("wscale", wscale), RAD_STR("dtype", "bf16"),
            RAD_INT("row_part", 0), RAD_STR("key_format", "e4m3_ue8m0_32"), RAD_INT("chain", 1),
        };
        RadArgs args_s{}; args_s.t = ts_s; args_s.n_t = 7; args_s.p = ps_s; args_s.n_p = 10;

        RadTensor ts_t[4] = {
            make_t2(dsc.ptr, RAD_F32, M, W),
            make_t2(dkeep.ptr, RAD_I32, M, nwords),
            make_t1(dpos.ptr, RAD_I32, M),
            make_t2(dsel.ptr, RAD_I32, M, topk),
        };
        RadParam ps_t[] = {
            RAD_INT("M", M), RAD_INT("width", W), RAD_INT("topk", topk),
            RAD_INT("ratio", ratio), RAD_INT("block", blk), RAD_INT("chain", 1),
        };
        RadArgs args_t{}; args_t.t = ts_t; args_t.n_t = 4; args_t.p = ps_t; args_t.n_p = 6;
        const int64_t sb = kt->scratch(&args_t);
        DevBuf<uint8_t> dscratch(sb > 0 ? (size_t)sb : 64u);
        args_t.scratch = dscratch.ptr;
        args_t.scratch_bytes = sb > 0 ? sb : 64;

        check(ks->launch(&args_s, stream) == RAD_OK, "33K index_score launch ok");
        check(kt->launch(&args_t, stream) == RAD_OK, "33K index_topk launch ok");
        HIP_OK(hipStreamSynchronize(stream));

        auto got_sc  = dsc.download();
        auto got_sel = dsel.download();
        /* Verify boundary score positions against CPU and full top-512 selection on row 0 and M-1. */
        const int check_js[] = { 0, 1, 63, 64, 8191, 8192, 16383, 16384, 33260, 33265, 33266 };
        float max_e = 0.0f;
        bool inf_ok = true;
        for (int m : { 0, M - 1 }) {
            const int lim = hpos[m] + 1;
            for (int j : check_js) {
                const float g = got_sc[(size_t)m * W + j];
                if (j >= lim) {
                    if (!(std::isinf(g) && g < 0.0f)) inf_ok = false;
                    continue;
                }
                const int b = hbt[j / cbs];
                const uint8_t* p = &hcache[((size_t)b * cbs + (j % cbs)) * eb];
                float kv[D];
                for (int gr = 0; gr < 4; ++gr) {
                    const float scv = h_ue8m0_to_f32(p[D + gr]);
                    for (int t = 0; t < 32; ++t) kv[gr * 32 + t] = h_fp8_e4m3_to_f32(p[gr * 32 + t]) * scv;
                }
                float total = 0.0f;
                for (int h = 0; h < H; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d)
                        dot += h_bf16_to_f32(hq[((size_t)m * H + h) * D + d]) * kv[d];
                    if (dot > 0.0f) total += dot * h_bf16_to_f32(hw[(size_t)m * H + h]);
                }
                const float refv = h_bf16_to_f32(h_f32_to_bf16(total * (float)wscale));
                max_e = std::max(max_e, std::fabs(g - refv));
            }
            /* Verify top-512 indices on row m are bit-exact with CPU stable selection over got_sc. */
            std::vector<int32_t> cands(lim);
            std::iota(cands.begin(), cands.end(), 0);
            auto cmp = [&](int32_t a, int32_t b) {
                float va = got_sc[(size_t)m * W + a], vb = got_sc[(size_t)m * W + b];
                if (va != vb) return va > vb;
                return a < b;
            };
            std::partial_sort(cands.begin(), cands.begin() + topk, cands.end(), cmp);
            std::sort(cands.begin(), cands.begin() + topk);
            std::vector<int32_t> row_sel(got_sel.begin() + (size_t)m * topk,
                                         got_sel.begin() + (size_t)(m + 1) * topk);
            check(row_sel == std::vector<int32_t>(cands.begin(), cands.begin() + topk),
                  "33K index_topk bit-exact with CPU");
        }
        check(inf_ok && max_e < 0.05f, "33K index_score_fp8 boundary positions match CPU");
        std::printf("  [PASS] 33K sparse indexer regression (C=33267, M=6, score+topk, chain=1)\n");
    }
}

/* ============================================================================ 5. DSpark walk */
uint64_t h_walk_key(float score, int tok) {
    uint32_t u = 0;
    std::memcpy(&u, &score, 4);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ((uint64_t)ord << 32) | (uint64_t)(~((uint32_t)tok));
}

void test_walk(const Plugin& pl, hipStream_t stream) {
    const RadKernelInfo* k = pl.find("ds41_dspark_walk_step_chained");
    const int M = 2, steps = 3, R = 64, V = 256, N = 128, voff = 64, world = 2;
    uint32_t seed = 5005u;
    std::vector<float> hlog((size_t)M * steps * N);
    std::vector<int32_t> hanc((size_t)M * steps);
    std::vector<uint16_t> hpred((size_t)V * R), hsucc((size_t)V * R);
    for (float& v : hlog) v = rng_f32(seed, -4.0f, 4.0f);
    for (int i = 0; i < M * steps; ++i) hanc[i] = (int)(rng_next(seed) % V);
    for (uint16_t& v : hpred) v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));
    for (uint16_t& v : hsucc) v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));

    DevBuf<float>    dlog(hlog.size()), dprev((size_t)M * 4 * world), dkeys((size_t)M * 4);
    DevBuf<int32_t>  danc(hanc.size()), dtok((size_t)M * steps);
    DevBuf<uint16_t> dpred(hpred.size()), dsucc(hsucc.size());
    dlog.upload(hlog); danc.upload(hanc); dpred.upload(hpred); dsucc.upload(hsucc);

    for (int form = 0; form <= 1; ++form) {
        for (int chain = 0; chain <= 1; ++chain) {
            dkeys.zero(); dprev.zero(); dtok.zero();
            /* Step 0: anchor -> keys */
            RadTensor ts[7] = {
                make_t2(dlog.ptr, RAD_F32, M * steps, N),
                make_t1(danc.ptr, RAD_I32, M * steps),
                make_t2(dprev.ptr, RAD_F32, M, 4 * world),
                make_t2(dpred.ptr, RAD_BF16, V, R),
                make_t2(dsucc.ptr, RAD_BF16, V, R),
                make_t2(dkeys.ptr, RAD_F32, M, 4),
                make_t2(dtok.ptr, RAD_I32, M, steps),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("step", 0), RAD_INT("steps", steps), RAD_INT("rank", R),
                RAD_INT("n_vocab", V), RAD_INT("N", N), RAD_INT("vocab_off", voff),
                RAD_INT("world", world), RAD_INT("anchor_stride", steps),
                RAD_STR("dtype", "f32"), RAD_INT("form", form), RAD_INT("chain", chain),
            };
            RadArgs args{}; args.t = ts; args.n_t = 7; args.p = ps; args.n_p = 12;
            check(k->launch(&args, stream) == RAD_OK, "dspark_walk step 0 launch ok");
            HIP_OK(hipStreamSynchronize(stream));
            auto got_keys_f = dkeys.download();

            /* Verify step 0 keys bit-exact against CPU */
            std::vector<uint64_t> ref_k(M, 0);
            for (int m = 0; m < M; ++m) {
                const int ptok = hanc[(size_t)m * steps];
                uint64_t best = 0;
                for (int c = 0; c < N; ++c) {
                    const int tok = voff + c;
                    float dot = 0.0f;
                    for (int j = 0; j < R; ++j)
                        dot = std::fmaf(h_bf16_to_f32(hpred[(size_t)ptok * R + j]),
                                        h_bf16_to_f32(hsucc[(size_t)tok * R + j]), dot);
                    const float sc = hlog[((size_t)m * steps + 0) * N + c] + dot;
                    const uint64_t kk = h_walk_key(sc, tok);
                    if (kk > best) best = kk;
                }
                ref_k[m] = best;
                uint64_t gk = 0;
                std::memcpy(&gk, &got_keys_f[(size_t)m * 4], 8);
                check(gk == best, "dspark_walk step 0 key bit-exact");
            }

            /* Feed keys as world=2 prev and run step = steps (final token write) */
            std::vector<float> hp((size_t)M * 4 * world, 0.0f);
            for (int m = 0; m < M; ++m) {
                std::memcpy(&hp[(size_t)m * 4 * world + 0], &ref_k[m], 8);
                std::memcpy(&hp[(size_t)m * 4 * world + 4], &ref_k[m], 8);
            }
            dprev.upload(hp);
            ps[1] = RAD_INT("step", steps);
            check(k->launch(&args, stream) == RAD_OK, "dspark_walk final step launch ok");
            HIP_OK(hipStreamSynchronize(stream));
            auto got_tok = dtok.download();
            for (int m = 0; m < M; ++m) {
                const int want = (int)(~((uint32_t)(ref_k[m] & 0xffffffffull)));
                check(got_tok[(size_t)m * steps + (steps - 1)] == want,
                      "dspark_walk final token exact");
            }
        }
    }
    std::printf("  [PASS] dspark_walk_step (form 0/1, chain 0/1)\n");

    /* 5b: TP8-scale vocab shard N=16160 (127 blocks > 64 chained cap -> 2x grid-stride loop). */
    {
        const int M2 = 2, steps2 = 2, R2 = 64, V2 = 16160, N2 = 16160, world2 = 1;
        uint32_t seed2 = 5050u;
        std::vector<float> hlog2((size_t)M2 * steps2 * N2);
        std::vector<int32_t> hanc2((size_t)M2 * steps2);
        std::vector<uint16_t> hpred2((size_t)V2 * R2), hsucc2((size_t)V2 * R2);
        for (float& v : hlog2) v = rng_f32(seed2, -3.0f, 3.0f);
        for (int i = 0; i < M2 * steps2; ++i) hanc2[i] = (int)(rng_next(seed2) % V2);
        for (uint16_t& v : hpred2) v = h_f32_to_bf16(rng_f32(seed2, -0.25f, 0.25f));
        for (uint16_t& v : hsucc2) v = h_f32_to_bf16(rng_f32(seed2, -0.25f, 0.25f));
        /* Plant known peaks in the second grid-stride pass (c > 8192) to prove all iterations run. */
        hlog2[(size_t)0 * N2 + 12345] = 42.0f;
        hlog2[(size_t)(1 * steps2 + 0) * N2 + 15999] = 45.0f;

        DevBuf<float>    dlog2(hlog2.size()), dprev2((size_t)M2 * 4), dkeys2((size_t)M2 * 4);
        DevBuf<int32_t>  danc2(hanc2.size()), dtok2((size_t)M2 * steps2);
        DevBuf<uint16_t> dpred2(hpred2.size()), dsucc2(hsucc2.size());
        dlog2.upload(hlog2); danc2.upload(hanc2); dpred2.upload(hpred2); dsucc2.upload(hsucc2);

        for (int form = 0; form <= 1; ++form) {
            std::vector<uint64_t> keys_plain(M2, 0), keys_chain(M2, 0);
            for (int chain = 0; chain <= 1; ++chain) {
                dkeys2.zero(); dprev2.zero(); dtok2.zero();
                RadTensor ts2[7] = {
                    make_t2(dlog2.ptr, RAD_F32, M2 * steps2, N2),
                    make_t1(danc2.ptr, RAD_I32, M2 * steps2),
                    make_t2(dprev2.ptr, RAD_F32, M2, 4),
                    make_t2(dpred2.ptr, RAD_BF16, V2, R2),
                    make_t2(dsucc2.ptr, RAD_BF16, V2, R2),
                    make_t2(dkeys2.ptr, RAD_F32, M2, 4),
                    make_t2(dtok2.ptr, RAD_I32, M2, steps2),
                };
                RadParam ps2[] = {
                    RAD_INT("M", M2), RAD_INT("step", 0), RAD_INT("steps", steps2), RAD_INT("rank", R2),
                    RAD_INT("n_vocab", V2), RAD_INT("N", N2), RAD_INT("vocab_off", 0),
                    RAD_INT("world", world2), RAD_INT("anchor_stride", steps2),
                    RAD_STR("dtype", "f32"), RAD_INT("form", form), RAD_INT("chain", chain),
                };
                RadArgs a2{}; a2.t = ts2; a2.n_t = 7; a2.p = ps2; a2.n_p = 12;
                check(k->launch(&a2, stream) == RAD_OK, "dspark_walk N=16160 launch ok");
                HIP_OK(hipStreamSynchronize(stream));
                auto gkf = dkeys2.download();
                for (int m = 0; m < M2; ++m) {
                    uint64_t kv = 0;
                    std::memcpy(&kv, &gkf[(size_t)m * 4], 8);
                    (chain ? keys_chain[m] : keys_plain[m]) = kv;
                }
            }
            for (int m = 0; m < M2; ++m) {
                check(keys_chain[m] == keys_plain[m], "dspark_walk N=16160 chain==plain bit-exact");
                const int tok_got = (int)(~((uint32_t)(keys_chain[m] & 0xffffffffull)));
                check(tok_got == (m == 0 ? 12345 : 15999), "dspark_walk N=16160 second-pass peak hit");
            }
        }
        std::printf("  [PASS] dspark_walk_step N=16160 grid-stride chained parity (form 0/1)\n");
    }
}

/* ============================================================================ 6. MXFP4 + SwiGLU */
void test_mxfp4_and_swiglu(const Plugin& pl, hipStream_t stream) {
    /* 6a: swiglu_clamped_quant_fp8 */
    {
        const RadKernelInfo* k = pl.find("ds41_swiglu_clamped_quant_fp8");
        const int M = 8, n = 256, grp = 128;
        const double limit = 7.0;
        uint32_t seed = 6006u;
        std::vector<uint16_t> hgu((size_t)M * 2 * n);
        for (uint16_t& v : hgu) v = h_f32_to_bf16(rng_f32(seed, -9.0f, 9.0f));

        std::vector<float> ref_act((size_t)M * n);
        std::vector<float> ref_sc((size_t)M * (n / grp));
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < n; ++j) {
                float g = std::min(h_bf16_to_f32(hgu[(size_t)m * 2 * n + j]), (float)limit);
                float u = std::max(-(float)limit, std::min((float)limit, h_bf16_to_f32(hgu[(size_t)m * 2 * n + n + j])));
                float silu = g / (1.0f + std::exp(-g));
                ref_act[(size_t)m * n + j] = silu * u;
            }
            for (int b = 0; b < n / grp; ++b) {
                float mx = 0.0f;
                for (int j = 0; j < grp; ++j) mx = std::max(mx, std::fabs(ref_act[(size_t)m * n + b * grp + j]));
                ref_sc[(size_t)m * (n / grp) + b] = mx > 0.0f ? mx / 448.0f : 1.0f;
            }
        }

        DevBuf<uint16_t> dgu(hgu.size()), dbf((size_t)M * n);
        DevBuf<uint8_t>  dq((size_t)M * n);
        DevBuf<float>    dsc((size_t)M * (n / grp));
        dgu.upload(hgu);
        for (int chain = 0; chain <= 1; ++chain) {
            dq.zero(); dsc.zero(); dbf.zero();
            RadTensor ts[4] = {
                make_t2(dgu.ptr, RAD_BF16, M, 2 * n),
                make_t2(dq.ptr, RAD_F8E4M3, M, n),
                make_t2(dsc.ptr, RAD_F32, M, n / grp),
                make_t2(dbf.ptr, RAD_BF16, M, n),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_F64("limit", limit),
                RAD_INT("group", grp), RAD_STR("dtype", "bf16"), RAD_INT("chain", chain),
            };
            RadArgs args{}; args.t = ts; args.n_t = 4; args.p = ps; args.n_p = 6;
            check(k->launch(&args, stream) == RAD_OK, "swiglu_clamped_quant_fp8 launch ok");
            HIP_OK(hipStreamSynchronize(stream));
            auto gq = dq.download();
            auto gbf = dbf.download();
            auto gsc = dsc.download();
            float max_e = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int j = 0; j < n; ++j) {
                    const float sc = gsc[(size_t)m * (n / grp) + j / grp];
                    const float deq = h_fp8_e4m3_to_f32(gq[(size_t)m * n + j]) * sc;
                    const float ref = ref_act[(size_t)m * n + j];
                    const float tol = std::max(0.08f, std::fabs(ref) * 0.08f);
                    if (std::fabs(deq - ref) > tol) max_e = std::max(max_e, std::fabs(deq - ref));
                    if (std::fabs(h_bf16_to_f32(gbf[(size_t)m * n + j]) - ref) >
                        std::max(0.05f, std::fabs(ref) * 0.02f))
                        max_e = 999.0f;
                }
            }
            check(max_e == 0.0f, "swiglu_clamped_quant_fp8 matches CPU");
        }
        std::printf("  [PASS] swiglu_clamped_quant_fp8 (with out_bf16, chain 0/1)\n");
    }

    /* 6b: moe_gemm_q mxfp4a8 (parts=1 and parts=2, a_group=128 and 32, token/sorted) */
    {
        const RadKernelInfo* k = pl.find("ds41_moe_mxfp4_decode");
        const int M = 4, N = 64, K = 256, ne = 8, topk = 2, T = M * topk;
        uint32_t seed = 6100u;

        /* Allocate even (0,2,4,6) and odd (1,3,5,7) MXFP4 expert weights */
        const int ne_half = ne / 2;
        std::vector<std::vector<uint8_t>> hw_ev(ne_half), hs_ev(ne_half), hw_od(ne_half), hs_od(ne_half);
        std::vector<DevBuf<uint8_t>*> dw_ev, ds_ev, dw_od, ds_od;
        std::vector<void*> p_wev(ne_half), p_sev(ne_half), p_wod(ne_half), p_sod(ne_half);
        for (int e = 0; e < ne_half; ++e) {
            hw_ev[e].resize((size_t)N * (K / 2));
            hs_ev[e].resize((size_t)N * (K / 32));
            hw_od[e].resize((size_t)N * (K / 2));
            hs_od[e].resize((size_t)N * (K / 32));
            for (uint8_t& b : hw_ev[e]) b = (uint8_t)(rng_next(seed) & 0xffu);
            for (uint8_t& b : hs_ev[e]) b = (uint8_t)(124 + (rng_next(seed) % 6u));
            for (uint8_t& b : hw_od[e]) b = (uint8_t)(rng_next(seed) & 0xffu);
            for (uint8_t& b : hs_od[e]) b = (uint8_t)(124 + (rng_next(seed) % 6u));
            auto* b0 = new DevBuf<uint8_t>(hw_ev[e].size()); b0->upload(hw_ev[e]); dw_ev.push_back(b0); p_wev[e] = b0->ptr;
            auto* b1 = new DevBuf<uint8_t>(hs_ev[e].size()); b1->upload(hs_ev[e]); ds_ev.push_back(b1); p_sev[e] = b1->ptr;
            auto* b2 = new DevBuf<uint8_t>(hw_od[e].size()); b2->upload(hw_od[e]); dw_od.push_back(b2); p_wod[e] = b2->ptr;
            auto* b3 = new DevBuf<uint8_t>(hs_od[e].size()); b3->upload(hs_od[e]); ds_od.push_back(b3); p_sod[e] = b3->ptr;
        }
        DevBuf<void*> dt_wev(ne_half), dt_sev(ne_half), dt_wod(ne_half), dt_sod(ne_half);
        dt_wev.upload(p_wev); dt_sev.upload(p_sev); dt_wod.upload(p_wod); dt_sod.upload(p_sod);

        /* Routing: e0 has 2 rows, e1 has 1 row, e4 has 2 rows, e7 has 1 row; 2 dropped rows at end */
        std::vector<int32_t> h_off = { 0, 2, 3, 3, 3, 5, 5, 5, 6 };
        std::vector<int32_t> h_srt = { 0, 5, 2, 3, 6, 7, 1, 4 };
        DevBuf<int32_t> doff(h_off.size()), dsrt(h_srt.size());
        doff.upload(h_off); dsrt.upload(h_srt);

        for (int a_grp : { 128, 32 }) {
            for (int parts : { 1, 2 }) {
                for (int sorted : { 0, 1 }) {
                    const int a_rows = sorted ? T : M;
                    std::vector<uint8_t> ha((size_t)a_rows * K);
                    std::vector<float>   has((size_t)a_rows * (K / a_grp));
                    for (uint8_t& b : ha) b = h_f32_to_fp8_e4m3(rng_f32(seed, -2.0f, 2.0f));
                    for (float& v : has) v = rng_f32(seed, 0.01f, 0.05f);

                    std::vector<float> ref((size_t)T * N, 0.0f);
                    for (int e = 0; e < ne; ++e) {
                        const auto& wv = (e & 1) ? hw_od[e >> 1] : hw_ev[e >> 1];
                        const auto& sv = (e & 1) ? hs_od[e >> 1] : hs_ev[e >> 1];
                        for (int r = h_off[e]; r < h_off[e + 1]; ++r) {
                            const int slot = h_srt[r];
                            const int arow = sorted ? r : (slot / topk);
                            for (int n = 0; n < N; ++n) {
                                float acc = 0.0f;
                                for (int k0 = 0; k0 < K; k0 += 32) {
                                    const float ws = h_ue8m0_to_f32(sv[(size_t)n * (K / 32) + k0 / 32]);
                                    const float as = has[(size_t)arow * (K / a_grp) + k0 / a_grp];
                                    float s32 = 0.0f;
                                    for (int j = 0; j < 32; ++j) {
                                        const uint8_t pb = wv[(size_t)n * (K / 2) + (k0 + j) / 2];
                                        const uint8_t nib = ((k0 + j) & 1) ? (pb >> 4) : (pb & 0xfu);
                                        s32 += h_fp8_e4m3_to_f32(ha[(size_t)arow * K + k0 + j]) *
                                               h_fp4_e2m1_to_f32(nib);
                                    }
                                    acc += s32 * ws * as;
                                }
                                ref[(size_t)r * N + n] = acc;
                            }
                        }
                    }

                    DevBuf<uint8_t>  da(ha.size());
                    DevBuf<float>    das(has.size());
                    DevBuf<uint16_t> dy((size_t)T * N);
                    da.upload(ha); das.upload(has);

                    for (int chain = 0; chain <= 1; ++chain) {
                        std::vector<uint16_t> fill_y((size_t)T * N, 0x3f80u);
                        dy.upload(fill_y);
                        RadTensor ts[9] = {
                            make_t2(da.ptr, RAD_F8E4M3, a_rows, K),
                            make_t2(das.ptr, RAD_F32, a_rows, K / a_grp),
                            make_wtab(dt_wev.ptr, RAD_FP4E2M1, ne_half, N, K),
                            make_wtab(dt_sev.ptr, RAD_E8M0, ne_half, N, K / 32),
                            make_t1(dsrt.ptr, RAD_I32, T),
                            make_t1(doff.ptr, RAD_I32, ne + 1),
                            make_wtab(dt_wod.ptr, RAD_FP4E2M1, ne_half, N, K),
                            make_wtab(dt_sod.ptr, RAD_E8M0, ne_half, N, K / 32),
                            make_t2(dy.ptr, RAD_BF16, T, N),
                        };
                        RadParam ps[] = {
                            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                            RAD_INT("n_expert", ne), RAD_INT("top_k", topk), RAD_INT("group", 128),
                            RAD_STR("a_order", sorted ? "sorted" : "token"), RAD_STR("dtype", "mxfp4a8"),
                            RAD_INT("parts", parts), RAD_INT("a_group", a_grp), RAD_INT("chain", chain),
                        };
                        RadArgs args{}; args.t = ts; args.n_t = 9; args.p = ps; args.n_p = 11;
                        const int rc = k->launch(&args, stream);
                        if (rc != RAD_OK) std::fprintf(stderr, "  moe_mxfp4 rc=%d\n", rc);
                        check(rc == RAD_OK, "moe_mxfp4_decode launch ok");
                        HIP_OK(hipStreamSynchronize(stream));
                        auto got = dy.download();
                        float max_e = 0.0f;
                        for (size_t i = 0; i < ref.size(); ++i)
                            max_e = std::max(max_e, std::fabs(h_bf16_to_f32(got[i]) - ref[i]));
                        /* Dropped tail rows [6..7] must be zeroed. */
                        for (int r = h_off[ne]; r < T; ++r)
                            for (int n = 0; n < N; ++n)
                                if (got[(size_t)r * N + n] != 0u) max_e = 999.0f;
                        if (max_e >= 0.1f)
                            std::fprintf(stderr, "  moe_mxfp4 detail: max_e=%.6f\n", max_e);
                        check(max_e < 0.1f, "moe_mxfp4_decode matches CPU");
                    }
                    /* Verify ABI 52 no_zero_tail=1 leaves tail rows untouched. */
                    if (a_grp == 128 && parts == 1 && sorted == 0) {
                        std::vector<uint16_t> fill_y((size_t)T * N, 0x3f80u);
                        dy.upload(fill_y);
                        RadTensor ts[9] = {
                            make_t2(da.ptr, RAD_F8E4M3, a_rows, K),
                            make_t2(das.ptr, RAD_F32, a_rows, K / a_grp),
                            make_wtab(dt_wev.ptr, RAD_FP4E2M1, ne_half, N, K),
                            make_wtab(dt_sev.ptr, RAD_E8M0, ne_half, N, K / 32),
                            make_t1(dsrt.ptr, RAD_I32, T),
                            make_t1(doff.ptr, RAD_I32, ne + 1),
                            make_wtab(dt_wod.ptr, RAD_FP4E2M1, ne_half, N, K),
                            make_wtab(dt_sod.ptr, RAD_E8M0, ne_half, N, K / 32),
                            make_t2(dy.ptr, RAD_BF16, T, N),
                        };
                        RadParam ps[] = {
                            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                            RAD_INT("n_expert", ne), RAD_INT("top_k", topk), RAD_INT("group", 128),
                            RAD_STR("a_order", "token"), RAD_STR("dtype", "mxfp4a8"),
                            RAD_INT("parts", parts), RAD_INT("a_group", a_grp),
                            RAD_INT("no_zero_tail", 1), RAD_INT("chain", 1),
                        };
                        RadArgs args{}; args.t = ts; args.n_t = 9; args.p = ps; args.n_p = 12;
                        check(k->launch(&args, stream) == RAD_OK, "moe_mxfp4 no_zero_tail=1 launch ok");
                        HIP_OK(hipStreamSynchronize(stream));
                        auto got = dy.download();
                        bool tail_kept = true;
                        for (int r = h_off[ne]; r < T; ++r)
                            for (int n = 0; n < N; ++n)
                                if (got[(size_t)r * N + n] != 0x3f80u) tail_kept = false;
                        check(tail_kept, "moe_mxfp4 no_zero_tail=1 preserves tail sentinel");
                    }
                }
            }
        }
        for (auto* p : dw_ev) delete p;
        for (auto* p : ds_ev) delete p;
        for (auto* p : dw_od) delete p;
        for (auto* p : ds_od) delete p;
        std::printf("  [PASS] moe_gemm_q mxfp4a8 decode (a_group 128/32, parts 1/2, token/sorted, chain 0/1)\n");
    }
}

/* ============================================================================ 7. Prefill ops */
void test_prefill(const Plugin& pl, hipStream_t stream) {
    /* 7a: rope_rows_roundtrip prefill (M=72, block=32, fp4_e2m1 and fp8_e4m3) */
    {
        const RadKernelInfo* k = pl.find("ds41_rope_rt_prefill");
        const int M = 72, H = 4, D = 128, rot = 64, off = 64, blk = 32;
        uint32_t seed = 7007u;
        std::vector<uint16_t> hx0((size_t)M * H * D);
        std::vector<float> hcs((size_t)M * rot);
        std::vector<int32_t> hpos(M);
        for (uint16_t& v : hx0) v = h_f32_to_bf16(rng_f32(seed, -2.0f, 2.0f));
        for (int m = 0; m < M; ++m) {
            hpos[m] = m;
            for (int p = 0; p < rot / 2; ++p) {
                float a = 0.03f * (float)(m + 1) * (float)(p + 1);
                hcs[(size_t)m * rot + p] = std::cos(a);
                hcs[(size_t)m * rot + rot / 2 + p] = std::sin(a);
            }
        }
        DevBuf<uint16_t> dx(hx0.size());
        DevBuf<float>    dcs(hcs.size());
        DevBuf<int32_t>  dpos(hpos.size());
        dcs.upload(hcs); dpos.upload(hpos);

        for (int is_fp4 = 0; is_fp4 <= 1; ++is_fp4) {
            std::vector<uint16_t> ref = hx0;
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < H; ++h) {
                    float row[D];
                    for (int d = 0; d < D; ++d) row[d] = h_bf16_to_f32(hx0[((size_t)m * H + h) * D + d]);
                    for (int p = 0; p < rot / 2; ++p) {
                        int i0 = off + 2 * p, i1 = i0 + 1;
                        float c = hcs[(size_t)m * rot + p], s = hcs[(size_t)m * rot + rot / 2 + p];
                        float x0 = row[i0], x1 = row[i1];
                        row[i0] = h_bf16_to_f32(h_f32_to_bf16(x0 * c - x1 * s));
                        row[i1] = h_bf16_to_f32(h_f32_to_bf16(x0 * s + x1 * c));
                    }
                    for (int b0 = 0; b0 < D; b0 += blk) {
                        float mx = 0.0f;
                        for (int j = 0; j < blk; ++j) mx = std::max(mx, std::fabs(row[b0 + j]));
                        const float fmax_v = is_fp4 ? 6.0f : 448.0f;
                        const float sc = mx > 0.0f ? h_ue8m0_to_f32(h_ue8m0_from_f32(mx / fmax_v)) : 1.0f;
                        for (int j = 0; j < blk; ++j) {
                            float qv = is_fp4 ? h_fp4_e2m1_to_f32(h_f32_to_fp4_e2m1(row[b0 + j] / sc))
                                              : h_fp8_e4m3_to_f32(h_f32_to_fp8_e4m3(row[b0 + j] / sc));
                            ref[((size_t)m * H + h) * D + b0 + j] = h_f32_to_bf16(qv * sc);
                        }
                    }
                }
            }
            for (int chain = 0; chain <= 1; ++chain) {
                dx.upload(hx0);
                RadTensor ts[3] = {
                    make_t2(dx.ptr, RAD_BF16, M, H * D),
                    make_t2(dcs.ptr, RAD_F32, M, rot),
                    make_t1(dpos.ptr, RAD_I32, M),
                };
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_dim", D),
                    RAD_INT("rot", rot), RAD_INT("off", off), RAD_STR("mode", "gptj"),
                    RAD_INT("inverse", 0), RAD_INT("block", blk),
                    RAD_STR("format", is_fp4 ? "fp4_e2m1" : "fp8_e4m3"),
                    RAD_STR("scale", "ue8m0"), RAD_STR("dtype", "bf16"), RAD_INT("chain", chain),
                };
                RadArgs args{}; args.t = ts; args.n_t = 3; args.p = ps; args.n_p = 12;
                check(k->launch(&args, stream) == RAD_OK, "rope_rt_prefill launch ok");
                HIP_OK(hipStreamSynchronize(stream));
                auto got = dx.download();
                int bad = 0;
                for (size_t i = 0; i < ref.size(); ++i)
                    if (std::fabs(h_bf16_to_f32(got[i]) - h_bf16_to_f32(ref[i])) > 0.05f) ++bad;
                check(bad == 0, "rope_rt_prefill matches CPU");
            }
        }
        std::printf("  [PASS] rope_rows_roundtrip prefill uint4 (fp8/fp4, chain 0/1)\n");
    }

    /* 7b: Full chunked-prefill width stress (M=2048 rope_rt at pos 31219..33266 and
     * M=16384 swiglu_clamped_quant_fp8 with chain=1 requested). */
    {
        const RadKernelInfo* kr = pl.find("ds41_rope_rt_prefill");
        const RadKernelInfo* ks = pl.find("ds41_swiglu_clamped_quant_fp8");

        const int M = 2048, H = 4, D = 128, rot = 64, off = 64, blk = 32, tab_rows = 33267;
        const int pos0 = tab_rows - M; /* 31219..33266 */
        uint32_t seed = 733267u;
        std::vector<uint16_t> hx((size_t)M * H * D);
        std::vector<float> hcs((size_t)tab_rows * rot, 0.0f);
        std::vector<int32_t> hpos(M);
        for (uint16_t& v : hx) v = h_f32_to_bf16(rng_f32(seed, -1.5f, 1.5f));
        for (int m = 0; m < M; ++m) {
            hpos[m] = pos0 + m;
            for (int p = 0; p < rot / 2; ++p) {
                const float a = 0.017f * (float)(m + 1) * (float)(p + 1);
                hcs[(size_t)(pos0 + m) * rot + p] = std::cos(a);
                hcs[(size_t)(pos0 + m) * rot + rot / 2 + p] = std::sin(a);
            }
        }
        DevBuf<uint16_t> dx(hx.size());
        DevBuf<float>    dcs(hcs.size());
        DevBuf<int32_t>  dpos(hpos.size());
        dx.upload(hx); dcs.upload(hcs); dpos.upload(hpos);
        RadTensor ts_r[3] = {
            make_t2(dx.ptr, RAD_BF16, M, H * D),
            make_t2(dcs.ptr, RAD_F32, tab_rows, rot),
            make_t1(dpos.ptr, RAD_I32, M),
        };
        RadParam ps_r[] = {
            RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_dim", D),
            RAD_INT("rot", rot), RAD_INT("off", off), RAD_STR("mode", "gptj"),
            RAD_INT("inverse", 0), RAD_INT("block", blk),
            RAD_STR("format", "fp8_e4m3"), RAD_STR("scale", "ue8m0"),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
        };
        RadArgs args_r{}; args_r.t = ts_r; args_r.n_t = 3; args_r.p = ps_r; args_r.n_p = 12;
        check(kr->launch(&args_r, stream) == RAD_OK, "2048-row rope_rt_prefill launch ok");

        /* M_exp = 16384 (2048 * top_k=8) swiglu_clamped_quant_fp8 with chain=1 */
        const int SM = 16384, SN = 1024, SNKB = SN / 128;
        std::vector<uint16_t> sgu((size_t)SM * 2 * SN, h_f32_to_bf16(0.5f));
        for (int c = 0; c < 2 * SN; ++c) {
            sgu[c] = h_f32_to_bf16(rng_f32(seed, -3.0f, 3.0f));
            sgu[(size_t)(SM - 1) * 2 * SN + c] = h_f32_to_bf16(rng_f32(seed, -3.0f, 3.0f));
        }
        DevBuf<uint16_t> dgu(sgu.size());
        DevBuf<uint8_t>  dq8((size_t)SM * SN);
        DevBuf<float>    dsc((size_t)SM * SNKB);
        dgu.upload(sgu); dq8.zero(); dsc.zero();
        RadTensor ts_s[3] = {
            make_t2(dgu.ptr, RAD_BF16, SM, 2 * SN),
            make_t2(dq8.ptr, RAD_F8E4M3, SM, SN),
            make_t2(dsc.ptr, RAD_F32, SM, SNKB),
        };
        RadParam ps_s[] = {
            RAD_INT("M", SM), RAD_INT("n", SN), RAD_INT("group", 128),
            RAD_F64("limit", 7.0), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
        };
        RadArgs args_s{}; args_s.t = ts_s; args_s.n_t = 3; args_s.p = ps_s; args_s.n_p = 6;
        check(ks->launch(&args_s, stream) == RAD_OK, "16384-row swiglu_clamped_quant launch ok");

        HIP_OK(hipStreamSynchronize(stream));
        auto got_sc = dsc.download();
        check(got_sc[0] > 0.0f && got_sc[(size_t)(SM - 1) * SNKB + (SNKB - 1)] > 0.0f,
              "16384-row swiglu_clamped_quant scales valid");
        std::printf("  [PASS] chunked-prefill width stress (M=2048 rope + M=16384 swiglu, chain=1)\n");
    }
}

/* ============================================================================ 8. 8-rank collectives */
void run_mhc_pcn_cpu(int M, int n, int hc, float eps,
                     const std::vector<uint16_t>& x_sum, const std::vector<uint16_t>& h,
                     const std::vector<float>& post, const std::vector<float>& comb,
                     const std::vector<float>& pre, const std::vector<float>& w,
                     std::vector<uint16_t>& out, std::vector<uint16_t>& xc, std::vector<uint16_t>& y) {
    out.resize((size_t)M * hc * n);
    xc.resize((size_t)M * n);
    y.resize((size_t)M * n);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            float v = 0.0f;
            for (int k = 0; k < hc; ++k) {
                float u = 0.0f;
                for (int j = 0; j < hc; ++j)
                    u += comb[((size_t)m * hc + j) * hc + k] * h_bf16_to_f32(h[((size_t)m * hc + j) * n + i]);
                u += post[(size_t)m * hc + k] * h_bf16_to_f32(x_sum[(size_t)m * n + i]);
                uint16_t ob = h_f32_to_bf16(u);
                out[((size_t)m * hc + k) * n + i] = ob;
                v += pre[(size_t)m * hc + k] * h_bf16_to_f32(ob);
            }
            uint16_t xb = h_f32_to_bf16(v);
            xc[(size_t)m * n + i] = xb;
            float xf = h_bf16_to_f32(xb);
            ss += (double)xf * xf;
        }
        float inv = 1.0f / std::sqrt((float)(ss / n) + eps);
        for (int i = 0; i < n; ++i)
            y[(size_t)m * n + i] = h_f32_to_bf16(h_bf16_to_f32(xc[(size_t)m * n + i]) * inv * w[i]);
    }
}

/* Guard multi-rank spin-wait AR loops against oversubscribing fewer GPUs than ranks (Issue #474). */
bool gpu_test_allow_ranks(int need_ranks, int ngpu, const char* what) {
    if (ngpu >= need_ranks) return true;
    const char* ov = std::getenv("KTQ_GPU_TEST_ALLOW_OVERSUBSCRIBE");
    if (ov && std::strcmp(ov, "1") == 0) return true;
    std::printf("  [SKIP] %s (needs %d GPUs, visible=%d; set KTQ_GPU_TEST_ALLOW_OVERSUBSCRIBE=1 to force)\n",
                what, need_ranks, ngpu);
    return false;
}

void test_8rank_collectives(const Plugin& pl, int ngpu) {
    constexpr int WS = 8;
    if (!gpu_test_allow_ranks(WS, ngpu, "ds41_8rank_collectives")) return;

    const RadKernelInfo* k_ar_b16 = pl.find("ds41_ar8_exact_b16_host");
    const RadKernelInfo* k_ar_f32 = pl.find("ds41_ar8_exact_f32_host");
    const RadKernelInfo* k_ag_b16 = pl.find("ds41_ag8_b16_host");
    const RadKernelInfo* k_ag_b32 = pl.find("ds41_ag8_b32_host");
    const RadKernelInfo* k_pcn    = pl.find("ds41_ar8_mhc_pcn_host");
    const RadKernelInfo* k_gpcn   = pl.find("ds41_ar8_gather_mhc_pcn_host");

    std::atomic<int> err{ 0 };

    /* When simulating 8 ranks on fewer than 8 physical GPUs, cap per-rank collective blocks so
     * total lockstep 1024-thread blocks on any shared 32-WGP gfx1201 card stay <= 16 (50% WGP). */
    const int ranks_per_gpu = (WS + ngpu - 1) / ngpu;
    bool set_blk_cap = false;
    if (!std::getenv("R4D_AR_MAX_BLOCKS") && ranks_per_gpu > 1) {
        const int safe_blk = std::max(1, 16 / ranks_per_gpu);
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%d", safe_blk);
        setenv("R4D_AR_MAX_BLOCKS", buf, 1);
        set_blk_cap = true;
    }

    /* 8a: all_reduce exact BF16 (1-shot 1024 + 2-shot 40960) and F32 (1-shot 1024 + 2-shot 24576) */
    for (int f32_mode = 0; f32_mode <= 1; ++f32_mode) {
        const RadKernelInfo* k = f32_mode ? k_ar_f32 : k_ar_b16;
        const int sizes[2] = { 1024, f32_mode ? 24576 : 40960 };
        for (int si = 0; si < 2; ++si) {
            const int N = sizes[si];
            const long long grp = 8000 + f32_mode * 10 + si;
            std::vector<std::vector<uint16_t>> in_b16(WS);
            std::vector<std::vector<float>>    in_f32(WS);
            uint32_t seed = 8100u + (uint32_t)(f32_mode * 100 + si);
            for (int r = 0; r < WS; ++r) {
                if (f32_mode) {
                    in_f32[r].resize(N);
                    for (float& v : in_f32[r]) v = rng_f32(seed, -1.0f, 1.0f);
                } else {
                    in_b16[r].resize(N);
                    for (uint16_t& v : in_b16[r]) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));
                }
            }
            std::vector<uint16_t> ref_b16(f32_mode ? 0 : N);
            std::vector<float>    ref_f32(f32_mode ? N : 0);
            for (int i = 0; i < N; ++i) {
                float s = 0.0f;
                for (int r = 0; r < WS; ++r)
                    s += f32_mode ? in_f32[r][i] : h_bf16_to_f32(in_b16[r][i]);
                if (f32_mode) ref_f32[i] = s;
                else          ref_b16[i] = h_f32_to_bf16(s);
            }

            HostBarrier bar(WS);
            std::vector<std::thread> ths;
            for (int r = 0; r < WS; ++r) {
                ths.emplace_back([&, r]() {
                    HIP_OK(hipSetDevice(r % ngpu));
                    hipStream_t st = nullptr;
                    HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
                    RadParam init_p[] = {
                        RAD_INT("world_size", WS), RAD_INT("numel", N),
                        RAD_STR("dtype", f32_mode ? "f32" : "bf16"), RAD_INT("exact", 1),
                        RAD_INT("tp_group", grp),
                    };
                    void* inst = nullptr;
                    if (k->init(init_p, 5, r, WS, &inst) != RAD_OK || !inst) { err.fetch_add(1); return; }
                    for (int chain = 0; chain <= 1; ++chain) {
                        if (f32_mode) {
                            DevBuf<float> dx(N), dy(N);
                            dx.upload(in_f32[r]); dy.zero();
                            bar.wait();
                            RadTensor ts[2] = { make_t1(dx.ptr, RAD_F32, N), make_t1(dy.ptr, RAD_F32, N) };
                            RadParam ps[] = {
                                RAD_INT("world_size", WS), RAD_INT("numel", N), RAD_STR("dtype", "f32"),
                                RAD_INT("exact", 1), RAD_INT("chain", chain),
                            };
                            RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                            if (k->launch(&a, st) != RAD_OK) err.fetch_add(1);
                            HIP_OK(hipStreamSynchronize(st));
                            bar.wait();
                            if (dy.download() != ref_f32) err.fetch_add(1);
                        } else {
                            DevBuf<uint16_t> dx(N), dy(N);
                            dx.upload(in_b16[r]); dy.zero();
                            bar.wait();
                            RadTensor ts[2] = { make_t1(dx.ptr, RAD_BF16, N), make_t1(dy.ptr, RAD_BF16, N) };
                            RadParam ps[] = {
                                RAD_INT("world_size", WS), RAD_INT("numel", N), RAD_STR("dtype", "bf16"),
                                RAD_INT("exact", 1), RAD_INT("chain", chain),
                            };
                            RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                            if (k->launch(&a, st) != RAD_OK) err.fetch_add(1);
                            HIP_OK(hipStreamSynchronize(st));
                            bar.wait();
                            if (dy.download() != ref_b16) err.fetch_add(1);
                        }
                    }
                    k->fini(inst);
                    HIP_OK(hipStreamDestroy(st));
                });
            }
            for (auto& t : ths) t.join();
        }
    }
    check(err.load() == 0, "8-rank all_reduce (bf16/f32, 1-shot/2-shot, chain 0/1) bit-exact");

    /* 8b: all_gather contiguous (bf16/u16), row-interleaved (f32, row=4 DSpark keys), and
     * same-width 4-byte integer operands (i32/u32 2D sparse indexer tables under dtype=f32). */
    for (int mode = 0; mode <= 3; ++mode) {
        const bool is32 = (mode == 1 || mode == 2 || mode == 3);
        const bool row_mode = (mode == 1);
        const RadKernelInfo* k = is32 ? k_ag_b32 : k_ag_b16;
        const int rows = 4, cols = row_mode ? 4 : 64, N = rows * cols;
        const uint32_t opd_dt = (mode == 0) ? RAD_BF16
                              : (mode == 1) ? RAD_F32
                              : (mode == 2) ? RAD_I32
                                            : RAD_U32;
        const long long grp = 8200 + mode;
        std::vector<std::vector<uint32_t>> in32(WS);
        std::vector<std::vector<uint16_t>> in16(WS);
        for (int r = 0; r < WS; ++r) {
            if (is32) {
                in32[r].resize(N);
                for (int i = 0; i < N; ++i) in32[r][i] = (uint32_t)((r + 1) * 10000 + i);
            } else {
                in16[r].resize(N);
                for (int i = 0; i < N; ++i) in16[r][i] = (uint16_t)((r + 1) * 1000 + i);
            }
        }
        std::vector<uint32_t> ref32(is32 ? WS * N : 0);
        std::vector<uint16_t> ref16(is32 ? 0 : WS * N);
        if (row_mode) {
            for (int m = 0; m < rows; ++m)
                for (int r = 0; r < WS; ++r)
                    for (int c = 0; c < cols; ++c)
                        ref32[((size_t)m * WS + r) * cols + c] = in32[r][(size_t)m * cols + c];
        } else if (is32) {
            for (int r = 0; r < WS; ++r)
                for (int i = 0; i < N; ++i)
                    ref32[(size_t)r * N + i] = in32[r][i];
        } else {
            for (int r = 0; r < WS; ++r)
                for (int i = 0; i < N; ++i)
                    ref16[(size_t)r * N + i] = in16[r][i];
        }
        HostBarrier bar(WS);
        std::vector<std::thread> ths;
        for (int r = 0; r < WS; ++r) {
            ths.emplace_back([&, r]() {
                HIP_OK(hipSetDevice(r % ngpu));
                hipStream_t st = nullptr;
                HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
                RadParam init_p[] = {
                    RAD_INT("world_size", WS), RAD_INT("numel", N),
                    RAD_STR("dtype", is32 ? "f32" : "bf16"), RAD_INT("row", row_mode ? cols : 0),
                    RAD_INT("tp_group", grp),
                };
                void* inst = nullptr;
                if (k->init(init_p, 5, r, WS, &inst) != RAD_OK || !inst) { err.fetch_add(1); return; }
                for (int chain = 0; chain <= 1; ++chain) {
                    if (is32) {
                        DevBuf<uint32_t> dx(N), dy(WS * N);
                        dx.upload(in32[r]); dy.zero();
                        bar.wait();
                        RadTensor ts[2] = {
                            row_mode ? make_t1(dx.ptr, opd_dt, N) : make_t2(dx.ptr, opd_dt, rows, cols),
                            row_mode ? make_t1(dy.ptr, opd_dt, WS * N) : make_t2(dy.ptr, opd_dt, WS * rows, cols),
                        };
                        RadParam ps[] = {
                            RAD_INT("world_size", WS), RAD_INT("numel", N), RAD_STR("dtype", "f32"),
                            RAD_INT("row", row_mode ? cols : 0), RAD_INT("chain", chain),
                        };
                        RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                        if (k->launch(&a, st) != RAD_OK) err.fetch_add(1);
                        HIP_OK(hipStreamSynchronize(st));
                        bar.wait();
                        if (dy.download() != ref32) err.fetch_add(1);
                        if (mode == 2 && chain == 0 && r == 0) {
                            /* Negative checks (pre-launch validation, no collective barrier). */
                            RadTensor bad_mix[2] = { make_t1(dx.ptr, RAD_I32, N), make_t1(dy.ptr, RAD_F32, WS * N) };
                            RadArgs am{}; am.t = bad_mix; am.n_t = 2; am.p = ps; am.n_p = 5; am.instance = inst;
                            if (k->launch(&am, st) != RAD_E_DTYPE) err.fetch_add(1);
                            RadTensor bad_w[2] = { make_t1(dx.ptr, RAD_BF16, N), make_t1(dy.ptr, RAD_BF16, WS * N) };
                            RadArgs aw{}; aw.t = bad_w; aw.n_t = 2; aw.p = ps; aw.n_p = 5; aw.instance = inst;
                            if (k->launch(&aw, st) != RAD_E_DTYPE) err.fetch_add(1);
                        }
                    } else {
                        DevBuf<uint16_t> dx(N), dy(WS * N);
                        dx.upload(in16[r]); dy.zero();
                        bar.wait();
                        const uint32_t dt16 = chain ? RAD_U16 : RAD_BF16;
                        RadTensor ts[2] = { make_t1(dx.ptr, dt16, N), make_t1(dy.ptr, dt16, WS * N) };
                        RadParam ps[] = {
                            RAD_INT("world_size", WS), RAD_INT("numel", N), RAD_STR("dtype", "bf16"),
                            RAD_INT("row", 0), RAD_INT("chain", chain),
                        };
                        RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                        if (k->launch(&a, st) != RAD_OK) err.fetch_add(1);
                        HIP_OK(hipStreamSynchronize(st));
                        bar.wait();
                        if (dy.download() != ref16) err.fetch_add(1);
                    }
                }
                k->fini(inst);
                HIP_OK(hipStreamDestroy(st));
            });
        }
        for (auto& t : ths) t.join();
    }
    check(err.load() == 0, "8-rank all_gather (bf16/u16 + f32/i32/u32 contiguous & row-interleaved, chain 0/1) bit-exact");

    /* 8c: ar_mhc_post_collapse_rmsnorm (M=1,2 1-shot + M=6,17,32 2-shot tail via RADIANCE_DS41_AR8_TAIL=4) */
    setenv("RADIANCE_DS41_AR8_TAIL", "4", 1);
    for (int M : { 1, 2, 6, 17, 32 }) {
        const int n = 512, hc = 4;
        const float eps = 1e-6f;
        const long long grp = 8300 + M;
        uint32_t seed = 8300u + (uint32_t)M;
        std::vector<std::vector<uint16_t>> x_rank(WS, std::vector<uint16_t>((size_t)M * n));
        for (int r = 0; r < WS; ++r)
            for (uint16_t& v : x_rank[r]) v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));
        std::vector<uint16_t> h((size_t)M * hc * n), ref_x((size_t)M * n);
        std::vector<float> post((size_t)M * hc), comb((size_t)M * hc * hc), pre((size_t)M * hc), w(n);
        for (uint16_t& v : h) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));
        for (float& v : post) v = rng_f32(seed, 0.1f, 0.9f);
        for (float& v : comb) v = rng_f32(seed, 0.0f, 0.5f);
        for (float& v : pre)  v = rng_f32(seed, 0.1f, 0.9f);
        for (float& v : w)    v = rng_f32(seed, 0.5f, 1.5f);
        for (int i = 0; i < M * n; ++i) {
            float s = 0.0f;
            for (int r = 0; r < WS; ++r) s += h_bf16_to_f32(x_rank[r][i]);
            ref_x[i] = h_f32_to_bf16(s);
        }
        std::vector<uint16_t> ref_out, ref_xc, ref_y;
        run_mhc_pcn_cpu(M, n, hc, eps, ref_x, h, post, comb, pre, w, ref_out, ref_xc, ref_y);

        HostBarrier bar(WS);
        std::vector<std::thread> ths;
        for (int r = 0; r < WS; ++r) {
            ths.emplace_back([&, r]() {
                HIP_OK(hipSetDevice(r % ngpu));
                hipStream_t st = nullptr;
                HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
                RadParam init_p[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", eps),
                    RAD_INT("world_size", WS), RAD_STR("dtype", "bf16"), RAD_INT("wire", 0),
                    RAD_INT("tp_group", grp),
                };
                void* inst = nullptr;
                if (k_pcn->init(init_p, 8, r, WS, &inst) != RAD_OK || !inst) { err.fetch_add(1); return; }
                DevBuf<uint16_t> dx((size_t)M * n), dh(h.size()), dout(ref_out.size()), dxc(ref_xc.size()), dy(ref_y.size());
                DevBuf<float>    dpost(post.size()), dcomb(comb.size()), dpre(pre.size()), dw(w.size());
                dh.upload(h); dpost.upload(post); dcomb.upload(comb); dpre.upload(pre); dw.upload(w);
                for (int chain = 0; chain <= 1; ++chain) {
                    dx.upload(x_rank[r]); dout.zero(); dxc.zero(); dy.zero();
                    bar.wait();
                    RadTensor ts[9] = {
                        make_t2(dx.ptr, RAD_BF16, M, n),
                        make_t2(dh.ptr, RAD_BF16, M, hc * n),
                        make_t2(dpost.ptr, RAD_F32, M, hc),
                        make_t2(dcomb.ptr, RAD_F32, M, hc * hc),
                        make_t2(dout.ptr, RAD_BF16, M, hc * n),
                        make_t2(dpre.ptr, RAD_F32, M, hc),
                        make_t2(dxc.ptr, RAD_BF16, M, n),
                        make_t1(dw.ptr, RAD_F32, n),
                        make_t2(dy.ptr, RAD_BF16, M, n),
                    };
                    RadParam ps[] = {
                        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", eps),
                        RAD_INT("world_size", WS), RAD_STR("dtype", "bf16"), RAD_INT("wire", 0),
                        RAD_INT("chain", chain),
                    };
                    RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 8; a.instance = inst;
                    if (k_pcn->launch(&a, st) != RAD_OK) err.fetch_add(1);
                    HIP_OK(hipStreamSynchronize(st));
                    bar.wait();
                    auto gx = dx.download(), go = dout.download(), gxc = dxc.download(), gy = dy.download();
                    if (gx != ref_x || go != ref_out || gxc != ref_xc) err.fetch_add(1);
                    for (size_t i = 0; i < ref_y.size(); ++i)
                        if (std::fabs(h_bf16_to_f32(gy[i]) - h_bf16_to_f32(ref_y[i])) > 0.02f) err.fetch_add(1);
                }
                k_pcn->fini(inst);
                HIP_OK(hipStreamDestroy(st));
            });
        }
        for (auto& t : ths) t.join();
    }
    check(err.load() == 0, "8-rank ar_mhc_post_collapse_rmsnorm (1-shot + 2-shot tail, chain 0/1) exact");

    /* 8d: ar_gather_mhc_post_collapse_rmsnorm (M=1,2 1-shot + M=10,17,32 2-shot tail, with shared+sigmoid fold) */
    for (int M : { 1, 2, 10, 17, 32 }) {
        const int n = 512, hc = 4, topk = 4, T = M * topk;
        const float eps = 1e-6f;
        const long long grp = 8400 + M;
        uint32_t seed = 8400u + (uint32_t)M;
        std::vector<std::vector<uint16_t>> xexp_r(WS, std::vector<uint16_t>((size_t)T * n));
        std::vector<std::vector<uint16_t>> sh_r(WS, std::vector<uint16_t>((size_t)M * n));
        std::vector<float>    ew((size_t)M * topk);
        std::vector<int32_t>  srt(T);
        std::vector<uint16_t> sg((size_t)M), h((size_t)M * hc * n);
        std::vector<float>    post((size_t)M * hc), comb((size_t)M * hc * hc), pre((size_t)M * hc), w(n);
        for (int i = 0; i < T; ++i) srt[i] = (i * 7 + 3) % T; /* permutation of 0..T-1 */
        /* ensure permutation is exact bijection */
        std::iota(srt.begin(), srt.end(), 0);
        std::reverse(srt.begin(), srt.end());
        for (float& v : ew) v = rng_f32(seed, 0.05f, 0.4f);
        for (uint16_t& v : sg) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));
        for (uint16_t& v : h) v = h_f32_to_bf16(rng_f32(seed, -1.0f, 1.0f));
        for (float& v : post) v = rng_f32(seed, 0.1f, 0.9f);
        for (float& v : comb) v = rng_f32(seed, 0.0f, 0.5f);
        for (float& v : pre)  v = rng_f32(seed, 0.1f, 0.9f);
        for (float& v : w)    v = rng_f32(seed, 0.5f, 1.5f);
        for (int r = 0; r < WS; ++r) {
            for (uint16_t& v : xexp_r[r]) v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));
            for (uint16_t& v : sh_r[r])   v = h_f32_to_bf16(rng_f32(seed, -0.5f, 0.5f));
        }

        /* CPU reference: per-rank gather + shared fold -> bf16 -> ascending-rank exact sum -> mHC PCN */
        std::vector<std::vector<uint16_t>> partial(WS, std::vector<uint16_t>((size_t)M * n));
        for (int r = 0; r < WS; ++r) {
            for (int m = 0; m < M; ++m) {
                const float gval = 1.0f / (1.0f + std::exp(-h_bf16_to_f32(sg[m])));
                for (int i = 0; i < n; ++i) {
                    float acc = 0.0f;
                    for (int j = 0; j < topk; ++j) {
                        const int slot = m * topk + j;
                        int s_idx = -1;
                        for (int s = 0; s < T; ++s)
                            if (srt[s] == slot) { s_idx = s; break; }
                        if (s_idx >= 0)
                            acc += ew[slot] * h_bf16_to_f32(xexp_r[r][(size_t)s_idx * n + i]);
                    }
                    const uint16_t g  = h_f32_to_bf16(acc);
                    const uint16_t pr = h_f32_to_bf16(h_bf16_to_f32(sh_r[r][(size_t)m * n + i]) * gval);
                    partial[r][(size_t)m * n + i] = h_f32_to_bf16(h_bf16_to_f32(pr) + h_bf16_to_f32(g));
                }
            }
        }
        std::vector<uint16_t> ref_x((size_t)M * n);
        for (int i = 0; i < M * n; ++i) {
            float s = 0.0f;
            for (int r = 0; r < WS; ++r) s += h_bf16_to_f32(partial[r][i]);
            ref_x[i] = h_f32_to_bf16(s);
        }
        std::vector<uint16_t> ref_out, ref_xc, ref_y;
        run_mhc_pcn_cpu(M, n, hc, eps, ref_x, h, post, comb, pre, w, ref_out, ref_xc, ref_y);

        HostBarrier bar(WS);
        std::vector<std::thread> ths;
        for (int r = 0; r < WS; ++r) {
            ths.emplace_back([&, r]() {
                HIP_OK(hipSetDevice(r % ngpu));
                hipStream_t st = nullptr;
                HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
                RadParam init_p[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", eps),
                    RAD_INT("top_k", topk), RAD_INT("world_size", WS), RAD_STR("dtype", "bf16"),
                    RAD_STR("act", "sigmoid"), RAD_INT("wire", 0), RAD_INT("tail_min", 4),
                    RAD_INT("tp_group", grp),
                };
                void* inst = nullptr;
                if (k_gpcn->init(init_p, 11, r, WS, &inst) != RAD_OK || !inst) { err.fetch_add(1); return; }
                DevBuf<uint16_t> dxe(xexp_r[r].size()), dsh(sh_r[r].size()), dsg(sg.size()),
                                 dx((size_t)M * n), dh(h.size()), dout(ref_out.size()),
                                 dxc(ref_xc.size()), dy(ref_y.size());
                DevBuf<float>    dew(ew.size()), dpost(post.size()), dcomb(comb.size()),
                                 dpre(pre.size()), dw(w.size());
                DevBuf<int32_t>  dsrt(srt.size());
                dxe.upload(xexp_r[r]); dsh.upload(sh_r[r]); dsg.upload(sg); dew.upload(ew);
                dsrt.upload(srt); dh.upload(h); dpost.upload(post); dcomb.upload(comb);
                dpre.upload(pre); dw.upload(w);
                for (int chain = 0; chain <= 1; ++chain) {
                    dx.zero(); dout.zero(); dxc.zero(); dy.zero();
                    bar.wait();
                    RadTensor ts[14] = {
                        make_t2(dxe.ptr, RAD_BF16, T, n),
                        make_t2(dew.ptr, RAD_F32, M, topk),
                        make_t1(dsrt.ptr, RAD_I32, T),
                        make_t2(dsh.ptr, RAD_BF16, M, n),
                        make_t2(dsg.ptr, RAD_BF16, M, 1),
                        make_t2(dx.ptr, RAD_BF16, M, n),
                        make_t2(dh.ptr, RAD_BF16, M, hc * n),
                        make_t2(dpost.ptr, RAD_F32, M, hc),
                        make_t2(dcomb.ptr, RAD_F32, M, hc * hc),
                        make_t2(dout.ptr, RAD_BF16, M, hc * n),
                        make_t2(dpre.ptr, RAD_F32, M, hc),
                        make_t2(dxc.ptr, RAD_BF16, M, n),
                        make_t1(dw.ptr, RAD_F32, n),
                        make_t2(dy.ptr, RAD_BF16, M, n),
                    };
                    RadParam ps[] = {
                        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", eps),
                        RAD_INT("top_k", topk), RAD_INT("world_size", WS), RAD_STR("dtype", "bf16"),
                        RAD_STR("act", "sigmoid"), RAD_INT("wire", 0), RAD_INT("tail_min", 4),
                        RAD_INT("chain", chain),
                    };
                    RadArgs a{}; a.t = ts; a.n_t = 14; a.p = ps; a.n_p = 11; a.instance = inst;
                    const int lrc = k_gpcn->launch(&a, st);
                    if (lrc != RAD_OK) {
                        if (r == 0) std::fprintf(stderr, "  8d M=%d chain=%d launch rc=%d\n", M, chain, lrc);
                        err.fetch_add(1);
                    }
                    HIP_OK(hipStreamSynchronize(st));
                    bar.wait();
                    auto gx = dx.download(), go = dout.download(), gxc = dxc.download(), gy = dy.download();
                    float mdx = 0.0f, mdo = 0.0f, mdxc = 0.0f, mdy = 0.0f;
                    for (size_t i = 0; i < ref_x.size(); ++i) {
                        mdx  = std::max(mdx,  std::fabs(h_bf16_to_f32(gx[i])  - h_bf16_to_f32(ref_x[i])));
                        mdxc = std::max(mdxc, std::fabs(h_bf16_to_f32(gxc[i]) - h_bf16_to_f32(ref_xc[i])));
                        mdy  = std::max(mdy,  std::fabs(h_bf16_to_f32(gy[i])  - h_bf16_to_f32(ref_y[i])));
                    }
                    for (size_t i = 0; i < ref_out.size(); ++i)
                        mdo = std::max(mdo, std::fabs(h_bf16_to_f32(go[i]) - h_bf16_to_f32(ref_out[i])));
                    if (mdx > 0.02f || mdxc > 0.02f || mdy > 0.03f || mdo > 0.02f) {
                        if (r == 0)
                            std::fprintf(stderr, "  8d M=%d chain=%d err: mdx=%.4f mdo=%.4f mdxc=%.4f mdy=%.4f\n",
                                         M, chain, mdx, mdo, mdxc, mdy);
                        err.fetch_add(1);
                    }
                }
                k_gpcn->fini(inst);
                HIP_OK(hipStreamDestroy(st));
            });
        }
        for (auto& t : ths) t.join();
    }
    unsetenv("RADIANCE_DS41_AR8_TAIL");
    check(err.load() == 0, "8-rank ar_gather_mhc_post_collapse_rmsnorm (1-shot + 2-shot tail, chain 0/1) exact");
    std::printf("  [PASS] 8-rank collectives on %d GPU(s) (AR8, AG8, AR8+mHC-PCN, AR8+gather+mHC-PCN, M=1..32, chain 0/1)\n", ngpu);

    /* 8e: Odd / non-16-byte-multiple numel (1, 3, 5, 7, 3409) on a 4096-bound instance,
     * covering all_gather (f32, bf16, i8, plus odd row-interleaved) and all_reduce (f32, bf16, fp16)
     * across both host-mailbox and P2P (when peer access is supported between visible GPUs). */
    bool p2p_ok = true;
    for (int d0 = 0; d0 < ngpu && p2p_ok; ++d0) {
        for (int d1 = 0; d1 < ngpu && p2p_ok; ++d1) {
            if (d0 == d1) continue;
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, d0, d1) != hipSuccess || !can) p2p_ok = false;
        }
    }
    const int n_modes = p2p_ok ? 2 : 1; /* 0 = host mailbox, 1 = P2P */
    const int odd_ns[5] = { 1, 3, 5, 7, 3409 };

    /* 8e-1: all_gather odd numel (f32, bf16, i8) + odd row-interleaved (rows=5, row=3, f32) */
    for (int p2p = 0; p2p < n_modes; ++p2p) {
        const RadKernelInfo* ks[3] = {
            pl.find(p2p ? "ds41_ag8_b32" : "ds41_ag8_b32_host"),
            pl.find(p2p ? "ds41_ag8_b16" : "ds41_ag8_b16_host"),
            pl.find(p2p ? "ds41_ag8_b8"  : "ds41_ag8_b8_host"),
        };
        const char* dts[3] = { "f32", "bf16", "i8" };
        const uint32_t dt_ids[3] = { RAD_F32, RAD_BF16, RAD_I8 };
        const int esz[3] = { 4, 2, 1 };
        for (int di = 0; di < 3; ++di) {
            const long long grp = 8500 + p2p * 10 + di;
            HostBarrier bar(WS);
            std::vector<std::thread> ths;
            for (int r = 0; r < WS; ++r) {
                ths.emplace_back([&, r, di, p2p]() {
                    HIP_OK(hipSetDevice(r % ngpu));
                    hipStream_t st = nullptr;
                    HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
                    /* Initialize at band upper bound 4096, dispatch odd numels inside the band. */
                    RadParam init_p[] = {
                        RAD_INT("world_size", WS), RAD_INT("numel", 4096),
                        RAD_STR("dtype", dts[di]), RAD_INT("tp_group", grp),
                    };
                    void* inst = nullptr;
                    if (ks[di]->init(init_p, 4, r, WS, &inst) != RAD_OK || !inst) {
                        err.fetch_add(1); return;
                    }
                    for (int ni = 0; ni < 5; ++ni) {
                        const int N = odd_ns[ni];
                        const size_t nbytes = (size_t)N * (size_t)esz[di];
                        std::vector<uint8_t> hx(nbytes), ref((size_t)WS * nbytes);
                        for (size_t i = 0; i < nbytes; ++i)
                            hx[i] = (uint8_t)(((r + 1) * 37u + i * 13u + (size_t)ni) & 0xffu);
                        for (int rr = 0; rr < WS; ++rr)
                            for (size_t i = 0; i < nbytes; ++i)
                                ref[(size_t)rr * nbytes + i] =
                                    (uint8_t)(((rr + 1) * 37u + i * 13u + (size_t)ni) & 0xffu);
                        DevBuf<uint8_t> dx(nbytes), dy((size_t)WS * nbytes);
                        dx.upload(hx);
                        for (int chain = 0; chain <= 1; ++chain) {
                            dy.zero();
                            bar.wait();
                            RadTensor ts[2] = {
                                make_t1(dx.ptr, dt_ids[di], N),
                                make_t1(dy.ptr, dt_ids[di], WS * N),
                            };
                            RadParam ps[] = {
                                RAD_INT("world_size", WS), RAD_INT("numel", N),
                                RAD_STR("dtype", dts[di]), RAD_INT("row", 0), RAD_INT("chain", chain),
                            };
                            RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                            if (ks[di]->launch(&a, st) != RAD_OK) err.fetch_add(1);
                            HIP_OK(hipStreamSynchronize(st));
                            bar.wait();
                            if (dy.download() != ref) err.fetch_add(1);
                        }
                    }
                    /* Odd row-interleaved gather for f32 (rows=5, row=3 -> numel=15, not /4). */
                    if (di == 0) {
                        const int rows = 5, cols = 3, N = rows * cols;
                        std::vector<uint32_t> hx(N), ref((size_t)WS * N);
                        for (int i = 0; i < N; ++i) hx[i] = (uint32_t)((r + 1) * 1000 + i);
                        for (int m = 0; m < rows; ++m)
                            for (int rr = 0; rr < WS; ++rr)
                                for (int c = 0; c < cols; ++c)
                                    ref[((size_t)m * WS + rr) * cols + c] =
                                        (uint32_t)((rr + 1) * 1000 + m * cols + c);
                        DevBuf<uint32_t> dx(N), dy((size_t)WS * N);
                        dx.upload(hx);
                        for (int chain = 0; chain <= 1; ++chain) {
                            dy.zero();
                            bar.wait();
                            RadTensor ts[2] = {
                                make_t2(dx.ptr, RAD_F32, rows, cols),
                                make_t2(dy.ptr, RAD_F32, rows, WS * cols),
                            };
                            RadParam ps[] = {
                                RAD_INT("world_size", WS), RAD_INT("numel", N),
                                RAD_STR("dtype", "f32"), RAD_INT("row", cols), RAD_INT("chain", chain),
                            };
                            RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                            if (ks[di]->launch(&a, st) != RAD_OK) err.fetch_add(1);
                            HIP_OK(hipStreamSynchronize(st));
                            bar.wait();
                            if (dy.download() != ref) err.fetch_add(1);
                        }
                    }
                    ks[di]->fini(inst);
                    HIP_OK(hipStreamDestroy(st));
                });
            }
            for (auto& t : ths) t.join();
        }
    }
    check(err.load() == 0, "8-rank odd-numel all_gather (1,3,5,7,3409 + row=3, f32/bf16/i8, host+p2p, chain 0/1) bit-exact");

    /* 8e-2: all_reduce odd numel (1, 3, 5, 7, 3409) across f32, bf16, fp16 (host + P2P) */
    for (int p2p = 0; p2p < n_modes; ++p2p) {
        const RadKernelInfo* ks[3] = {
            pl.find(p2p ? "ds41_ar8_exact_f32" : "ds41_ar8_exact_f32_host"),
            pl.find(p2p ? "ds41_ar8_exact_b16" : "ds41_ar8_exact_b16_host"),
            pl.find(p2p ? "ds41_ar8_exact_b16" : "ds41_ar8_exact_b16_host"),
        };
        const char* dts[3] = { "f32", "bf16", "fp16" };
        for (int di = 0; di < 3; ++di) {
            const long long grp = 8600 + p2p * 10 + di;
            HostBarrier bar(WS);
            std::vector<std::thread> ths;
            for (int r = 0; r < WS; ++r) {
                ths.emplace_back([&, r, di, p2p]() {
                    HIP_OK(hipSetDevice(r % ngpu));
                    hipStream_t st = nullptr;
                    HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
                    RadParam init_p[] = {
                        RAD_INT("world_size", WS), RAD_INT("numel", 4096),
                        RAD_STR("dtype", dts[di]), RAD_INT("exact", 1), RAD_INT("tp_group", grp),
                    };
                    void* inst = nullptr;
                    if (ks[di]->init(init_p, 5, r, WS, &inst) != RAD_OK || !inst) {
                        err.fetch_add(1); return;
                    }
                    for (int ni = 0; ni < 5; ++ni) {
                        const int N = odd_ns[ni];
                        if (di == 0) {
                            std::vector<float> hx(N), ref(N, 0.0f);
                            for (int i = 0; i < N; ++i) {
                                hx[i] = 0.0625f * (float)(((r * 17 + i * 5) % 31) - 15);
                                float s = 0.0f;
                                for (int rr = 0; rr < WS; ++rr)
                                    s += 0.0625f * (float)(((rr * 17 + i * 5) % 31) - 15);
                                ref[i] = s;
                            }
                            DevBuf<float> dx(N), dy(N);
                            dx.upload(hx);
                            for (int chain = 0; chain <= 1; ++chain) {
                                dy.zero();
                                bar.wait();
                                RadTensor ts[2] = { make_t1(dx.ptr, RAD_F32, N), make_t1(dy.ptr, RAD_F32, N) };
                                RadParam ps[] = {
                                    RAD_INT("world_size", WS), RAD_INT("numel", N), RAD_STR("dtype", "f32"),
                                    RAD_INT("exact", 1), RAD_INT("chain", chain),
                                };
                                RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                                if (ks[di]->launch(&a, st) != RAD_OK) err.fetch_add(1);
                                HIP_OK(hipStreamSynchronize(st));
                                bar.wait();
                                if (dy.download() != ref) err.fetch_add(1);
                            }
                        } else {
                            const bool is_f16 = (di == 2);
                            const uint32_t dt_id = is_f16 ? RAD_F16 : RAD_BF16;
                            std::vector<uint16_t> hx(N), ref(N);
                            for (int i = 0; i < N; ++i) {
                                auto val = [&](int rr) {
                                    const float f = 0.0625f * (float)(((rr * 17 + i * 5) % 31) - 15);
                                    return is_f16 ? h_f32_to_fp16(f) : h_f32_to_bf16(f);
                                };
                                hx[i] = val(r);
                                float s = 0.0f;
                                for (int rr = 0; rr < WS; ++rr)
                                    s += is_f16 ? h_fp16_to_f32(val(rr)) : h_bf16_to_f32(val(rr));
                                ref[i] = is_f16 ? h_f32_to_fp16(s) : h_f32_to_bf16(s);
                            }
                            DevBuf<uint16_t> dx(N), dy(N);
                            dx.upload(hx);
                            for (int chain = 0; chain <= 1; ++chain) {
                                dy.zero();
                                bar.wait();
                                RadTensor ts[2] = { make_t1(dx.ptr, dt_id, N), make_t1(dy.ptr, dt_id, N) };
                                RadParam ps[] = {
                                    RAD_INT("world_size", WS), RAD_INT("numel", N), RAD_STR("dtype", dts[di]),
                                    RAD_INT("exact", 1), RAD_INT("chain", chain),
                                };
                                RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst;
                                if (ks[di]->launch(&a, st) != RAD_OK) err.fetch_add(1);
                                HIP_OK(hipStreamSynchronize(st));
                                bar.wait();
                                if (dy.download() != ref) err.fetch_add(1);
                            }
                        }
                    }
                    ks[di]->fini(inst);
                    HIP_OK(hipStreamDestroy(st));
                });
            }
            for (auto& t : ths) t.join();
        }
    }
    check(err.load() == 0, "8-rank odd-numel all_reduce (1,3,5,7,3409, f32/bf16/fp16, host+p2p, chain 0/1) bit-exact");
    std::printf("  [PASS] 8-rank odd-numel collectives (1,3,5,7,3409 + odd row, host%s, chain 0/1)\n",
                p2p_ok ? "+P2P" : "");

    /* 8f: 20 MiB multi-window prefill all_reduce (T=2048, D=5120 -> 10,485,760 bf16 = 5x 4 MiB
     * two-shot windows, repeated 4x back-to-back with chain=1 across both host-mailbox and P2P) +
     * 8 MiB multi-window all_gather (2048 * 1024 f32, chain=1). Regression test for the nb=64
     * co-residency deadlock and multi-window chaining hazard on 33K chunked prefill. */
    {
        const int N_AR = 2048 * 5120; /* 10,485,760 bf16 = 20 MiB -> 5 windows of 4 MiB */
        const int N_AG = 2048 * 1024; /* 2,097,152 f32 = 8 MiB -> 2 windows of 4 MiB */
        for (int p2p = 0; p2p < n_modes; ++p2p) {
            const RadKernelInfo* kar = pl.find(p2p ? "ds41_ar8_exact_b16" : "ds41_ar8_exact_b16_host");
            const RadKernelInfo* kag = pl.find(p2p ? "ds41_ag8_b32" : "ds41_ag8_b32_host");
            const long long grp_ar = 8700 + p2p;
            const long long grp_ag = 8750 + p2p;
            HostBarrier bar(WS);
            std::vector<std::thread> ths;
            for (int r = 0; r < WS; ++r) {
                ths.emplace_back([&, r, p2p]() {
                    HIP_OK(hipSetDevice(r % ngpu));
                    hipStream_t st = nullptr;
                    HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

                    /* Multi-window 20 MiB BF16 all_reduce (4 consecutive iterations = 20 two-shot windows). */
                    RadParam ip_ar[] = {
                        RAD_INT("world_size", WS), RAD_INT("numel", N_AR),
                        RAD_STR("dtype", "bf16"), RAD_INT("exact", 1), RAD_INT("tp_group", grp_ar),
                    };
                    void* inst_ar = nullptr;
                    if (kar->init(ip_ar, 5, r, WS, &inst_ar) != RAD_OK || !inst_ar) {
                        err.fetch_add(1); return;
                    }
                    std::vector<uint16_t> hx_ar(N_AR);
                    for (int i = 0; i < N_AR; ++i) {
                        const float f = 0.0625f * (float)(((r * 13 + (i & 31) * 3 + (i >> 18)) % 17) - 8);
                        hx_ar[i] = h_f32_to_bf16(f);
                    }
                    DevBuf<uint16_t> dx_ar(N_AR), dy_ar(N_AR);
                    dx_ar.upload(hx_ar);
                    for (int iter = 0; iter < 4; ++iter) {
                        if (iter == 3) dy_ar.zero();
                        bar.wait();
                        RadTensor ts[2] = { make_t1(dx_ar.ptr, RAD_BF16, N_AR),
                                            make_t1(dy_ar.ptr, RAD_BF16, N_AR) };
                        RadParam ps[] = {
                            RAD_INT("world_size", WS), RAD_INT("numel", N_AR),
                            RAD_STR("dtype", "bf16"), RAD_INT("exact", 1), RAD_INT("chain", 1),
                        };
                        RadArgs a{}; a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 5; a.instance = inst_ar;
                        if (kar->launch(&a, st) != RAD_OK) err.fetch_add(1);
                        HIP_OK(hipStreamSynchronize(st));
                        bar.wait();
                    }
                    auto gy_ar = dy_ar.download();
                    /* Verify across all 5 window boundaries (every 2,097,152 elements) and interior samples. */
                    for (int w = 0; w < 5; ++w) {
                        const int base = w * 2097152;
                        for (int off : { 0, 1, 7, 1024, 1048576, 2097150, 2097151 }) {
                            const int idx = base + off;
                            if (idx >= N_AR) continue;
                            float s = 0.0f;
                            for (int rr = 0; rr < WS; ++rr)
                                s += 0.0625f * (float)(((rr * 13 + (idx & 31) * 3 + (idx >> 18)) % 17) - 8);
                            if (gy_ar[idx] != h_f32_to_bf16(s)) { err.fetch_add(1); break; }
                        }
                    }
                    kar->fini(inst_ar);

                    /* Multi-window 8 MiB F32 all_gather (2 windows of 4 MiB, chain=1). */
                    RadParam ip_ag[] = {
                        RAD_INT("world_size", WS), RAD_INT("numel", N_AG),
                        RAD_STR("dtype", "f32"), RAD_INT("tp_group", grp_ag),
                    };
                    void* inst_ag = nullptr;
                    if (kag->init(ip_ag, 4, r, WS, &inst_ag) != RAD_OK || !inst_ag) {
                        err.fetch_add(1); HIP_OK(hipStreamDestroy(st)); return;
                    }
                    std::vector<uint32_t> hx_ag(N_AG);
                    for (int i = 0; i < N_AG; ++i)
                        hx_ag[i] = (uint32_t)((r + 1) * 10000000u + (uint32_t)i);
                    DevBuf<uint32_t> dx_ag(N_AG), dy_ag((size_t)WS * N_AG);
                    dx_ag.upload(hx_ag);
                    dy_ag.zero();
                    bar.wait();
                    RadTensor ts_ag[2] = { make_t1(dx_ag.ptr, RAD_F32, N_AG),
                                           make_t1(dy_ag.ptr, RAD_F32, (int64_t)WS * N_AG) };
                    RadParam ps_ag[] = {
                        RAD_INT("world_size", WS), RAD_INT("numel", N_AG),
                        RAD_STR("dtype", "f32"), RAD_INT("row", 0), RAD_INT("chain", 1),
                    };
                    RadArgs a_ag{}; a_ag.t = ts_ag; a_ag.n_t = 2; a_ag.p = ps_ag; a_ag.n_p = 5;
                    a_ag.instance = inst_ag;
                    if (kag->launch(&a_ag, st) != RAD_OK) err.fetch_add(1);
                    HIP_OK(hipStreamSynchronize(st));
                    bar.wait();
                    auto gy_ag = dy_ag.download();
                    for (int rr = 0; rr < WS; ++rr) {
                        for (int idx : { 0, 1, 1048575, 1048576, N_AG - 2, N_AG - 1 }) {
                            const uint32_t expect = (uint32_t)((rr + 1) * 10000000u + (uint32_t)idx);
                            if (gy_ag[(size_t)rr * N_AG + idx] != expect) { err.fetch_add(1); break; }
                        }
                    }
                    kag->fini(inst_ag);
                    HIP_OK(hipStreamDestroy(st));
                });
            }
            for (auto& t : ths) t.join();
        }
        check(err.load() == 0,
              "8-rank 20 MiB multi-window prefill all_reduce (4x5 windows) + 8 MiB all_gather bit-exact");
        std::printf("  [PASS] 8-rank 20 MiB multi-window prefill AR8 (nb<=8) + 8 MiB AG8 (host%s, chain=1)\n",
                    p2p_ok ? "+P2P" : "");
    }
    if (set_blk_cap) unsetenv("R4D_AR_MAX_BLOCKS");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_deepseek41.so\n", argv[0]);
        return 2;
    }
    int ngpu = 0;
    HIP_OK(hipGetDeviceCount(&ngpu));
    if (ngpu < 1) {
        std::fprintf(stderr, "no ROCm GPU visible\n");
        return 2;
    }
    HIP_OK(hipSetDevice(0));

    Plugin pl;
    pl.h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!pl.h) {
        std::fprintf(stderr, "dlopen(%s): %s\n", argv[1], dlerror());
        return 2;
    }
    pl.kc = reinterpret_cast<int (*)()>(dlsym(pl.h, "rad_kernel_count"));
    pl.ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(pl.h, "rad_kernel_at"));
    if (!pl.kc || !pl.ka) {
        std::fprintf(stderr, "missing rad_kernel_count/at\n");
        return 2;
    }

    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreate(&stream));

    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("libr4d_deepseek41_gpu_test: running on %d visible GPU(s)...\n", ngpu);
    test_router(pl, stream);
    test_ggml_pair(pl, stream);
    test_kv_fused(pl, stream);
    test_sparse(pl, stream);
    test_walk(pl, stream);
    test_mxfp4_and_swiglu(pl, stream);
    test_prefill(pl, stream);
    test_8rank_collectives(pl, ngpu);

    HIP_OK(hipStreamDestroy(stream));
    dlclose(pl.h);

    if (g_fails) {
        std::fprintf(stderr, "libr4d_deepseek41_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_deepseek41_gpu_test: ALL PASS\n");
    return 0;
}
