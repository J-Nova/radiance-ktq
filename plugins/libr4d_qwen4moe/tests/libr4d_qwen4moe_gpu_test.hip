// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_qwen4moe_gpu_test.hip -- RDNA 4 device tests for libr4d_qwen4moe.so.
 *
 * Usage: libr4d_qwen4moe_gpu_test /path/to/libr4d_qwen4moe.so
 *
 * Covers:
 *   1. Plugin ABI open and rad_kernel_chain == 2 contract across all 4 exported kernels.
 *   2. qsa_score_bf16_h16 parity, chain=0/1 bit-exactness, and refusals.
 *   3. dflash_conv_had_quant_i8g_bf16 parity (taps 2 & 4, group 128 & 256, block 4/8/16,
 *      zero-row scale=1), chain=0/1 bit-exactness, and refusals.
 *   4. dflash_conv_add_rmsnorm_bf16 parity (THR 256/512/1024, taps 2 & 4, f32/bf16 gain,
 *      wadd & mult, block 4/8), chain=0/1 bit-exactness, and aliasing/shape refusals.
 *   5. qsa_work_bkey_tail_bf16 parity (n 128 & 256, GPW 1 & 4, rank-5 RAD_KV_FULL cache,
 *      neox/mrope/imrope, YaRN, prefill alias guard), chain=0/1 bit-exactness, and refusals.
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>
#include <rad_yarn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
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

RadTensor mk_t_pitch2(void* data, uint32_t dt, int64_t d0, int64_t d1, int64_t s0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[0] = s0;
    t.stride[1] = 1;
    return t;
}

/* ============================================================ 1. qsa_score_bf16_h16 */

void ref_qsa_score(
    const uint16_t* q, int q_ld,
    const uint16_t* bk, int bk_ld,
    const int32_t* bt, int bt_ld,
    const int32_t* cu, const int32_t* nc,
    float* out, int out_ld,
    int nseq, int heads, int n, int nb)
{
    const float inv = 1.0f / std::sqrt((float)n);
    for (int s = 0; s < nseq; ++s) {
        const int nbs = std::min(nc[s], nb);
        for (int m = cu[s]; m < cu[s + 1]; ++m) {
            for (int b = 0; b < nbs; ++b) {
                const int pg = bt[(size_t)s * bt_ld + b];
                if (pg < 0) {
                    out[(size_t)m * out_ld + b] = -INFINITY;
                    continue;
                }
                const uint16_t* kp = bk + (size_t)pg * bk_ld;
                float sum = 0.0f;
                for (int h = 0; h < heads; ++h) {
                    const uint16_t* qp = q + (size_t)m * q_ld + (size_t)h * n;
                    double dot = 0.0;
                    for (int d = 0; d < n; ++d) dot += (double)bf2f(qp[d]) * (double)bf2f(kp[d]);
                    if (dot > 0.0) sum += (float)dot;
                }
                out[(size_t)m * out_ld + b] = sum * inv;
            }
        }
    }
}

void run_qsa_case(const RadKernelInfo* ki, const char* tag,
                  int heads, int n, int nb, int pages,
                  const std::vector<int>& q_lens, const std::vector<int>& nc_vals,
                  int q_pad, int bk_pad, int bt_pad, int out_pad)
{
    const int nseq = (int)q_lens.size();
    std::vector<int32_t> cu(nseq + 1, 0);
    int M = 0;
    for (int s = 0; s < nseq; ++s) {
        M += q_lens[s];
        cu[s + 1] = M;
    }
    const int q_ld = heads * n + q_pad;
    const int bk_ld = n + bk_pad;
    const int bt_ld = nb + bt_pad;
    const int out_ld = nb + out_pad;

    std::vector<uint16_t> h_q((size_t)M * q_ld, 0);
    for (int m = 0; m < M; ++m)
        for (int i = 0; i < heads * n; ++i)
            h_q[(size_t)m * q_ld + i] = f2bf(rndf(-0.75f, 0.75f));

    std::vector<uint16_t> h_bk((size_t)pages * bk_ld, 0);
    for (int p = 0; p < pages; ++p)
        for (int i = 0; i < n; ++i)
            h_bk[(size_t)p * bk_ld + i] = f2bf(rndf(-0.75f, 0.75f));

    std::vector<int32_t> h_bt((size_t)nseq * bt_ld, -1);
    for (int s = 0; s < nseq; ++s) {
        for (int b = 0; b < nb; ++b) {
            if ((b + s) % 9 == 4) h_bt[(size_t)s * bt_ld + b] = -1;
            else h_bt[(size_t)s * bt_ld + b] = (int32_t)((s * 17 + b * 5 + 3) % pages);
        }
    }
    std::vector<int32_t> h_nc(nc_vals.begin(), nc_vals.end());

    const float sentinel = 12345.0f;
    std::vector<float> ref((size_t)M * out_ld, sentinel);
    ref_qsa_score(h_q.data(), q_ld, h_bk.data(), bk_ld, h_bt.data(), bt_ld,
                  cu.data(), h_nc.data(), ref.data(), out_ld, nseq, heads, n, nb);

    DevBuf<uint16_t> d_q(h_q), d_bk(h_bk);
    DevBuf<int32_t> d_bt(h_bt), d_cu(cu), d_nc(h_nc);
    std::vector<float> init_out((size_t)M * out_ld, sentinel);
    DevBuf<float> d_o0(init_out), d_o1(init_out);

    for (int ch : { 0, 1 }) {
        RadTensor ts[6] = {
            mk_t_pitch2(d_q.ptr, RAD_BF16, M, heads * n, q_ld),
            mk_t_pitch2(d_bk.ptr, RAD_BF16, pages, n, bk_ld),
            mk_t_pitch2(d_bt.ptr, RAD_I32, nseq, nb, bt_ld),
            mk_t(d_cu.ptr, RAD_I32, { nseq + 1 }),
            mk_t(d_nc.ptr, RAD_I32, { nseq }),
            mk_t_pitch2(ch ? d_o1.ptr : d_o0.ptr, RAD_F32, M, nb, out_ld),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("heads", heads),
            RAD_INT("blocks", nb), RAD_INT("seqs", nseq),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs args{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        const int rc = ki->launch(&args, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto got0 = d_o0.to_host();
    const auto got1 = d_o1.to_host();
    const bool chain_exact = (std::memcmp(got0.data(), got1.data(), got0.size() * sizeof(float)) == 0);
    check(chain_exact, "qsa_score chain=0 == chain=1");

    float max_diff = 0.0f;
    int bad = 0;
    for (int s = 0; s < nseq; ++s) {
        const int nbs = std::min(h_nc[s], nb);
        for (int m = cu[s]; m < cu[s + 1]; ++m) {
            for (int b = 0; b < out_ld; ++b) {
                const float g = got0[(size_t)m * out_ld + b];
                const float r = ref[(size_t)m * out_ld + b];
                if (b >= nbs) {
                    if (g != sentinel) ++bad;
                } else if (std::isinf(r)) {
                    if (!(std::isinf(g) && g < 0.0f)) ++bad;
                } else {
                    const float d = std::fabs(g - r);
                    if (d > max_diff) max_diff = d;
                    if (!std::isfinite(g) || d > 2e-3f) ++bad;
                }
            }
        }
    }
    if (bad > 0) {
        std::fprintf(stderr, "FAIL [%s]: %d bad element(s), max_diff=%g\n", tag, bad, max_diff);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%3d H=%2d n=%3d nb=%2d max_diff=%.6f chain_exact=%d\n",
                    tag, M, heads, n, nb, max_diff, (int)chain_exact);
    }
}

void test_qsa_score_refusals(const RadKernelInfo* ki) {
    check(ki->launch(nullptr, nullptr) == RAD_E_INVAL, "qsa_score null RadArgs refused");
    DevBuf<uint16_t> d_q(4 * 16 * 256), d_bk(8 * 256);
    DevBuf<int32_t> d_bt(2 * 8), d_cu(3), d_nc(2);
    DevBuf<float> d_out(4 * 8);
    auto run_bad = [&](int heads, int n, int nb, int nseq, int64_t q_rank_elems) {
        RadTensor ts[6] = {
            mk_t(d_q.ptr, RAD_BF16, { q_rank_elems }),
            mk_t(d_bk.ptr, RAD_BF16, { 8, n }),
            mk_t(d_bt.ptr, RAD_I32, { nseq, nb }),
            mk_t(d_cu.ptr, RAD_I32, { nseq + 1 }),
            mk_t(d_nc.ptr, RAD_I32, { nseq }),
            mk_t(d_out.ptr, RAD_F32, { 4, nb }),
        };
        RadParam ps[] = {
            RAD_INT("M", 4), RAD_INT("n", n), RAD_INT("heads", heads),
            RAD_INT("blocks", nb), RAD_INT("seqs", nseq), RAD_STR("dtype", "bf16"),
        };
        RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
        return ki->launch(&a, nullptr);
    };
    check(run_bad(17, 256, 8, 2, 4 * 17 * 256) == RAD_E_SHAPE, "qsa_score heads > 16 refused");
    check(run_bad(16, 48, 8, 2, 4 * 16 * 48) == RAD_E_SHAPE, "qsa_score n not mult of 32 refused");
    check(run_bad(16, 288, 8, 2, 4 * 16 * 288) == RAD_E_SHAPE, "qsa_score n > 256 refused");
    check(run_bad(16, 256, 8, 2, 16) == RAD_E_SHAPE, "qsa_score undersized q refused");
}

/* ============================================================ 2. dflash_conv_had_quant_i8g */

void cpu_fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

void ref_dflash_conv_bf16(const uint16_t* x, const uint16_t* delta, const uint16_t* base,
                          uint16_t* out, int T, int H, int dpitch, int NG, int taps,
                          int cgrp, int bsz) {
    const int mask = bsz - 1;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const int g = h / cgrp;
            float acc = (bf2f(base[h]) + bf2f(delta[(size_t)t * dpitch + g])) *
                        bf2f(x[(size_t)t * H + h]);
            for (int tap = 1; tap < taps; ++tap) {
                if ((t & mask) >= tap) {
                    const float bt = bf2f(base[(size_t)tap * H + h]);
                    const float dt = bf2f(delta[(size_t)t * dpitch + (size_t)tap * NG + g]);
                    const float xs = bf2f(x[(size_t)(t - tap) * H + h]);
                    acc += (bt + dt) * xs;
                }
            }
            out[(size_t)t * H + h] = f2bf(acc);
        }
    }
}

void ref_had_quant_i8g(const uint16_t* h2, int8_t* q, float* sc, int T, int H, int qgrp) {
    const int nkb = H / qgrp;
    const int sub = qgrp / 128;
    for (int t = 0; t < T; ++t) {
        for (int kb = 0; kb < nkb; ++kb) {
            float buf[256];
            float am = 0.0f;
            for (int s = 0; s < sub; ++s) {
                const int c0 = (kb * sub + s) * 128;
                for (int j = 0; j < 128; ++j)
                    buf[s * 128 + j] = bf2f(h2[(size_t)t * H + c0 + j]);
                cpu_fwht128(buf + s * 128);
                for (int j = 0; j < 128; ++j)
                    am = std::max(am, std::fabs(buf[s * 128 + j]));
            }
            const float scale = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            sc[(size_t)t * nkb + kb] = scale;
            const float inv = 1.0f / scale;
            for (int j = 0; j < qgrp; ++j) {
                const float clamped = std::fmin(std::fmax(buf[j] * inv, -127.0f), 127.0f);
                q[(size_t)t * H + kb * qgrp + j] = (int8_t)(int)std::nearbyint(clamped);
            }
        }
    }
}

void run_dfcq_case(const RadKernelInfo* ki, const char* tag,
                   int T, int H, int taps, int cgrp, int bsz, int qgrp, bool zero_last_row) {
    const int NG = H / cgrp;
    const int half = taps * NG;
    const int dpitch = 2 * half;
    const int nkb = H / qgrp;

    std::vector<uint16_t> h_x((size_t)T * H, 0);
    std::vector<uint16_t> h_coef((size_t)T * dpitch, 0);
    std::vector<uint16_t> h_base((size_t)taps * H, 0);
    for (int t = 0; t < T; ++t) {
        if (zero_last_row && t == T - 1) continue;
        for (int h = 0; h < H; ++h) h_x[(size_t)t * H + h] = f2bf(rndf(-1.0f, 1.0f));
        for (int c = 0; c < dpitch; ++c) h_coef[(size_t)t * dpitch + c] = f2bf(rndf(-0.5f, 0.5f));
    }
    for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = f2bf(rndf(-0.5f, 0.5f));
    if (zero_last_row) {
        /* Force all taps zero on row T-1 by zeroing coef and base only on T-1's block start if needed;
         * here place zero row at block start (T-1) % bsz == 0 so tap>0 is masked too. */
    }

    std::vector<uint16_t> h_h2((size_t)T * H, 0);
    std::vector<int8_t>   ref_q((size_t)T * H, 0);
    std::vector<float>    ref_s((size_t)T * nkb, 0.0f);
    ref_dflash_conv_bf16(h_x.data(), h_coef.data(), h_base.data(), h_h2.data(),
                         T, H, dpitch, NG, taps, cgrp, bsz);
    ref_had_quant_i8g(h_h2.data(), ref_q.data(), ref_s.data(), T, H, qgrp);

    DevBuf<uint16_t> d_x(h_x), d_coef(h_coef), d_base(h_base);
    DevBuf<int8_t>   d_q0((size_t)T * H), d_q1((size_t)T * H);
    DevBuf<float>    d_s0((size_t)T * nkb), d_s1((size_t)T * nkb);

    for (int ch : { 0, 1 }) {
        RadTensor ts[5] = {
            mk_t(d_x.ptr, RAD_BF16, { T, H }),
            mk_t_pitch2(d_coef.ptr, RAD_BF16, T, half, dpitch),
            mk_t(d_base.ptr, RAD_BF16, { taps, H }),
            mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_I8, { T, H }),
            mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { T, nkb }),
        };
        RadParam ps[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", taps),
            RAD_INT("group_size", cgrp), RAD_INT("NG", NG), RAD_INT("block_size", bsz),
            RAD_INT("group", qgrp), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 5, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        const int rc = ki->launch(&a, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
    const auto s0 = d_s0.to_host(), s1 = d_s1.to_host();
    const bool chain_exact = (q0 == q1) && (s0 == s1);
    check(chain_exact, "dflash_conv_had_quant_i8g chain=0 == chain=1");

    int max_qdiff = 0, q_gt1 = 0;
    float max_sdiff = 0.0f;
    for (size_t i = 0; i < q0.size(); ++i) {
        const int d = std::abs((int)q0[i] - (int)ref_q[i]);
        if (d > max_qdiff) max_qdiff = d;
        if (d > 1) ++q_gt1;
    }
    for (size_t i = 0; i < s0.size(); ++i) {
        const float d = std::fabs(s0[i] - ref_s[i]);
        if (d > max_sdiff) max_sdiff = d;
    }
    if (q_gt1 > 0 || max_sdiff > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: q_gt1=%d max_qdiff=%d max_sdiff=%g\n",
                     tag, q_gt1, max_qdiff, max_sdiff);
        ++g_fails;
    } else {
        std::printf("  ok %-36s T=%3d H=%4d taps=%d bsz=%2d qgrp=%3d max_qd=%d max_sd=%.2e chain=%d\n",
                    tag, T, H, taps, bsz, qgrp, max_qdiff, max_sdiff, (int)chain_exact);
    }
}

void test_dfcq_refusals(const RadKernelInfo* ki) {
    check(ki->launch(nullptr, nullptr) == RAD_E_INVAL, "dfcq null args refused");
    DevBuf<uint16_t> d_x(8 * 256), d_d(8 * 64), d_b(2 * 256);
    DevBuf<int8_t>   d_q(8 * 256);
    DevBuf<float>    d_s(8 * 2);
    RadTensor ts[5] = {
        mk_t(d_x.ptr, RAD_BF16, { 8, 256 }),
        mk_t_pitch2(d_d.ptr, RAD_BF16, 8, 32, 64),
        mk_t(d_b.ptr, RAD_BF16, { 2, 256 }),
        mk_t(d_q.ptr, RAD_I8, { 8, 256 }),
        mk_t(d_s.ptr, RAD_F32, { 8, 2 }),
    };
    RadParam bad_taps[] = {
        RAD_INT("T", 8), RAD_INT("hidden_size", 256), RAD_INT("taps", 3),
        RAD_INT("group_size", 16), RAD_INT("NG", 16), RAD_INT("block_size", 8),
        RAD_INT("group", 128), RAD_STR("dtype", "bf16"),
    };
    RadArgs a1{ ts, 5, bad_taps, 8, nullptr, 0 };
    check(ki->launch(&a1, nullptr) == RAD_E_INVAL, "dfcq taps=3 refused");

    RadParam bad_bsz[] = {
        RAD_INT("T", 8), RAD_INT("hidden_size", 256), RAD_INT("taps", 2),
        RAD_INT("group_size", 16), RAD_INT("NG", 16), RAD_INT("block_size", 6),
        RAD_INT("group", 128), RAD_STR("dtype", "bf16"),
    };
    RadArgs a2{ ts, 5, bad_bsz, 8, nullptr, 0 };
    check(ki->launch(&a2, nullptr) == RAD_E_INVAL, "dfcq non-pow2 block_size refused");
}

/* ============================================================ 3. dflash_conv_add_rmsnorm */

void run_dfcan_case(const RadKernelInfo* ki, const char* tag,
                    int T, int H, int taps, int cgrp, int bsz,
                    float eps, float wadd, float mult, bool w_bf16) {
    const int NG = H / cgrp;
    const int half = taps * NG;
    const int dpitch = 2 * half;

    std::vector<uint16_t> h_src((size_t)T * H), h_coef((size_t)T * dpitch);
    std::vector<uint16_t> h_base((size_t)taps * H), h_x((size_t)T * H);
    for (auto& v : h_src)  v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_coef) v = f2bf(rndf(-0.5f, 0.5f));
    for (auto& v : h_base) v = f2bf(rndf(-0.5f, 0.5f));
    for (auto& v : h_x)    v = f2bf(rndf(-1.0f, 1.0f));

    std::vector<float>    h_wf32(H);
    std::vector<uint16_t> h_wbf16(H);
    for (int i = 0; i < H; ++i) {
        const float wv = rndf(0.25f, 1.75f);
        h_wf32[i]  = wv;
        h_wbf16[i] = f2bf(wv);
    }

    /* Reference: dflash_conv (using second half of coef, matching DFlash2 finish) -> x += h2 -> rmsnorm. */
    std::vector<uint16_t> h_h2((size_t)T * H);
    ref_dflash_conv_bf16(h_src.data(), h_coef.data() + half, h_base.data(), h_h2.data(),
                         T, H, dpitch, NG, taps, cgrp, bsz);
    std::vector<uint16_t> ref_x = h_x, ref_y((size_t)T * H);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < H; ++i) {
            const uint16_t xn = f2bf(bf2f(ref_x[(size_t)t * H + i]) + bf2f(h_h2[(size_t)t * H + i]));
            ref_x[(size_t)t * H + i] = xn;
            const double v = (double)bf2f(xn);
            ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)H) + eps);
        for (int i = 0; i < H; ++i) {
            const float g = w_bf16 ? bf2f(h_wbf16[i]) : h_wf32[i];
            ref_y[(size_t)t * H + i] = f2bf(bf2f(ref_x[(size_t)t * H + i]) * inv_rms * (g + wadd) * mult);
        }
    }

    DevBuf<uint16_t> d_src(h_src), d_coef(h_coef), d_base(h_base);
    DevBuf<uint16_t> d_x0(h_x), d_x1(h_x);
    DevBuf<uint16_t> d_y0((size_t)T * H), d_y1((size_t)T * H);
    DevBuf<float>    d_wf(h_wf32);
    DevBuf<uint16_t> d_wb(h_wbf16);

    for (int ch : { 0, 1 }) {
        RadTensor ts[6] = {
            mk_t(d_src.ptr, RAD_BF16, { T, H }),
            mk_t_pitch2(d_coef.ptr + half, RAD_BF16, T, half, dpitch),
            mk_t(d_base.ptr, RAD_BF16, { taps, H }),
            mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { T, H }),
            w_bf16 ? mk_t(d_wb.ptr, RAD_BF16, { H }) : mk_t(d_wf.ptr, RAD_F32, { H }),
            mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { T, H }),
        };
        RadParam ps[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", taps),
            RAD_INT("group_size", cgrp), RAD_INT("NG", NG), RAD_INT("block_size", bsz),
            RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
            RAD_F64("wadd", wadd), RAD_F64("mult", mult), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        const int rc = ki->launch(&a, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto x0 = d_x0.to_host(), x1 = d_x1.to_host();
    const auto y0 = d_y0.to_host(), y1 = d_y1.to_host();
    const bool chain_exact = (x0 == x1) && (y0 == y1);
    check(chain_exact, "dflash_conv_add_rmsnorm chain=0 == chain=1");

    int x_bad = 0, y_gt1 = 0;
    float max_ydiff = 0.0f;
    for (size_t i = 0; i < x0.size(); ++i) {
        if (x0[i] != ref_x[i]) ++x_bad;
        const float dy = std::fabs(bf2f(y0[i]) - bf2f(ref_y[i]));
        if (dy > max_ydiff) max_ydiff = dy;
        const int ulp = std::abs((int)y0[i] - (int)ref_y[i]);
        if (ulp > 1 && dy > 1e-2f) ++y_gt1;
    }
    if (x_bad > 0 || y_gt1 > 0) {
        std::fprintf(stderr, "FAIL [%s]: x_bad=%d y_gt1=%d max_ydiff=%g\n",
                     tag, x_bad, y_gt1, max_ydiff);
        ++g_fails;
    } else {
        std::printf("  ok %-36s T=%3d H=%4d taps=%d bsz=%2d x_exact=1 max_yd=%.2e chain=%d\n",
                    tag, T, H, taps, bsz, max_ydiff, (int)chain_exact);
    }
}

void test_dfcan_refusals(const RadKernelInfo* ki) {
    check(ki->launch(nullptr, nullptr) == RAD_E_INVAL, "dfcan null args refused");
    DevBuf<uint16_t> d_src(8 * 256), d_d(8 * 64), d_b(2 * 256), d_x(8 * 256), d_y(8 * 256);
    DevBuf<float>    d_w(256);
    RadParam ps[] = {
        RAD_INT("T", 8), RAD_INT("hidden_size", 256), RAD_INT("taps", 2),
        RAD_INT("group_size", 16), RAD_INT("NG", 16), RAD_INT("block_size", 8),
        RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16"),
    };
    /* Aliasing src == y must be refused. */
    RadTensor ts_alias[6] = {
        mk_t(d_src.ptr, RAD_BF16, { 8, 256 }),
        mk_t_pitch2(d_d.ptr, RAD_BF16, 8, 32, 64),
        mk_t(d_b.ptr, RAD_BF16, { 2, 256 }),
        mk_t(d_x.ptr, RAD_BF16, { 8, 256 }),
        mk_t(d_w.ptr, RAD_F32, { 256 }),
        mk_t(d_src.ptr, RAD_BF16, { 8, 256 }),
    };
    RadArgs a1{ ts_alias, 6, ps, 8, nullptr, 0 };
    check(ki->launch(&a1, nullptr) == RAD_E_INVAL, "dfcan alias src==y refused");

    /* Aliasing x == y must be refused. */
    ts_alias[5] = mk_t(d_x.ptr, RAD_BF16, { 8, 256 });
    check(ki->launch(&a1, nullptr) == RAD_E_INVAL, "dfcan alias x==y refused");
}

/* ============================================================ 4. qsa_work_bkey_tail */

void run_qbt_case(const RadKernelInfo* ki, const char* tag,
                  int n, int rd, int ring, const std::vector<int>& seq_p0,
                  const std::vector<int>& seq_len, int W, int pages,
                  const char* mode, const char* sections, bool pass_rope,
                  float wadd, float rscale, RadYarn yarn, bool rank5_cache) {
    constexpr int ratio = 4;
    const int seqs = (int)seq_p0.size();
    std::vector<int32_t> cu(seqs + 1, 0), pos;
    for (int s = 0; s < seqs; ++s) {
        for (int j = 0; j < seq_len[s]; ++j) pos.push_back(seq_p0[s] + j);
        cu[s + 1] = (int32_t)pos.size();
    }
    const int T = (int)pos.size();
    const int k_ld = 5 * n; /* pitched like (heads + 1) * head_dim with heads=4 */
    const int koff = 4 * n;
    const int slots = seqs + 2;
    const int bt_ld = 64;

    std::vector<uint16_t> h_qk((size_t)T * k_ld, 0);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < n; ++c)
            h_qk[(size_t)t * k_ld + koff + c] = f2bf(rndf(-1.0f, 1.0f));

    std::vector<uint16_t> h_state((size_t)slots * ring * n, 0);
    for (auto& v : h_state) v = f2bf(rndf(-1.0f, 1.0f));

    std::vector<int32_t> h_sidx((size_t)seqs * 2, 0);
    for (int s = 0; s < seqs; ++s) {
        h_sidx[s * 2 + 0] = s;
        h_sidx[s * 2 + 1] = slots - 1;
    }

    std::vector<int32_t> h_bt((size_t)seqs * bt_ld, -1);
    for (int s = 0; s < seqs; ++s)
        for (int b = 0; b < bt_ld; ++b)
            h_bt[(size_t)s * bt_ld + b] = (s * 19 + b * 3 + 1) % pages;

    std::vector<float> h_w(n);
    for (int c = 0; c < n; ++c) h_w[c] = rndf(-0.3f, 0.7f);

    std::vector<int32_t> h_rope((size_t)3 * T, 0);
    for (int t = 0; t < T; ++t) {
        h_rope[0 * T + t] = pos[t] + 2;
        h_rope[1 * T + t] = pos[t] + 5;
        h_rope[2 * T + t] = pos[t] + 9;
    }

    /* Reference computation. */
    std::vector<uint16_t> ref_state = h_state;
    for (int s = 0; s < seqs; ++s) {
        const int t0 = cu[s], t1 = cu[s + 1];
        if (t1 - t0 > ring - ratio + 1) continue;
        const int sl = h_sidx[s * 2];
        for (int t = std::max(t0, t1 - ring); t < t1; ++t) {
            const size_t dst = ((size_t)sl * ring + (size_t)(pos[t] % ring)) * n;
            const size_t src = (size_t)t * k_ld + koff;
            for (int c = 0; c < n; ++c) ref_state[dst + c] = h_qk[src + c];
        }
    }

    const int bstep = pass_rope ? 3 : 1;
    std::vector<int32_t> ref_page(W, -1), ref_bpos((size_t)W * bstep, 0), ref_nc(seqs, 0);
    std::vector<uint16_t> init_cache((size_t)pages * n, f2bf(0.0f));
    std::vector<uint16_t> ref_cache = init_cache;

    long s0 = 0, s1 = 0, s2 = 0;
    int mode_id = 0;
    if (std::strcmp(mode, "mrope") == 0) { mode_id = 2; std::sscanf(sections, "%ld %ld %ld", &s0, &s1, &s2); }
    else if (std::strcmp(mode, "imrope") == 0) { mode_id = 3; std::sscanf(sections, "%ld %ld %ld", &s0, &s1, &s2); }

    const float eps = 1e-6f;
    const float theta = 1000000.0f;
    const float rdiv = rscale != 0.0f ? rscale : 1.0f;
    int run = 0;
    for (int s = 0; s < seqs; ++s) {
        const int t0 = cu[s], t1 = cu[s + 1];
        ref_nc[s] = t1 > t0 ? (pos[t1 - 1] + 1) / ratio : 0;
        if (t1 <= t0) continue;
        const int p0 = pos[t0], p1 = pos[t1 - 1];
        const int lo = p0 / ratio, hi = (p1 + 1) / ratio - 1;
        for (int b = lo; b <= hi; ++b) {
            const int w_idx = run + (b - lo);
            if (w_idx >= W) break;
            const int first = b * ratio;
            const int sl = h_sidx[s * 2];
            const int pg = h_bt[(size_t)s * bt_ld + b];
            ref_page[w_idx] = pg;
            int32_t bp3[3] = { first, first, first };
            if (pass_rope) {
                for (int j = 0; j < 3; ++j) {
                    bp3[j] = first >= p0
                        ? h_rope[(size_t)j * T + t0 + (first - p0)]
                        : first + (h_rope[t0] - p0);
                    ref_bpos[(size_t)w_idx * bstep + j] = bp3[j];
                }
            } else {
                ref_bpos[(size_t)w_idx * bstep] = first;
            }
            std::vector<float> mean(n, 0.0f);
            double ss = 0.0;
            for (int c = 0; c < n; ++c) {
                float sum = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    const int qpos = first + r;
                    uint16_t raw = 0;
                    if (qpos < p0) raw = h_state[((size_t)sl * ring + (size_t)(qpos % ring)) * n + c];
                    else           raw = h_qk[(size_t)(t0 + (qpos - p0)) * k_ld + koff + c];
                    sum += bf2f(raw);
                }
                mean[c] = bf2f(f2bf(sum * 0.25f));
                ss += (double)mean[c] * (double)mean[c];
            }
            const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
            std::vector<float> normed(n);
            for (int c = 0; c < n; ++c) normed[c] = mean[c] * inv_rms * (h_w[c] + wadd);
            const int half = rd / 2;
            for (int c = 0; c < n; ++c) {
                if (c < rd) {
                    const int pair = c < half ? c : (c - half);
                    float inv = 1.0f / std::pow(theta, (float)(2 * pair) / (float)rd);
                    inv = yarn.frequency(inv, pair);
                    int comp = 0;
                    if (pass_rope) {
                        if (mode_id == 3) {
                            if (pair % 3 == 1 && pair < 3 * s1) comp = 1;
                            else if (pair % 3 == 2 && pair < 3 * s2) comp = 2;
                        } else if (mode_id == 2) {
                            comp = pair < s0 ? 0 : (pair < s0 + s1 ? 1 : 2);
                        }
                    }
                    const float ang = ((float)bp3[comp] / rdiv) * inv;
                    float sn = std::sin(ang), cs = std::cos(ang);
                    if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
                    const float x0 = normed[pair], x1 = normed[pair + half];
                    const float rv = c < half ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
                    ref_cache[(size_t)pg * n + c] = f2bf(rv);
                } else {
                    ref_cache[(size_t)pg * n + c] = f2bf(normed[c]);
                }
            }
        }
        run += hi >= lo ? hi - lo + 1 : 0;
    }

    DevBuf<uint16_t> d_qk(h_qk), d_st0(h_state), d_st1(h_state);
    DevBuf<uint16_t> d_ca0(init_cache), d_ca1(init_cache);
    DevBuf<int32_t>  d_pos(pos), d_cu(cu), d_sidx(h_sidx), d_bt(h_bt), d_rope(h_rope);
    DevBuf<int32_t>  d_pg0(W), d_pg1(W), d_bp0((size_t)W * bstep), d_bp1((size_t)W * bstep);
    DevBuf<int32_t>  d_nc0(seqs), d_nc1(seqs);
    DevBuf<float>    d_w(h_w);

    for (int ch : { 0, 1 }) {
        RadTensor t_rope{};
        if (pass_rope) t_rope = mk_t(d_rope.ptr, RAD_I32, { 3, T });
        RadTensor t_bpos = pass_rope
            ? mk_t(ch ? d_bp1.ptr : d_bp0.ptr, RAD_I32, { W, 3 })
            : mk_t(ch ? d_bp1.ptr : d_bp0.ptr, RAD_I32, { W });
        RadTensor t_cache = rank5_cache
            ? mk_t(ch ? d_ca1.ptr : d_ca0.ptr, RAD_BF16, { pages, 2, 1, ratio, n / (2 * ratio) })
            : mk_t(ch ? d_ca1.ptr : d_ca0.ptr, RAD_BF16, { pages, n });
        RadTensor ts[12] = {
            mk_t_pitch2(d_qk.ptr + koff, RAD_BF16, T, n, k_ld),
            mk_t(d_pos.ptr, RAD_I32, { T }),
            mk_t(d_cu.ptr, RAD_I32, { seqs + 1 }),
            mk_t(ch ? d_st1.ptr : d_st0.ptr, RAD_BF16, { slots, 1, ring, n }),
            mk_t(d_sidx.ptr, RAD_I32, { seqs, 2 }),
            mk_t(d_bt.ptr, RAD_I32, { seqs, bt_ld }),
            mk_t(d_w.ptr, RAD_F32, { n }),
            t_rope,
            mk_t(ch ? d_pg1.ptr : d_pg0.ptr, RAD_I32, { W }),
            t_bpos,
            mk_t(ch ? d_nc1.ptr : d_nc0.ptr, RAD_I32, { seqs }),
            t_cache,
        };
        std::vector<RadParam> ps = {
            RAD_INT("M", T), RAD_INT("n", n), RAD_INT("ratio", ratio), RAD_INT("ring", ring),
            RAD_INT("seqs", seqs), RAD_INT("work", W), RAD_INT("rotary_dim", rd),
            RAD_INT("block_size", ratio), RAD_F64("eps", eps), RAD_F64("theta", theta),
            RAD_F64("scale", rscale), RAD_F64("wadd", wadd), RAD_STR("dtype", "bf16"),
            RAD_STR("mode", mode), RAD_INT("chain", ch),
        };
        if (sections && *sections) ps.push_back(RAD_STR("sections", sections));
        if (yarn.factor != 0.0f) {
            ps.push_back(RAD_F64("yarn_factor", yarn.factor));
            ps.push_back(RAD_F64("yarn_low", yarn.low));
            ps.push_back(RAD_F64("yarn_high", yarn.high));
            ps.push_back(RAD_F64("yarn_magnitude", yarn.magnitude));
        }
        RadArgs a{ ts, 12, ps.data(), (int)ps.size(), nullptr, 0 };
        const int rc = ki->launch(&a, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto pg0 = d_pg0.to_host(), pg1 = d_pg1.to_host();
    const auto bp0 = d_bp0.to_host(), bp1 = d_bp1.to_host();
    const auto nc0 = d_nc0.to_host(), nc1 = d_nc1.to_host();
    const auto st0 = d_st0.to_host(), st1 = d_st1.to_host();
    const auto ca0 = d_ca0.to_host(), ca1 = d_ca1.to_host();
    const bool chain_exact = (pg0 == pg1) && (bp0 == bp1) && (nc0 == nc1) &&
                             (st0 == st1) && (ca0 == ca1);
    check(chain_exact, "qsa_work_bkey_tail chain=0 == chain=1");
    check(pg0 == ref_page, "qsa_work_bkey_tail page exact");
    check(bp0 == ref_bpos, "qsa_work_bkey_tail bpos exact");
    check(nc0 == ref_nc,   "qsa_work_bkey_tail nc exact");
    check(st0 == ref_state,"qsa_work_bkey_tail state exact (incl. alias guard)");

    int ca_gt1 = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < ca0.size(); ++i) {
        const float d = std::fabs(bf2f(ca0[i]) - bf2f(ref_cache[i]));
        if (d > max_diff) max_diff = d;
        const int ulp = std::abs((int)ca0[i] - (int)ref_cache[i]);
        if (ulp > 1 && d > 1e-2f) ++ca_gt1;
    }
    if (ca_gt1 > 0) {
        std::fprintf(stderr, "FAIL [%s]: cache_gt1=%d max_diff=%g\n", tag, ca_gt1, max_diff);
        ++g_fails;
    } else {
        std::printf("  ok %-36s T=%2d n=%3d W=%2d mode=%-6s max_d=%.2e chain=%d\n",
                    tag, T, n, W, mode, max_diff, (int)chain_exact);
    }
}

void test_qbt_refusals(const RadKernelInfo* ki) {
    check(ki->launch(nullptr, nullptr) == RAD_E_INVAL, "qbt null args refused");
    DevBuf<uint16_t> d_k(4 * 128), d_st(1 * 11 * 128), d_ca(8 * 128);
    DevBuf<int32_t>  d_pos(4), d_cu(2), d_sidx(1), d_bt(8), d_pg(4), d_bp(4), d_nc(1);
    DevBuf<float>    d_w(128);
    RadTensor ts[12] = {
        mk_t(d_k.ptr, RAD_BF16, { 4, 128 }),
        mk_t(d_pos.ptr, RAD_I32, { 4 }),
        mk_t(d_cu.ptr, RAD_I32, { 2 }),
        mk_t(d_st.ptr, RAD_BF16, { 1, 1, 11, 128 }),
        mk_t(d_sidx.ptr, RAD_I32, { 1, 1 }),
        mk_t(d_bt.ptr, RAD_I32, { 1, 8 }),
        mk_t(d_w.ptr, RAD_F32, { 128 }),
        RadTensor{},
        mk_t(d_pg.ptr, RAD_I32, { 4 }),
        mk_t(d_bp.ptr, RAD_I32, { 4 }),
        mk_t(d_nc.ptr, RAD_I32, { 1 }),
        mk_t(d_ca.ptr, RAD_BF16, { 8, 128 }),
    };
    RadParam bad_ratio[] = {
        RAD_INT("M", 4), RAD_INT("n", 128), RAD_INT("ratio", 8), RAD_INT("ring", 11),
        RAD_INT("seqs", 1), RAD_INT("rotary_dim", 64), RAD_F64("eps", 1e-6),
        RAD_F64("theta", 1e6), RAD_STR("dtype", "bf16"), RAD_STR("mode", "neox"),
    };
    RadArgs a1{ ts, 12, bad_ratio, 10, nullptr, 0 };
    check(ki->launch(&a1, nullptr) == RAD_E_SHAPE, "qbt ratio != 4 refused");

    RadParam bad_mode[] = {
        RAD_INT("M", 4), RAD_INT("n", 128), RAD_INT("ratio", 4), RAD_INT("ring", 11),
        RAD_INT("seqs", 1), RAD_INT("rotary_dim", 64), RAD_F64("eps", 1e-6),
        RAD_F64("theta", 1e6), RAD_STR("dtype", "bf16"), RAD_STR("mode", "gptj"),
    };
    RadArgs a2{ ts, 12, bad_mode, 10, nullptr, 0 };
    check(ki->launch(&a2, nullptr) == RAD_E_INVAL, "qbt gptj mode refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_qwen4moe.so\n", argv[0]);
        return 2;
    }

    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    if (ndev <= 0) {
        std::fprintf(stderr, "No HIP devices visible\n");
        return 2;
    }
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 2;
    }
    auto kc      = reinterpret_cast<int (*)()>(dlsym(handle, "rad_kernel_count"));
    auto ka      = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(handle, "rad_kernel_at"));
    auto ch      = reinterpret_cast<int (*)(int)>(dlsym(handle, "rad_kernel_chain"));
    auto open_fn = reinterpret_cast<int (*)()>(dlsym(handle, "rad_plugin_open"));
    check(kc && ka && ch && open_fn, "required ABI symbols present");
    if (open_fn) check(open_fn() == RAD_OK, "rad_plugin_open == RAD_OK on gfx12");

    const RadKernelInfo* qsa_h16 = nullptr;
    const RadKernelInfo* dfcq    = nullptr;
    const RadKernelInfo* dfcan   = nullptr;
    const RadKernelInfo* qbt     = nullptr;
    const int n = kc ? kc() : 0;
    check(n == 4, "four kernel rows exported");
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (!k || !k->name) continue;
        check(ch(i) == 2, "rad_kernel_chain == 2");
        if (std::strcmp(k->name, "qsa_score_bf16_h16") == 0)              qsa_h16 = k;
        if (std::strcmp(k->name, "dflash_conv_had_quant_i8g_bf16") == 0)  dfcq    = k;
        if (std::strcmp(k->name, "dflash_conv_add_rmsnorm_bf16") == 0)    dfcan   = k;
        if (std::strcmp(k->name, "qsa_work_bkey_tail_bf16") == 0)         qbt     = k;
    }
    check(qsa_h16 && dfcq && dfcan && qbt, "all four kernels resolved");

    if (qsa_h16) {
        std::printf("[GPU] qsa_score_bf16_h16 parity & chain suite...\n");
        run_qsa_case(qsa_h16, "M1_H16_n256_kvec4",     16, 256, 40, 24, { 1 },          { 37 },           0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M4_H9_n32_kvec1",        9,  32, 35, 20, { 1, 3 },       { 12, 35 },       0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M16_H12_n64_kvec2_pad", 12,  64, 48, 32, { 5, 4, 7 },    { 48, 0, 29 },    8, 2, 4, 5);
        run_qsa_case(qsa_h16, "M64_H16_n128_ragged",   16, 128, 64, 48, { 17, 23, 24 }, { 64, 33, 50 },   0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M65_H13_n192_kvec2",    13, 192, 40, 32, { 31, 34 },     { 40, 21 },       0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M128_H16_n256_wide",    16, 256, 72, 64, { 40, 44, 44 }, { 72, 55, 68 },   0, 0, 0, 0);
        test_qsa_score_refusals(qsa_h16);
    }

    if (dfcq) {
        std::printf("[GPU] dflash_conv_had_quant_i8g_bf16 parity & chain suite...\n");
        run_dfcq_case(dfcq, "qwen4_T8_H2048_t2_b8_g128",   8, 2048, 2, 16,  8, 128, false);
        run_dfcq_case(dfcq, "qwen4_T16_H2048_t2_b4_lo",   16, 2048, 2, 16,  4, 128, false);
        run_dfcq_case(dfcq, "qwen4_T64_H2048_t2_b8_g128", 64, 2048, 2, 16,  8, 128, false);
        run_dfcq_case(dfcq, "wide_T16_H512_t2_b8_g256",   16,  512, 2, 16,  8, 256, false);
        run_dfcq_case(dfcq, "taps4_T32_H512_t4_b8_g128",  32,  512, 4, 16,  8, 128, false);
        run_dfcq_case(dfcq, "zero_row_T9_H256_t2_b8",      9,  256, 2, 16,  8, 128, true);
        test_dfcq_refusals(dfcq);
    }

    if (dfcan) {
        std::printf("[GPU] dflash_conv_add_rmsnorm_bf16 parity & chain suite...\n");
        run_dfcan_case(dfcan, "thr1024_T8_H2048_t2_b8",    8, 2048, 2, 16, 8, 1e-6f, 0.0f, 1.0f,  false);
        run_dfcan_case(dfcan, "thr1024_T16_H2048_t2_b4",  16, 2048, 2, 16, 4, 1e-6f, 1.0f, 0.75f, false);
        run_dfcan_case(dfcan, "thr512_T40_H2048_t2_b8",   40, 2048, 2, 16, 8, 1e-6f, 0.0f, 1.0f,  true);
        run_dfcan_case(dfcan, "thr256_T80_H2048_t2_b8",   80, 2048, 2, 16, 8, 1e-6f, 0.0f, 1.0f,  false);
        run_dfcan_case(dfcan, "taps4_T12_H512_t4_b4",     12,  512, 4, 16, 4, 1e-6f, 0.0f, 1.0f,  false);
        test_dfcan_refusals(dfcan);
    }

    if (qbt) {
        std::printf("[GPU] qsa_work_bkey_tail_bf16 parity & chain suite...\n");
        RadYarn no_yarn{};
        RadYarn with_yarn{ 2.0f, 8.0f, 24.0f, 1.07f };
        run_qbt_case(qbt, "decode_straddle_n128_neox",  128, 64, 11, { 7 },        { 1 },      2, 32, "neox",   "",         false, 1.0f, 1.0f, no_yarn,   true);
        run_qbt_case(qbt, "verify_T8_n128_neox_r5",     128, 64, 11, { 5 },        { 8 },      4, 32, "neox",   "",         false, 1.0f, 1.0f, no_yarn,   true);
        run_qbt_case(qbt, "multi_seq_n128_imrope",      128, 64, 11, { 3, 6, 12 }, { 4, 3, 5 },6, 48, "imrope", "11 11 10", true,  1.0f, 1.0f, no_yarn,   true);
        run_qbt_case(qbt, "dense_n256_mrope_yarn",      256, 64, 11, { 2, 9 },     { 6, 5 },   6, 48, "mrope",  "11 11 10", true,  1.0f, 1.0f, with_yarn, false);
        run_qbt_case(qbt, "wide_W20_gpw4_alias_guard",  128, 64, 11, { 2, 6 },     { 10, 4 }, 20, 64, "neox",   "",         false, 1.0f, 1.0f, no_yarn,   true);
        test_qbt_refusals(qbt);
    }

    dlclose(handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_qwen4moe_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_qwen4moe_gpu_test: all checks passed\n");
    return 0;
}
