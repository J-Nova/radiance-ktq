// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// SPDX-FileCopyrightText: Copyright 2026 Sergey7210
/* libr4d_qwen4moe_gpu_test.hip -- RDNA 4 device tests for libr4d_qwen4moe.so.
 *
 * Usage: libr4d_qwen4moe_gpu_test /path/to/libr4d_qwen4moe.so
 *
 * Covers:
 *   1. Plugin ABI open and rad_kernel_chain == 2 contract across all 13 exported kernels.
 *   2. qsa_score_bf16_h16 parity, chain=0/1 bit-exactness, and refusals.
 *   3. dflash_conv_had_quant_i8g_bf16 parity (taps 2 & 4, group 128 & 256, block 4/8/16,
 *      zero-row scale=1), chain=0/1 bit-exactness, and refusals.
 *   4. dflash_conv_add_rmsnorm_bf16 parity (THR 256/512/1024, taps 2 & 4, f32/bf16 gain,
 *      wadd & mult, block 4/8), chain=0/1 bit-exactness, and refusals.
 *   5. qsa_work_bkey_tail_bf16 parity (n 128 & 256, GPW 1 & 4, rank-5 RAD_KV_FULL cache,
 *      neox/mrope/imrope, YaRN, prefill alias guard), chain=0/1 bit-exactness, and refusals.
 *   6. hc_write_bf16_chain parity vs CPU f32/BF16 reference and chain=0/1 bit-exactness.
 *   7. hc_read_bf16_chain parity (inject=0/1, group=0/128, rotate=0/1, i8, M in {1,4,8,32},
 *      n in {128,2048}, lowrank in {256,320}, chain=0/1 bit-exactness).
 *   8. hc_write_read_bf16 parity (with y==x and inj_in==inj_out aliasing) vs sequential.
 *   9. gather_hc_write_bf16 and gather_hc_write_read_bf16 parity (sigmoid shared arm + aliasing).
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
#include <thread>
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

/* Round-half-away BF16 matching stock libr4d hc_write / r4d_gdn_wmma.h f2bf. */
uint16_t f2bf_ha(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x8000u) >> 16);
}

float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float ref_silu(float x)    { return x / (1.0f + std::exp(-x)); }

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

RadTensor mk_none() {
    RadTensor t{};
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


/* ================================================================ HyperConn CPU references */

void ref_fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j], b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

void ref_hc_write(const std::vector<uint16_t>& y, const std::vector<uint16_t>& inj,
                  std::vector<uint16_t>& h, int M, int n, int hc) {
    const int hn = hc * n;
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < hc; ++s) {
            const float p = bf2f(inj[(size_t)m * hc + s]);
            for (int i = 0; i < n; ++i) {
                const float yf = bf2f(y[(size_t)m * n + i]);
                const float hf = bf2f(h[(size_t)m * hn + (size_t)s * n + i]);
                h[(size_t)m * hn + (size_t)s * n + i] = f2bf_ha(hf + p * yf);
            }
        }
    }
}

void ref_moe_gather(const std::vector<uint16_t>& ye, const std::vector<uint16_t>& ew,
                    const std::vector<int32_t>& sorted, const std::vector<uint16_t>* sh,
                    const std::vector<uint16_t>* sg, bool sig,
                    std::vector<uint16_t>& y, int M, int n, int top_k) {
    y.assign((size_t)M * n, 0);
    for (int m = 0; m < M; ++m) {
        std::vector<int> inv(top_k, -1);
        for (int idx = 0; idx < M * top_k; ++idx) {
            const int f = sorted[idx];
            if (f >= m * top_k && f < (m + 1) * top_k) inv[f - m * top_k] = idx;
        }
        float gate = 0.0f;
        if (sh && sg) {
            const float v0 = bf2f((*sg)[m]);
            gate = sig ? ref_sigmoid(v0) : v0;
        }
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                if (inv[j] < 0) continue;
                acc += bf2f(ew[(size_t)m * top_k + j]) * bf2f(ye[(size_t)inv[j] * n + c]);
            }
            uint16_t g = f2bf(acc);
            if (sh && sg) {
                const uint16_t p = f2bf(bf2f((*sh)[(size_t)m * n + c]) * gate);
                y[(size_t)m * n + c] = f2bf(bf2f(p) + bf2f(g));
            } else {
                y[(size_t)m * n + c] = g;
            }
        }
    }
}

void ref_hc_read(const std::vector<uint16_t>& h, const std::vector<float>& w_norm,
                 const std::vector<uint16_t>& w_down, const std::vector<uint16_t>& w_up,
                 const std::vector<uint16_t>* w_inj,
                 std::vector<uint16_t>& x_out, std::vector<uint16_t>* inj_out,
                 std::vector<int8_t>* q_i8, std::vector<float>* s_i8,
                 std::vector<int8_t>* rq_i8, std::vector<float>* rs_i8,
                 int M, int n, int hc, int lowrank, float eps, float wadd) {
    const int hn = hc * n;
    const float inv_hc = 1.0f / (float)hc;
    x_out.assign((size_t)M * n, 0);
    if (inj_out) inj_out->assign((size_t)M * hc, 0);

    std::vector<uint16_t> N((size_t)M * hn, 0);
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < hc; ++s) {
            double ss = 0.0;
            for (int i = 0; i < n; ++i) {
                const double v = (double)bf2f(h[(size_t)m * hn + (size_t)s * n + i]);
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
            for (int i = 0; i < n; ++i) {
                const int idx = s * n + i;
                const float v = bf2f(h[(size_t)m * hn + idx]) * inv * (w_norm[idx] + wadd);
                N[(size_t)m * hn + idx] = f2bf(v);
            }
        }
        std::vector<float> mid(lowrank, 0.0f);
        for (int r = 0; r < lowrank; ++r) {
            double dot = 0.0;
            for (int k = 0; k < hn; ++k)
                dot += (double)bf2f(w_down[(size_t)r * hn + k]) * (double)bf2f(N[(size_t)m * hn + k]);
            mid[r] = ref_silu((float)dot * inv_hc);
        }
        if (w_inj && inj_out) {
            for (int s = 0; s < hc; ++s) {
                double dot = 0.0;
                for (int k = 0; k < hn; ++k)
                    dot += (double)bf2f((*w_inj)[(size_t)s * hn + k]) * (double)bf2f(N[(size_t)m * hn + k]);
                (*inj_out)[(size_t)m * hc + s] = f2bf(2.0f * ref_sigmoid((float)dot * inv_hc));
            }
        }
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int s = 0; s < hc; ++s) {
                const int row_w = s * n + i;
                double dot = 0.0;
                for (int r = 0; r < lowrank; ++r)
                    dot += (double)bf2f(w_up[(size_t)row_w * lowrank + r]) * (double)mid[r];
                acc += (double)ref_sigmoid((float)dot) * (double)bf2f(N[(size_t)m * hn + row_w]);
            }
            x_out[(size_t)m * n + i] = f2bf((float)acc * inv_hc);
        }
    }

    if (q_i8 && s_i8) {
        const int ng = n / 128;
        q_i8->assign((size_t)M * n, 0);
        s_i8->assign((size_t)M * ng, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (int j = 0; j < 128; ++j)
                    amax = std::max(amax, std::fabs(bf2f(x_out[(size_t)m * n + g * 128 + j])));
                const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
                (*s_i8)[(size_t)m * ng + g] = sc;
                for (int j = 0; j < 128; ++j) {
                    const float qv = std::max(-127.0f, std::min(127.0f, bf2f(x_out[(size_t)m * n + g * 128 + j]) / sc));
                    (*q_i8)[(size_t)m * n + g * 128 + j] = (int8_t)std::nearbyintf(qv);
                }
            }
        }
    }
    if (rq_i8 && rs_i8) {
        const int ng = n / 128;
        rq_i8->assign((size_t)M * n, 0);
        rs_i8->assign((size_t)M * ng, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g) {
                float tmp[128];
                for (int j = 0; j < 128; ++j) tmp[j] = bf2f(x_out[(size_t)m * n + g * 128 + j]);
                ref_fwht128(tmp);
                float amax = 0.0f;
                for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(tmp[j]));
                const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
                (*rs_i8)[(size_t)m * ng + g] = sc;
                for (int j = 0; j < 128; ++j) {
                    const float qv = std::max(-127.0f, std::min(127.0f, tmp[j] / sc));
                    (*rq_i8)[(size_t)m * n + g * 128 + j] = (int8_t)std::nearbyintf(qv);
                }
            }
        }
    }
}

float max_bf16_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        md = std::max(md, std::fabs(bf2f(a[i]) - bf2f(b[i])));
    return md;
}

/* ================================================================ HyperConn GPU tests */

void run_hc_write_case(const RadKernelInfo* ki, const char* tag, int M, int n, int hc) {
    const int hn = hc * n;
    std::vector<uint16_t> h_y((size_t)M * n), h_inj((size_t)M * hc), h_init((size_t)M * hn);
    for (auto& v : h_y)    v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : h_inj)  v = f2bf(rndf(0.1f, 1.9f));
    for (auto& v : h_init) v = f2bf(rndf(-2.0f, 2.0f));

    auto h_ref = h_init;
    ref_hc_write(h_y, h_inj, h_ref, M, n, hc);

    DevBuf<uint16_t> d_y(h_y), d_inj(h_inj), d_h0(h_init), d_h1(h_init);
    for (int ch : { 0, 1 }) {
        RadTensor ts[3] = {
            mk_t(d_y.ptr, RAD_BF16, { M, n }),
            mk_t(d_inj.ptr, RAD_BF16, { M, hc }),
            mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_BF16, { M, hn }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
        if (ki->launch(&a, nullptr) != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch failed\n", tag, ch);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());
    const auto g0 = d_h0.to_host(), g1 = d_h1.to_host();
    const bool chain_exact = (g0 == g1);
    const bool ref_exact   = (g0 == h_ref);
    if (!chain_exact || !ref_exact) {
        std::fprintf(stderr, "FAIL [%s]: chain_exact=%d ref_exact=%d max_diff=%g\n",
                     tag, (int)chain_exact, (int)ref_exact, max_bf16_diff(g0, h_ref));
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d hc=%d bit_exact=1 chain_exact=1\n", tag, M, n, hc);
    }
}

void run_hc_read_case(const RadKernelInfo* ki, const char* tag,
                      int M, int n, int hc, int lowrank, int inject, int group, int rotate) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_h((size_t)M * hn);
    std::vector<float>    h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lowrank * hn), h_wu((size_t)hn * lowrank);
    std::vector<uint16_t> h_wi((size_t)hc * hn);
    for (auto& v : h_h)  v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_wn) v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd) v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu) v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi) v = f2bf(rndf(-0.15f, 0.15f));

    std::vector<uint16_t> ref_x, ref_inj;
    std::vector<int8_t> ref_q, ref_rq;
    std::vector<float> ref_s, ref_rs;
    ref_hc_read(h_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                ref_x, inject ? &ref_inj : nullptr,
                group ? &ref_q : nullptr, group ? &ref_s : nullptr,
                rotate ? &ref_rq : nullptr, rotate ? &ref_rs : nullptr,
                M, n, hc, lowrank, eps, wadd);

    DevBuf<uint16_t> d_h(h_h), d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
    DevBuf<float>    d_wn(h_wn);
    DevBuf<uint16_t> d_x0((size_t)M * n), d_x1((size_t)M * n);
    DevBuf<uint16_t> d_i0((size_t)M * hc), d_i1((size_t)M * hc);
    DevBuf<int8_t>   d_q0((size_t)M * n), d_q1((size_t)M * n);
    DevBuf<float>    d_s0((size_t)M * (n / 128)), d_s1((size_t)M * (n / 128));
    DevBuf<int8_t>   d_rq0((size_t)M * n), d_rq1((size_t)M * n);
    DevBuf<float>    d_rs0((size_t)M * (n / 128)), d_rs1((size_t)M * (n / 128));

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0 };
    const int64_t sb = ki->scratch(&a_sc);
    DevBuf<uint8_t> d_scratch((size_t)sb);

    for (int ch : { 0, 1 }) {
        RadTensor ts[11] = {
            mk_t(d_h.ptr, RAD_BF16, { M, hn }),
            mk_t(d_wn.ptr, RAD_F32, { hn }),
            mk_t(d_wd.ptr, RAD_BF16, { lowrank, hn }),
            mk_t(d_wu.ptr, RAD_BF16, { hn, lowrank }),
            inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
            mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { M, n }),
            inject ? mk_t(ch ? d_i1.ptr : d_i0.ptr, RAD_BF16, { M, hc }) : mk_none(),
            group  ? mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_I8, { M, n }) : mk_none(),
            group  ? mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, n / 128 }) : mk_none(),
            rotate ? mk_t(ch ? d_rq1.ptr : d_rq0.ptr, RAD_I8, { M, n }) : mk_none(),
            rotate ? mk_t(ch ? d_rs1.ptr : d_rs0.ptr, RAD_F32, { M, n / 128 }) : mk_none(),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
            RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd),
            RAD_INT("inject", inject), RAD_INT("group", group), RAD_INT("rotate", rotate),
            RAD_STR("mix", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 11, ps, 12, d_scratch.ptr, sb };
        const int rc = ki->launch(&a, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto x0 = d_x0.to_host(), x1 = d_x1.to_host();
    const bool chain_exact = (x0 == x1);
    const float dx = max_bf16_diff(x0, ref_x);
    float di = 0.0f;
    if (inject) {
        const auto i0 = d_i0.to_host(), i1 = d_i1.to_host();
        if (i0 != i1) { std::fprintf(stderr, "FAIL [%s]: inj chain mismatch\n", tag); ++g_fails; }
        di = max_bf16_diff(i0, ref_inj);
    }
    int q_bad = 0;
    if (group) {
        const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
        if (q0 != q1) ++q_bad;
        const auto s0 = d_s0.to_host();
        for (size_t i = 0; i < ref_s.size(); ++i)
            if (std::fabs(s0[i] - ref_s[i]) > 1e-3f) ++q_bad;
    }
    if (rotate) {
        const auto rq0 = d_rq0.to_host(), rq1 = d_rq1.to_host();
        if (rq0 != rq1) ++q_bad;
        const auto rs0 = d_rs0.to_host();
        for (size_t i = 0; i < ref_rs.size(); ++i)
            if (std::fabs(rs0[i] - ref_rs[i]) > 2e-2f) ++q_bad;
    }
    if (!chain_exact || dx > 2e-2f || di > 2e-2f || q_bad > 0) {
        std::fprintf(stderr, "FAIL [%s]: chain_exact=%d dx=%g di=%g q_bad=%d\n",
                     tag, (int)chain_exact, dx, di, q_bad);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d lr=%3d dx=%.5f di=%.5f chain_exact=1\n",
                    tag, M, n, lowrank, dx, di);
    }
}

void run_hc_write_read_case(const RadKernelInfo* ki, const char* tag,
                            int M, int n, int hc, int lowrank, int inject, int group, int rotate,
                            bool alias_inj = true) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_y((size_t)M * n), h_inj_in((size_t)M * hc), h_init((size_t)M * hn);
    std::vector<float>    h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lowrank * hn), h_wu((size_t)hn * lowrank), h_wi((size_t)hc * hn);
    for (auto& v : h_y)      v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_inj_in) v = f2bf(rndf(0.1f, 1.9f));
    for (auto& v : h_init)   v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_wn)     v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)     v = f2bf(rndf(-0.15f, 0.15f));

    auto ref_h = h_init;
    ref_hc_write(h_y, h_inj_in, ref_h, M, n, hc);
    std::vector<uint16_t> ref_x, ref_inj;
    ref_hc_read(ref_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                ref_x, inject ? &ref_inj : nullptr, nullptr, nullptr, nullptr, nullptr,
                M, n, hc, lowrank, eps, wadd);

    DevBuf<float>    d_wn(h_wn);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
    DevBuf<uint16_t> d_yx0(h_y), d_yx1(h_y);            /* aliased y == x */
    DevBuf<uint16_t> d_inj_in0(h_inj_in), d_inj_in1(h_inj_in);
    DevBuf<uint16_t> d_inj_out0((size_t)M * hc), d_inj_out1((size_t)M * hc);
    DevBuf<uint16_t> d_h0(h_init), d_h1(h_init);
    DevBuf<int8_t>   d_q0((size_t)M * n), d_rq0((size_t)M * n);
    DevBuf<float>    d_s0((size_t)M * (n / 128)), d_rs0((size_t)M * (n / 128));

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0 };
    const int64_t sb = ki->scratch(&a_sc);
    DevBuf<uint8_t> d_scratch((size_t)sb);

    for (int ch : { 0, 1 }) {
        uint16_t* pyx     = ch ? d_yx1.ptr      : d_yx0.ptr;
        uint16_t* pinj_in = ch ? d_inj_in1.ptr  : d_inj_in0.ptr;
        uint16_t* pinj_o  = alias_inj ? pinj_in : (ch ? d_inj_out1.ptr : d_inj_out0.ptr);
        uint16_t* ph      = ch ? d_h1.ptr       : d_h0.ptr;
        /* Stock v2.6.0 kRadSo_295 12-operand layout:
         * [0] h, [1] w, [2] mix_down, [3] mix_up, [4] inject_w?, [5] x (INOUT),
         * [6] inj?, [7] q?, [8] scale?, [9] rq?, [10] rscale?, [11] inj_prev. */
        RadTensor ts[12] = {
            mk_t(ph, RAD_BF16, { M, hn }),
            mk_t(d_wn.ptr, RAD_F32, { hn }),
            mk_t(d_wd.ptr, RAD_BF16, { lowrank, hn }),
            mk_t(d_wu.ptr, RAD_BF16, { hn, lowrank }),
            inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
            mk_t(pyx, RAD_BF16, { M, n }),
            inject ? mk_t(pinj_o, RAD_BF16, { M, hc }) : mk_none(),
            group  ? mk_t(d_q0.ptr, RAD_I8, { M, n }) : mk_none(),
            group  ? mk_t(d_s0.ptr, RAD_F32, { M, n / 128 }) : mk_none(),
            rotate ? mk_t(d_rq0.ptr, RAD_I8, { M, n }) : mk_none(),
            rotate ? mk_t(d_rs0.ptr, RAD_F32, { M, n / 128 }) : mk_none(),
            mk_t(pinj_in, RAD_BF16, { M, hc }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
            RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd),
            RAD_INT("inject", inject), RAD_INT("group", group), RAD_INT("rotate", rotate),
            RAD_STR("mix", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 12, ps, 12, d_scratch.ptr, sb };
        const int rc = ki->launch(&a, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto h0 = d_h0.to_host(), h1 = d_h1.to_host();
    const auto x0 = d_yx0.to_host(), x1 = d_yx1.to_host();
    const bool h_exact = (h0 == ref_h && h0 == h1);
    const bool chain_exact = (x0 == x1);
    const float dx = max_bf16_diff(x0, ref_x);
    float di = 0.0f;
    bool inj_chain = true;
    if (inject) {
        const auto i0 = alias_inj ? d_inj_in0.to_host() : d_inj_out0.to_host();
        const auto i1 = alias_inj ? d_inj_in1.to_host() : d_inj_out1.to_host();
        inj_chain = (i0 == i1);
        di = max_bf16_diff(i0, ref_inj);
    }
    if (!h_exact || !chain_exact || !inj_chain || dx > 2e-2f || di > 2e-2f) {
        std::fprintf(stderr, "FAIL [%s]: h_exact=%d chain_exact=%d inj_chain=%d dx=%g di=%g\n",
                     tag, (int)h_exact, (int)chain_exact, (int)inj_chain, dx, di);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d lr=%3d h_exact=1 dx=%.5f di=%.5f chain_exact=1\n",
                    tag, M, n, lowrank, dx, di);
    }
}

void run_gather_hc_cases(const RadKernelInfo* k_gw, const RadKernelInfo* k_gwr,
                         const char* tag, int M, int n, int hc, int top_k, int lowrank,
                         bool with_shared, int inject) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_ye((size_t)M * top_k * n), h_ew((size_t)M * top_k);
    std::vector<int32_t>  h_sorted((size_t)M * top_k);
    std::vector<uint16_t> h_sh((size_t)M * n), h_sg((size_t)M);
    std::vector<uint16_t> h_inj_in((size_t)M * hc), h_init((size_t)M * hn);
    std::vector<float>    h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lowrank * hn), h_wu((size_t)hn * lowrank), h_wi((size_t)hc * hn);

    for (auto& v : h_ye)     v = f2bf(rndf(-0.5f, 0.5f));
    for (auto& v : h_ew)     v = f2bf(rndf(0.05f, 0.35f));
    for (int i = 0; i < M * top_k; ++i) h_sorted[i] = i;
    /* Deterministic permutation + drop one slot if M*top_k > 4. */
    for (int i = M * top_k - 1; i > 0; --i) {
        const int j = (int)(rnd() % (uint32_t)(i + 1));
        std::swap(h_sorted[i], h_sorted[j]);
    }
    if (M * top_k > 4) h_sorted[0] = -1;

    for (auto& v : h_sh)     v = f2bf(rndf(-0.5f, 0.5f));
    for (auto& v : h_sg)     v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_inj_in) v = f2bf(rndf(0.1f, 1.9f));
    for (auto& v : h_init)   v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_wn)     v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)     v = f2bf(rndf(-0.15f, 0.15f));

    std::vector<uint16_t> ref_y;
    ref_moe_gather(h_ye, h_ew, h_sorted,
                   with_shared ? &h_sh : nullptr, with_shared ? &h_sg : nullptr,
                   with_shared, ref_y, M, n, top_k);
    auto ref_h = h_init;
    ref_hc_write(ref_y, h_inj_in, ref_h, M, n, hc);
    std::vector<uint16_t> ref_x, ref_inj;
    ref_hc_read(ref_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                ref_x, inject ? &ref_inj : nullptr, nullptr, nullptr, nullptr, nullptr,
                M, n, hc, lowrank, eps, wadd);

    DevBuf<uint16_t> d_ye(h_ye), d_ew(h_ew), d_sh(h_sh), d_sg(h_sg);
    DevBuf<int32_t>  d_sorted(h_sorted);
    DevBuf<float>    d_wn(h_wn);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);

    /* (a) gather_hc_write */
    if (k_gw) {
        DevBuf<uint16_t> d_y0((size_t)M * n), d_y1((size_t)M * n);
        DevBuf<uint16_t> d_inj(h_inj_in), d_h0(h_init), d_h1(h_init);
        for (int ch : { 0, 1 }) {
            RadTensor ts[8] = {
                mk_t(d_ye.ptr, RAD_BF16, { M * top_k, n }),
                mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
                mk_t(d_sorted.ptr, RAD_I32, { M * top_k }),
                with_shared ? mk_t(d_sh.ptr, RAD_BF16, { M, n }) : mk_none(),
                with_shared ? mk_t(d_sg.ptr, RAD_BF16, { M, 1 }) : mk_none(),
                mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { M, n }),
                mk_t(d_inj.ptr, RAD_BF16, { M, hc }),
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_BF16, { M, hn }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("top_k", top_k),
                RAD_STR("dtype", "bf16"), RAD_STR("act", with_shared ? "sigmoid" : "none"),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 8, ps, 7, nullptr, 0 };
            if (k_gw->launch(&a, nullptr) != RAD_OK) { ++g_fails; return; }
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto h0 = d_h0.to_host(), h1 = d_h1.to_host();
        const auto y0 = d_y0.to_host(), y1 = d_y1.to_host();
        if (h0 != ref_h || h0 != h1 || y0 != ref_y || y0 != y1) {
            std::fprintf(stderr, "FAIL [gw_%s]: h_diff=%g y_diff=%g\n",
                         tag, max_bf16_diff(h0, ref_h), max_bf16_diff(y0, ref_y));
            ++g_fails;
        } else {
            std::printf("  ok gw_%-33s M=%2d n=%4d k=%2d bit_exact=1 chain_exact=1\n",
                        tag, M, n, top_k);
        }
    }

    /* (b) gather_hc_write_read (with aliased y == x and inj_in == inj_out) */
    if (k_gwr) {
        DevBuf<uint16_t> d_yx0((size_t)M * n), d_yx1((size_t)M * n);
        DevBuf<uint16_t> d_inj0(h_inj_in), d_inj1(h_inj_in);
        DevBuf<uint16_t> d_h0(h_init), d_h1(h_init);
        RadParam ps_sc[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
        };
        RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0 };
        const int64_t sb = k_gwr->scratch(&a_sc);
        DevBuf<uint8_t> d_scratch((size_t)sb);

        for (int ch : { 0, 1 }) {
            uint16_t* pyx  = ch ? d_yx1.ptr  : d_yx0.ptr;
            uint16_t* pinj = ch ? d_inj1.ptr : d_inj0.ptr;
            uint16_t* ph   = ch ? d_h1.ptr   : d_h0.ptr;
            RadTensor ts[18] = {
                mk_t(d_ye.ptr, RAD_BF16, { M * top_k, n }),
                mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
                mk_t(d_sorted.ptr, RAD_I32, { M * top_k }),
                with_shared ? mk_t(d_sh.ptr, RAD_BF16, { M, n }) : mk_none(),
                with_shared ? mk_t(d_sg.ptr, RAD_BF16, { M, 1 }) : mk_none(),
                mk_t(pyx, RAD_BF16, { M, n }),
                mk_t(pinj, RAD_BF16, { M, hc }),
                mk_t(ph, RAD_BF16, { M, hn }),
                mk_t(d_wn.ptr, RAD_F32, { hn }),
                mk_t(d_wd.ptr, RAD_BF16, { lowrank, hn }),
                mk_t(d_wu.ptr, RAD_BF16, { hn, lowrank }),
                inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
                mk_t(pyx, RAD_BF16, { M, n }),
                inject ? mk_t(pinj, RAD_BF16, { M, hc }) : mk_none(),
                mk_none(), mk_none(), mk_none(), mk_none(),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("top_k", top_k),
                RAD_INT("lowrank", lowrank), RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                RAD_STR("act", with_shared ? "sigmoid" : "none"), RAD_F64("wadd", wadd),
                RAD_INT("inject", inject), RAD_INT("group", 0), RAD_INT("rotate", 0),
                RAD_STR("mix", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 18, ps, 14, d_scratch.ptr, sb };
            if (k_gwr->launch(&a, nullptr) != RAD_OK) { ++g_fails; return; }
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto h0 = d_h0.to_host(), h1 = d_h1.to_host();
        const auto x0 = d_yx0.to_host(), x1 = d_yx1.to_host();
        const float dx = max_bf16_diff(x0, ref_x);
        if (h0 != ref_h || h0 != h1 || x0 != x1 || dx > 2e-2f) {
            std::fprintf(stderr, "FAIL [gwr_%s]: h_ok=%d chain_ok=%d dx=%g\n",
                         tag, (int)(h0 == ref_h && h0 == h1), (int)(x0 == x1), dx);
            ++g_fails;
        } else {
            std::printf("  ok gwr_%-32s M=%2d n=%4d k=%2d h_exact=1 dx=%.5f chain_exact=1\n",
                        tag, M, n, top_k, dx);
        }
    }
}


void run_ar_hc_write_read_case(const RadKernelInfo* ki, const char* tag,
                               long long tp_group, int M, int n, int hc, int lowrank, int inject) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_y0((size_t)M * n), h_y1((size_t)M * n);
    std::vector<uint16_t> h_inj_in((size_t)M * hc), h_init((size_t)M * hn);
    std::vector<float>    h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lowrank * hn), h_wu((size_t)hn * lowrank), h_wi((size_t)hc * hn);
    for (auto& v : h_y0)     v = f2bf(rndf(-0.75f, 0.75f));
    for (auto& v : h_y1)     v = f2bf(rndf(-0.75f, 0.75f));
    for (auto& v : h_inj_in) v = f2bf(rndf(0.1f, 1.9f));
    for (auto& v : h_init)   v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_wn)     v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)     v = f2bf(rndf(-0.15f, 0.15f));

    std::vector<uint16_t> ref_ysum((size_t)M * n);
    for (size_t i = 0; i < ref_ysum.size(); ++i)
        ref_ysum[i] = f2bf(bf2f(h_y0[i]) + bf2f(h_y1[i]));
    auto ref_h = h_init;
    ref_hc_write(ref_ysum, h_inj_in, ref_h, M, n, hc);
    std::vector<uint16_t> ref_x, ref_inj;
    ref_hc_read(ref_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                ref_x, inject ? &ref_inj : nullptr, nullptr, nullptr, nullptr, nullptr,
                M, n, hc, lowrank, eps, wadd);

    RadParam ps_init[] = {
        RAD_RANGE("M", 1, M), RAD_INT("n", n), RAD_INT("world_size", 2),
        RAD_INT("wire", 0), RAD_INT("tp_group", tp_group),
    };
    void* inst[2] = { nullptr, nullptr };
    int rc_init[2] = { 0, 0 };
    std::thread t_init[2];
    for (int r = 0; r < 2; ++r) {
        t_init[r] = std::thread([&, r]() {
            rc_init[r] = ki->init(ps_init, 5, r, 2, &inst[r]);
        });
    }
    t_init[0].join();
    t_init[1].join();
    if (rc_init[0] != RAD_OK || rc_init[1] != RAD_OK || !inst[0] || !inst[1]) {
        std::fprintf(stderr, "FAIL [%s]: init rc=(%d,%d)\n", tag, rc_init[0], rc_init[1]);
        ++g_fails;
        if (inst[0]) ki->fini(inst[0]);
        if (inst[1]) ki->fini(inst[1]);
        return;
    }

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0 };
    const int64_t sb = ki->scratch(&a_sc);

    DevBuf<float>    d_wn(h_wn);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi), d_inj_in(h_inj_in);
    DevBuf<uint16_t> d_y[2][2] = { { DevBuf<uint16_t>(h_y0), DevBuf<uint16_t>(h_y0) },
                                   { DevBuf<uint16_t>(h_y1), DevBuf<uint16_t>(h_y1) } };
    DevBuf<uint16_t> d_h[2][2] = { { DevBuf<uint16_t>(h_init), DevBuf<uint16_t>(h_init) },
                                   { DevBuf<uint16_t>(h_init), DevBuf<uint16_t>(h_init) } };
    DevBuf<uint16_t> d_x[2][2] = { { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
                                   { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) } };
    DevBuf<uint16_t> d_io[2][2] = { { DevBuf<uint16_t>((size_t)M * hc), DevBuf<uint16_t>((size_t)M * hc) },
                                    { DevBuf<uint16_t>((size_t)M * hc), DevBuf<uint16_t>((size_t)M * hc) } };
    DevBuf<uint8_t>  d_sc[2] = { DevBuf<uint8_t>((size_t)sb), DevBuf<uint8_t>((size_t)sb) };

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    for (int ch : { 0, 1 }) {
        int rc_run[2] = { 0, 0 };
        std::thread tr[2];
        for (int r = 0; r < 2; ++r) {
            tr[r] = std::thread([&, r, ch]() {
                RadTensor ts[13] = {
                    mk_t(d_y[r][ch].ptr, RAD_BF16, { M, n }),
                    mk_t(d_inj_in.ptr, RAD_BF16, { M, hc }),
                    mk_t(d_h[r][ch].ptr, RAD_BF16, { M, hn }),
                    mk_t(d_wn.ptr, RAD_F32, { hn }),
                    mk_t(d_wd.ptr, RAD_BF16, { lowrank, hn }),
                    mk_t(d_wu.ptr, RAD_BF16, { hn, lowrank }),
                    inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
                    mk_t(d_x[r][ch].ptr, RAD_BF16, { M, n }),
                    inject ? mk_t(d_io[r][ch].ptr, RAD_BF16, { M, hc }) : mk_none(),
                    mk_none(), mk_none(), mk_none(), mk_none(),
                };
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lowrank),
                    RAD_INT("world_size", 2), RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                    RAD_INT("wire", 0), RAD_F64("wadd", wadd), RAD_INT("inject", inject),
                    RAD_INT("group", 0), RAD_INT("rotate", 0), RAD_STR("mix", "bf16"),
                    RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 13, ps, 14, d_sc[r].ptr, sb, inst[r] };
                rc_run[r] = ki->launch(&a, (RadStream)st[r]);
            });
        }
        tr[0].join();
        tr[1].join();
        HIPCHECK(hipStreamSynchronize(st[0]));
        HIPCHECK(hipStreamSynchronize(st[1]));
        if (rc_run[0] != RAD_OK || rc_run[1] != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=(%d,%d)\n", tag, ch, rc_run[0], rc_run[1]);
            ++g_fails;
            break;
        }
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    ki->fini(inst[0]);
    ki->fini(inst[1]);

    const auto h0 = d_h[0][0].to_host(), h1 = d_h[0][1].to_host(), hr1 = d_h[1][0].to_host();
    const auto x0 = d_x[0][0].to_host(), x1 = d_x[0][1].to_host(), xr1 = d_x[1][0].to_host();
    const bool h_exact = (h0 == ref_h && h0 == h1 && h0 == hr1);
    const bool ch_eq   = (x0 == x1);
    const bool rk_eq   = (x0 == xr1);
    const bool chain_exact = (ch_eq && rk_eq);
    const float dx = max_bf16_diff(x0, ref_x);
    if (!h_exact || !chain_exact || dx > 2e-2f) {
        std::fprintf(stderr, "FAIL [%s]: h_exact=%d chain_exact=%d (ch=%d rk=%d) dx=%g\n",
                     tag, (int)h_exact, (int)chain_exact, (int)ch_eq, (int)rk_eq, dx);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d lr=%3d h_exact=1 dx=%.5f chain_exact=1\n",
                    tag, M, n, lowrank, dx);
    }
}

/* ------------------------------------------------------------------ f32 router GPU tests */

void ref_router_topk_f32(const std::vector<float>& lg, int M, int ne, int top_k, int norm,
                         std::vector<int32_t>& ids, std::vector<uint16_t>& ew) {
    ids.assign((size_t)M * (size_t)top_k, -1);
    ew.assign((size_t)M * (size_t)top_k, 0);
    for (int m = 0; m < M; ++m) {
        const float* row = lg.data() + (size_t)m * (size_t)ne;
        float mx = -INFINITY;
        for (int e = 0; e < ne; ++e) {
            if (!std::isnan(row[e]) && row[e] > mx) mx = row[e];
        }
        float sum = 0.0f;
        for (int e = 0; e < ne; ++e) {
            if (!std::isnan(row[e])) sum += std::exp(row[e] - mx);
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        std::vector<int> used(ne, 0);
        std::vector<float> p_sel;
        std::vector<uint16_t> pb_sel;
        for (int r = 0; r < top_k; ++r) {
            int best_e = -1;
            float best_v = -INFINITY;
            for (int e = 0; e < ne; ++e) {
                if (used[e] || std::isnan(row[e])) continue;
                if (best_e < 0 || row[e] > best_v) {
                    best_e = e;
                    best_v = row[e];
                }
            }
            if (best_e < 0) break;
            used[best_e] = 1;
            const float p = std::exp(best_v - mx) * inv;
            ids[(size_t)m * (size_t)top_k + (size_t)r] = best_e;
            p_sel.push_back(p);
            pb_sel.push_back(f2bf(p));
        }
        float wsum = 0.0f;
        for (float p : p_sel) wsum += p;
        for (size_t r = 0; r < p_sel.size(); ++r) {
            ew[(size_t)m * (size_t)top_k + r] =
                (norm && wsum > 0.0f) ? f2bf(bf2f(pb_sel[r]) * (1.0f / wsum)) : pb_sel[r];
        }
    }
}

void ref_moe_scatter(const std::vector<int32_t>& ids, int M, int top_k, int n_local, int base,
                     const std::vector<int>& prot,
                     std::vector<int32_t>& sorted, std::vector<int32_t>& off,
                     std::vector<int32_t>& cnt) {
    auto place = [&](int e) -> int {
        int below = 0;
        for (size_t j = 0; j < prot.size(); ++j) {
            if (prot[j] == e) return n_local - (int)prot.size() + (int)j;
            if (prot[j] < e) ++below;
        }
        return e - below;
    };
    const int T = M * top_k;
    cnt.assign((size_t)n_local, 0);
    std::vector<int> slot_e((size_t)T, -1);
    for (int i = 0; i < T; ++i) {
        const int l = ids[(size_t)i] - base;
        if (l >= 0 && l < n_local) {
            const int p = place(l);
            slot_e[(size_t)i] = p;
            ++cnt[(size_t)p];
        }
    }
    off.assign((size_t)n_local + 1, 0);
    for (int e = 0; e < n_local; ++e) off[(size_t)e + 1] = off[(size_t)e] + cnt[(size_t)e];
    sorted.assign((size_t)T, -1);
    std::vector<int32_t> cur = off;
    for (int i = 0; i < T; ++i) {
        const int p = slot_e[(size_t)i];
        if (p >= 0) sorted[(size_t)cur[(size_t)p]++] = i;
    }
}

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    auto to_ord = [](uint16_t h) -> int32_t {
        if (h == 0x8000u) h = 0u;
        return (h & 0x8000u) ? -(int32_t)(h & 0x7fffu) : (int32_t)h;
    };
    const int32_t d = to_ord(a) - to_ord(b);
    return d < 0 ? -d : d;
}

void run_router_topk_f32_case(const RadKernelInfo* k_rt, const char* tag,
                              int M, int ne, int top_k, int norm, bool bf16_collide) {
    std::vector<float> h_lg((size_t)M * (size_t)ne);
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < ne; ++e) {
            if (bf16_collide) {
                /* Values around 1.0 that all round to the same bf16 (1.0f = 0x3f80) but have
                 * distinct f32 order, plus exact ties on row 0 (experts 3 and 7). */
                float v = 1.0f + 1.0e-5f * (float)((e * 37 + m * 13) % ne);
                if (m == 0 && (e == 3 || e == 7)) v = 1.0035f;
                h_lg[(size_t)m * (size_t)ne + (size_t)e] = v;
            } else {
                h_lg[(size_t)m * (size_t)ne + (size_t)e] = rndf(-3.0f, 3.0f);
            }
        }
    }
    std::vector<int32_t> ref_ids;
    std::vector<uint16_t> ref_ew;
    ref_router_topk_f32(h_lg, M, ne, top_k, norm, ref_ids, ref_ew);

    DevBuf<float> d_lg(h_lg);
    DevBuf<int32_t> d_ids0((size_t)M * (size_t)top_k), d_ids1((size_t)M * (size_t)top_k);
    DevBuf<uint16_t> d_ew0((size_t)M * (size_t)top_k), d_ew1((size_t)M * (size_t)top_k);

    auto run_one = [&](int chain_v, DevBuf<int32_t>& d_ids, DevBuf<uint16_t>& d_ew) -> int {
        RadTensor ts[3] = {
            mk_t(d_lg.ptr, RAD_F32, { M, ne }),
            mk_t(d_ids.ptr, RAD_I32, { M, top_k }),
            mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
        };
        RadParam ps[6] = {
            RAD_INT("M", M), RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_INT("norm", norm), RAD_STR("dtype", "f32"), RAD_INT("chain", chain_v),
        };
        RadArgs a{ ts, 3, ps, 6, nullptr, 0 };
        const int rc = k_rt->launch(&a, nullptr);
        HIPCHECK(hipDeviceSynchronize());
        return rc;
    };
    const int rc0 = run_one(0, d_ids0, d_ew0);
    const int rc1 = run_one(1, d_ids1, d_ew1);
    const auto g_ids0 = d_ids0.to_host(), g_ids1 = d_ids1.to_host();
    const auto g_ew0 = d_ew0.to_host(), g_ew1 = d_ew1.to_host();

    int max_ulp = 0;
    for (size_t i = 0; i < ref_ew.size(); ++i)
        max_ulp = std::max(max_ulp, bf16_ulp_diff(g_ew0[i], ref_ew[i]));
    const bool ids_ok = (g_ids0 == ref_ids);
    const bool ch_ok  = (g_ids0 == g_ids1 && g_ew0 == g_ew1);
    const bool ok = (rc0 == RAD_OK && rc1 == RAD_OK && ids_ok && max_ulp <= 1 && ch_ok);
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s]: rc0=%d rc1=%d ids_ok=%d max_ulp=%d ch_ok=%d\n",
                     tag, rc0, rc1, (int)ids_ok, max_ulp, (int)ch_ok);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%3d ne=%3d k=%2d norm=%d ids_exact=1 max_ulp=%d chain_exact=1\n",
                    tag, M, ne, top_k, norm, max_ulp);
    }
}

void run_router_topk_scatter_f32_case(const RadKernelInfo* k_rts, const char* tag,
                                      int M, int ne, int n_local, int base, int top_k, int norm,
                                      const char* prot_str, const std::vector<int>& prot) {
    std::vector<float> h_lg((size_t)M * (size_t)ne);
    for (int m = 0; m < M; ++m)
        for (int e = 0; e < ne; ++e)
            h_lg[(size_t)m * (size_t)ne + (size_t)e] = rndf(-2.5f, 2.5f);

    std::vector<int32_t> ref_ids, ref_sorted, ref_off, ref_cnt;
    std::vector<uint16_t> ref_ew;
    ref_router_topk_f32(h_lg, M, ne, top_k, norm, ref_ids, ref_ew);
    ref_moe_scatter(ref_ids, M, top_k, n_local, base, prot, ref_sorted, ref_off, ref_cnt);

    const int T = M * top_k;
    DevBuf<float> d_lg(h_lg);
    DevBuf<int32_t> d_ids0((size_t)T), d_ids1((size_t)T);
    DevBuf<uint16_t> d_ew0((size_t)T), d_ew1((size_t)T);
    DevBuf<int32_t> d_s0((size_t)T), d_s1((size_t)T);
    DevBuf<int32_t> d_o0((size_t)n_local + 1), d_o1((size_t)n_local + 1);
    DevBuf<int32_t> d_c0((size_t)n_local), d_c1((size_t)n_local);

    auto run_one = [&](int chain_v, DevBuf<int32_t>& d_ids, DevBuf<uint16_t>& d_ew,
                       DevBuf<int32_t>& d_s, DevBuf<int32_t>& d_o, DevBuf<int32_t>& d_c) -> int {
        RadTensor ts[6] = {
            mk_t(d_lg.ptr, RAD_F32, { M, ne }),
            mk_t(d_ids.ptr, RAD_I32, { M, top_k }),
            mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
            mk_t(d_s.ptr, RAD_I32, { T }),
            mk_t(d_o.ptr, RAD_I32, { n_local + 1 }),
            mk_t(d_c.ptr, RAD_I32, { n_local }),
        };
        std::vector<RadParam> ps = {
            RAD_INT("M", M), RAD_INT("n_expert", ne), RAD_INT("n_local", n_local),
            RAD_INT("top_k", top_k), RAD_INT("norm", norm), RAD_STR("dtype", "f32"),
            RAD_INT("expert_base", base), RAD_INT("chain", chain_v),
        };
        if (prot_str && prot_str[0]) ps.push_back(RAD_STR("protect", prot_str));
        RadArgs a{ ts, 6, ps.data(), (int)ps.size(), nullptr, 0 };
        const int rc = k_rts->launch(&a, nullptr);
        HIPCHECK(hipDeviceSynchronize());
        return rc;
    };

    const int rc0 = run_one(0, d_ids0, d_ew0, d_s0, d_o0, d_c0);
    const int rc1 = run_one(1, d_ids1, d_ew1, d_s1, d_o1, d_c1);
    const auto g_ids0 = d_ids0.to_host(), g_ids1 = d_ids1.to_host();
    const auto g_ew0 = d_ew0.to_host(), g_ew1 = d_ew1.to_host();
    const auto g_s0 = d_s0.to_host(), g_s1 = d_s1.to_host();
    const auto g_o0 = d_o0.to_host(), g_o1 = d_o1.to_host();
    const auto g_c0 = d_c0.to_host(), g_c1 = d_c1.to_host();

    int max_ulp = 0;
    for (size_t i = 0; i < ref_ew.size(); ++i)
        max_ulp = std::max(max_ulp, bf16_ulp_diff(g_ew0[i], ref_ew[i]));
    const bool exact = (g_ids0 == ref_ids && g_s0 == ref_sorted && g_o0 == ref_off && g_c0 == ref_cnt);
    const bool ch_ok = (g_ids0 == g_ids1 && g_ew0 == g_ew1 && g_s0 == g_s1 && g_o0 == g_o1 && g_c0 == g_c1);
    const bool ok = (rc0 == RAD_OK && rc1 == RAD_OK && exact && max_ulp <= 1 && ch_ok);
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s]: rc0=%d rc1=%d exact=%d max_ulp=%d ch_ok=%d\n",
                     tag, rc0, rc1, (int)exact, max_ulp, (int)ch_ok);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d ne=%3d nl=%3d k=%2d exact=1 max_ulp=%d chain_exact=1\n",
                    tag, M, ne, n_local, top_k, max_ulp);
    }
}

void run_router_gemm_topk_scatter_f32_case(const RadKernelInfo* k_rgts, const RadKernelInfo* k_rts,
                                           const char* tag, int M, int K, int ne, int n_local,
                                           int base, int top_k, int norm, bool with_gate,
                                           const char* prot_str) {
    std::vector<uint16_t> h_a((size_t)M * (size_t)K);
    std::vector<uint16_t> h_b((size_t)ne * (size_t)K);
    std::vector<uint16_t> h_gb((size_t)K);
    const float sc = 1.0f / std::sqrt((float)K);
    for (auto& v : h_a)  v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_b)  v = f2bf(rndf(-sc, sc));
    for (auto& v : h_gb) v = f2bf(rndf(-sc, sc));

    std::vector<float> ref_lg((size_t)M * (size_t)ne, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < ne; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += bf2f(h_a[(size_t)m * (size_t)K + (size_t)k]) *
                       bf2f(h_b[(size_t)n * (size_t)K + (size_t)k]);
            ref_lg[(size_t)m * (size_t)ne + (size_t)n] = acc;
        }
    }
    std::vector<float> ref_gate((size_t)M, 0.0f);
    if (with_gate) {
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += bf2f(h_a[(size_t)m * (size_t)K + (size_t)k]) * bf2f(h_gb[(size_t)k]);
            ref_gate[(size_t)m] = acc;
        }
    }

    const int T = M * top_k;
    DevBuf<uint16_t> d_a(h_a), d_b(h_b), d_gb(h_gb);
    DevBuf<float> d_lg0((size_t)M * (size_t)ne), d_lg1((size_t)M * (size_t)ne);
    DevBuf<int32_t> d_ids0((size_t)T), d_ids1((size_t)T), d_ids_rts((size_t)T);
    DevBuf<uint16_t> d_ew0((size_t)T), d_ew1((size_t)T), d_ew_rts((size_t)T);
    DevBuf<int32_t> d_s0((size_t)T), d_s1((size_t)T), d_s_rts((size_t)T);
    DevBuf<int32_t> d_o0((size_t)n_local + 1), d_o1((size_t)n_local + 1), d_o_rts((size_t)n_local + 1);
    DevBuf<int32_t> d_c0((size_t)n_local), d_c1((size_t)n_local), d_c_rts((size_t)n_local);
    DevBuf<uint16_t> d_gate0((size_t)M), d_gate1((size_t)M);

    void* inst = nullptr;
    const int irc = k_rgts->init(nullptr, 0, 0, 1, &inst);
    check(irc == RAD_OK && inst != nullptr, "router_gemm_topk_scatter_f32 init");
    if (irc != RAD_OK || !inst) return;

    auto run_one = [&](int chain_v, DevBuf<float>& d_lg, DevBuf<int32_t>& d_ids,
                       DevBuf<uint16_t>& d_ew, DevBuf<int32_t>& d_s, DevBuf<int32_t>& d_o,
                       DevBuf<int32_t>& d_c, DevBuf<uint16_t>& d_gate) -> int {
        RadTensor empty{};
        RadTensor ts[10] = {
            mk_t(d_a.ptr, RAD_BF16, { M, K }),
            mk_t(d_b.ptr, RAD_BF16, { ne, K }),
            with_gate ? mk_t(d_gb.ptr, RAD_BF16, { 1, K }) : empty,
            mk_t(d_lg.ptr, RAD_F32, { M, ne }),
            mk_t(d_ids.ptr, RAD_I32, { M, top_k }),
            mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
            mk_t(d_s.ptr, RAD_I32, { T }),
            mk_t(d_o.ptr, RAD_I32, { n_local + 1 }),
            mk_t(d_c.ptr, RAD_I32, { n_local }),
            with_gate ? mk_t(d_gate.ptr, RAD_BF16, { M, 1 }) : empty,
        };
        std::vector<RadParam> ps = {
            RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", ne), RAD_INT("n_local", n_local),
            RAD_INT("top_k", top_k), RAD_INT("norm", norm), RAD_STR("dtype", "f32"),
            RAD_INT("expert_base", base), RAD_INT("chain", chain_v),
        };
        if (prot_str && prot_str[0]) ps.push_back(RAD_STR("protect", prot_str));
        RadArgs a{ ts, 10, ps.data(), (int)ps.size(), nullptr, 0 };
        a.instance = inst;
        const int rc = k_rgts->launch(&a, nullptr);
        HIPCHECK(hipDeviceSynchronize());
        return rc;
    };

    const int rc0 = run_one(0, d_lg0, d_ids0, d_ew0, d_s0, d_o0, d_c0, d_gate0);
    /* Run a second time on the same instance (chain=1) to verify counter reset + chain parity. */
    const int rc1 = run_one(1, d_lg1, d_ids1, d_ew1, d_s1, d_o1, d_c1, d_gate1);
    k_rgts->fini(inst);

    /* Cross-check selection+sort bit-for-bit against router_topk_scatter_f32 on the same logits. */
    int rc_rts = RAD_OK;
    if (k_rts) {
        RadTensor ts[6] = {
            mk_t(d_lg0.ptr, RAD_F32, { M, ne }),
            mk_t(d_ids_rts.ptr, RAD_I32, { M, top_k }),
            mk_t(d_ew_rts.ptr, RAD_BF16, { M, top_k }),
            mk_t(d_s_rts.ptr, RAD_I32, { T }),
            mk_t(d_o_rts.ptr, RAD_I32, { n_local + 1 }),
            mk_t(d_c_rts.ptr, RAD_I32, { n_local }),
        };
        std::vector<RadParam> ps = {
            RAD_INT("M", M), RAD_INT("n_expert", ne), RAD_INT("n_local", n_local),
            RAD_INT("top_k", top_k), RAD_INT("norm", norm), RAD_STR("dtype", "f32"),
            RAD_INT("expert_base", base),
        };
        if (prot_str && prot_str[0]) ps.push_back(RAD_STR("protect", prot_str));
        RadArgs a{ ts, 6, ps.data(), (int)ps.size(), nullptr, 0 };
        rc_rts = k_rts->launch(&a, nullptr);
        HIPCHECK(hipDeviceSynchronize());
    }

    const auto g_lg0 = d_lg0.to_host(), g_lg1 = d_lg1.to_host();
    const auto g_ids0 = d_ids0.to_host(), g_ids1 = d_ids1.to_host(), g_ids_r = d_ids_rts.to_host();
    const auto g_ew0 = d_ew0.to_host(), g_ew1 = d_ew1.to_host(), g_ew_r = d_ew_rts.to_host();
    const auto g_s0 = d_s0.to_host(), g_s1 = d_s1.to_host(), g_s_r = d_s_rts.to_host();
    const auto g_o0 = d_o0.to_host(), g_o1 = d_o1.to_host(), g_o_r = d_o_rts.to_host();
    const auto g_c0 = d_c0.to_host(), g_c1 = d_c1.to_host(), g_c_r = d_c_rts.to_host();
    const auto g_gt0 = d_gate0.to_host(), g_gt1 = d_gate1.to_host();

    float max_dlg = 0.0f;
    for (size_t i = 0; i < ref_lg.size(); ++i)
        max_dlg = std::max(max_dlg, std::fabs(g_lg0[i] - ref_lg[i]));
    float max_dgt = 0.0f;
    if (with_gate) {
        for (int m = 0; m < M; ++m)
            max_dgt = std::max(max_dgt, std::fabs(bf2f(g_gt0[(size_t)m]) - ref_gate[(size_t)m]));
    }
    const bool rts_eq = !k_rts || (rc_rts == RAD_OK && g_ids0 == g_ids_r && g_ew0 == g_ew_r &&
                                   g_s0 == g_s_r && g_o0 == g_o_r && g_c0 == g_c_r);
    const bool ch_ok = (g_lg0 == g_lg1 && g_ids0 == g_ids1 && g_ew0 == g_ew1 &&
                        g_s0 == g_s1 && g_o0 == g_o1 && g_c0 == g_c1 &&
                        (!with_gate || g_gt0 == g_gt1));
    const bool ok = (rc0 == RAD_OK && rc1 == RAD_OK && max_dlg < 1e-3f &&
                     (!with_gate || max_dgt < 2e-2f) && rts_eq && ch_ok);
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s]: rc0=%d rc1=%d max_dlg=%g max_dgt=%g rts_eq=%d ch_ok=%d\n",
                     tag, rc0, rc1, max_dlg, max_dgt, (int)rts_eq, (int)ch_ok);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d K=%4d ne=%3d gate=%d dlg=%.2e rts_exact=1 chain_exact=1\n",
                    tag, M, K, ne, (int)with_gate, max_dlg);
    }
}

void test_router_f32_refusals(const RadKernelInfo* k_rt, const RadKernelInfo* k_rts,
                              const RadKernelInfo* k_rgts) {
    DevBuf<uint16_t> d_bf16(256);
    DevBuf<float> d_f32(256);
    DevBuf<int32_t> d_i32(256);

    /* router_topk_f32 refuses BF16 logits. */
    {
        RadTensor ts[3] = {
            mk_t(d_bf16.ptr, RAD_BF16, { 1, 16 }),
            mk_t(d_i32.ptr, RAD_I32, { 1, 4 }),
            mk_t(d_bf16.ptr, RAD_BF16, { 1, 4 }),
        };
        RadParam ps[5] = {
            RAD_INT("M", 1), RAD_INT("n_expert", 16), RAD_INT("top_k", 4),
            RAD_INT("norm", 1), RAD_STR("dtype", "f32"),
        };
        RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
        check(k_rt->launch(&a, nullptr) == RAD_E_DTYPE, "router_topk_f32 refuses bf16 logits");
    }

    /* router_topk_scatter_f32 refuses M * top_k > 1024. */
    {
        RadTensor ts[6] = {
            mk_t(d_f32.ptr, RAD_F32, { 129, 16 }),
            mk_t(d_i32.ptr, RAD_I32, { 129, 8 }),
            mk_t(d_bf16.ptr, RAD_BF16, { 129, 8 }),
            mk_t(d_i32.ptr, RAD_I32, { 129 * 8 }),
            mk_t(d_i32.ptr, RAD_I32, { 17 }),
            mk_t(d_i32.ptr, RAD_I32, { 16 }),
        };
        RadParam ps[6] = {
            RAD_INT("M", 129), RAD_INT("n_expert", 16), RAD_INT("n_local", 16),
            RAD_INT("top_k", 8), RAD_INT("norm", 1), RAD_STR("dtype", "f32"),
        };
        RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
        check(k_rts->launch(&a, nullptr) == RAD_E_SHAPE, "router_topk_scatter_f32 refuses M*top_k>1024");
    }

    /* router_gemm_topk_scatter_f32 refuses null instance. */
    {
        RadTensor empty{};
        RadTensor ts[10] = {
            mk_t(d_bf16.ptr, RAD_BF16, { 1, 16 }),
            mk_t(d_bf16.ptr, RAD_BF16, { 16, 16 }),
            empty,
            mk_t(d_f32.ptr, RAD_F32, { 1, 16 }),
            mk_t(d_i32.ptr, RAD_I32, { 1, 4 }),
            mk_t(d_bf16.ptr, RAD_BF16, { 1, 4 }),
            mk_t(d_i32.ptr, RAD_I32, { 4 }),
            mk_t(d_i32.ptr, RAD_I32, { 17 }),
            mk_t(d_i32.ptr, RAD_I32, { 16 }),
            empty,
        };
        RadParam ps[7] = {
            RAD_INT("M", 1), RAD_INT("K", 16), RAD_INT("n_expert", 16), RAD_INT("n_local", 16),
            RAD_INT("top_k", 4), RAD_INT("norm", 1), RAD_STR("dtype", "f32"),
        };
        RadArgs a{ ts, 10, ps, 7, nullptr, 0 };
        check(k_rgts->launch(&a, nullptr) == RAD_E_STATE,
              "router_gemm_topk_scatter_f32 refuses null instance");
    }
}

/* ============================================================ 5. f32 residual HC, junctions & PLE */

void ref_hc_read_f32(
    const std::vector<float>& h, const std::vector<float>& wn,
    const std::vector<uint16_t>& wd, const std::vector<uint16_t>& wu,
    const std::vector<uint16_t>* wi,
    std::vector<uint16_t>& x_out, std::vector<float>* inj_out,
    int M, int n, int hc, int lr, float eps, float wadd) {
    const int hn = hc * n;
    x_out.assign((size_t)M * n, 0);
    if (inj_out) inj_out->assign((size_t)M * hc, 0.0f);
    std::vector<double> N((size_t)hn);
    std::vector<double> d((size_t)lr);
    for (int r = 0; r < M; ++r) {
        const float* hr = h.data() + (size_t)r * hn;
        for (int c = 0; c < hc; ++c) {
            double ss = 0.0;
            for (int i = 0; i < n; ++i) {
                const double v = (double)hr[(size_t)c * n + i];
                ss += v * v;
            }
            const double sc = 1.0 / std::sqrt(ss / (double)n + (double)eps);
            for (int i = 0; i < n; ++i) {
                const int j = c * n + i;
                N[(size_t)j] = (double)hr[j] * sc * ((double)wn[j] + (double)wadd);
            }
        }
        for (int k = 0; k < lr; ++k) {
            double acc = 0.0;
            const uint16_t* wr = wd.data() + (size_t)k * hn;
            for (int j = 0; j < hn; ++j) acc += N[(size_t)j] * (double)bf2f(wr[j]);
            const double a = acc / (double)hc;
            d[(size_t)k] = a / (1.0 + std::exp(-a));
        }
        if (wi && inj_out) {
            for (int c = 0; c < hc; ++c) {
                double acc = 0.0;
                const uint16_t* wr = wi->data() + (size_t)c * hn;
                for (int j = 0; j < hn; ++j) acc += N[(size_t)j] * (double)bf2f(wr[j]);
                (*inj_out)[(size_t)r * hc + c] = (float)(2.0 / (1.0 + std::exp(-(acc / (double)hc))));
            }
        }
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int c = 0; c < hc; ++c) {
                const int j = c * n + i;
                double acc = 0.0;
                const uint16_t* wr = wu.data() + (size_t)j * lr;
                for (int k = 0; k < lr; ++k) acc += d[(size_t)k] * (double)bf2f(wr[k]);
                const double g = 1.0 / (1.0 + std::exp(-acc));
                sum += g * N[(size_t)j];
            }
            x_out[(size_t)r * n + i] = f2bf((float)(sum / (double)hc));
        }
    }
}

float max_f32_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

void run_hc_enter_write_f32_cases(const RadKernelInfo* k_enter, const RadKernelInfo* k_write) {
    for (int M : { 1, 8, 37 }) {
        const int n = 2048, hc = 4, hn = hc * n;
        std::vector<uint16_t> h_x((size_t)M * n), h_y((size_t)M * n);
        std::vector<float>    h_inj((size_t)M * hc);
        for (auto& v : h_x)   v = f2bf(rndf(-1.5f, 1.5f));
        for (auto& v : h_y)   v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : h_inj) v = rndf(0.1f, 1.9f);

        std::vector<float> ref_h((size_t)M * hn);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < hc; ++c)
                for (int i = 0; i < n; ++i)
                    ref_h[(size_t)r * hn + (size_t)c * n + i] = bf2f(h_x[(size_t)r * n + i]);

        DevBuf<uint16_t> d_x(h_x), d_y(h_y);
        DevBuf<float>    d_inj(h_inj), d_h0((size_t)M * hn), d_h1((size_t)M * hn);
        for (int ch : { 0, 1 }) {
            RadTensor ts[2] = {
                mk_t(d_x.ptr, RAD_BF16, { M, n }),
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_F32, { M, hn }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_STR("dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 2, ps, 5, nullptr, 0, nullptr };
            check(k_enter->launch(&a, nullptr) == RAD_OK, "hc_enter_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto e0 = d_h0.to_host(), e1 = d_h1.to_host();
        check(e0 == ref_h && e0 == e1, "hc_enter_f32 exact parity & chain=0/1");

        std::vector<float> ref_hw = ref_h;
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < hc; ++c)
                for (int i = 0; i < n; ++i)
                    ref_hw[(size_t)r * hn + (size_t)c * n + i] +=
                        h_inj[(size_t)r * hc + c] * bf2f(h_y[(size_t)r * n + i]);

        for (int ch : { 0, 1 }) {
            RadTensor ts[3] = {
                mk_t(d_y.ptr, RAD_BF16, { M, n }),
                mk_t(d_inj.ptr, RAD_F32, { M, hc }),
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_F32, { M, hn }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_STR("dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0, nullptr };
            check(k_write->launch(&a, nullptr) == RAD_OK, "hc_write_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto w0 = d_h0.to_host(), w1 = d_h1.to_host();
        const float dh = max_f32_diff(w0, ref_hw);
        if (dh > 1e-5f || w0 != w1) {
            std::fprintf(stderr, "FAIL [hc_enter/write_f32 M=%d]: dh=%g ch_eq=%d\n",
                         M, dh, (int)(w0 == w1));
            ++g_fails;
        } else {
            std::printf("  ok hc_enter_write_f32_M%-16d M=%2d n=%4d dh=%.2e chain_exact=1\n",
                        M, M, n, dh);
        }
    }
}

void run_hc_read_f32_case(const RadKernelInfo* k_read, const char* tag,
                          int M, int n, int hc, int lr, int inject, int group, int rotate) {
    const int hn = hc * n;
    const int ng = (group > 0) ? (n / group) : 0;
    const float eps = 1e-6f, wadd = 1.0f;

    std::vector<float>    h_h((size_t)M * hn), h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lr * hn), h_wu((size_t)hn * lr), h_wi((size_t)hc * hn);
    for (auto& v : h_h)  v = rndf(-1.2f, 1.2f);
    for (auto& v : h_wn) v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd) v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu) v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi) v = f2bf(rndf(-0.15f, 0.15f));

    std::vector<uint16_t> ref_x;
    std::vector<float>    ref_inj;
    ref_hc_read_f32(h_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                    ref_x, inject ? &ref_inj : nullptr, M, n, hc, lr, eps, wadd);

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
    const int64_t sb = k_read->scratch(&a_sc);

    DevBuf<float>    d_h(h_h), d_wn(h_wn);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
    DevBuf<uint16_t> d_x0((size_t)M * n), d_x1((size_t)M * n);
    DevBuf<float>    d_i0((size_t)M * hc), d_i1((size_t)M * hc);
    DevBuf<int8_t>   d_q0((size_t)M * n), d_q1((size_t)M * n);
    DevBuf<float>    d_s0((size_t)M * std::max(ng, 1)), d_s1((size_t)M * std::max(ng, 1));
    DevBuf<int8_t>   d_rq0((size_t)M * n), d_rq1((size_t)M * n);
    DevBuf<float>    d_rs0((size_t)M * std::max(ng, 1)), d_rs1((size_t)M * std::max(ng, 1));
    DevBuf<uint8_t>  d_sc((size_t)sb);

    bool rotated_ok = true;
    for (int ch : { 0, 1 }) {
        RadTensor ts[11] = {
            mk_t(d_h.ptr, RAD_F32, { M, hn }),
            mk_t(d_wn.ptr, RAD_F32, { hn }),
            mk_t(d_wd.ptr, RAD_BF16, { lr, hn }),
            mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
            inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
            mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { M, n }),
            inject ? mk_t(ch ? d_i1.ptr : d_i0.ptr, RAD_F32, { M, hc }) : mk_none(),
            group ? mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_I8, { M, n }) : mk_none(),
            group ? mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, ng }) : mk_none(),
            (group && rotate) ? mk_t(ch ? d_rq1.ptr : d_rq0.ptr, RAD_I8, { M, n }) : mk_none(),
            (group && rotate) ? mk_t(ch ? d_rs1.ptr : d_rs0.ptr, RAD_F32, { M, ng }) : mk_none(),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
            RAD_F64("eps", eps), RAD_STR("dtype", "f32"), RAD_F64("wadd", wadd),
            RAD_INT("inject", inject), RAD_INT("group", group), RAD_INT("rotate", rotate),
            RAD_STR("mix", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 11, ps, 12, d_sc.ptr, sb, nullptr };
        if (k_read->launch(&a, nullptr) != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s ch=%d]: hc_read_f32 launch failed\n", tag, ch);
            ++g_fails;
            return;
        }
        if (group && rotate) {
            // The rotated int8 trunk requests rq/rs without q/qs. Dropping the
            // plain outputs must not change the rotated codes or their scales.
            DevBuf<uint16_t> x_only((size_t)M * n);
            DevBuf<float> i_only((size_t)M * hc);
            DevBuf<int8_t> rq_only((size_t)M * n);
            DevBuf<float> rs_only((size_t)M * ng);
            ts[5] = mk_t(x_only.ptr, RAD_BF16, { M, n });
            if (inject) ts[6] = mk_t(i_only.ptr, RAD_F32, { M, hc });
            ts[7] = ts[8] = mk_none();
            ts[9] = mk_t(rq_only.ptr, RAD_I8, { M, n });
            ts[10] = mk_t(rs_only.ptr, RAD_F32, { M, ng });
            if (k_read->launch(&a, nullptr) != RAD_OK) {
                std::fprintf(stderr, "FAIL [%s ch=%d]: rq-only launch failed\n", tag, ch);
                ++g_fails;
                return;
            }
            const auto rq_ref = (ch ? d_rq1 : d_rq0).to_host();
            const auto rs_ref = (ch ? d_rs1 : d_rs0).to_host();
            const bool codes_ok = rq_only.to_host() == rq_ref;
            const bool scales_ok = rs_only.to_host() == rs_ref;
            if (!codes_ok || !scales_ok) {
                std::fprintf(stderr, "FAIL [%s ch=%d]: rq-only codes_equal=%d scales_equal=%d\n",
                             tag, ch, (int)codes_ok, (int)scales_ok);
                rotated_ok = false;
            }
        }
    }
    HIPCHECK(hipDeviceSynchronize());
    const auto x0 = d_x0.to_host(), x1 = d_x1.to_host();
    const float dx = max_bf16_diff(x0, ref_x);
    float di = 0.0f;
    bool ch_ok = (x0 == x1);
    if (inject) {
        const auto i0 = d_i0.to_host(), i1 = d_i1.to_host();
        di = max_f32_diff(i0, ref_inj);
        ch_ok = ch_ok && (i0 == i1);
    }
    if (group) {
        const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
        const auto s0 = d_s0.to_host(), s1 = d_s1.to_host();
        ch_ok = ch_ok && (q0 == q1) && (s0 == s1);
        /* Verify i8 dequantization matches BF16 x within 1.5 * scale. */
        float dq_max = 0.0f;
        for (int r = 0; r < M; ++r) {
            for (int g = 0; g < ng; ++g) {
                const float sc = s0[(size_t)r * ng + g];
                for (int k = 0; k < group; ++k) {
                    const float rec = (float)q0[(size_t)r * n + g * group + k] * sc;
                    const float xv  = bf2f(x0[(size_t)r * n + g * group + k]);
                    dq_max = std::max(dq_max, std::fabs(rec - xv) - 0.6f * sc);
                }
            }
        }
        check(dq_max <= 1e-4f, "hc_read_f32 i8 quant error within 0.6*scale");
        if (rotate) {
            const auto rq0 = d_rq0.to_host(), rq1 = d_rq1.to_host();
            const auto rs0 = d_rs0.to_host(), rs1 = d_rs1.to_host();
            ch_ok = ch_ok && (rq0 == rq1) && (rs0 == rs1);
        }
    }
    if (!rotated_ok) { ++g_fails; return; }
    if (!ch_ok || dx > 1.5e-2f || di > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: dx=%g di=%g ch_ok=%d\n", tag, dx, di, (int)ch_ok);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d hc=%d grp=%3d dx=%.5f di=%.2e chain_exact=1\n",
                    tag, M, n, hc, group, dx, di);
    }
}

/* Chunk-size invariance check: M=32 in one call must be bit-identical to two M=16 chunks. */
void run_hc_read_f32_chunk_invariance(const RadKernelInfo* k_read) {
    const int M = 32, n = 2048, hc = 4, lr = 320, hn = hc * n, grp = 128, ng = n / grp;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<float>    h_h((size_t)M * hn), h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lr * hn), h_wu((size_t)hn * lr), h_wi((size_t)hc * hn);
    for (auto& v : h_h)  v = rndf(-1.2f, 1.2f);
    for (auto& v : h_wn) v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd) v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu) v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi) v = f2bf(rndf(-0.15f, 0.15f));

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
    const int64_t sb = k_read->scratch(&a_sc);

    DevBuf<float>    d_h(h_h), d_wn(h_wn);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
    DevBuf<uint16_t> d_x_full((size_t)M * n), d_x_chk((size_t)M * n);
    DevBuf<float>    d_i_full((size_t)M * hc), d_i_chk((size_t)M * hc);
    DevBuf<int8_t>   d_q_full((size_t)M * n), d_q_chk((size_t)M * n);
    DevBuf<float>    d_s_full((size_t)M * ng), d_s_chk((size_t)M * ng);
    DevBuf<uint8_t>  d_sc((size_t)sb);

    auto run_slice = [&](int r0, int rows, uint16_t* xd, float* id, int8_t* qd, float* sd) {
        RadTensor ts[11] = {
            mk_t(d_h.ptr + (size_t)r0 * hn, RAD_F32, { rows, hn }),
            mk_t(d_wn.ptr, RAD_F32, { hn }),
            mk_t(d_wd.ptr, RAD_BF16, { lr, hn }),
            mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
            mk_t(d_wi.ptr, RAD_BF16, { hc, hn }),
            mk_t(xd + (size_t)r0 * n, RAD_BF16, { rows, n }),
            mk_t(id + (size_t)r0 * hc, RAD_F32, { rows, hc }),
            mk_t(qd + (size_t)r0 * n, RAD_I8, { rows, n }),
            mk_t(sd + (size_t)r0 * ng, RAD_F32, { rows, ng }),
            mk_none(), mk_none(),
        };
        RadParam ps[] = {
            RAD_INT("M", rows), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
            RAD_F64("eps", eps), RAD_STR("dtype", "f32"), RAD_F64("wadd", wadd),
            RAD_INT("inject", 1), RAD_INT("group", grp), RAD_INT("rotate", 0),
            RAD_STR("mix", "bf16"), RAD_INT("chain", 0),
        };
        RadArgs a{ ts, 11, ps, 12, d_sc.ptr, sb, nullptr };
        check(k_read->launch(&a, nullptr) == RAD_OK, "hc_read_f32 chunk slice ok");
    };

    run_slice(0, 32, d_x_full.ptr, d_i_full.ptr, d_q_full.ptr, d_s_full.ptr);
    run_slice(0, 16, d_x_chk.ptr,  d_i_chk.ptr,  d_q_chk.ptr,  d_s_chk.ptr);
    run_slice(16, 16, d_x_chk.ptr, d_i_chk.ptr,  d_q_chk.ptr,  d_s_chk.ptr);
    HIPCHECK(hipDeviceSynchronize());

    const bool ok = (d_x_full.to_host() == d_x_chk.to_host()) &&
                    (d_i_full.to_host() == d_i_chk.to_host()) &&
                    (d_q_full.to_host() == d_q_chk.to_host()) &&
                    (d_s_full.to_host() == d_s_chk.to_host());
    if (!ok) {
        std::fprintf(stderr, "FAIL [hc_read_f32_chunk_invariance]: M=32 != 2xM=16\n");
        ++g_fails;
    } else {
        std::printf("  ok hc_read_f32_chunk_32_vs_2x16         bit_exact=1\n");
    }
}

void run_hc_write_read_f32_cases(const RadKernelInfo* k_wr, const RadKernelInfo* k_w,
                                 const RadKernelInfo* k_r) {
    struct Cfg { const char* tag; int M; bool alias_inj; };
    const Cfg cfgs[] = {
        { "hc_wr_f32_M1_aw",       1, false },
        { "hc_wr_f32_M8_aw",       8, false },
        { "hc_wr_f32_M8_alias",    8, true  },
        { "hc_wr_f32_M16_tiled",  16, false },
    };
    const int n = 2048, hc = 4, lr = 320, hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    for (const auto& cfg : cfgs) {
        const int M = cfg.M;
        std::vector<float>    h_h((size_t)M * hn), h_wn((size_t)hn), h_ip((size_t)M * hc);
        std::vector<uint16_t> h_y((size_t)M * n), h_wd((size_t)lr * hn), h_wu((size_t)hn * lr),
                              h_wi((size_t)hc * hn);
        for (auto& v : h_h)  v = rndf(-1.0f, 1.0f);
        for (auto& v : h_wn) v = rndf(-0.25f, 0.25f);
        for (auto& v : h_ip) v = rndf(0.1f, 1.9f);
        for (auto& v : h_y)  v = f2bf(rndf(-0.75f, 0.75f));
        for (auto& v : h_wd) v = f2bf(rndf(-0.15f, 0.15f));
        for (auto& v : h_wu) v = f2bf(rndf(-0.15f, 0.15f));
        for (auto& v : h_wi) v = f2bf(rndf(-0.15f, 0.15f));

        RadParam ps_sc[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
        };
        RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
        const int64_t sb = k_wr->scratch(&a_sc);

        DevBuf<float>    d_wn(h_wn), d_ip(h_ip);
        DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
        DevBuf<float>    d_href(h_h), d_h0(h_h), d_h1(h_h);
        DevBuf<uint16_t> d_yref(h_y), d_x0(h_y), d_x1(h_y);
        DevBuf<float>    d_iref((size_t)M * hc), d_i0((size_t)M * hc), d_i1((size_t)M * hc);
        DevBuf<uint8_t>  d_sc((size_t)sb);

        /* Sequential reference on GPU: hc_write_f32 -> hc_read_f32. */
        {
            RadTensor tw[3] = {
                mk_t(d_yref.ptr, RAD_BF16, { M, n }),
                mk_t(d_ip.ptr, RAD_F32, { M, hc }),
                mk_t(d_href.ptr, RAD_F32, { M, hn }),
            };
            RadParam pw[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_STR("dtype", "f32"), RAD_INT("chain", 0),
            };
            RadArgs aw{ tw, 3, pw, 5, nullptr, 0, nullptr };
            check(k_w->launch(&aw, nullptr) == RAD_OK, "seq hc_write_f32 ok");

            RadTensor tr[11] = {
                mk_t(d_href.ptr, RAD_F32, { M, hn }), mk_t(d_wn.ptr, RAD_F32, { hn }),
                mk_t(d_wd.ptr, RAD_BF16, { lr, hn }), mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
                mk_t(d_wi.ptr, RAD_BF16, { hc, hn }), mk_t(d_yref.ptr, RAD_BF16, { M, n }),
                mk_t(d_iref.ptr, RAD_F32, { M, hc }), mk_none(), mk_none(), mk_none(), mk_none(),
            };
            RadParam pr[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
                RAD_F64("eps", eps), RAD_STR("dtype", "f32"), RAD_F64("wadd", wadd),
                RAD_INT("inject", 1), RAD_INT("group", 0), RAD_INT("rotate", 0),
                RAD_STR("mix", "bf16"), RAD_INT("chain", 0),
            };
            RadArgs ar{ tr, 11, pr, 12, d_sc.ptr, sb, nullptr };
            check(k_r->launch(&ar, nullptr) == RAD_OK, "seq hc_read_f32 ok");
        }

        for (int ch : { 0, 1 }) {
            DevBuf<float> d_ip_loc(h_ip);
            float* inj_out_ptr = cfg.alias_inj ? d_ip_loc.ptr : (ch ? d_i1.ptr : d_i0.ptr);
            RadTensor ts[12] = {
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_F32, { M, hn }),
                mk_t(d_wn.ptr, RAD_F32, { hn }),
                mk_t(d_wd.ptr, RAD_BF16, { lr, hn }),
                mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
                mk_t(d_wi.ptr, RAD_BF16, { hc, hn }),
                mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { M, n }),
                mk_t(inj_out_ptr, RAD_F32, { M, hc }),
                mk_none(), mk_none(), mk_none(), mk_none(),
                mk_t(cfg.alias_inj ? d_ip_loc.ptr : d_ip.ptr, RAD_F32, { M, hc }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
                RAD_F64("eps", eps), RAD_STR("dtype", "f32"), RAD_F64("wadd", wadd),
                RAD_INT("inject", 1), RAD_INT("group", 0), RAD_INT("rotate", 0),
                RAD_STR("mix", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 12, ps, 12, d_sc.ptr, sb, nullptr };
            check(k_wr->launch(&a, nullptr) == RAD_OK, "hc_write_read_f32 launch ok");
            if (cfg.alias_inj) {
                HIPCHECK(hipMemcpy(ch ? d_i1.ptr : d_i0.ptr, d_ip_loc.ptr,
                                   (size_t)M * hc * sizeof(float), hipMemcpyDeviceToDevice));
            }
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto hr = d_href.to_host(), h0 = d_h0.to_host(), h1 = d_h1.to_host();
        const auto xr = d_yref.to_host(), x0 = d_x0.to_host(), x1 = d_x1.to_host();
        const auto ir = d_iref.to_host(), i0 = d_i0.to_host(), i1 = d_i1.to_host();
        const float dh = max_f32_diff(h0, hr);
        const float dx = max_bf16_diff(x0, xr);
        const float di = max_f32_diff(i0, ir);
        const bool ch_ok = (h0 == h1 && x0 == x1 && i0 == i1);
        if (!ch_ok || dh > 1e-6f || dx > 1e-3f || di > 1e-5f) {
            std::fprintf(stderr, "FAIL [%s]: dh=%g dx=%g di=%g ch_ok=%d\n",
                         cfg.tag, dh, dx, di, (int)ch_ok);
            ++g_fails;
        } else {
            std::printf("  ok %-36s M=%2d dh=%.2e dx=%.5f di=%.2e chain_exact=1\n",
                        cfg.tag, M, dh, dx, di);
        }
    }
}

void run_gather_hc_f32_cases(const RadKernelInfo* k_gw, const RadKernelInfo* k_gwr,
                             const char* tag, int M, int n, int hc, int top_k, int lr,
                             bool has_shared, int inject) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_ye((size_t)M * top_k * n), h_ew((size_t)M * top_k);
    std::vector<int32_t>  h_sorted((size_t)M * top_k);
    for (int i = 0; i < M * top_k; ++i) h_sorted[i] = i;
    for (int i = M * top_k - 1; i > 0; --i) std::swap(h_sorted[i], h_sorted[rnd() % (i + 1)]);
    for (auto& v : h_ye) v = f2bf(rndf(-0.75f, 0.75f));
    for (auto& v : h_ew) v = f2bf(rndf(0.02f, 0.4f));

    std::vector<uint16_t> h_sh((size_t)M * n), h_sg((size_t)M);
    for (auto& v : h_sh) v = f2bf(rndf(-0.5f, 0.5f));
    for (auto& v : h_sg) v = f2bf(rndf(-1.5f, 1.5f));

    std::vector<float>    h_inj((size_t)M * hc), h_init((size_t)M * hn), h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lr * hn), h_wu((size_t)hn * lr), h_wi((size_t)hc * hn);
    for (auto& v : h_inj)  v = rndf(0.1f, 1.9f);
    for (auto& v : h_init) v = rndf(-1.0f, 1.0f);
    for (auto& v : h_wn)   v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)   v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)   v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)   v = f2bf(rndf(-0.15f, 0.15f));

    /* CPU reference gather (matches gather_group8 bit-for-bit) + f32 hc_write + f32 hc_read. */
    std::vector<uint16_t> ref_y((size_t)M * n, 0);
    for (int r = 0; r < M; ++r) {
        std::vector<int32_t> slot(top_k, -1);
        for (int idx = 0; idx < M * top_k; ++idx) {
            const int32_t f = h_sorted[idx];
            if (f >= r * top_k && f < (r + 1) * top_k) slot[f - r * top_k] = idx;
        }
        const float gate = has_shared ? ref_sigmoid(bf2f(h_sg[r])) : 0.0f;
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                if (slot[j] < 0) continue;
                acc += bf2f(h_ew[(size_t)r * top_k + j]) * bf2f(h_ye[(size_t)slot[j] * n + c]);
            }
            if (has_shared) {
                const uint16_t g = f2bf(acc);
                const uint16_t p = f2bf(bf2f(h_sh[(size_t)r * n + c]) * gate);
                ref_y[(size_t)r * n + c] = f2bf(bf2f(p) + bf2f(g));
            } else {
                ref_y[(size_t)r * n + c] = f2bf(acc);
            }
        }
    }
    std::vector<float> ref_h = h_init;
    for (int r = 0; r < M; ++r)
        for (int s = 0; s < hc; ++s)
            for (int c = 0; c < n; ++c)
                ref_h[(size_t)r * hn + (size_t)s * n + c] +=
                    h_inj[(size_t)r * hc + s] * bf2f(ref_y[(size_t)r * n + c]);

    std::vector<uint16_t> ref_x;
    std::vector<float>    ref_io;
    ref_hc_read_f32(ref_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                    ref_x, inject ? &ref_io : nullptr, M, n, hc, lr, eps, wadd);

    DevBuf<uint16_t> d_ye(h_ye), d_ew(h_ew), d_sh(h_sh), d_sg(h_sg);
    DevBuf<int32_t>  d_sorted(h_sorted);
    DevBuf<float>    d_inj(h_inj), d_wn(h_wn);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);

    if (k_gw) {
        DevBuf<uint16_t> d_y0((size_t)M * n), d_y1((size_t)M * n);
        DevBuf<float>    d_h0(h_init), d_h1(h_init);
        for (int ch : { 0, 1 }) {
            RadTensor ts[8] = {
                mk_t(d_ye.ptr, RAD_BF16, { M * top_k, n }),
                mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
                mk_t(d_sorted.ptr, RAD_I32, { M * top_k }),
                has_shared ? mk_t(d_sh.ptr, RAD_BF16, { M, n }) : mk_none(),
                has_shared ? mk_t(d_sg.ptr, RAD_BF16, { M }) : mk_none(),
                mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { M, n }),
                mk_t(d_inj.ptr, RAD_F32, { M, hc }),
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_F32, { M, hn }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("top_k", top_k),
                RAD_STR("dtype", "f32"), RAD_STR("act", has_shared ? "sigmoid" : "none"),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 8, ps, 7, nullptr, 0, nullptr };
            check(k_gw->launch(&a, nullptr) == RAD_OK, "gather_hc_write_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto y0 = d_y0.to_host(), y1 = d_y1.to_host();
        const auto h0 = d_h0.to_host(), h1 = d_h1.to_host();
        const float dh = max_f32_diff(h0, ref_h);
        if (y0 != ref_y || y0 != y1 || h0 != h1 || dh > 1e-5f) {
            std::fprintf(stderr, "FAIL [gwf_%s]: y_eq=%d ch_eq=%d dh=%g\n",
                         tag, (int)(y0 == ref_y), (int)(y0 == y1 && h0 == h1), dh);
            ++g_fails;
        } else {
            std::printf("  ok gwf_%-32s M=%2d n=%4d k=%2d y_exact=1 dh=%.2e chain_exact=1\n",
                        tag, M, n, top_k, dh);
        }
    }

    if (k_gwr) {
        RadParam ps_sc[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
        };
        RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
        const int64_t sb = k_gwr->scratch(&a_sc);
        DevBuf<uint8_t>  d_sc((size_t)sb);
        DevBuf<float>    d_h0(h_init), d_h1(h_init), d_io0((size_t)M * hc), d_io1((size_t)M * hc);
        DevBuf<uint16_t> d_yx0((size_t)M * n), d_yx1((size_t)M * n);
        for (int ch : { 0, 1 }) {
            RadTensor ts[18] = {
                mk_t(d_ye.ptr, RAD_BF16, { M * top_k, n }),
                mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
                mk_t(d_sorted.ptr, RAD_I32, { M * top_k }),
                has_shared ? mk_t(d_sh.ptr, RAD_BF16, { M, n }) : mk_none(),
                has_shared ? mk_t(d_sg.ptr, RAD_BF16, { M }) : mk_none(),
                mk_t(ch ? d_yx1.ptr : d_yx0.ptr, RAD_BF16, { M, n }),
                mk_t(d_inj.ptr, RAD_F32, { M, hc }),
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_F32, { M, hn }),
                mk_t(d_wn.ptr, RAD_F32, { hn }),
                mk_t(d_wd.ptr, RAD_BF16, { lr, hn }),
                mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
                inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
                mk_t(ch ? d_yx1.ptr : d_yx0.ptr, RAD_BF16, { M, n }),
                inject ? mk_t(ch ? d_io1.ptr : d_io0.ptr, RAD_F32, { M, hc }) : mk_none(),
                mk_none(), mk_none(), mk_none(), mk_none(),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("top_k", top_k),
                RAD_INT("lowrank", lr), RAD_F64("eps", eps), RAD_STR("dtype", "f32"),
                RAD_STR("act", has_shared ? "sigmoid" : "none"), RAD_F64("wadd", wadd),
                RAD_INT("inject", inject), RAD_INT("group", 0), RAD_INT("rotate", 0),
                RAD_STR("mix", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 18, ps, 14, d_sc.ptr, sb, nullptr };
            check(k_gwr->launch(&a, nullptr) == RAD_OK, "gather_hc_write_read_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto h0 = d_h0.to_host(), h1 = d_h1.to_host();
        const auto x0 = d_yx0.to_host(), x1 = d_yx1.to_host();
        const float dh = max_f32_diff(h0, ref_h);
        const float dx = max_bf16_diff(x0, ref_x);
        if (h0 != h1 || x0 != x1 || dh > 1e-5f || dx > 1.5e-2f) {
            std::fprintf(stderr, "FAIL [gwrf_%s]: ch_eq=%d dh=%g dx=%g\n",
                         tag, (int)(h0 == h1 && x0 == x1), dh, dx);
            ++g_fails;
        } else {
            std::printf("  ok gwrf_%-31s M=%2d n=%4d k=%2d dh=%.2e dx=%.5f chain_exact=1\n",
                        tag, M, n, top_k, dh, dx);
        }
    }
}

void run_ar_hc_write_read_f32_case(const RadKernelInfo* ki, const char* tag,
                                   long long tp_group, int M, int n, int hc, int lr, int inject) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_y0((size_t)M * n), h_y1((size_t)M * n);
    std::vector<float>    h_inj_in((size_t)M * hc), h_init((size_t)M * hn), h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lr * hn), h_wu((size_t)hn * lr), h_wi((size_t)hc * hn);
    for (auto& v : h_y0)     v = f2bf(rndf(-0.75f, 0.75f));
    for (auto& v : h_y1)     v = f2bf(rndf(-0.75f, 0.75f));
    for (auto& v : h_inj_in) v = rndf(0.1f, 1.9f);
    for (auto& v : h_init)   v = rndf(-1.0f, 1.0f);
    for (auto& v : h_wn)     v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)     v = f2bf(rndf(-0.15f, 0.15f));

    std::vector<uint16_t> ref_ysum((size_t)M * n);
    for (size_t i = 0; i < ref_ysum.size(); ++i)
        ref_ysum[i] = f2bf(bf2f(h_y0[i]) + bf2f(h_y1[i]));
    auto ref_h = h_init;
    for (int r = 0; r < M; ++r)
        for (int s = 0; s < hc; ++s)
            for (int c = 0; c < n; ++c)
                ref_h[(size_t)r * hn + (size_t)s * n + c] +=
                    h_inj_in[(size_t)r * hc + s] * bf2f(ref_ysum[(size_t)r * n + c]);
    std::vector<uint16_t> ref_x;
    std::vector<float>    ref_inj;
    ref_hc_read_f32(ref_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                    ref_x, inject ? &ref_inj : nullptr, M, n, hc, lr, eps, wadd);

    RadParam ps_init[] = {
        RAD_RANGE("M", 1, M), RAD_INT("n", n), RAD_INT("world_size", 2),
        RAD_INT("wire", 0), RAD_INT("tp_group", tp_group),
    };
    void* inst[2] = { nullptr, nullptr };
    int rc_init[2] = { 0, 0 };
    std::thread t_init[2];
    for (int r = 0; r < 2; ++r)
        t_init[r] = std::thread([&, r]() { rc_init[r] = ki->init(ps_init, 5, r, 2, &inst[r]); });
    t_init[0].join(); t_init[1].join();
    if (rc_init[0] != RAD_OK || rc_init[1] != RAD_OK || !inst[0] || !inst[1]) {
        std::fprintf(stderr, "FAIL [%s]: init rc=(%d,%d)\n", tag, rc_init[0], rc_init[1]);
        ++g_fails;
        if (inst[0]) ki->fini(inst[0]);
        if (inst[1]) ki->fini(inst[1]);
        return;
    }

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
    const int64_t sb = ki->scratch(&a_sc);

    DevBuf<float>    d_wn(h_wn), d_inj_in(h_inj_in);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
    DevBuf<uint16_t> d_y[2][2] = { { DevBuf<uint16_t>(h_y0), DevBuf<uint16_t>(h_y0) },
                                   { DevBuf<uint16_t>(h_y1), DevBuf<uint16_t>(h_y1) } };
    DevBuf<float>    d_h[2][2] = { { DevBuf<float>(h_init), DevBuf<float>(h_init) },
                                   { DevBuf<float>(h_init), DevBuf<float>(h_init) } };
    DevBuf<uint16_t> d_x[2][2] = { { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
                                   { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) } };
    DevBuf<float>    d_io[2][2] = { { DevBuf<float>((size_t)M * hc), DevBuf<float>((size_t)M * hc) },
                                    { DevBuf<float>((size_t)M * hc), DevBuf<float>((size_t)M * hc) } };
    DevBuf<uint8_t>  d_sc[2] = { DevBuf<uint8_t>((size_t)sb), DevBuf<uint8_t>((size_t)sb) };

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    for (int ch : { 0, 1 }) {
        int rc_run[2] = { 0, 0 };
        std::thread tr[2];
        for (int r = 0; r < 2; ++r) {
            tr[r] = std::thread([&, r, ch]() {
                RadTensor ts[13] = {
                    mk_t(d_y[r][ch].ptr, RAD_BF16, { M, n }),
                    mk_t(d_inj_in.ptr, RAD_F32, { M, hc }),
                    mk_t(d_h[r][ch].ptr, RAD_F32, { M, hn }),
                    mk_t(d_wn.ptr, RAD_F32, { hn }),
                    mk_t(d_wd.ptr, RAD_BF16, { lr, hn }),
                    mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
                    inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
                    mk_t(d_x[r][ch].ptr, RAD_BF16, { M, n }),
                    inject ? mk_t(d_io[r][ch].ptr, RAD_F32, { M, hc }) : mk_none(),
                    mk_none(), mk_none(), mk_none(), mk_none(),
                };
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
                    RAD_INT("world_size", 2), RAD_F64("eps", eps), RAD_STR("dtype", "f32"),
                    RAD_INT("wire", 0), RAD_F64("wadd", wadd), RAD_INT("inject", inject),
                    RAD_INT("group", 0), RAD_INT("rotate", 0), RAD_STR("mix", "bf16"),
                    RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 13, ps, 14, d_sc[r].ptr, sb, inst[r] };
                rc_run[r] = ki->launch(&a, (RadStream)st[r]);
            });
        }
        tr[0].join(); tr[1].join();
        HIPCHECK(hipStreamSynchronize(st[0]));
        HIPCHECK(hipStreamSynchronize(st[1]));
        if (rc_run[0] != RAD_OK || rc_run[1] != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s ch=%d]: rc=(%d,%d)\n", tag, ch, rc_run[0], rc_run[1]);
            ++g_fails;
            break;
        }
    }
    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    ki->fini(inst[0]);
    ki->fini(inst[1]);

    const auto h0 = d_h[0][0].to_host(), h1 = d_h[0][1].to_host(), hr1 = d_h[1][0].to_host();
    const auto x0 = d_x[0][0].to_host(), x1 = d_x[0][1].to_host(), xr1 = d_x[1][0].to_host();
    const float dh = max_f32_diff(h0, ref_h);
    const float dx = max_bf16_diff(x0, ref_x);
    if (h0 != h1 || h0 != hr1 || x0 != x1 || x0 != xr1 || dh > 1e-5f || dx > 1.5e-2f) {
        std::fprintf(stderr, "FAIL [%s]: dh=%g dx=%g ch_eq=%d rk_eq=%d\n",
                     tag, dh, dx, (int)(h0 == h1 && x0 == x1), (int)(h0 == hr1 && x0 == xr1));
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d lr=%3d dh=%.2e dx=%.5f chain_exact=1\n",
                    tag, M, n, lr, dh, dx);
    }
}

void run_ar_gather_hc_write_read_f32_case(const RadKernelInfo* ki, const char* tag,
                                          long long tp_group, int M, int n, int hc, int top_k,
                                          int lr, bool has_shared, int inject) {
    const int hn = hc * n;
    const float eps = 1e-6f, wadd = 1.0f;
    std::vector<uint16_t> h_ye[2], h_sh[2];
    std::vector<uint16_t> h_ew((size_t)M * top_k), h_sg((size_t)M);
    std::vector<int32_t>  h_sorted((size_t)M * top_k);
    for (int i = 0; i < M * top_k; ++i) h_sorted[i] = i;
    for (int i = M * top_k - 1; i > 0; --i) std::swap(h_sorted[i], h_sorted[rnd() % (i + 1)]);
    for (auto& v : h_ew) v = f2bf(rndf(0.02f, 0.4f));
    for (auto& v : h_sg) v = f2bf(rndf(-1.5f, 1.5f));
    for (int r = 0; r < 2; ++r) {
        h_ye[r].resize((size_t)M * top_k * n);
        h_sh[r].resize((size_t)M * n);
        for (auto& v : h_ye[r]) v = f2bf(rndf(-0.5f, 0.5f));
        for (auto& v : h_sh[r]) v = f2bf(rndf(-0.4f, 0.4f));
    }
    std::vector<float>    h_inj_in((size_t)M * hc), h_init((size_t)M * hn), h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lr * hn), h_wu((size_t)hn * lr), h_wi((size_t)hc * hn);
    for (auto& v : h_inj_in) v = rndf(0.1f, 1.9f);
    for (auto& v : h_init)   v = rndf(-1.0f, 1.0f);
    for (auto& v : h_wn)     v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)     v = f2bf(rndf(-0.15f, 0.15f));

    auto ref_gather_one = [&](int rank) {
        std::vector<uint16_t> y((size_t)M * n, 0);
        for (int r = 0; r < M; ++r) {
            std::vector<int32_t> slot(top_k, -1);
            for (int idx = 0; idx < M * top_k; ++idx) {
                const int32_t f = h_sorted[idx];
                if (f >= r * top_k && f < (r + 1) * top_k) slot[f - r * top_k] = idx;
            }
            const float gate = has_shared ? ref_sigmoid(bf2f(h_sg[r])) : 0.0f;
            for (int c = 0; c < n; ++c) {
                float acc = 0.0f;
                for (int j = 0; j < top_k; ++j) {
                    if (slot[j] < 0) continue;
                    acc += bf2f(h_ew[(size_t)r * top_k + j]) *
                           bf2f(h_ye[rank][(size_t)slot[j] * n + c]);
                }
                if (has_shared) {
                    const uint16_t g = f2bf(acc);
                    const uint16_t p = f2bf(bf2f(h_sh[rank][(size_t)r * n + c]) * gate);
                    y[(size_t)r * n + c] = f2bf(bf2f(p) + bf2f(g));
                } else {
                    y[(size_t)r * n + c] = f2bf(acc);
                }
            }
        }
        return y;
    };
    const auto y0_ref = ref_gather_one(0), y1_ref = ref_gather_one(1);
    std::vector<uint16_t> ref_ysum((size_t)M * n);
    for (size_t i = 0; i < ref_ysum.size(); ++i)
        ref_ysum[i] = f2bf(bf2f(y0_ref[i]) + bf2f(y1_ref[i]));
    auto ref_h = h_init;
    for (int r = 0; r < M; ++r)
        for (int s = 0; s < hc; ++s)
            for (int c = 0; c < n; ++c)
                ref_h[(size_t)r * hn + (size_t)s * n + c] +=
                    h_inj_in[(size_t)r * hc + s] * bf2f(ref_ysum[(size_t)r * n + c]);
    std::vector<uint16_t> ref_x;
    std::vector<float>    ref_inj;
    ref_hc_read_f32(ref_h, h_wn, h_wd, h_wu, inject ? &h_wi : nullptr,
                    ref_x, inject ? &ref_inj : nullptr, M, n, hc, lr, eps, wadd);

    RadParam ps_init[] = {
        RAD_RANGE("M", 1, M), RAD_INT("n", n), RAD_INT("world_size", 2),
        RAD_INT("wire", 0), RAD_INT("tp_group", tp_group),
    };
    void* inst[2] = { nullptr, nullptr };
    int rc_init[2] = { 0, 0 };
    std::thread t_init[2];
    for (int r = 0; r < 2; ++r)
        t_init[r] = std::thread([&, r]() { rc_init[r] = ki->init(ps_init, 5, r, 2, &inst[r]); });
    t_init[0].join(); t_init[1].join();
    if (rc_init[0] != RAD_OK || rc_init[1] != RAD_OK || !inst[0] || !inst[1]) {
        std::fprintf(stderr, "FAIL [%s]: init rc=(%d,%d)\n", tag, rc_init[0], rc_init[1]);
        ++g_fails;
        if (inst[0]) ki->fini(inst[0]);
        if (inst[1]) ki->fini(inst[1]);
        return;
    }

    RadParam ps_sc[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr),
    };
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
    const int64_t sb = ki->scratch(&a_sc);

    DevBuf<uint16_t> d_ye[2] = { DevBuf<uint16_t>(h_ye[0]), DevBuf<uint16_t>(h_ye[1]) };
    DevBuf<uint16_t> d_sh[2] = { DevBuf<uint16_t>(h_sh[0]), DevBuf<uint16_t>(h_sh[1]) };
    DevBuf<uint16_t> d_ew(h_ew), d_sg(h_sg), d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);
    DevBuf<int32_t>  d_sorted(h_sorted);
    DevBuf<float>    d_wn(h_wn), d_inj_in(h_inj_in);
    DevBuf<uint16_t> d_y[2][2] = {
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
    };
    DevBuf<float> d_h[2][2] = {
        { DevBuf<float>(h_init), DevBuf<float>(h_init) },
        { DevBuf<float>(h_init), DevBuf<float>(h_init) },
    };
    DevBuf<uint16_t> d_x[2][2] = {
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
    };
    DevBuf<float> d_io[2][2] = {
        { DevBuf<float>((size_t)M * hc), DevBuf<float>((size_t)M * hc) },
        { DevBuf<float>((size_t)M * hc), DevBuf<float>((size_t)M * hc) },
    };
    DevBuf<uint8_t> d_sc[2] = { DevBuf<uint8_t>((size_t)sb), DevBuf<uint8_t>((size_t)sb) };

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    for (int ch : { 0, 1 }) {
        int rc_run[2] = { 0, 0 };
        std::thread tr[2];
        for (int r = 0; r < 2; ++r) {
            tr[r] = std::thread([&, r, ch]() {
                RadTensor ts[18] = {
                    mk_t(d_ye[r].ptr, RAD_BF16, { M * top_k, n }),
                    mk_t(d_ew.ptr, RAD_BF16, { M, top_k }),
                    mk_t(d_sorted.ptr, RAD_I32, { M * top_k }),
                    has_shared ? mk_t(d_sh[r].ptr, RAD_BF16, { M, n }) : mk_none(),
                    has_shared ? mk_t(d_sg.ptr, RAD_BF16, { M }) : mk_none(),
                    mk_t(d_y[r][ch].ptr, RAD_BF16, { M, n }),
                    mk_t(d_inj_in.ptr, RAD_F32, { M, hc }),
                    mk_t(d_h[r][ch].ptr, RAD_F32, { M, hn }),
                    mk_t(d_wn.ptr, RAD_F32, { hn }),
                    mk_t(d_wd.ptr, RAD_BF16, { lr, hn }),
                    mk_t(d_wu.ptr, RAD_BF16, { hn, lr }),
                    inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
                    mk_t(d_x[r][ch].ptr, RAD_BF16, { M, n }),
                    inject ? mk_t(d_io[r][ch].ptr, RAD_F32, { M, hc }) : mk_none(),
                    mk_none(), mk_none(), mk_none(), mk_none(),
                };
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("top_k", top_k),
                    RAD_INT("lowrank", lr), RAD_INT("world_size", 2), RAD_F64("eps", eps),
                    RAD_STR("dtype", "f32"), RAD_STR("act", has_shared ? "sigmoid" : "none"),
                    RAD_INT("wire", 0), RAD_F64("wadd", wadd), RAD_INT("inject", inject),
                    RAD_INT("group", 0), RAD_INT("rotate", 0), RAD_STR("mix", "bf16"),
                    RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 18, ps, 16, d_sc[r].ptr, sb, inst[r] };
                rc_run[r] = ki->launch(&a, (RadStream)st[r]);
            });
        }
        tr[0].join(); tr[1].join();
        HIPCHECK(hipStreamSynchronize(st[0]));
        HIPCHECK(hipStreamSynchronize(st[1]));
        if (rc_run[0] != RAD_OK || rc_run[1] != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s ch=%d]: rc=(%d,%d)\n", tag, ch, rc_run[0], rc_run[1]);
            ++g_fails;
            break;
        }
    }
    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    ki->fini(inst[0]);
    ki->fini(inst[1]);

    const auto h0 = d_h[0][0].to_host(), h1 = d_h[0][1].to_host(), hr1 = d_h[1][0].to_host();
    const auto x0 = d_x[0][0].to_host(), x1 = d_x[0][1].to_host(), xr1 = d_x[1][0].to_host();
    const float dh = max_f32_diff(h0, ref_h);
    const float dx = max_bf16_diff(x0, ref_x);
    if (h0 != h1 || h0 != hr1 || x0 != x1 || x0 != xr1 || dh > 1e-5f || dx > 1.5e-2f) {
        std::fprintf(stderr, "FAIL [%s]: dh=%g dx=%g ch_eq=%d rk_eq=%d\n",
                     tag, dh, dx, (int)(h0 == h1 && x0 == x1), (int)(h0 == hr1 && x0 == xr1));
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d k=%2d dh=%.2e dx=%.5f chain_exact=1\n",
                    tag, M, n, top_k, dh, dx);
    }
}

void run_ple_add_gather_f32_cases(const RadKernelInfo* k_ple, const RadKernelInfo* k_add,
                                  const RadKernelInfo* k_gr) {
    /* 1. ple_gate_f32 across PT=1 (n=256), PT=8 (n=2048), PT=16 (n=3072) */
    for (int n : { 256, 2048, 3072 }) {
        const int M = 4, hc = 4, hn = hc * n;
        const float eps = 1e-6f, wadd = 1.0f, geps = 1e-6f;
        std::vector<uint16_t> h_k((size_t)M * hn), h_v((size_t)M * n);
        std::vector<float>    h_q((size_t)M * hn), h_wk((size_t)hn), h_wq((size_t)hn), h_wc((size_t)hn);
        for (auto& x : h_k)  x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : h_q)  x = rndf(-1.2f, 1.2f);
        for (auto& x : h_v)  x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : h_wk) x = rndf(-0.2f, 0.2f);
        for (auto& x : h_wq) x = rndf(-0.2f, 0.2f);
        for (auto& x : h_wc) x = rndf(-0.2f, 0.2f);
        /* Zero row 0 stream 0 of k to exercise exact-zero sign(0) == 0 edge case. */
        for (int d = 0; d < n; ++d) h_k[d] = 0;

        std::vector<uint16_t> ref_gv((size_t)M * hn), ref_gvn((size_t)M * hn);
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < hc; ++c) {
                const int base = c * n;
                double sk = 0.0, sq = 0.0;
                for (int d = 0; d < n; ++d) {
                    const double kv = bf2f(h_k[(size_t)r * hn + base + d]);
                    const double qv = h_q[(size_t)r * hn + base + d];
                    sk += kv * kv;
                    sq += qv * qv;
                }
                const double rk = 1.0 / std::sqrt(sk / n + eps);
                const double rq = 1.0 / std::sqrt(sq / n + eps);
                double dot = 0.0;
                for (int d = 0; d < n; ++d) {
                    const float kk = bf2f(f2bf((float)(bf2f(h_k[(size_t)r * hn + base + d]) * rk *
                                                       (h_wk[base + d] + wadd))));
                    const float qq = (float)(h_q[(size_t)r * hn + base + d] * rq *
                                             (h_wq[base + d] + wadd));
                    dot += (double)kk * (double)qq;
                }
                double s = dot / std::sqrt((double)n);
                const double mag = std::sqrt(std::fabs(s) < geps ? geps : std::fabs(s));
                s = s > 0.0 ? mag : (s < 0.0 ? -mag : 0.0);
                const float gate = (float)(1.0 / (1.0 + std::exp(-s)));
                double sg = 0.0;
                for (int d = 0; d < n; ++d) {
                    const uint16_t g = f2bf(gate * bf2f(h_v[(size_t)r * n + d]));
                    ref_gv[(size_t)r * hn + base + d] = g;
                    const double gv = bf2f(g);
                    sg += gv * gv;
                }
                const double rg = 1.0 / std::sqrt(sg / n + eps);
                for (int d = 0; d < n; ++d) {
                    const float gv = bf2f(ref_gv[(size_t)r * hn + base + d]);
                    ref_gvn[(size_t)r * hn + base + d] =
                        f2bf((float)(gv * rg * (h_wc[base + d] + wadd)));
                }
            }
        }

        DevBuf<uint16_t> d_k(h_k), d_v(h_v), d_gv0((size_t)M * hn), d_gv1((size_t)M * hn),
                         d_gvn0((size_t)M * hn), d_gvn1((size_t)M * hn);
        DevBuf<float>    d_q(h_q), d_wk(h_wk), d_wq(h_wq), d_wc(h_wc);
        for (int ch : { 0, 1 }) {
            RadTensor ts[8] = {
                mk_t(d_k.ptr, RAD_BF16, { M, hn }), mk_t(d_q.ptr, RAD_F32, { M, hn }),
                mk_t(d_v.ptr, RAD_BF16, { M, n }),  mk_t(d_wk.ptr, RAD_F32, { hn }),
                mk_t(d_wq.ptr, RAD_F32, { hn }),    mk_t(d_wc.ptr, RAD_F32, { hn }),
                mk_t(ch ? d_gv1.ptr : d_gv0.ptr, RAD_BF16, { M, hn }),
                mk_t(ch ? d_gvn1.ptr : d_gvn0.ptr, RAD_BF16, { M, hn }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", eps),
                RAD_STR("dtype", "f32"), RAD_F64("wadd", wadd), RAD_F64("gate_eps", geps),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 8, ps, 8, nullptr, 0, nullptr };
            check(k_ple->launch(&a, nullptr) == RAD_OK, "ple_gate_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto gv0 = d_gv0.to_host(), gv1 = d_gv1.to_host();
        const auto gn0 = d_gvn0.to_host(), gn1 = d_gvn1.to_host();
        const float dgv = max_bf16_diff(gv0, ref_gv);
        const float dgn = max_bf16_diff(gn0, ref_gvn);
        if (gv0 != gv1 || gn0 != gn1 || dgv > 1.5e-2f || dgn > 2e-2f) {
            std::fprintf(stderr, "FAIL [ple_gate_f32 n=%d]: dgv=%g dgn=%g ch_eq=%d\n",
                         n, dgv, dgn, (int)(gv0 == gv1 && gn0 == gn1));
            ++g_fails;
        } else {
            std::printf("  ok ple_gate_f32_n%-21d M=%2d n=%4d dgv=%.5f dgn=%.5f chain_exact=1\n",
                        n, M, n, dgv, dgn);
        }
    }

    /* 2. add_f32_bf16 (in-place y == a) */
    {
        const int M = 17, n = 8192;
        std::vector<float>    h_a((size_t)M * n), ref_y((size_t)M * n);
        std::vector<uint16_t> h_b((size_t)M * n);
        for (size_t i = 0; i < h_a.size(); ++i) {
            h_a[i]   = rndf(-2.0f, 2.0f);
            h_b[i]   = f2bf(rndf(-1.0f, 1.0f));
            ref_y[i] = h_a[i] + bf2f(h_b[i]);
        }
        DevBuf<float>    d_a0(h_a), d_a1(h_a);
        DevBuf<uint16_t> d_b(h_b);
        for (int ch : { 0, 1 }) {
            float* ap = ch ? d_a1.ptr : d_a0.ptr;
            RadTensor ts[3] = {
                mk_t(ap, RAD_F32, { M, n }),
                mk_t(d_b.ptr, RAD_BF16, { M, n }),
                mk_t(ap, RAD_F32, { M, n }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 4, nullptr, 0, nullptr };
            check(k_add->launch(&a, nullptr) == RAD_OK, "add_f32_bf16 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto y0 = d_a0.to_host(), y1 = d_a1.to_host();
        if (y0 != ref_y || y0 != y1) {
            std::fprintf(stderr, "FAIL [add_f32_bf16]: exact=%d ch_eq=%d\n",
                         (int)(y0 == ref_y), (int)(y0 == y1));
            ++g_fails;
        } else {
            std::printf("  ok add_f32_bf16_inplace                 M=%2d n=%4d bit_exact=1 chain_exact=1\n",
                        M, n);
        }
    }

    /* 3. gather_rows_f32 (out_dtype=f32 and out_dtype=bf16, with negative & OOB indices) */
    {
        const int src_M = 12, M = 6, n = 8192;
        std::vector<float>   h_x((size_t)src_M * n);
        std::vector<int32_t> h_idx = { 0, 5, -1, 11, 12, 3 };
        for (auto& v : h_x) v = rndf(-2.0f, 2.0f);

        std::vector<float>    ref_f32((size_t)M * n, 0.0f);
        std::vector<uint16_t> ref_bf16((size_t)M * n, 0);
        for (int m = 0; m < M; ++m) {
            const int r = h_idx[m];
            if (r < 0 || r >= src_M) continue;
            for (int i = 0; i < n; ++i) {
                const float v = h_x[(size_t)r * n + i];
                ref_f32[(size_t)m * n + i]  = v;
                ref_bf16[(size_t)m * n + i] = f2bf(v);
            }
        }
        DevBuf<float>    d_x(h_x), d_yf0((size_t)M * n), d_yf1((size_t)M * n);
        DevBuf<uint16_t> d_yb0((size_t)M * n), d_yb1((size_t)M * n);
        DevBuf<int32_t>  d_idx(h_idx);
        for (int ch : { 0, 1 }) {
            RadTensor tf[3] = {
                mk_t(d_x.ptr, RAD_F32, { src_M, n }),
                mk_t(d_idx.ptr, RAD_I32, { M }),
                mk_t(ch ? d_yf1.ptr : d_yf0.ptr, RAD_F32, { M, n }),
            };
            RadParam pf[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "f32"),
                RAD_STR("out_dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs af{ tf, 3, pf, 5, nullptr, 0, nullptr };
            check(k_gr->launch(&af, nullptr) == RAD_OK, "gather_rows_f32 f32 launch ok");

            RadTensor tb[3] = {
                mk_t(d_x.ptr, RAD_F32, { src_M, n }),
                mk_t(d_idx.ptr, RAD_I32, { M }),
                mk_t(ch ? d_yb1.ptr : d_yb0.ptr, RAD_BF16, { M, n }),
            };
            RadParam pb[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "f32"),
                RAD_STR("out_dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs ab{ tb, 3, pb, 5, nullptr, 0, nullptr };
            check(k_gr->launch(&ab, nullptr) == RAD_OK, "gather_rows_f32 bf16 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto yf0 = d_yf0.to_host(), yf1 = d_yf1.to_host();
        const auto yb0 = d_yb0.to_host(), yb1 = d_yb1.to_host();
        if (yf0 != ref_f32 || yf0 != yf1 || yb0 != ref_bf16 || yb0 != yb1) {
            std::fprintf(stderr, "FAIL [gather_rows_f32]: f32_eq=%d bf16_eq=%d\n",
                         (int)(yf0 == ref_f32 && yf0 == yf1), (int)(yb0 == ref_bf16 && yb0 == yb1));
            ++g_fails;
        } else {
            std::printf("  ok gather_rows_f32_f32_and_bf16         M=%2d n=%4d bit_exact=1 chain_exact=1\n",
                        M, n);
        }
    }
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

    auto find_k = [&](const char* name) -> const RadKernelInfo* {
        const int n = kc ? kc() : 0;
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = ka(i);
            if (k && k->name && std::strcmp(k->name, name) == 0) return k;
        }
        return nullptr;
    };

    const int n = kc ? kc() : 0;
    check(n == 23, "23 kernel rows exported");
    for (int i = 0; i < n; ++i) check(ch(i) == 2, "rad_kernel_chain == 2");

    const RadKernelInfo* qsa_h16   = find_k("qsa_score_bf16_h16");
    const RadKernelInfo* k_gw      = find_k("gather_hc_write_bf16");
    const RadKernelInfo* k_gwr     = find_k("gather_hc_write_read_bf16");
    const RadKernelInfo* k_arwr    = find_k("ar_hc_write_read_bf16");
    const RadKernelInfo* k_arwrh   = find_k("ar_hc_write_read_bf16_host");
    const RadKernelInfo* k_rt      = find_k("router_topk_f32");
    const RadKernelInfo* k_rts     = find_k("router_topk_scatter_f32");
    const RadKernelInfo* k_rgts    = find_k("router_gemm_topk_scatter_f32");
    const RadKernelInfo* k_hce_f   = find_k("hc_enter_f32");
    const RadKernelInfo* k_hcw_f   = find_k("hc_write_f32");
    const RadKernelInfo* k_hcr_f   = find_k("hc_read_f32");
    const RadKernelInfo* k_hcwr_f  = find_k("hc_write_read_f32");
    const RadKernelInfo* k_gwf     = find_k("gather_hc_write_f32");
    const RadKernelInfo* k_gwrf    = find_k("gather_hc_write_read_f32");
    const RadKernelInfo* k_arwrf   = find_k("ar_hc_write_read_f32");
    const RadKernelInfo* k_arwrfh  = find_k("ar_hc_write_read_f32_host");
    const RadKernelInfo* k_argwrf  = find_k("ar_gather_hc_write_read_f32");
    const RadKernelInfo* k_argwrfh = find_k("ar_gather_hc_write_read_f32_host");
    const RadKernelInfo* k_ple_f   = find_k("ple_gate_f32");
    const RadKernelInfo* k_add_f   = find_k("add_f32_bf16");
    const RadKernelInfo* k_gr_f    = find_k("gather_rows_f32");
    check(qsa_h16 && k_gw && k_gwr && k_arwr && k_arwrh &&
          k_rt && k_rts && k_rgts &&
          k_hce_f && k_hcw_f && k_hcr_f && k_hcwr_f &&
          k_gwf && k_gwrf && k_arwrf && k_arwrfh && k_argwrf && k_argwrfh &&
          k_ple_f && k_add_f && k_gr_f,
          "all pure delta BF16, f32-router, and f32-residual kernels resolved");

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

    if (k_gw || k_gwr) {
        std::printf("[GPU] gather_hc_write & gather_hc_write_read parity & chain suite...\n");
        run_gather_hc_cases(k_gw, k_gwr, "M1_n2048_k8_sh1",   1, 2048, 4,  8, 320, true,  1);
        run_gather_hc_cases(k_gw, k_gwr, "M8_n2048_k8_sh1",   8, 2048, 4,  8, 320, true,  1);
        run_gather_hc_cases(k_gw, k_gwr, "M4_n2048_k10_sh0",  4, 2048, 4, 10, 256, false, 0);
        run_gather_hc_cases(k_gw, k_gwr, "M16_n2048_k8_sh1", 16, 2048, 4,  8, 320, true,  1);
        run_gather_hc_cases(k_gw, k_gwr, "M32_n2048_k8_sh1", 32, 2048, 4,  8, 320, true,  1);
        run_gather_hc_cases(k_gw, k_gwr, "M64_n2048_k8_sh1", 64, 2048, 4,  8, 320, true,  1);
    }

    if (k_arwr && k_arwrh) {
        std::printf("[GPU] ar_hc_write_read_bf16 (P2P + host) parity & chain suite...\n");
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M1_n2048_lr320",  9001,  1, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M16_n2048_lr320", 9002, 16, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M32_n2048_lr320", 9003, 32, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M64_n2048_lr320", 9004, 64, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwrh, "arwr_host_M16_n2048_lr320",9005, 16, 2048, 4, 320, 1);
    }

    if (k_rt && k_rts && k_rgts) {
        std::printf("[GPU] router_*_f32 parity, bf16-collision, EP/protect & chain suite...\n");
        run_router_topk_f32_case(k_rt, "rt_f32_M1_ne256_k8_collide",   1, 256,  8, 1, true);
        run_router_topk_f32_case(k_rt, "rt_f32_M33_ne256_k8_norm0",   33, 256,  8, 0, false);
        run_router_topk_f32_case(k_rt, "rt_f32_M128_ne512_k10_norm1",128, 512, 10, 1, true);

        run_router_topk_scatter_f32_case(k_rts, "rts_f32_M1_ne256_k8",
                                         1, 256, 256, 0, 8, 1, nullptr, {});
        run_router_topk_scatter_f32_case(k_rts, "rts_f32_M16_ne256_ep128_prot",
                                         16, 256, 128, 128, 8, 1, "3,17,64", { 3, 17, 64 });
        run_router_topk_scatter_f32_case(k_rts, "rts_f32_M32_ne512_k10",
                                         32, 512, 512, 0, 10, 1, nullptr, {});

        run_router_gemm_topk_scatter_f32_case(k_rgts, k_rts, "rgts_f32_M1_K2048_ne256_gate",
                                              1, 2048, 256, 256, 0, 8, 1, true, nullptr);
        run_router_gemm_topk_scatter_f32_case(k_rgts, k_rts, "rgts_f32_M8_K2048_ne256_nogate",
                                              8, 2048, 256, 256, 0, 8, 1, false, nullptr);
        run_router_gemm_topk_scatter_f32_case(k_rgts, k_rts, "rgts_f32_M16_K2048_ep128_prot",
                                              16, 2048, 256, 128, 128, 8, 1, true, "2,15");
        run_router_gemm_topk_scatter_f32_case(k_rgts, k_rts, "rgts_f32_M64_K128_ne512_k10",
                                              64, 128, 512, 512, 0, 10, 1, true, nullptr);

        test_router_f32_refusals(k_rt, k_rts, k_rgts);
    }

    if (k_hce_f && k_hcw_f && k_hcr_f && k_hcwr_f) {
        std::printf("[GPU] f32-residual hc_{enter,write,read,write_read}_f32 suite...\n");
        run_hc_enter_write_f32_cases(k_hce_f, k_hcw_f);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M1_n2048_lr320",         1, 2048, 4, 320, 1,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M2_n2048_lr320_g",       2, 2048, 4, 320, 1,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M3_n2048_noinj_g",       3, 2048, 4, 256, 0,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M4_n2048_i8_rot_g",      4, 2048, 4, 320, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M5_n2048_lr300_g",       5, 2048, 4, 300, 1,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M6_n2048_lr320_g",       6, 2048, 4, 320, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M7_n2560_lr320_g",       7, 2560, 4, 320, 1,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M8_n2560_lr320_g",       8, 2560, 4, 320, 1,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M4_n128_fast_a",         4,  128, 4, 256, 1,   0, 0);
        // m464 dimensions at the fast/tiled boundary and for the 35-token reproducer.
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M8_n2048_i8_rot",   8, 2048, 4, 256, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M9_n2048_i8_rot",   9, 2048, 4, 256, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M35_n2048_i8_rot", 35, 2048, 4, 256, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M16_n2048_i8_rot",      16, 2048, 4, 320, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M32_n2048_noinj",       32, 2048, 4, 256, 0,   0, 0);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M37_n2048_lr300_tail",  37, 2048, 4, 300, 1, 128, 1);
        run_hc_read_f32_case(k_hcr_f, "hcr_f32_M4_hc3_fallback",        4,  256, 3, 128, 1,   0, 0);
        run_hc_read_f32_chunk_invariance(k_hcr_f);
        run_hc_write_read_f32_cases(k_hcwr_f, k_hcw_f, k_hcr_f);
    }

    if (k_gwf && k_gwrf) {
        std::printf("[GPU] f32-residual gather_hc_write & gather_hc_write_read suite...\n");
        run_gather_hc_f32_cases(k_gwf, k_gwrf, "M1_n2048_k8_sh1",   1, 2048, 4,  8, 320, true,  1);
        run_gather_hc_f32_cases(k_gwf, k_gwrf, "M6_n2048_k8_sh1",   6, 2048, 4,  8, 320, true,  1);
        run_gather_hc_f32_cases(k_gwf, k_gwrf, "M8_n2048_k8_sh1",   8, 2048, 4,  8, 320, true,  1);
        run_gather_hc_f32_cases(k_gwf, k_gwrf, "M16_n2048_k10_sh0",16, 2048, 4, 10, 256, false, 0);
    }

    if (k_arwrf && k_arwrfh) {
        std::printf("[GPU] f32-residual ar_hc_write_read_f32 (P2P + host) suite...\n");
        run_ar_hc_write_read_f32_case(k_arwrf,  "arwrf_p2p_M1_n2048_lr320",  9101,  1, 2048, 4, 320, 1);
        run_ar_hc_write_read_f32_case(k_arwrf,  "arwrf_p2p_M6_n2048_lr320",  9106,  6, 2048, 4, 320, 1);
        run_ar_hc_write_read_f32_case(k_arwrf,  "arwrf_p2p_M16_n2048_lr320", 9102, 16, 2048, 4, 320, 1);
        run_ar_hc_write_read_f32_case(k_arwrfh, "arwrf_host_M16_n2048_lr320",9103, 16, 2048, 4, 320, 1);
    }

    if (k_argwrf && k_argwrfh) {
        std::printf("[GPU] f32-residual ar_gather_hc_write_read_f32 (P2P + host) suite...\n");
        run_ar_gather_hc_write_read_f32_case(k_argwrf,  "argwrf_p2p_M1_k8_sh1",  9104,  1, 2048, 4, 8, 320, true, 1);
        run_ar_gather_hc_write_read_f32_case(k_argwrf,  "argwrf_p2p_M6_k8_sh1",  9107,  6, 2048, 4, 8, 320, true, 1);
        run_ar_gather_hc_write_read_f32_case(k_argwrfh, "argwrf_host_M8_k8_sh1", 9105,  8, 2048, 4, 8, 320, true, 1);
    }

    if (k_ple_f && k_add_f && k_gr_f) {
        std::printf("[GPU] f32-residual ple_gate_f32, add_f32_bf16 & gather_rows_f32 suite...\n");
        run_ple_add_gather_f32_cases(k_ple_f, k_add_f, k_gr_f);
    }

    dlclose(handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_qwen4moe_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_qwen4moe_gpu_test: all checks passed\n");
    return 0;
}
