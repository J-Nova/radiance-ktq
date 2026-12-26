// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_hy4flash_gpu_test.hip -- RDNA 4 device tests for libr4d_hy4flash.so delta kernels.
 *
 * Usage: libr4d_hy4flash_gpu_test /path/to/libr4d_hy4flash.so
 *
 * Covers libr4d_hy4flash OOT-only delta kernels, chained (chain=1) vs unchained (chain=0)
 * bit-exact parity, edge heights M = 1..128, zero stock v2.13.0 shadow checks, and refusals:
 *   1. moe_gather_inv_i8g (decode 16-slot & prefill wide paths, bf16 & f32 weights,
 *      group=128 & 256, form=2 vs form=3 parity, CPU FWHT+i8g reference).
 *   2. mla_row_norm_rope_store_bf16 (bf16 + i8/wht128 KV, gptj + imrope_gptj, f32 + bf16 gain).
 *   3. dsa_query_i8 (standard [M, 128] + multi-head [T, 64*128] flatten).
 *   4. quant_act_fp8_grp (group=16/64) + dequant_fp8_bf16 + had_quant_act_fp8 chain parity.
 *   5. cast_rowtopk_f32 (R=8/24, chain=0 == chain=1 bit-exact + CPU top-k reference).
 *   6. hy4_qsa_select_bf16 (signed/unsigned, own=0/1, chain parity, wide M=65 prefill path).
 *   7. hy4_kv_store_i8 + hy4_kv_store_streamed_i8 (chain parity, negative slots, ring residency).
 *   8. dsa_score_fp8_h16, dsa_score_i8_h16, dsa_score_i8 (NT=1/2, CPU ref, H=32 FP8 refusal).
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>

#include "r4d_row_i8_geom.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <tuple>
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

uint64_t g_rng = 0xD1B54A32D192ED03ull;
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

void host_fwht_128(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

int64_t floor_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

int host_imrope_comp(int pair_idx, int sh, int sw) {
    if (pair_idx % 3 == 1 && pair_idx < 3 * sh) return 1;
    if (pair_idx % 3 == 2 && pair_idx < 3 * sw) return 2;
    return 0;
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
        if (n) HIPCHECK(hipMemset(ptr, 0, n * sizeof(T)));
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



struct Hy4Kernels {
    void* handle = nullptr;
    const RadKernelInfo* dsa_score_fp8_h16 = nullptr;
    const RadKernelInfo* dsa_score_i8 = nullptr;
    const RadKernelInfo* dsa_score_i8_h16 = nullptr;
    const RadKernelInfo* dsa_query_i8 = nullptr;
    const RadKernelInfo* hy4_kv_store_i8 = nullptr;
    const RadKernelInfo* hy4_kv_store_streamed_i8 = nullptr;
    const RadKernelInfo* hy4_qsa_select_bf16 = nullptr;
    const RadKernelInfo* mla_row_norm_rope_store = nullptr;
    const RadKernelInfo* moe_gather_inv_i8g = nullptr;
    const RadKernelInfo* cast_rowtopk_f32 = nullptr;
    const RadKernelInfo* dequant_fp8_bf16 = nullptr;
    const RadKernelInfo* quant_act_fp8_grp = nullptr;
    const RadKernelInfo* had_quant_act_fp8 = nullptr;
};

Hy4Kernels load_plugin(const char* path) {
    Hy4Kernels k{};
    k.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!k.handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        std::exit(2);
    }
    auto kc = reinterpret_cast<int (*)()>(dlsym(k.handle, "rad_kernel_count"));
    auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(k.handle, "rad_kernel_at"));
    auto ch = reinterpret_cast<int (*)(int)>(dlsym(k.handle, "rad_kernel_chain"));
    auto open_fn = reinterpret_cast<int (*)()>(dlsym(k.handle, "rad_plugin_open"));
    check(kc && ka && ch && open_fn, "required ABI symbols present");
    if (open_fn) check(open_fn() == RAD_OK, "rad_plugin_open == RAD_OK on gfx12");

    auto check_bind = [&](const RadKernelInfo* row, int idx, const char* name,
                          const RadKernelInfo*& dst, int expect_chain) {
        if (std::strcmp(row->name, name) == 0) {
            dst = row;
            check(ch(idx) == expect_chain, "rad_kernel_chain matches expected for delta kernel");
        }
    };

    const char* const ar_chained_names[] = {
        "ar_rmsnorm_ihc_junction",
        "ar_rmsnorm_ihc_junction_host",
    };
    int ar_chained_found = 0;

    const int n = kc ? kc() : 0;
    check(n == 15, "libr4d_hy4flash exposes exact 15 delta rows (14 base + 1 host twin)");
    int shadow_stock = 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* row = ka(i);
        if (!row || !row->name) continue;
        if (std::strcmp(row->name, "dsa_score_fp8") == 0 ||
            std::strcmp(row->name, "mla_attn_paged_sink_bf16") == 0 ||
            std::strcmp(row->name, "mla_attn_sel_sink_bf16") == 0 ||
            std::strcmp(row->name, "engram_ids_i32") == 0 ||
            std::strcmp(row->name, "ihc_pre_bf16") == 0 ||
            std::strcmp(row->name, "hy4_host_embed_lookup_q") == 0 ||
            std::strcmp(row->name, "embed_lookup_q_bf16") == 0 ||
            std::strcmp(row->name, "ar_rmsnorm_ihc_junction_4rank") == 0 ||
            std::strcmp(row->name, "ar_rmsnorm_ihc_junction_4rank_lane") == 0) {
            ++shadow_stock;
        }
        check_bind(row, i, "dsa_score_fp8_h16", k.dsa_score_fp8_h16, 2);
        check_bind(row, i, "dsa_score_i8", k.dsa_score_i8, 2);
        check_bind(row, i, "dsa_score_i8_h16", k.dsa_score_i8_h16, 2);
        check_bind(row, i, "dsa_query_i8", k.dsa_query_i8, 2);
        check_bind(row, i, "hy4_kv_store_i8", k.hy4_kv_store_i8, 2);
        check_bind(row, i, "hy4_kv_store_streamed_i8", k.hy4_kv_store_streamed_i8, 2);
        check_bind(row, i, "hy4_qsa_select_bf16", k.hy4_qsa_select_bf16, 2);
        check_bind(row, i, "mla_row_norm_rope_store_bf16", k.mla_row_norm_rope_store, 2);
        check_bind(row, i, "moe_gather_inv_i8g", k.moe_gather_inv_i8g, 2);
        check_bind(row, i, "cast_rowtopk_f32", k.cast_rowtopk_f32, 2);
        check_bind(row, i, "dequant_fp8_bf16", k.dequant_fp8_bf16, 2);
        check_bind(row, i, "quant_act_fp8_grp", k.quant_act_fp8_grp, 2);
        check_bind(row, i, "had_quant_act_fp8", k.had_quant_act_fp8, 2);
        for (const char* ar_name : ar_chained_names) {
            if (std::strcmp(row->name, ar_name) == 0) {
                ++ar_chained_found;
                check(ch(i) == 2, "rad_kernel_chain == 2 for ar_rmsnorm_ihc_junction row");
            }
        }
    }

    check(ar_chained_found == 2, "both 2-rank ar_rmsnorm_ihc_junction rows (P2P + host twin) report chain == 2");
    check(shadow_stock == 0, "zero stock v2.13.0 duplicate rows present");
    check(k.dsa_score_fp8_h16 && k.dsa_score_i8 && k.dsa_score_i8_h16 && k.dsa_query_i8 &&
              k.hy4_kv_store_i8 && k.hy4_kv_store_streamed_i8 && k.hy4_qsa_select_bf16 &&
              k.mla_row_norm_rope_store && k.moe_gather_inv_i8g && k.cast_rowtopk_f32 &&
              k.dequant_fp8_bf16 && k.quant_act_fp8_grp && k.had_quant_act_fp8,
          "all 13 non-AR delta kernel rows resolved");
    return k;
}


/* ================================================================ 2. moe_gather_inv_i8g */

void ref_moe_gather_inv_i8g(
    const uint16_t* ye, const float* ew_f, const int32_t* inv,
    int M, int n, int top_k, int g8,
    std::vector<uint16_t>& y_out, std::vector<int8_t>& q8_out, std::vector<float>& s8_out)
{
    y_out.assign((size_t)M * n, 0);
    q8_out.assign((size_t)M * n, 0);
    s8_out.assign((size_t)M * (n / g8), 0.0f);

    for (int t = 0; t < M; ++t) {
        std::vector<float> row_bf(n, 0.0f);
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                const int idx = inv[(size_t)t * top_k + j];
                if (idx < 0) continue;
                acc += ew_f[(size_t)t * top_k + j] * bf2f(ye[(size_t)idx * n + c]);
            }
            const uint16_t b = f2bf(acc);
            y_out[(size_t)t * n + c] = b;
            row_bf[c] = bf2f(b);
        }
        /* Rotate each 128-wide block with unnormalized FWHT, then quantize per g8 group. */
        std::vector<float> rot = row_bf;
        for (int b = 0; b < n; b += 128) host_fwht_128(rot.data() + b);
        for (int g = 0; g < n / g8; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < g8; ++i) amax = std::max(amax, std::fabs(rot[g * g8 + i]));
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            s8_out[(size_t)t * (n / g8) + g] = sc;
            const float inv_s = 1.0f / sc;
            for (int i = 0; i < g8; ++i) {
                const float v = std::min(std::max(rot[g * g8 + i] * inv_s, -127.0f), 127.0f);
                q8_out[(size_t)t * n + g * g8 + i] = (int8_t)(int)std::nearbyintf(v);
            }
        }
    }
}

void test_moe_gather_i8g_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] moe_gather_inv_i8g (M=1..128, bf16/f32 ew, g8=128/256, chain parity)...\n");
    const int top_k = 16, n = 512;

    for (auto [M, f32_w, g8] : {
             std::tuple<int,bool,int>{1,   false, 128},
             std::tuple<int,bool,int>{16,  true,  256},
             std::tuple<int,bool,int>{32,  false, 128},
             std::tuple<int,bool,int>{33,  true,  128},
             std::tuple<int,bool,int>{64,  false, 256},
             std::tuple<int,bool,int>{65,  true,  128},
             std::tuple<int,bool,int>{128, false, 256},
         }) {
        const int T = M * top_k;
        std::vector<uint16_t> ye((size_t)T * n);
        for (auto& v : ye) v = f2bf(rndf(-0.6f, 0.6f));
        std::vector<float> ew_f((size_t)M * top_k);
        std::vector<uint16_t> ew_b((size_t)M * top_k);
        for (size_t i = 0; i < ew_f.size(); ++i) {
            const float w = rndf(0.02f, 0.25f);
            ew_b[i] = f2bf(w);
            ew_f[i] = f32_w ? w : bf2f(ew_b[i]);
        }
        std::vector<int32_t> inv((size_t)M * top_k);
        for (int t = 0; t < M; ++t) {
            for (int j = 0; j < top_k; ++j) {
                inv[(size_t)t * top_k + j] = ((t + j) % 13 == 5) ? -1 : ((t * top_k + j * 7 + 3) % T);
            }
        }

        std::vector<uint16_t> ref_y;
        std::vector<int8_t> ref_q8;
        std::vector<float> ref_s8;
        ref_moe_gather_inv_i8g(ye.data(), ew_f.data(), inv.data(), M, n, top_k, g8,
                               ref_y, ref_q8, ref_s8);

        DevBuf<uint16_t> d_ye(ye), d_ewb(ew_b), d_y0(M * n), d_y1(M * n);
        DevBuf<float> d_ewf(ew_f), d_s0(M * (n / g8)), d_s1(M * (n / g8));
        DevBuf<int32_t> d_inv(inv);
        DevBuf<int8_t> d_q0(M * n), d_q1(M * n);

        for (int ch : { 0, 1 }) {
            RadTensor ts[6] = {
                mk_t(d_ye.ptr, RAD_BF16, { T, n }),
                f32_w ? mk_t(d_ewf.ptr, RAD_F32, { M, top_k }) : mk_t(d_ewb.ptr, RAD_BF16, { M, top_k }),
                mk_t(d_inv.ptr, RAD_I32, { M, top_k }),
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_I8, { M, n }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, n / g8 }),
                mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { M, n }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("top_k", top_k),
                RAD_INT("group", g8), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.moe_gather_inv_i8g->launch(&a, nullptr) == RAD_OK, "moe_gather_inv_i8g launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto y0 = d_y0.to_host(), y1 = d_y1.to_host();
        const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
        const auto s0 = d_s0.to_host(), s1 = d_s1.to_host();
        check(y0 == y1 && q0 == q1 && s0 == s1, "moe_gather_inv_i8g chain=0 == chain=1 bit-exact");

        float max_ydiff = 0.0f, max_sdiff = 0.0f;
        int max_qdiff = 0;
        for (size_t i = 0; i < ref_y.size(); ++i)
            max_ydiff = std::max(max_ydiff, std::fabs(bf2f(y0[i]) - bf2f(ref_y[i])));
        for (size_t i = 0; i < ref_s8.size(); ++i)
            max_sdiff = std::max(max_sdiff, std::fabs(s0[i] - ref_s8[i]));
        for (size_t i = 0; i < ref_q8.size(); ++i)
            max_qdiff = std::max(max_qdiff, std::abs((int)q0[i] - (int)ref_q8[i]));

        check(max_ydiff <= 2e-2f, "moe_gather_inv_i8g y matches ref");
        check(max_sdiff <= 2e-3f, "moe_gather_inv_i8g q8_scale matches ref");
        check(max_qdiff <= 2, "moe_gather_inv_i8g q8 matches ref within 2 codes");
        std::printf("  ok moe_gather_inv_i8g M=%3d f32_w=%d g8=%3d y_diff=%.5f s_diff=%.5f q_diff=%d\n",
                    M, (int)f32_w, g8, max_ydiff, max_sdiff, max_qdiff);
    }

    /* Cross-check form=2 (wide) vs form=3 (16-slot decode) bit-exact parity at M=33. */
    {
        const int M = 33, T = M * top_k, g8 = 128;
        std::vector<uint16_t> ye((size_t)T * n);
        for (auto& v : ye) v = f2bf(rndf(-0.5f, 0.5f));
        std::vector<float> ew((size_t)M * top_k);
        for (auto& v : ew) v = rndf(0.05f, 0.2f);
        std::vector<int32_t> inv((size_t)M * top_k);
        for (int i = 0; i < T; ++i) inv[i] = i;
        DevBuf<uint16_t> d_ye(ye), d_y2(M * n), d_y3(M * n);
        DevBuf<float> d_ew(ew), d_s2(M * (n / g8)), d_s3(M * (n / g8));
        DevBuf<int32_t> d_inv(inv);
        DevBuf<int8_t> d_q2(M * n), d_q3(M * n);
        for (int form : { 2, 3 }) {
            RadTensor ts[6] = {
                mk_t(d_ye.ptr, RAD_BF16, { T, n }), mk_t(d_ew.ptr, RAD_F32, { M, top_k }),
                mk_t(d_inv.ptr, RAD_I32, { M, top_k }),
                mk_t(form == 2 ? d_q2.ptr : d_q3.ptr, RAD_I8, { M, n }),
                mk_t(form == 2 ? d_s2.ptr : d_s3.ptr, RAD_F32, { M, n / g8 }),
                mk_t(form == 2 ? d_y2.ptr : d_y3.ptr, RAD_BF16, { M, n }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("top_k", top_k),
                RAD_INT("group", g8), RAD_STR("dtype", "bf16"), RAD_INT("form", form),
            };
            RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.moe_gather_inv_i8g->launch(&a, nullptr) == RAD_OK, "moe_gather_inv_i8g form pin ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_y2.to_host() == d_y3.to_host() && d_q2.to_host() == d_q3.to_host() &&
                  d_s2.to_host() == d_s3.to_host(),
              "moe_gather_inv_i8g form=2 == form=3 bit-exact");
    }
}

/* ================================================================ 3. mla_row_norm_rope_store & mla_sink */

void ref_mla_row_front(
    std::vector<uint16_t>& row, const float* gain,
    const int32_t* pos, bool imrope, int sec_h, int sec_w,
    const int32_t* slots, int M, int L, int R, int bs, int n_blocks,
    float eps, double theta, bool kvi8,
    std::vector<uint16_t>& kv_bf16, std::vector<uint8_t>& kv_i8)
{
    const int W = L + R;
    const int row_bytes_i8 = r4d_row_i8::row_bytes(L, R);
    for (int m = 0; m < M; ++m) {
        uint16_t* yr = row.data() + (size_t)m * W;
        double ss = 0.0;
        for (int i = 0; i < L; ++i) {
            const float v = bf2f(yr[i]);
            ss += (double)v * (double)v;
        }
        const float ns = 1.0f / std::sqrt((float)(ss / (double)L) + eps);
        for (int i = 0; i < L; ++i) yr[i] = f2bf(bf2f(yr[i]) * ns * gain[i]);

        for (int i = 0; i < R / 2; ++i) {
            const int comp = imrope ? host_imrope_comp(i, sec_h, sec_w) : 0;
            const int pv = imrope ? pos[(size_t)comp * M + m] : pos[m];
            const double inv_freq = 1.0 / std::pow(theta, (double)(2 * i) / (double)R);
            const double ang = (double)pv * inv_freq;
            const float cc = (float)std::cos(ang), sn = (float)std::sin(ang);
            const float x0 = bf2f(yr[L + 2 * i]), x1 = bf2f(yr[L + 2 * i + 1]);
            yr[L + 2 * i] = f2bf(x0 * cc - x1 * sn);
            yr[L + 2 * i + 1] = f2bf(x0 * sn + x1 * cc);
        }

        const int sl = slots[m];
        if (sl < 0 || sl / bs >= n_blocks) continue;
        const size_t base = (size_t)(sl / bs) * bs + (size_t)(sl % bs);
        if (!kvi8) {
            std::memcpy(kv_bf16.data() + base * W, yr, (size_t)W * sizeof(uint16_t));
        } else {
            uint8_t* dst = kv_i8.data() + base * row_bytes_i8;
            float* scs = (float*)(dst + r4d_row_i8::scales_offset(L));
            for (int b = 0; b < L / 128; ++b) {
                float v[128];
                for (int j = 0; j < 128; ++j) v[j] = bf2f(yr[b * 128 + j]);
                host_fwht_128(v);
                float amax = 0.0f;
                for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
                if (amax > 0.0f) {
                    const float qsc = amax * (1.0f / 127.0f);
                    scs[b] = qsc * r4d_row_i8::kRotScale;
                    for (int j = 0; j < 128; ++j) {
                        const float q = std::min(std::max(v[j] / qsc, -127.0f), 127.0f);
                        dst[b * 128 + j] = (uint8_t)(int8_t)(int)std::nearbyintf(q);
                    }
                } else {
                    scs[b] = 1.0f;
                    std::memset(dst + b * 128, 0, 128);
                }
            }
            std::memcpy(dst + r4d_row_i8::rope_offset(L), yr + L, (size_t)R * sizeof(uint16_t));
        }
    }
}

void test_mla_row_front_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] mla_row_norm_rope_store_bf16 (bf16 + i8/wht128 KV, M=1..128)...\n");
    constexpr int L = 512, R = 64, W = L + R, bs = 16;
    const int row_bytes_i8 = r4d_row_i8::row_bytes(L, R);

    /* Part A: mla_row_norm_rope_store (bf16 & i8 KV, gptj & imrope_gptj, f32 & bf16 gain) */
    for (auto [M, kvi8, imrope, bf_gain] : {
             std::tuple<int,bool,bool,bool>{1,   false, false, false},
             std::tuple<int,bool,bool,bool>{16,  true,  false, true},
             std::tuple<int,bool,bool,bool>{64,  false, true,  false},
             std::tuple<int,bool,bool,bool>{65,  true,  true,  false},
             std::tuple<int,bool,bool,bool>{128, true,  false, false},
         }) {
        const int n_blocks = (M + bs - 1) / bs + 2;
        std::vector<uint16_t> row_init((size_t)M * W);
        for (auto& v : row_init) v = f2bf(rndf(-0.9f, 0.9f));
        std::vector<float> gain_f(L);
        std::vector<uint16_t> gain_b(L);
        for (int i = 0; i < L; ++i) {
            const float g = rndf(0.5f, 1.5f);
            gain_b[i] = f2bf(g);
            gain_f[i] = bf_gain ? bf2f(gain_b[i]) : g;
        }
        std::vector<int32_t> pos((size_t)(imrope ? 3 : 1) * M);
        for (int i = 0; i < (int)pos.size(); ++i) pos[i] = (i * 3 + 7) % 1024;
        std::vector<int32_t> slots(M);
        for (int m = 0; m < M; ++m) slots[m] = (m % 17 == 11) ? -1 : m;

        std::vector<uint16_t> ref_row = row_init;
        std::vector<uint16_t> ref_kv_b((size_t)n_blocks * bs * W, 0);
        std::vector<uint8_t> ref_kv_i((size_t)n_blocks * bs * row_bytes_i8, 0);
        ref_mla_row_front(ref_row, gain_f.data(), pos.data(), imrope, 10, 10,
                          slots.data(), M, L, R, bs, n_blocks, 1e-6f, 10000.0, kvi8,
                          ref_kv_b, ref_kv_i);

        DevBuf<uint16_t> d_r0(row_init), d_r1(row_init), d_gb(gain_b);
        DevBuf<float> d_gf(gain_f);
        DevBuf<int32_t> d_pos(pos), d_sl(slots);
        DevBuf<uint16_t> d_kvb0((size_t)n_blocks * bs * W), d_kvb1((size_t)n_blocks * bs * W);
        DevBuf<uint8_t> d_kvi0((size_t)n_blocks * bs * row_bytes_i8), d_kvi1((size_t)n_blocks * bs * row_bytes_i8);

        for (int ch : { 0, 1 }) {
            RadTensor ts[5] = {
                mk_t(ch ? d_r1.ptr : d_r0.ptr, RAD_BF16, { M, W }),
                bf_gain ? mk_t(d_gb.ptr, RAD_BF16, { L }) : mk_t(d_gf.ptr, RAD_F32, { L }),
                imrope ? mk_t(d_pos.ptr, RAD_I32, { 3, M }) : mk_t(d_pos.ptr, RAD_I32, { M }),
                mk_t(d_sl.ptr, RAD_I32, { M }),
                kvi8 ? mk_t(ch ? d_kvi1.ptr : d_kvi0.ptr, RAD_I8, { n_blocks, 1, bs, row_bytes_i8 })
                     : mk_t(ch ? d_kvb1.ptr : d_kvb0.ptr, RAD_BF16, { n_blocks, 1, bs, W }),
            };
            std::vector<RadParam> ps = {
                RAD_INT("M", M), RAD_INT("latent", L), RAD_INT("rope_dim", R),
                RAD_F64("eps", 1e-6), RAD_F64("theta", 10000.0), RAD_F64("scale", 1.0),
                RAD_STR("mode", imrope ? "imrope_gptj" : "gptj"),
                RAD_INT("block_size", bs), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            if (imrope) ps.push_back(RAD_STR("sections", "12 10 10"));
            RadArgs a{ ts, 5, ps.data(), (int)ps.size(), nullptr, 0 };
            check(hk.mla_row_norm_rope_store->launch(&a, nullptr) == RAD_OK,
                  "mla_row_norm_rope_store launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto r0 = d_r0.to_host(), r1 = d_r1.to_host();
        check(r0 == r1, "mla_row_norm_rope_store row chain=0 == chain=1 bit-exact");
        float max_rdiff = 0.0f;
        for (size_t i = 0; i < ref_row.size(); ++i)
            max_rdiff = std::max(max_rdiff, std::fabs(bf2f(r0[i]) - bf2f(ref_row[i])));
        check(max_rdiff <= 2e-2f, "mla_row_norm_rope_store row matches ref");

        if (!kvi8) {
            const auto k0 = d_kvb0.to_host(), k1 = d_kvb1.to_host();
            check(k0 == k1, "mla_row_norm_rope_store bf16 kv chain=0 == chain=1 bit-exact");
            float max_kdiff = 0.0f;
            for (size_t i = 0; i < ref_kv_b.size(); ++i)
                max_kdiff = std::max(max_kdiff, std::fabs(bf2f(k0[i]) - bf2f(ref_kv_b[i])));
            check(max_kdiff <= 2e-2f, "mla_row_norm_rope_store bf16 kv matches ref");
        } else {
            const auto k0 = d_kvi0.to_host(), k1 = d_kvi1.to_host();
            check(k0 == k1, "mla_row_norm_rope_store i8 kv chain=0 == chain=1 bit-exact");
            int max_cdiff = 0;
            for (int m = 0; m < M; ++m) {
                if (slots[m] < 0) continue;
                const size_t base = (size_t)slots[m] * row_bytes_i8;
                for (int d = 0; d < L; ++d) {
                    const int c0 = (int)(int8_t)k0[base + d];
                    const int cr = (int)(int8_t)ref_kv_i[base + d];
                    max_cdiff = std::max(max_cdiff, std::abs(c0 - cr));
                }
            }
            check(max_cdiff <= 2, "mla_row_norm_rope_store i8 codes match ref within 2");
        }
        std::printf("  ok mla_row_norm_rope_store M=%3d i8=%d imrope=%d bf_gain=%d rdiff=%.5f\n",
                    M, (int)kvi8, (int)imrope, (int)bf_gain, max_rdiff);
    }
}

void test_dsa_query_i8_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] dsa_query_i8 (standard [M, 128] + multi-head [T, 64*128] flatten)...\n");
    if (!hk.dsa_query_i8) return;
    struct Case { int T; int H; };
    const Case cases[] = { { 17, 1 }, { 6, 64 }, { 27, 64 } };
    for (const Case& c : cases) {
        const int M = c.T * c.H;
        std::vector<uint16_t> h_x((size_t)M * 128);
        for (auto& v : h_x) v = f2bf(rndf(-3.0f, 3.0f));
        std::vector<int8_t> ref_q((size_t)M * 128);
        std::vector<float> ref_s((size_t)M);
        for (int r = 0; r < M; ++r) {
            float v[128];
            for (int d = 0; d < 128; ++d) v[d] = bf2f(h_x[(size_t)r * 128 + d]);
            host_fwht_128(v);
            float am = 1e-4f;
            for (int d = 0; d < 128; ++d) {
                v[d] *= 0.08838834764831845f;
                am = std::max(am, std::fabs(v[d]));
            }
            const float sc = am * (1.0f / 127.0f);
            ref_s[(size_t)r] = sc;
            const float inv = 1.0f / sc;
            for (int d = 0; d < 128; ++d) {
                const float clamped = std::min(std::max(v[d] * inv, -127.0f), 127.0f);
                ref_q[(size_t)r * 128 + d] = (int8_t)std::lrintf(clamped);
            }
        }
        DevBuf<uint16_t> d_x(h_x);
        DevBuf<int8_t> d_q((size_t)M * 128), d_q_ch((size_t)M * 128);
        DevBuf<float> d_s((size_t)M), d_s_ch((size_t)M);
        RadTensor ts[] = {
            mk_t(d_x.ptr, RAD_BF16, { c.T, c.H * 128 }),
            mk_t(d_q.ptr, RAD_I8, { M, 128 }),
            mk_t(d_s.ptr, RAD_F32, { M, 1 }),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", 128), RAD_STR("dtype", "bf16"), RAD_INT("chain", 0) };
        RadArgs a{ ts, 3, ps, 4, nullptr, 0 };
        check(hk.dsa_query_i8->launch(&a, nullptr) == RAD_OK, "dsa_query_i8 launch ok");
        RadTensor ts_ch[] = {
            mk_t(d_x.ptr, RAD_BF16, { c.T, c.H * 128 }),
            mk_t(d_q_ch.ptr, RAD_I8, { M, 128 }),
            mk_t(d_s_ch.ptr, RAD_F32, { M, 1 }),
        };
        RadParam ps_ch[] = { RAD_INT("M", M), RAD_INT("n", 128), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs a_ch{ ts_ch, 3, ps_ch, 4, nullptr, 0 };
        check(hk.dsa_query_i8->launch(&a_ch, nullptr) == RAD_OK, "dsa_query_i8 chain=1 launch ok");
        HIPCHECK(hipDeviceSynchronize());
        auto got_q = d_q.to_host();
        auto got_s = d_s.to_host();
        check(got_q == d_q_ch.to_host() && got_s == d_s_ch.to_host(),
              "dsa_query_i8 chain=0 == chain=1 bit-exact");
        int max_qdiff = 0;
        float max_srel = 0.0f;
        for (int r = 0; r < M; ++r) {
            const float rel = std::fabs(got_s[(size_t)r] - ref_s[(size_t)r]) /
                              std::max(1e-6f, std::fabs(ref_s[(size_t)r]));
            if (rel > max_srel) max_srel = rel;
            for (int d = 0; d < 128; ++d) {
                const int diff = std::abs((int)got_q[(size_t)r * 128 + d] - (int)ref_q[(size_t)r * 128 + d]);
                if (diff > max_qdiff) max_qdiff = diff;
            }
        }
        check(max_qdiff <= 1 && max_srel < 1e-4f, "dsa_query_i8 matches CPU FWHT+i8 reference");
        std::printf("  ok dsa_query_i8 T=%d H=%d M=%d (max_qdiff=%d max_srel=%.2e)\n",
                    c.T, c.H, M, max_qdiff, max_srel);
    }
}


void test_quant_dequant_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] quant_act_fp8_grp + dequant_fp8_bf16 + had_quant_act_fp8 (chain parity)...\n");
    for (auto [M, n, g] : {
             std::tuple<int,int,int>{1,  16, 16},
             std::tuple<int,int,int>{32, 64, 64},
             std::tuple<int,int,int>{17, 64, 16},
         }) {
        const int nkb = (n + g - 1) / g;
        std::vector<uint16_t> h_x((size_t)M * n);
        for (auto& v : h_x) v = f2bf(rndf(-4.0f, 4.0f));
        DevBuf<uint16_t> d_x(h_x), d_y0((size_t)M * n), d_y1((size_t)M * n);
        DevBuf<uint8_t> d_q0((size_t)M * n), d_q1((size_t)M * n);
        DevBuf<float> d_s0((size_t)M * nkb), d_s1((size_t)M * nkb);

        for (int ch : { 0, 1 }) {
            RadTensor qts[3] = {
                mk_t(d_x.ptr, RAD_BF16, { M, n }),
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_F8E4M3, { M, n }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, nkb }),
            };
            RadParam qps[5] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", g),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs qa{ qts, 3, qps, 5, nullptr, 0 };
            check(hk.quant_act_fp8_grp->launch(&qa, nullptr) == RAD_OK,
                  "quant_act_fp8_grp launch ok");

            RadTensor dts[3] = {
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_F8E4M3, { M, n }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, nkb }),
                mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { M, n }),
            };
            RadArgs da{ dts, 3, qps, 5, nullptr, 0 };
            check(hk.dequant_fp8_bf16->launch(&da, nullptr) == RAD_OK,
                  "dequant_fp8_bf16 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_q0.to_host() == d_q1.to_host() && d_s0.to_host() == d_s1.to_host(),
              "quant_act_fp8_grp chain=0 == chain=1 bit-exact");
        const auto y0 = d_y0.to_host();
        check(y0 == d_y1.to_host(), "dequant_fp8_bf16 chain=0 == chain=1 bit-exact");
        float max_err = 0.0f;
        for (size_t i = 0; i < h_x.size(); ++i)
            max_err = std::max(max_err, std::fabs(bf2f(y0[i]) - bf2f(h_x[i])));
        check(max_err < 0.35f, "quant_act_fp8_grp -> dequant_fp8_bf16 roundtrip bounded");
        std::printf("  ok quant_act_fp8_grp + dequant M=%d n=%d g=%d max_err=%.4f\n",
                    M, n, g, max_err);
    }

    /* had_quant_act_fp8 (n=512, group=128, chain=0 == chain=1) */
    for (int M : { 1, 16, 64 }) {
        const int n = 512, nkb = n / 128;
        std::vector<uint16_t> h_x((size_t)M * n);
        for (auto& v : h_x) v = f2bf(rndf(-2.0f, 2.0f));
        DevBuf<uint16_t> d_x(h_x);
        DevBuf<uint8_t> d_q0((size_t)M * n), d_q1((size_t)M * n);
        DevBuf<float> d_s0((size_t)M * nkb), d_s1((size_t)M * nkb);
        for (int ch : { 0, 1 }) {
            RadTensor ts[3] = {
                mk_t(d_x.ptr, RAD_BF16, { M, n }),
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_F8E4M3, { M, n }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, nkb }),
            };
            RadParam ps[5] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 128),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
            check(hk.had_quant_act_fp8->launch(&a, nullptr) == RAD_OK,
                  "had_quant_act_fp8 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_q0.to_host() == d_q1.to_host() && d_s0.to_host() == d_s1.to_host(),
              "had_quant_act_fp8 chain=0 == chain=1 bit-exact");
        std::printf("  ok had_quant_act_fp8 M=%d n=%d chain parity\n", M, n);
    }
}

void test_cast_rowtopk_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] cast_rowtopk_f32 (M=1..16, R=8/24, chain parity + ref)...\n");
    for (auto [M, N, R] : {
             std::tuple<int,int,int>{1,  1024, 8},
             std::tuple<int,int,int>{8,  2048, 24},
         }) {
        std::vector<float> h_x((size_t)M * N);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rndf(-10.0f, 10.0f);
        DevBuf<float> d_x(h_x);
        DevBuf<int32_t> d_i0((size_t)M * R), d_i1((size_t)M * R);
        DevBuf<float> d_v0((size_t)M * R), d_v1((size_t)M * R);

        RadParam ps_base[5] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R),
            RAD_STR("dtype", "f32"), RAD_INT("chain", 0),
        };
        RadArgs a_sc{ nullptr, 0, ps_base, 4, nullptr, 0 };
        const int64_t sb = hk.cast_rowtopk_f32->scratch ? hk.cast_rowtopk_f32->scratch(&a_sc) : 0;
        DevBuf<uint8_t> d_scr((size_t)std::max<int64_t>(sb, 64));

        for (int ch : { 0, 1 }) {
            RadTensor ts[3] = {
                mk_t(d_x.ptr, RAD_F32, { M, N }),
                mk_t(ch ? d_i1.ptr : d_i0.ptr, RAD_I32, { M, R }),
                mk_t(ch ? d_v1.ptr : d_v0.ptr, RAD_F32, { M, R }),
            };
            RadParam ps[5] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R),
                RAD_STR("dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, sb > 0 ? d_scr.ptr : nullptr, std::max<int64_t>(sb, 0) };
            check(hk.cast_rowtopk_f32->launch(&a, nullptr) == RAD_OK,
                  "cast_rowtopk_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto i0 = d_i0.to_host(), i1 = d_i1.to_host();
        const auto v0 = d_v0.to_host(), v1 = d_v1.to_host();
        check(i0 == i1 && v0 == v1, "cast_rowtopk_f32 chain=0 == chain=1 bit-exact");

        /* Verify descending bf16-rounded top-R values against CPU sort. */
        bool ok_ref = true;
        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<float, int>> row((size_t)N);
            for (int j = 0; j < N; ++j) row[(size_t)j] = { bf2f(f2bf(h_x[(size_t)m * N + j])), j };
            std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int r = 0; r < R; ++r) {
                if (i0[(size_t)m * R + r] != row[(size_t)r].second ||
                    v0[(size_t)m * R + r] != row[(size_t)r].first) {
                    ok_ref = false;
                }
            }
        }
        check(ok_ref, "cast_rowtopk_f32 matches CPU bf16-rounded top-R reference");
        std::printf("  ok cast_rowtopk_f32 M=%d N=%d R=%d\n", M, N, R);
    }
}

uint32_t host_qsa_key(float v, int page, bool sgn) {
    if (!sgn) {
        if (page < 0 || !(v > -1e30f)) return 0u;
        const float clamped = v > 0.0f ? v : 0.0f;
        uint32_t u = 0;
        std::memcpy(&u, &clamped, sizeof(u));
        return u + 1u;
    }
    if (page < 0 || !std::isfinite(v)) return 0u;
    uint32_t bits = 0;
    if (v != 0.0f) std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

void ref_qsa_select(
    const float* score, const int32_t* bt, const int32_t* nc, const int32_t* pos,
    const int32_t* cu, int M, int nb, int topk, int ratio, int nseq, bool sgn, int ownq,
    std::vector<int32_t>& sel_out, std::vector<int32_t>& nsel_out, std::vector<int32_t>& su_out)
{
    sel_out.assign((size_t)M * (topk + 1), -1);
    nsel_out.assign((size_t)M, 0);
    su_out.assign((size_t)M, 0);
    for (int m = 0; m < M; ++m) {
        int seq = 0;
        for (int s = 0; s < nseq; ++s) {
            if (m >= cu[s] && m < cu[s + 1]) { seq = s; break; }
        }
        const int p = pos[m];
        const int own_lim = (p + 1 - ownq) / ratio;
        const int n = std::min(std::min(nc[seq], nb), own_lim);
        const float* sc = score + (size_t)m * nb;
        const int32_t* tb = bt + (size_t)seq * nb;
        int32_t* ou = sel_out.data() + (size_t)m * (topk + 1);

        struct Entry { uint32_t key; int b; int32_t page; };
        std::vector<Entry> live;
        for (int b = 0; b < n; ++b) {
            const uint32_t k = host_qsa_key(sc[b], tb[b], sgn);
            if (k != 0u) live.push_back({ k, b, tb[b] });
        }
        int out = 0;
        if (n <= topk || (int)live.size() <= topk) {
            for (const auto& e : live) ou[out++] = e.page;
        } else {
            std::vector<Entry> sorted = live;
            std::sort(sorted.begin(), sorted.end(), [](const Entry& a, const Entry& b) {
                if (a.key != b.key) return a.key > b.key;
                return a.b < b.b;
            });
            const uint32_t T = sorted[(size_t)topk - 1].key;
            int n_hi = 0;
            for (const auto& e : live) {
                if (e.key > T) ou[n_hi++] = e.page;
            }
            const int need = topk - n_hi;
            int taken_eq = 0;
            for (const auto& e : live) {
                if (e.key == T && taken_eq < need) ou[n_hi + taken_eq++] = e.page;
            }
            out = topk;
        }
        const int32_t part = ownq ? (p / ratio < nb ? tb[p / ratio] : -1)
                                  : (n < nb && (p + 1) % ratio != 0 ? tb[n] : -1);
        if (part >= 0) ou[out++] = part;
        nsel_out[(size_t)m] = out;
        su_out[(size_t)m] = (out == 0) ? 0 : (out - 1) * ratio + (p % ratio) + 1;
    }
}

void test_qsa_select_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] hy4_qsa_select_bf16 (signed/unsigned, own=0/1, chain parity, wide M=65)...\n");
    struct Case { int M, nseq, nb, topk, ratio, sgn, own; };
    const Case cases[] = {
        { 4,  2, 24, 6, 4, 1, 1 },
        { 4,  2, 24, 6, 4, 0, 0 },
        { 65, 1, 40, 8, 4, 1, 1 },
    };
    for (const Case& c : cases) {
        std::vector<float> score((size_t)c.M * c.nb);
        for (int m = 0; m < c.M; ++m) {
            for (int b = 0; b < c.nb; ++b) {
                score[(size_t)m * c.nb + b] = c.sgn ? rndf(-3.0f, 3.0f) : rndf(0.0f, 4.0f);
            }
            /* Inject exact ties and -inf sentinel to exercise deterministic tie-breaking. */
            if (c.nb >= 10) {
                score[(size_t)m * c.nb + 2] = 1.5f;
                score[(size_t)m * c.nb + 5] = 1.5f;
                score[(size_t)m * c.nb + 8] = 1.5f;
                score[(size_t)m * c.nb + 3] = -INFINITY;
            }
        }
        std::vector<int32_t> bt((size_t)c.nseq * c.nb);
        for (int s = 0; s < c.nseq; ++s) {
            for (int b = 0; b < c.nb; ++b) {
                bt[(size_t)s * c.nb + b] = (b == 6) ? -1 : (100 * s + b + 1);
            }
        }
        std::vector<int32_t> nc(c.nseq, c.nb);
        std::vector<int32_t> cu(c.nseq + 1, 0);
        if (c.nseq == 2) {
            cu = { 0, 2, c.M };
            nc = { 20, 22 };
        } else {
            cu = { 0, c.M };
            nc = { c.nb };
        }
        std::vector<int32_t> pos(c.M);
        for (int m = 0; m < c.M; ++m) {
            if (c.M == 4) {
                /* Mix block boundary ((p+1)%4 == 0 -> p=31, 63) and mid-block (p=30, 50). */
                const int preset[4] = { 31, 30, 63, 50 };
                pos[m] = preset[m];
            } else {
                pos[m] = (m < 4) ? (4 * m + 2) : (c.nb * c.ratio - 1 - (m % 8));
            }
        }

        std::vector<int32_t> ref_sel, ref_nsel, ref_su;
        ref_qsa_select(score.data(), bt.data(), nc.data(), pos.data(), cu.data(),
                       c.M, c.nb, c.topk, c.ratio, c.nseq, c.sgn != 0, c.own,
                       ref_sel, ref_nsel, ref_su);

        DevBuf<float> d_sc(score);
        DevBuf<int32_t> d_bt(bt), d_nc(nc), d_pos(pos), d_cu(cu);
        DevBuf<int32_t> d_sel0((size_t)c.M * (c.topk + 1)), d_sel1((size_t)c.M * (c.topk + 1));
        DevBuf<int32_t> d_ns0(c.M), d_ns1(c.M), d_su0(c.M), d_su1(c.M);

        for (int ch : { 0, 1 }) {
            RadTensor ts[8] = {
                mk_t(d_sc.ptr, RAD_F32, { c.M, c.nb }),
                mk_t(d_bt.ptr, RAD_I32, { c.nseq, c.nb }),
                mk_t(d_nc.ptr, RAD_I32, { c.nseq }),
                mk_t(d_pos.ptr, RAD_I32, { c.M }),
                mk_t(d_cu.ptr, RAD_I32, { c.nseq + 1 }),
                mk_t(ch ? d_sel1.ptr : d_sel0.ptr, RAD_I32, { c.M, c.topk + 1 }),
                mk_t(ch ? d_ns1.ptr : d_ns0.ptr, RAD_I32, { c.M }),
                mk_t(ch ? d_su1.ptr : d_su0.ptr, RAD_I32, { c.M }),
            };
            RadParam ps[] = {
                RAD_INT("M", c.M), RAD_INT("blocks", c.nb), RAD_INT("topk", c.topk),
                RAD_INT("ratio", c.ratio), RAD_INT("seqs", c.nseq),
                RAD_INT("signed", c.sgn), RAD_INT("own", c.own), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 8, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.hy4_qsa_select_bf16->launch(&a, nullptr) == RAD_OK,
                  "hy4_qsa_select_bf16 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto sel0 = d_sel0.to_host(), sel1 = d_sel1.to_host();
        const auto ns0 = d_ns0.to_host(), ns1 = d_ns1.to_host();
        const auto su0 = d_su0.to_host(), su1 = d_su1.to_host();
        check(sel0 == sel1 && ns0 == ns1 && su0 == su1,
              "hy4_qsa_select_bf16 chain=0 == chain=1 bit-exact");
        check(sel0 == ref_sel && ns0 == ref_nsel && su0 == ref_su,
              "hy4_qsa_select_bf16 matches CPU reference");
        std::printf("  ok hy4_qsa_select_bf16 M=%d nb=%d topk=%d sgn=%d own=%d\n",
                    c.M, c.nb, c.topk, c.sgn, c.own);
    }
}

void ref_row_i8_encode(const uint16_t* k_row, const uint16_t* v_row, int hd, int L, int R,
                       uint8_t* dst) {
    float* scs = (float*)(dst + r4d_row_i8::scales_offset(L));
    auto col_bf = [&](int c) -> uint16_t { return c < hd ? k_row[c] : v_row[c - hd]; };
    for (int b = 0; b < L / 128; ++b) {
        float v[128];
        for (int j = 0; j < 128; ++j) v[j] = bf2f(col_bf(b * 128 + j));
        host_fwht_128(v);
        float amax = 0.0f;
        for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
        if (amax > 0.0f) {
            const float qsc = amax * (1.0f / 127.0f);
            scs[b] = qsc * r4d_row_i8::kRotScale;
            for (int j = 0; j < 128; ++j) {
                const float q = std::min(std::max(v[j] / qsc, -127.0f), 127.0f);
                dst[b * 128 + j] = (uint8_t)(int8_t)(int)std::nearbyintf(q);
            }
        } else {
            scs[b] = 1.0f;
            std::memset(dst + b * 128, 0, 128);
        }
    }
    uint16_t* rope = (uint16_t*)(dst + r4d_row_i8::rope_offset(L));
    for (int i = 0; i < R; ++i) rope[i] = col_bf(L + i);
}

void test_hy4_kv_store_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] hy4_kv_store_i8 + hy4_kv_store_streamed_i8 (chain parity + ref)...\n");
    constexpr int M = 5, hd = 288, R = 64, L = 2 * hd - R, bs = 16, n_blocks = 3;
    const int rb = r4d_row_i8::row_bytes(L, R);
    std::vector<uint16_t> h_k((size_t)M * hd), h_v((size_t)M * hd);
    for (auto& x : h_k) x = f2bf(rndf(-1.2f, 1.2f));
    for (auto& x : h_v) x = f2bf(rndf(-1.2f, 1.2f));
    const std::vector<int32_t> slots = { 0, 17, -1, 31, 32 };

    std::vector<uint8_t> ref_kv((size_t)n_blocks * bs * rb, 0);
    for (int t = 0; t < M; ++t) {
        if (slots[t] < 0) continue;
        const size_t dst_off = (size_t)slots[t] * rb;
        ref_row_i8_encode(h_k.data() + (size_t)t * hd, h_v.data() + (size_t)t * hd,
                          hd, L, R, ref_kv.data() + dst_off);
    }

    DevBuf<uint16_t> d_k(h_k), d_v(h_v);
    DevBuf<int32_t> d_sl(slots);
    DevBuf<uint8_t> d_kv0((size_t)n_blocks * bs * rb), d_kv1((size_t)n_blocks * bs * rb);

    for (int ch : { 0, 1 }) {
        RadTensor ts[4] = {
            mk_t(d_k.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_v.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_sl.ptr, RAD_I32, { M }),
            mk_t(ch ? d_kv1.ptr : d_kv0.ptr, RAD_I8, { n_blocks, 1, bs, rb }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("n_head_kv", 1),
            RAD_INT("block_size", bs), RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R),
            RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 4, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(hk.hy4_kv_store_i8->launch(&a, nullptr) == RAD_OK, "hy4_kv_store_i8 launch ok");
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto kv0 = d_kv0.to_host(), kv1 = d_kv1.to_host();
    check(kv0 == kv1, "hy4_kv_store_i8 chain=0 == chain=1 bit-exact");
    int max_cdiff = 0;
    float max_sdiff = 0.0f;
    bool rope_exact = true;
    for (int t = 0; t < M; ++t) {
        if (slots[t] < 0) continue;
        const size_t base = (size_t)slots[t] * rb;
        for (int d = 0; d < L; ++d) {
            max_cdiff = std::max(max_cdiff, std::abs((int)(int8_t)kv0[base + d] -
                                                     (int)(int8_t)ref_kv[base + d]));
        }
        const float* got_s = (const float*)(kv0.data() + base + r4d_row_i8::scales_offset(L));
        const float* ref_s = (const float*)(ref_kv.data() + base + r4d_row_i8::scales_offset(L));
        for (int b = 0; b < L / 128; ++b)
            max_sdiff = std::max(max_sdiff, std::fabs(got_s[b] - ref_s[b]));
        if (std::memcmp(kv0.data() + base + r4d_row_i8::rope_offset(L),
                        ref_kv.data() + base + r4d_row_i8::rope_offset(L),
                        (size_t)R * sizeof(uint16_t)) != 0) {
            rope_exact = false;
        }
    }
    check(max_cdiff <= 2 && max_sdiff <= 1e-4f && rope_exact,
          "hy4_kv_store_i8 matches CPU FWHT+i8+rope reference");
    std::printf("  ok hy4_kv_store_i8 M=%d cdiff=%d sdiff=%.2e\n", M, max_cdiff, max_sdiff);

    /* Streamed twin: 3 logical host blocks, 2 device ring slots (blk 0 -> ring 1, blk 1 -> -1, blk 2 -> ring 0). */
    constexpr int ring_slots = 2;
    const std::vector<int32_t> res = { 1, -1, 0 };
    const size_t brow = (size_t)bs * rb;
    DevBuf<int32_t> d_res(res);
    DevBuf<uint8_t> d_rk0((size_t)ring_slots * brow), d_rk1((size_t)ring_slots * brow);
    DevBuf<uint8_t> d_hm0((size_t)n_blocks * brow), d_hm1((size_t)n_blocks * brow);

    for (int ch : { 0, 1 }) {
        RadTensor ts[6] = {
            mk_t(d_k.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_v.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_sl.ptr, RAD_I32, { M }),
            mk_t(ch ? d_rk1.ptr : d_rk0.ptr, RAD_I8, { ring_slots, 1, bs, rb }),
            mk_t(d_res.ptr, RAD_I32, { n_blocks }),
            mk_t(ch ? d_hm1.ptr : d_hm0.ptr, RAD_U8, { n_blocks, (int64_t)brow }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("n_head_kv", 1),
            RAD_INT("block_size", bs), RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R),
            RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(hk.hy4_kv_store_streamed_i8->launch(&a, nullptr) == RAD_OK,
              "hy4_kv_store_streamed_i8 launch ok");
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto rk0 = d_rk0.to_host(), rk1 = d_rk1.to_host();
    const auto hm0 = d_hm0.to_host(), hm1 = d_hm1.to_host();
    check(rk0 == rk1 && hm0 == hm1, "hy4_kv_store_streamed_i8 chain=0 == chain=1 bit-exact");
    check(hm0 == kv0, "hy4_kv_store_streamed_i8 host mirror matches non-streamed bit-for-bit");
    check(std::memcmp(rk0.data() + 1 * brow, kv0.data() + 0 * brow, brow) == 0 &&
          std::memcmp(rk0.data() + 0 * brow, kv0.data() + 2 * brow, brow) == 0,
          "hy4_kv_store_streamed_i8 ring slots match resident blocks");
    std::printf("  ok hy4_kv_store_streamed_i8 host mirror + ring residency parity\n");
}

float host_e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 15;
    const int mant = b & 7;
    if (exp == 0) return sign ? -std::ldexp((float)mant / 8.0f, -6) : std::ldexp((float)mant / 8.0f, -6);
    const float v = std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
    return sign ? -v : v;
}

uint8_t rnd_e4m3_normal() {
    const uint32_t r = rnd();
    const uint8_t sign = (uint8_t)((r & 1u) << 7);
    const uint8_t exp = (uint8_t)(5u + ((r >> 1) % 5u)); /* exponents 5..9: 0.25 .. 7.5 */
    const uint8_t mant = (uint8_t)((r >> 8) & 7u);
    return (uint8_t)(sign | (exp << 3) | mant);
}

void test_dsa_score_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] dsa_score (fp8_h16 NT=1/2, i8_h16, i8 H=32, H=32 FP8 refusal)...\n");
    struct Case {
        const RadKernelInfo* kinfo;
        const char* tag;
        const char* dtype;
        int H, M, seqs, blocks;
        bool i8;
    };
    const Case cases[] = {
        { hk.dsa_score_fp8_h16, "dsa_score_fp8_h16_nt1", "fp8_e4m3", 16, 3, 2, 24, false },
        { hk.dsa_score_fp8_h16, "dsa_score_fp8_h16_nt2", "fp8_e4m3", 16, 2, 1, 48, false },
        { hk.dsa_score_i8_h16,  "dsa_score_i8_h16",      "int8",     16, 3, 2, 40, true  },
        { hk.dsa_score_i8,      "dsa_score_i8_h32",      "int8",     32, 2, 1, 40, true  },
    };
    for (const Case& c : cases) {
        const int pages = c.seqs * c.blocks;
        std::vector<uint8_t> h_q((size_t)c.M * c.H * 128), h_k((size_t)pages * 128);
        for (auto& x : h_q) x = c.i8 ? (uint8_t)(int8_t)((int)(rnd() % 61) - 30) : rnd_e4m3_normal();
        for (auto& x : h_k) x = c.i8 ? (uint8_t)(int8_t)((int)(rnd() % 61) - 30) : rnd_e4m3_normal();

        std::vector<float> h_qs((size_t)c.M * c.H), h_g((size_t)c.M * c.H), h_ks((size_t)pages);
        for (auto& x : h_qs) x = rndf(0.05f, 0.5f);
        for (auto& x : h_g) x = rndf(-1.0f, 1.0f);
        for (auto& x : h_ks) x = rndf(0.05f, 0.5f);

        std::vector<int32_t> h_bt((size_t)c.seqs * c.blocks);
        for (int s = 0; s < c.seqs; ++s) {
            for (int b = 0; b < c.blocks; ++b) {
                h_bt[(size_t)s * c.blocks + b] = (b == 5) ? -1 : (s * c.blocks + b);
            }
        }
        std::vector<int32_t> h_cu = (c.seqs == 2) ? std::vector<int32_t>{ 0, 2, c.M }
                                                  : std::vector<int32_t>{ 0, c.M };
        std::vector<int32_t> h_nc = (c.seqs == 2) ? std::vector<int32_t>{ c.blocks - 6, c.blocks - 2 }
                                                  : std::vector<int32_t>{ c.blocks - 4 };

        const float norm = 1.0f / std::sqrt((float)(c.H * 128));
        std::vector<float> ref_o((size_t)c.M * c.blocks, -INFINITY);
        for (int r = 0; r < c.M; ++r) {
            int seq = 0;
            for (int s = 0; s < c.seqs; ++s) {
                if (r >= h_cu[s] && r < h_cu[s + 1]) { seq = s; break; }
            }
            for (int b = 0; b < c.blocks; ++b) {
                if (b >= h_nc[seq]) continue;
                const int p = h_bt[(size_t)seq * c.blocks + b];
                if (p < 0 || p >= pages) continue;
                float sum = 0.0f;
                for (int h = 0; h < c.H; ++h) {
                    float dot = 0.0f;
                    const uint8_t* qp = h_q.data() + ((size_t)r * c.H + h) * 128;
                    const uint8_t* kp = h_k.data() + (size_t)p * 128;
                    for (int d = 0; d < 128; ++d) {
                        const float qv = c.i8 ? (float)(int8_t)qp[d] : host_e4m3_to_f32(qp[d]);
                        const float kv = c.i8 ? (float)(int8_t)kp[d] : host_e4m3_to_f32(kp[d]);
                        dot += qv * kv;
                    }
                    sum += std::max(dot, 0.0f) * h_qs[(size_t)r * c.H + h] * h_g[(size_t)r * c.H + h];
                }
                ref_o[(size_t)r * c.blocks + b] = sum * h_ks[(size_t)p] * norm;
            }
        }

        DevBuf<uint8_t> d_q(h_q), d_k(h_k);
        DevBuf<float> d_qs(h_qs), d_g(h_g), d_ks(h_ks), d_o((size_t)c.M * c.blocks),
            d_o_ch((size_t)c.M * c.blocks);
        DevBuf<int32_t> d_bt(h_bt), d_cu(h_cu), d_nc(h_nc);
        const uint32_t qk_dt = c.i8 ? RAD_I8 : RAD_F8E4M3;
        RadTensor ts[9] = {
            mk_t(d_q.ptr, qk_dt, { c.M, c.H, 128 }),
            mk_t(d_qs.ptr, RAD_F32, { c.M, c.H }),
            mk_t(d_g.ptr, RAD_F32, { c.M, c.H }),
            mk_t(d_k.ptr, qk_dt, { pages, 128 }),
            mk_t(d_ks.ptr, RAD_F32, { pages }),
            mk_t(d_bt.ptr, RAD_I32, { c.seqs, c.blocks }),
            mk_t(d_cu.ptr, RAD_I32, { c.seqs + 1 }),
            mk_t(d_nc.ptr, RAD_I32, { c.seqs }),
            mk_t(d_o.ptr, RAD_F32, { c.M, c.blocks }),
        };
        RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", 128), RAD_INT("heads", c.H),
            RAD_INT("blocks", c.blocks), RAD_INT("seqs", c.seqs), RAD_STR("dtype", c.dtype),
            RAD_INT("chain", 0),
        };
        RadArgs a{ ts, 9, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(c.kinfo->launch(&a, nullptr) == RAD_OK, "dsa_score launch ok");
        RadTensor ts_ch[9] = {
            ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], ts[6], ts[7],
            mk_t(d_o_ch.ptr, RAD_F32, { c.M, c.blocks }),
        };
        RadParam ps_ch[] = {
            RAD_INT("M", c.M), RAD_INT("n", 128), RAD_INT("heads", c.H),
            RAD_INT("blocks", c.blocks), RAD_INT("seqs", c.seqs), RAD_STR("dtype", c.dtype),
            RAD_INT("chain", 1),
        };
        RadArgs a_ch{ ts_ch, 9, ps_ch, (int)(sizeof(ps_ch) / sizeof(ps_ch[0])), nullptr, 0 };
        check(c.kinfo->launch(&a_ch, nullptr) == RAD_OK, "dsa_score chain=1 launch ok");
        HIPCHECK(hipDeviceSynchronize());

        const auto got = d_o.to_host();
        const auto got_ch = d_o_ch.to_host();
        bool chain_eq = got.size() == got_ch.size();
        for (size_t i = 0; chain_eq && i < got.size(); ++i) {
            uint32_t u0 = 0, u1 = 0;
            std::memcpy(&u0, &got[i], 4);
            std::memcpy(&u1, &got_ch[i], 4);
            chain_eq = (u0 == u1);
        }
        check(chain_eq, "dsa_score chain=0 == chain=1 bit-exact");
        float max_diff = 0.0f;
        bool inf_ok = true;
        for (size_t i = 0; i < ref_o.size(); ++i) {
            if (std::isinf(ref_o[i]) && ref_o[i] < 0.0f) {
                if (!(std::isinf(got[i]) && got[i] < 0.0f)) inf_ok = false;
            } else {
                max_diff = std::max(max_diff, std::fabs(got[i] - ref_o[i]));
            }
        }
        check(inf_ok && max_diff <= 1e-2f, "dsa_score matches CPU reference");
        std::printf("  ok %-22s max_diff=%.5f\n", c.tag, max_diff);
    }

    /* Verify stock 32-head FP8 band returns RAD_E_UNSUPPORTED (never shadows stock libr4d.so). */
    {
        DevBuf<uint8_t> d_q(32 * 128), d_k(16 * 128);
        DevBuf<float> d_qs(32), d_g(32), d_ks(16), d_o(16);
        DevBuf<int32_t> d_bt(16), d_cu(2), d_nc(1);
        RadTensor ts[9] = {
            mk_t(d_q.ptr, RAD_F8E4M3, { 1, 32, 128 }),
            mk_t(d_qs.ptr, RAD_F32, { 1, 32 }),
            mk_t(d_g.ptr, RAD_F32, { 1, 32 }),
            mk_t(d_k.ptr, RAD_F8E4M3, { 16, 128 }),
            mk_t(d_ks.ptr, RAD_F32, { 16 }),
            mk_t(d_bt.ptr, RAD_I32, { 1, 16 }),
            mk_t(d_cu.ptr, RAD_I32, { 2 }),
            mk_t(d_nc.ptr, RAD_I32, { 1 }),
            mk_t(d_o.ptr, RAD_F32, { 1, 16 }),
        };
        RadParam ps[] = {
            RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("heads", 32),
            RAD_INT("blocks", 16), RAD_INT("seqs", 1), RAD_STR("dtype", "fp8_e4m3"),
        };
        RadArgs a{ ts, 9, ps, 6, nullptr, 0 };
        check(hk.dsa_score_fp8_h16->launch(&a, nullptr) == RAD_E_UNSUPPORTED,
              "dsa_score refuses stock (heads=32, fp8_e4m3) band");
    }
}

void test_refusals(const Hy4Kernels& hk) {
    std::printf("[GPU] libr4d_hy4flash launch-shim refusals...\n");
    RadArgs empty{};
    check(hk.dsa_score_fp8_h16->launch(&empty, nullptr) == RAD_E_INVAL, "dsa_score_fp8_h16 empty args refused");
    check(hk.dsa_score_i8->launch(&empty, nullptr) == RAD_E_INVAL, "dsa_score_i8 empty args refused");
    check(hk.dsa_score_i8_h16->launch(&empty, nullptr) == RAD_E_INVAL, "dsa_score_i8_h16 empty args refused");
    check(hk.dsa_query_i8->launch(&empty, nullptr) == RAD_E_INVAL, "dsa_query_i8 empty args refused");
    check(hk.hy4_kv_store_i8->launch(&empty, nullptr) == RAD_E_INVAL, "hy4_kv_store_i8 empty args refused");
    check(hk.hy4_kv_store_streamed_i8->launch(&empty, nullptr) == RAD_E_INVAL, "hy4_kv_store_streamed_i8 empty args refused");
    check(hk.hy4_qsa_select_bf16->launch(&empty, nullptr) == RAD_E_INVAL, "hy4_qsa_select_bf16 empty args refused");
    check(hk.mla_row_norm_rope_store->launch(&empty, nullptr) == RAD_E_INVAL, "mla_row_norm_rope_store empty args refused");
    check(hk.moe_gather_inv_i8g->launch(&empty, nullptr) == RAD_E_INVAL, "moe_gather_inv_i8g empty args refused");
    const int cast_rc = hk.cast_rowtopk_f32->launch(&empty, nullptr);
    check(cast_rc == RAD_E_INVAL || cast_rc == RAD_E_SHAPE, "cast_rowtopk_f32 empty args refused");
    check(hk.dequant_fp8_bf16->launch(&empty, nullptr) == RAD_E_INVAL, "dequant_fp8_bf16 empty args refused");
    check(hk.quant_act_fp8_grp->launch(&empty, nullptr) == RAD_E_INVAL, "quant_act_fp8_grp empty args refused");
    check(hk.had_quant_act_fp8->launch(&empty, nullptr) == RAD_E_INVAL, "had_quant_act_fp8 empty args refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_hy4flash.so\n", argv[0]);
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

    const Hy4Kernels hk = load_plugin(argv[1]);
    test_moe_gather_i8g_suite(hk);
    test_mla_row_front_suite(hk);
    test_dsa_query_i8_suite(hk);
    test_quant_dequant_suite(hk);
    test_cast_rowtopk_suite(hk);
    test_qsa_select_suite(hk);
    test_hy4_kv_store_suite(hk);
    test_dsa_score_suite(hk);
    test_refusals(hk);

    dlclose(hk.handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_hy4flash_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_hy4flash_gpu_test: all checks passed\n");
    return 0;
}

