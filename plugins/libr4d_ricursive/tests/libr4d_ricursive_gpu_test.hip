// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode, keptn42, and the radiance contributors
/* libr4d_ricursive_gpu_test.hip -- RDNA 4 device tests and microbench for libr4d_ricursive.so.
 *
 * Usage: libr4d_ricursive_gpu_test /path/to/libr4d_ricursive.so [--bench]
 *
 * Covers:
 *   1. attn_paged / attn_paged_qrow (bf16 & i8 KV, scalar unsplit, split-KV decode, WMMA prefill,
 *      sliding window, causal/non-causal, ragged cu_seqlens, missing blocks, zero visible keys).
 *   2. dflash_conv (taps=4, group_size=16, bf16, block boundaries 16 & 4, T=80..200).
 *   3. valres_lerp (bf16 vec8 aligned and scalar fallback, bf16/f32 lambda, cliff grid padding).
 *   4. Chained (chain=1) vs unchained (chain=0) bit-identical parity at M <= 128.
 *   5. Launch-shim argument validation and error refusals.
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
#include <string>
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

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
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

uint16_t f2h_bits(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

float h_bits2f(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, sizeof(h));
    return (float)h;
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
    }
    DevBuf(const std::vector<T>& h) : count(h.size()) {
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

struct PluginKernels {
    void* handle = nullptr;
    const RadKernelInfo* attn_bf16 = nullptr;
    const RadKernelInfo* attn_i8 = nullptr;
    const RadKernelInfo* attn_qrow_bf16 = nullptr;
    const RadKernelInfo* attn_qrow_i8 = nullptr;
    const RadKernelInfo* dflash_conv = nullptr;
    const RadKernelInfo* dflash_conv_had_quant_i8g = nullptr;
    const RadKernelInfo* dflash_conv_add_rmsnorm = nullptr;
    const RadKernelInfo* dflash_conv_quant_fp8 = nullptr;
    const RadKernelInfo* valres_lerp = nullptr;
    const RadKernelInfo* swiglu_clamped = nullptr;
};

PluginKernels load_plugin(const char* path) {
    PluginKernels pk{};
    pk.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!pk.handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        std::exit(2);
    }
    auto kc = reinterpret_cast<int (*)()>(dlsym(pk.handle, "rad_kernel_count"));
    auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(pk.handle, "rad_kernel_at"));
    auto ch = reinterpret_cast<int (*)(int)>(dlsym(pk.handle, "rad_kernel_chain"));
    auto open_fn = reinterpret_cast<int (*)()>(dlsym(pk.handle, "rad_plugin_open"));
    check(kc && ka && ch && open_fn, "required ABI symbols present");
    if (open_fn) check(open_fn() == RAD_OK, "rad_plugin_open == RAD_OK on gfx12");

    const int n = kc ? kc() : 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (!k || !k->name) continue;
        check(ch(i) == 2, "rad_kernel_chain == 2 for every row");
        if (std::strcmp(k->name, "attn_window_h128_gqa10_bf16kv") == 0) pk.attn_bf16 = k;
        else if (std::strcmp(k->name, "attn_window_h128_gqa10_i8kv") == 0) pk.attn_i8 = k;
        else if (std::strcmp(k->name, "attn_qrow_h128_gqa10_bf16kv") == 0) pk.attn_qrow_bf16 = k;
        else if (std::strcmp(k->name, "attn_qrow_h128_gqa10_i8kv") == 0) pk.attn_qrow_i8 = k;
        else if (std::strcmp(k->name, "dflash_conv_t4_g16_bf16") == 0) pk.dflash_conv = k;
        else if (std::strcmp(k->name, "dflash_conv_had_quant_i8g_t4_g16_bf16") == 0)
            pk.dflash_conv_had_quant_i8g = k;
        else if (std::strcmp(k->name, "dflash_conv_add_rmsnorm_t4_g16_bf16") == 0)
            pk.dflash_conv_add_rmsnorm = k;
        else if (std::strcmp(k->name, "dflash_conv_quant_fp8_t4_g16_bf16") == 0)
            pk.dflash_conv_quant_fp8 = k;
        else if (std::strcmp(k->name, "valres_lerp_bf16") == 0) pk.valres_lerp = k;
        else if (std::strcmp(k->name, "swiglu_clamped_bf16") == 0) pk.swiglu_clamped = k;
    }
    check(pk.attn_bf16 && pk.attn_i8 && pk.attn_qrow_bf16 && pk.attn_qrow_i8 &&
              pk.dflash_conv && pk.dflash_conv_had_quant_i8g && pk.dflash_conv_add_rmsnorm &&
              pk.dflash_conv_quant_fp8 && pk.valres_lerp && pk.swiglu_clamped,
          "all 10 kernel rows resolved");
    return pk;
}

/* ================================================================ Host References */

void ref_attn_paged(
    const uint16_t* q, int64_t q_rs, int64_t q_hs,
    const void* kv, int64_t kv_sb, int64_t kv_sh, bool is_i8,
    const int32_t* bt, int64_t bt_rs,
    const int32_t* seqused, const int32_t* cu,
    const float* kdes, const float* vdes,
    uint16_t* out,
    int n_seq, int q_len_u, int n_head, int kvh, int hd, int causal, int window, float scale)
{
    const int gqa = n_head / kvh;
    for (int s = 0; s < n_seq; ++s) {
        const int tok0 = cu ? cu[s] : s * q_len_u;
        const int qlen = cu ? (cu[s + 1] - cu[s]) : q_len_u;
        const int ctx = seqused[s];
        for (int p = 0; p < qlen; ++p) {
            const int pos = ctx - qlen + p;
            for (int h = 0; h < n_head; ++h) {
                const int kh = h / gqa;
                const float kds = kdes ? kdes[s * kvh + kh] : 1.0f;
                const float vds = vdes ? vdes[s * kvh + kh] : 1.0f;
                const uint16_t* qp = q + (int64_t)(tok0 + p) * q_rs + (int64_t)h * q_hs;
                std::vector<float> scores(ctx, -INFINITY);
                float mx = -INFINITY;
                for (int j = 0; j < ctx; ++j) {
                    if (causal && j > pos) continue;
                    if (window > 0 && !(pos - j < window && (causal || j - pos < window))) continue;
                    const int lb = j / 16, off = j % 16;
                    const int blk = bt[(int64_t)s * bt_rs + lb];
                    if (blk < 0) continue;
                    float dot = 0.0f;
                    if (is_i8) {
                        const int8_t* kp = (const int8_t*)kv + (int64_t)blk * kv_sb +
                                           (int64_t)kh * kv_sh + (int64_t)off * (2 * hd + 4);
                        for (int d = 0; d < hd; ++d) dot += bf2f(qp[d]) * (float)kp[d];
                        uint16_t ks_bits = 0;
                        std::memcpy(&ks_bits, kp + 2 * hd, 2);
                        dot *= h_bits2f(ks_bits);
                    } else {
                        const uint16_t* kp = (const uint16_t*)kv + (int64_t)blk * kv_sb +
                                             (int64_t)kh * kv_sh + (int64_t)off * (2 * hd);
                        for (int d = 0; d < hd; ++d) dot += bf2f(qp[d]) * bf2f(kp[d]);
                    }
                    scores[j] = dot * scale * kds;
                    if (scores[j] > mx) mx = scores[j];
                }
                uint16_t* op = out + (int64_t)(tok0 + p) * (n_head * hd) + (int64_t)h * hd;
                if (mx == -INFINITY) {
                    for (int d = 0; d < hd; ++d) op[d] = 0;
                    continue;
                }
                std::vector<float> acc(hd, 0.0f);
                float sum = 0.0f;
                for (int j = 0; j < ctx; ++j) {
                    if (scores[j] == -INFINITY) continue;
                    const float w = std::exp2((scores[j] - mx) * 1.4426950408889634f);
                    sum += w;
                    const int lb = j / 16, off = j % 16;
                    const int blk = bt[(int64_t)s * bt_rs + lb];
                    if (is_i8) {
                        const int8_t* slot = (const int8_t*)kv + (int64_t)blk * kv_sb +
                                             (int64_t)kh * kv_sh + (int64_t)off * (2 * hd + 4);
                        uint16_t vs_bits = 0;
                        std::memcpy(&vs_bits, slot + 2 * hd + 2, 2);
                        const float pv = w * h_bits2f(vs_bits);
                        for (int d = 0; d < hd; ++d) acc[d] += pv * (float)slot[hd + d];
                    } else {
                        const uint16_t* slot = (const uint16_t*)kv + (int64_t)blk * kv_sb +
                                               (int64_t)kh * kv_sh + (int64_t)off * (2 * hd);
                        for (int d = 0; d < hd; ++d) acc[d] += w * bf2f(slot[hd + d]);
                    }
                }
                const float inv = sum > 0.0f ? vds / sum : 0.0f;
                for (int d = 0; d < hd; ++d) op[d] = f2bf(acc[d] * inv);
            }
        }
    }
}

void ref_dflash_conv(const uint16_t* x, const uint16_t* delta, const uint16_t* base,
                     uint16_t* out, int T, int H, int dpitch, int NG, int bsz) {
    const int mask = bsz - 1;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const int g = h / 16;
            float acc = (bf2f(base[h]) + bf2f(delta[(size_t)t * dpitch + g])) * bf2f(x[(size_t)t * H + h]);
            for (int tap = 1; tap < 4; ++tap) {
                if ((t & mask) >= tap) {
                    acc += (bf2f(base[(size_t)tap * H + h]) +
                            bf2f(delta[(size_t)t * dpitch + (size_t)tap * NG + g])) *
                           bf2f(x[(size_t)(t - tap) * H + h]);
                }
            }
            out[(size_t)t * H + h] = f2bf(acc);
        }
    }
}

void ref_valres_lerp(const uint16_t* vr, const uint16_t* nm, float lam, uint16_t* out,
                     int M, int H, int vr_ld, int nm_ld, int o_ld) {
    const float blend = 1.0f / (1.0f + std::exp(-lam));
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < H; ++i) {
            const float a = bf2f(vr[(size_t)m * vr_ld + i]);
            const float b = bf2f(nm[(size_t)m * nm_ld + i]);
            out[(size_t)m * o_ld + i] = f2bf(a + blend * (b - a));
        }
    }
}

void ref_fwht128(float* v) {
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

uint8_t ref_f32_to_e4m3_rtne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        const float fl = std::floor(scaled);
        const float rem = scaled - fl;
        int m = (int)fl;
        if (rem > 0.5f || (rem == 0.5f && (m & 1))) ++m;
        if (m >= 8) return sign | 0x08u;
        return sign | (uint8_t)m;
    }
    const int f32_exp = (int)((u >> 23) & 0xFFu) - 127;
    const uint32_t f32_man = u & 0x7FFFFFu;
    int e4 = f32_exp + 7;
    const uint32_t lsb = (f32_man >> 20) & 1u;
    const uint32_t rounded = f32_man + 0x7FFFFu + lsb;
    uint32_t m3 = rounded >> 20;
    if (m3 >= 8u) {
        m3 = 0;
        ++e4;
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return sign | 0x7Eu;
    return sign | (uint8_t)((e4 << 3) | m3);
}

/* ================================================================ Device Tests */

struct AttnCase {
    const char* name;
    bool is_i8;
    bool qrow;
    bool split_kv;
    bool ragged;
    bool has_descale;
    bool missing_blk;
    bool zero_vis;
    int n_seq;
    std::vector<int> q_lens;
    std::vector<int> ctxs;
    int kvh;
    int causal;
    int window;
    int chain;
    float tol;
    float custom_scale = 0.0f;
};

int32_t bf16_ord_u(uint16_t h) {
    return (h & 0x8000u) ? (int32_t)(0x8000u - (h & 0x7fffu)) : (int32_t)(h + 0x8000u);
}

int32_t bf16_ulp_diff_u(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    const bool a_nan = (a & 0x7fffu) > 0x7f80u;
    const bool b_nan = (b & 0x7fffu) > 0x7f80u;
    if (a_nan && b_nan) return 0;
    if (a_nan || b_nan) return 999999;
    return std::abs(bf16_ord_u(a) - bf16_ord_u(b));
}

void run_attn_case(const PluginKernels& pk, const AttnCase& c) {
    const int hd = 128, gqa = 10, n_head = c.kvh * gqa;
    const int q_max = *std::max_element(c.q_lens.begin(), c.q_lens.end());
    int total_q = 0;
    std::vector<int32_t> cu_h(c.n_seq + 1, 0);
    for (int s = 0; s < c.n_seq; ++s) {
        total_q += c.q_lens[s];
        cu_h[s + 1] = total_q;
    }
    const int max_ctx = *std::max_element(c.ctxs.begin(), c.ctxs.end());
    const int max_blocks = std::max(1, (max_ctx + 15) / 16);
    const int total_blocks = c.n_seq * max_blocks + 2;

    const int q_mult = c.qrow ? 3 : 1;
    const int64_t q_rs = (int64_t)q_mult * n_head * hd;
    std::vector<uint16_t> q_h((size_t)total_q * q_rs, 0);
    for (int t = 0; t < total_q; ++t)
        for (int d = 0; d < n_head * hd; ++d)
            q_h[(size_t)t * q_rs + d] = f2bf(rndf(-0.7f, 0.7f));

    std::vector<int32_t> bt_h((size_t)c.n_seq * max_blocks, -1);
    for (int s = 0; s < c.n_seq; ++s) {
        for (int b = 0; b < max_blocks; ++b) {
            if (c.zero_vis || (c.missing_blk && b == 1)) bt_h[(size_t)s * max_blocks + b] = -1;
            else bt_h[(size_t)s * max_blocks + b] = (s * max_blocks + b + 1) % total_blocks;
        }
    }

    const int slot_e = c.is_i8 ? (2 * hd + 4) : (2 * hd);
    const int64_t kv_sh = 16LL * slot_e;
    const int64_t kv_sb = (int64_t)c.kvh * kv_sh;
    std::vector<uint8_t> kv_h((size_t)total_blocks * kv_sb * (c.is_i8 ? 1 : 2), 0);
    if (c.is_i8) {
        for (int b = 0; b < total_blocks; ++b)
            for (int kh = 0; kh < c.kvh; ++kh)
                for (int off = 0; off < 16; ++off) {
                    int8_t* sl = (int8_t*)kv_h.data() + (int64_t)b * kv_sb +
                                 (int64_t)kh * kv_sh + (int64_t)off * slot_e;
                    for (int d = 0; d < 2 * hd; ++d) sl[d] = (int8_t)((int)(rnd() % 61) - 30);
                    uint16_t ks = f2h_bits(rndf(0.01f, 0.05f));
                    uint16_t vs = f2h_bits(rndf(0.01f, 0.05f));
                    std::memcpy(sl + 2 * hd, &ks, 2);
                    std::memcpy(sl + 2 * hd + 2, &vs, 2);
                }
    } else {
        uint16_t* kv16 = (uint16_t*)kv_h.data();
        for (size_t i = 0; i < (size_t)total_blocks * kv_sb; ++i)
            kv16[i] = f2bf(rndf(-0.7f, 0.7f));
    }

    std::vector<float> kdes_h((size_t)c.n_seq * c.kvh), vdes_h((size_t)c.n_seq * c.kvh);
    for (size_t i = 0; i < kdes_h.size(); ++i) {
        kdes_h[i] = rndf(0.6f, 1.4f);
        vdes_h[i] = rndf(0.6f, 1.4f);
    }

    const float scale = c.custom_scale > 0.0f ? c.custom_scale : (1.0f / std::sqrt((float)hd));
    std::vector<uint16_t> ref_out((size_t)total_q * n_head * hd, 0);
    ref_attn_paged(q_h.data(), q_rs, hd, kv_h.data(), kv_sb, kv_sh, c.is_i8,
                   bt_h.data(), max_blocks, c.ctxs.data(), c.ragged ? cu_h.data() : nullptr,
                   c.has_descale ? kdes_h.data() : nullptr,
                   c.has_descale ? vdes_h.data() : nullptr,
                   ref_out.data(), c.n_seq, q_max, n_head, c.kvh, hd, c.causal, c.window, scale);

    DevBuf<uint16_t> d_q(q_h), d_out(total_q * n_head * hd);
    DevBuf<uint8_t> d_kv(kv_h);
    DevBuf<int32_t> d_bt(bt_h), d_su(c.ctxs), d_cu(cu_h);
    DevBuf<float> d_kd(kdes_h), d_vd(vdes_h);
    const RadKernelInfo* kinfo = c.qrow
        ? (c.is_i8 ? pk.attn_qrow_i8 : pk.attn_qrow_bf16)
        : (c.is_i8 ? pk.attn_i8 : pk.attn_bf16);
    const int64_t scratch_bytes = c.split_kv ? kinfo->scratch(nullptr) : 0;
    DevBuf<uint8_t> d_scratch(scratch_bytes);

    RadTensor ts[8] = {
        c.qrow ? mk_t_pitch2(d_q.ptr, RAD_BF16, total_q, n_head * hd, q_rs)
               : mk_t(d_q.ptr, RAD_BF16, { total_q, n_head, hd }),
        mk_t(d_kv.ptr, c.is_i8 ? RAD_I8 : RAD_BF16, { total_blocks, c.kvh, 16, slot_e }),
        mk_t(d_bt.ptr, RAD_I32, { c.n_seq, max_blocks }),
        mk_t(d_su.ptr, RAD_I32, { c.n_seq }),
        c.has_descale ? mk_t(d_kd.ptr, RAD_F32, { c.n_seq, c.kvh }) : RadTensor{},
        c.has_descale ? mk_t(d_vd.ptr, RAD_F32, { c.n_seq, c.kvh }) : RadTensor{},
        c.ragged ? mk_t(d_cu.ptr, RAD_I32, { c.n_seq + 1 }) : RadTensor{},
        mk_t(d_out.ptr, RAD_BF16, { total_q, n_head, hd }),
    };
    RadParam ps[] = {
        RAD_INT("q_len", q_max), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
        RAD_INT("block_size", 16), RAD_INT("causal", c.causal), RAD_INT("window", c.window),
        RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", c.is_i8 ? "i8" : "bf16"),
        RAD_F64("scale", scale), RAD_INT("max_ctx", max_ctx), RAD_INT("chain", c.chain),
    };
    RadArgs args{};
    args.t = ts; args.n_t = 8;
    args.p = ps; args.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
    args.scratch = c.split_kv ? d_scratch.ptr : nullptr;
    args.scratch_bytes = scratch_bytes;

    HIPCHECK(hipMemset(d_out.ptr, 0x5A, ref_out.size() * 2));
    const int rc = kinfo->launch(&args, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    if (rc != RAD_OK) {
        std::fprintf(stderr, "FAIL [%s]: launch returned %d\n", c.name, rc);
        ++g_fails;
        return;
    }

    auto got = d_out.to_host();
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        const float d = std::fabs(bf2f(got[i]) - bf2f(ref_out[i]));
        if (d > max_diff) max_diff = d;
        if (c.zero_vis && got[i] != 0) max_diff = 999.0f;
    }
    if (max_diff > c.tol) {
        std::fprintf(stderr, "FAIL [%s]: max_diff=%g > tol=%g\n", c.name, max_diff, c.tol);
        ++g_fails;
    } else {
        std::printf("  ok %-36s max_diff=%.6f\n", c.name, max_diff);
    }
}

void test_attn_suite(const PluginKernels& pk) {
    std::printf("[GPU] attn_paged / attn_paged_qrow suite...\n");
    run_attn_case(pk, { "scalar_bf16_unsplit", false, false, false, false, false, false, false,
                        2, { 2, 2 }, { 20, 35 }, 2, 1, 0, 0, 0.01f });
    run_attn_case(pk, { "splitkv_bf16_decode", false, false, true, false, false, false, false,
                        1, { 1 }, { 512 }, 2, 1, 0, 0, 0.01f });
    run_attn_case(pk, { "splitkv_i8_win_descale_missing", true, false, true, false, true, true, false,
                        1, { 1 }, { 512 }, 2, 1, 256, 0, 0.015f });
    run_attn_case(pk, { "wmma_bf16_prefill_causal", false, false, false, false, false, false, false,
                        2, { 80, 80 }, { 96, 112 }, 2, 1, 0, 0, 0.02f });
    run_attn_case(pk, { "wmma_i8_prefill_noncausal_win", true, false, false, false, true, false, false,
                        1, { 72 }, { 80 }, 2, 0, 32, 0, 0.025f });
    run_attn_case(pk, { "ragged_scalar_bf16", false, false, true, true, false, false, false,
                        3, { 2, 3, 1 }, { 18, 35, 10 }, 2, 1, 0, 0, 0.01f });
    run_attn_case(pk, { "ragged_wmma_bf16", false, false, false, true, false, false, false,
                        2, { 64, 66 }, { 80, 96 }, 2, 1, 0, 0, 0.02f });
    run_attn_case(pk, { "qrow_bf16_splitkv", false, true, true, false, false, false, false,
                        1, { 4 }, { 256 }, 2, 1, 1024, 0, 0.01f });
    run_attn_case(pk, { "qrow_i8_wmma", true, true, false, false, true, false, false,
                        1, { 64 }, { 70 }, 2, 1, 64, 0, 0.025f });
    run_attn_case(pk, { "zero_visible_keys", false, false, true, false, false, true, true,
                        1, { 1 }, { 32 }, 2, 1, 16, 0, 0.0f });
    run_attn_case(pk, { "seqused_zero_bf16", false, false, true, false, false, false, true,
                        1, { 1 }, { 0 }, 2, 1, 0, 0, 0.0f });
    run_attn_case(pk, { "nondefault_scale_bf16", false, false, true, false, false, false, false,
                        1, { 4 }, { 128 }, 2, 1, 0, 1, 0.01f, 0.25f });
    run_attn_case(pk, { "qrow_ragged_noncausal_win", false, true, true, true, false, false, false,
                        3, { 2, 3, 1 }, { 24, 40, 12 }, 2, 0, 16, 1, 0.01f });
    run_attn_case(pk, { "partial_neg_pos_valid_blocks", false, false, true, false, false, false, false,
                        1, { 4 }, { 2 }, 2, 1, 1, 0, 0.01f });
    /* SWA interior fast-path parity across WMMA prefill tiles (q_len=96, ctx=192, window=64). */
    run_attn_case(pk, { "wmma_bf16_prefill_swa64_causal", false, false, false, false, false, false, false,
                        1, { 96 }, { 192 }, 2, 1, 64, 0, 0.02f });
    run_attn_case(pk, { "wmma_i8_prefill_swa64_causal", true, false, false, false, true, false, false,
                        1, { 96 }, { 192 }, 2, 1, 64, 0, 0.025f });
    run_attn_case(pk, { "wmma_bf16_prefill_swa64_noncausal", false, false, false, false, false, false, false,
                        1, { 96 }, { 192 }, 2, 0, 64, 0, 0.02f });
    run_attn_case(pk, { "wmma_i8_prefill_swa64_noncausal", true, false, false, false, true, false, false,
                        1, { 96 }, { 192 }, 2, 0, 64, 0, 0.025f });
}

void test_dflash_conv_suite(const PluginKernels& pk) {
    std::printf("[GPU] dflash_conv t4/g16 suite...\n");
    for (auto [T, H, bsz, ch] : { std::tuple<int,int,int,int>{18, 256, 16, 0},
                                  std::tuple<int,int,int,int>{3, 256, 16, 1},
                                  std::tuple<int,int,int,int>{8, 256, 1, 1},
                                  std::tuple<int,int,int,int>{16, 5120, 16, 1},
                                  std::tuple<int,int,int,int>{64, 512, 16, 1},
                                  std::tuple<int,int,int,int>{65, 512, 16, 1},
                                  std::tuple<int,int,int,int>{200, 256, 16, 0} }) {
        const int NG = H / 16, dpitch = 2 * 4 * NG;
        std::vector<uint16_t> x((size_t)T * H), delta((size_t)T * dpitch), base(4 * H), ref((size_t)T * H, 0);
        for (auto& v : x) v = f2bf(rndf(-1.5f, 1.5f));
        for (auto& v : delta) v = f2bf(rndf(-0.3f, 0.3f));
        for (auto& v : base) v = f2bf(rndf(-0.5f, 0.5f));
        ref_dflash_conv(x.data(), delta.data(), base.data(), ref.data(), T, H, dpitch, NG, bsz);

        DevBuf<uint16_t> d_x(x), d_d(delta), d_b(base), d_o((size_t)T * H);
        RadTensor ts[4] = {
            mk_t(d_x.ptr, RAD_BF16, { T, H }),
            mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch),
            mk_t(d_b.ptr, RAD_BF16, { 4, H }),
            mk_t(d_o.ptr, RAD_BF16, { T, H }),
        };
        RadParam ps[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
            RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", bsz),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 4, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(pk.dflash_conv->launch(&a, nullptr) == RAD_OK, "dflash_conv launch ok");
        HIPCHECK(hipDeviceSynchronize());
        auto got = d_o.to_host();
        int mismatches = 0;
        for (size_t i = 0; i < ref.size(); ++i) if (got[i] != ref[i]) ++mismatches;
        check(mismatches == 0, "dflash_conv bit-exact with host RTNE ref");
        std::printf("  ok dflash_conv T=%d H=%d bsz=%d chain=%d mismatches=%d\n",
                    T, H, bsz, ch, mismatches);
    }
    /* T == 0 no-op and finish-half delta slice offset (delta + 4 * NG). */
    {
        const int H = 256, NG = H / 16, dpitch = 2 * 4 * NG;
        DevBuf<uint16_t> d_x(H), d_d(dpitch), d_b(4 * H), d_o(H);
        RadTensor ts0[4] = {
            mk_t(d_x.ptr, RAD_BF16, { 0, H }),
            mk_t_pitch2(d_d.ptr, RAD_BF16, 0, 4 * NG, dpitch),
            mk_t(d_b.ptr, RAD_BF16, { 4, H }),
            mk_t(d_o.ptr, RAD_BF16, { 0, H }),
        };
        RadParam ps0[] = {
            RAD_INT("T", 0), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
            RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 16),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
        };
        RadArgs a0{ ts0, 4, ps0, 8, nullptr, 0 };
        check(pk.dflash_conv->launch(&a0, nullptr) == RAD_OK, "dflash_conv T==0 ok");

        const int T = 16;
        std::vector<uint16_t> x((size_t)T * H), delta((size_t)T * dpitch), base(4 * H), ref((size_t)T * H, 0);
        for (auto& v : x) v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : delta) v = f2bf(rndf(-0.25f, 0.25f));
        for (auto& v : base) v = f2bf(rndf(-0.5f, 0.5f));
        ref_dflash_conv(x.data(), delta.data() + 4 * NG, base.data(), ref.data(), T, H, dpitch, NG, 16);
        DevBuf<uint16_t> df_x(x), df_d(delta), df_b(base), df_o((size_t)T * H);
        RadTensor tsf[4] = {
            mk_t(df_x.ptr, RAD_BF16, { T, H }),
            mk_t_pitch2(df_d.ptr + 4 * NG, RAD_BF16, T, 4 * NG, dpitch),
            mk_t(df_b.ptr, RAD_BF16, { 4, H }),
            mk_t(df_o.ptr, RAD_BF16, { T, H }),
        };
        RadParam psf[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
            RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 16),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
        };
        RadArgs af{ tsf, 4, psf, 8, nullptr, 0 };
        check(pk.dflash_conv->launch(&af, nullptr) == RAD_OK, "dflash_conv finish-half slice launch");
        HIPCHECK(hipDeviceSynchronize());
        check(df_o.to_host() == ref, "dflash_conv finish-half slice bit-exact");
    }
}

void test_valres_suite(const PluginKernels& pk) {
    std::printf("[GPU] valres_lerp vec8/scalar suite...\n");
    for (auto [M, H, f32_lam, ch] : { std::tuple<int,int,bool,int>{1, 5120, false, 1},
                                      std::tuple<int,int,bool,int>{16, 5120, true, 1},
                                      std::tuple<int,int,bool,int>{64, 5120, true, 1},
                                      std::tuple<int,int,bool,int>{65, 5120, true, 1},
                                      std::tuple<int,int,bool,int>{256, 5120, true, 0},
                                      std::tuple<int,int,bool,int>{257, 5120, false, 0},
                                      std::tuple<int,int,bool,int>{5, 132, true, 1} }) {
        std::vector<uint16_t> vr((size_t)M * H), nm((size_t)M * H), ref((size_t)M * H);
        for (auto& v : vr) v = f2bf(rndf(-2.0f, 2.0f));
        for (auto& v : nm) v = f2bf(rndf(-2.0f, 2.0f));
        const float lam_val = f32_lam ? -1.25f : bf2f(f2bf(0.75f));
        ref_valres_lerp(vr.data(), nm.data(), lam_val, ref.data(), M, H, H, H, H);

        DevBuf<uint16_t> d_vr(vr), d_nm(nm), d_o((size_t)M * H);
        std::vector<float> lam_f{ lam_val };
        std::vector<uint16_t> lam_b{ f2bf(lam_val) };
        DevBuf<float> d_lf(lam_f);
        DevBuf<uint16_t> d_lb(lam_b);

        RadTensor ts[4] = {
            mk_t(d_vr.ptr, RAD_BF16, { M, H }),
            mk_t(d_nm.ptr, RAD_BF16, { M, H }),
            f32_lam ? mk_t(d_lf.ptr, RAD_F32, { 1 }) : mk_t(d_lb.ptr, RAD_BF16, { 1 }),
            mk_t(d_o.ptr, RAD_BF16, { M, H }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("hidden", H), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 4, ps, 4, nullptr, 0 };
        check(pk.valres_lerp->launch(&a, nullptr) == RAD_OK, "valres_lerp launch ok");
        HIPCHECK(hipDeviceSynchronize());
        auto got = d_o.to_host();
        int32_t max_ulp = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            max_ulp = std::max(max_ulp, bf16_ulp_diff_u(got[i], ref[i]));
        check(max_ulp <= 1, "valres_lerp matches host FP32 ref within 1 ULP");
        std::printf("  ok valres_lerp M=%d H=%d f32_lam=%d chain=%d max_ulp=%d\n",
                    M, H, (int)f32_lam, ch, max_ulp);
    }
    /* M == 0, pitched (vr_ld > hidden), and GPU NaN/Inf propagation. */
    {
        const int M = 4, H = 128, ld = 144;
        DevBuf<uint16_t> d_vr((size_t)M * ld), d_nm((size_t)M * ld), d_o((size_t)M * ld);
        std::vector<float> lf{ 0.25f };
        DevBuf<float> d_lf(lf);

        RadTensor ts0[4] = {
            mk_t(d_vr.ptr, RAD_BF16, { 0, H }), mk_t(d_nm.ptr, RAD_BF16, { 0, H }),
            mk_t(d_lf.ptr, RAD_F32, { 1 }), mk_t(d_o.ptr, RAD_BF16, { 0, H }),
        };
        RadParam ps0[] = { RAD_INT("M", 0), RAD_INT("hidden", H), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs a0{ ts0, 4, ps0, 4, nullptr, 0 };
        check(pk.valres_lerp->launch(&a0, nullptr) == RAD_OK, "valres_lerp M==0 ok");

        std::vector<uint16_t> h_vr((size_t)M * ld, 0), h_nm((size_t)M * ld, 0), h_ref((size_t)M * ld, 0);
        for (int r = 0; r < M; ++r) {
            for (int i = 0; i < H; ++i) {
                h_vr[(size_t)r * ld + i] = f2bf(rndf(-1.0f, 1.0f));
                h_nm[(size_t)r * ld + i] = f2bf(rndf(-1.0f, 1.0f));
            }
        }
        h_vr[0] = 0x7fffu; /* NaN */
        h_nm[1] = 0x7f80u; /* +Inf */
        ref_valres_lerp(h_vr.data(), h_nm.data(), lf[0], h_ref.data(), M, H, ld, ld, ld);
        DevBuf<uint16_t> dp_vr(h_vr), dp_nm(h_nm), dp_o((size_t)M * ld);
        RadTensor tsp[4] = {
            mk_t_pitch2(dp_vr.ptr, RAD_BF16, M, H, ld),
            mk_t_pitch2(dp_nm.ptr, RAD_BF16, M, H, ld),
            mk_t(d_lf.ptr, RAD_F32, { 1 }),
            mk_t_pitch2(dp_o.ptr, RAD_BF16, M, H, ld),
        };
        RadParam psp[] = { RAD_INT("M", M), RAD_INT("hidden", H), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs ap{ tsp, 4, psp, 4, nullptr, 0 };
        check(pk.valres_lerp->launch(&ap, nullptr) == RAD_OK, "valres_lerp pitched + NaN/Inf launch");
        HIPCHECK(hipDeviceSynchronize());
        const auto got = dp_o.to_host();
        check((got[0] & 0x7fffu) > 0x7f80u, "valres_lerp preserves NaN");
        check(got[1] == 0x7f80u, "valres_lerp preserves +Inf");
        int bad = 0;
        for (int r = 0; r < M; ++r)
            for (int i = 0; i < H; ++i)
                if (bf16_ulp_diff_u(got[(size_t)r * ld + i], h_ref[(size_t)r * ld + i]) > 1) ++bad;
        check(bad == 0, "valres_lerp pitched matches host FP32 ref within 1 ULP");
    }
}

void test_dflash_conv_fused_suite(const PluginKernels& pk) {
    std::printf("[GPU] dflash_conv fused suite (had_quant_i8g, quant_fp8, add_rmsnorm)...\n");

    /* 1. dflash_conv_had_quant_i8g: group=128 & 256, T=16, 64 (chained), 65 (unchained). */
    for (auto [T, H, bsz, qgrp] : { std::tuple<int,int,int,int>{16, 5120, 16, 128},
                                    std::tuple<int,int,int,int>{64, 512, 16, 128},
                                    std::tuple<int,int,int,int>{65, 512, 4, 256} }) {
        const int NG = H / 16, dpitch = 2 * 4 * NG, nkb = H / qgrp;
        std::vector<uint16_t> x((size_t)T * H), delta((size_t)T * dpitch), base(4 * H), h2((size_t)T * H);
        for (auto& v : x) v = f2bf(rndf(-1.2f, 1.2f));
        for (auto& v : delta) v = f2bf(rndf(-0.25f, 0.25f));
        for (auto& v : base) v = f2bf(rndf(-0.5f, 0.5f));
        ref_dflash_conv(x.data(), delta.data(), base.data(), h2.data(), T, H, dpitch, NG, bsz);

        std::vector<int8_t> ref_q((size_t)T * H, 0);
        std::vector<float> ref_s((size_t)T * nkb, 0.0f);
        const int sub_n = qgrp / 128;
        for (int t = 0; t < T; ++t) {
            for (int kb = 0; kb < nkb; ++kb) {
                float rot[256];
                float mx = 0.0f;
                for (int sub = 0; sub < sub_n; ++sub) {
                    const int c0 = (kb * sub_n + sub) * 128;
                    for (int j = 0; j < 128; ++j) rot[sub * 128 + j] = bf2f(h2[(size_t)t * H + c0 + j]);
                    ref_fwht128(rot + sub * 128);
                    for (int j = 0; j < 128; ++j) mx = std::max(mx, std::fabs(rot[sub * 128 + j]));
                }
                const float sc = mx > 0.0f ? mx * (1.0f / 127.0f) : 1.0f;
                ref_s[(size_t)t * nkb + kb] = sc;
                const float inv = 1.0f / sc;
                for (int j = 0; j < qgrp; ++j) {
                    const float cl = std::min(std::max(rot[j] * inv, -127.0f), 127.0f);
                    ref_q[(size_t)t * H + kb * qgrp + j] = (int8_t)(int)std::rintf(cl);
                }
            }
        }

        DevBuf<uint16_t> d_x(x), d_d(delta), d_b(base);
        DevBuf<int8_t> d_q0((size_t)T * H), d_q1((size_t)T * H);
        DevBuf<float> d_s0((size_t)T * nkb), d_s1((size_t)T * nkb);
        for (int ch : { 0, 1 }) {
            RadTensor ts[5] = {
                mk_t(d_x.ptr, RAD_BF16, { T, H }),
                mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch),
                mk_t(d_b.ptr, RAD_BF16, { 4, H }),
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_I8, { T, H }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { T, nkb }),
            };
            RadParam ps[] = {
                RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
                RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", bsz),
                RAD_INT("group", qgrp), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 5, ps, 9, nullptr, 0 };
            check(pk.dflash_conv_had_quant_i8g->launch(&a, nullptr) == RAD_OK,
                  "dflash_conv_had_quant_i8g launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
        const auto s0 = d_s0.to_host(), s1 = d_s1.to_host();
        check(q0 == q1 && s0 == s1, "dflash_conv_had_quant_i8g chain=0 == chain=1 bit-exact");
        int q_bad = 0;
        float s_err = 0.0f;
        for (size_t i = 0; i < ref_q.size(); ++i)
            if (std::abs((int)q0[i] - (int)ref_q[i]) > 1) ++q_bad;
        for (size_t i = 0; i < ref_s.size(); ++i)
            s_err = std::max(s_err, std::fabs(s0[i] - ref_s[i]) / std::max(ref_s[i], 1e-6f));
        check(q_bad == 0 && s_err < 1e-5f, "dflash_conv_had_quant_i8g matches host ref");
        std::printf("  ok dflash_conv_had_quant_i8g T=%d H=%d bsz=%d qgrp=%d q_bad=%d s_err=%g\n",
                    T, H, bsz, qgrp, q_bad, s_err);
    }

    /* 2. dflash_conv_quant_fp8: T=16, 64 (chained), 65 (unchained), plus zero-row scale==1.0f check. */
    for (auto [T, H, bsz] : { std::tuple<int,int,int>{16, 5120, 16},
                              std::tuple<int,int,int>{64, 512, 16},
                              std::tuple<int,int,int>{65, 512, 4} }) {
        const int NG = H / 16, dpitch = 2 * 4 * NG, nkb = H / 128;
        std::vector<uint16_t> x((size_t)T * H), delta((size_t)T * dpitch), base(4 * H), h2((size_t)T * H);
        for (auto& v : x) v = f2bf(rndf(-1.5f, 1.5f));
        for (auto& v : delta) v = f2bf(rndf(-0.25f, 0.25f));
        for (auto& v : base) v = f2bf(rndf(-0.5f, 0.5f));
        /* Force row 0 (start of block 0) to exact zero to verify zero-group scale == 1.0f. */
        for (int h = 0; h < H; ++h) x[h] = 0;
        ref_dflash_conv(x.data(), delta.data(), base.data(), h2.data(), T, H, dpitch, NG, bsz);

        std::vector<uint8_t> ref_q((size_t)T * H, 0);
        std::vector<float> ref_s((size_t)T * nkb, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int kb = 0; kb < nkb; ++kb) {
                float mx = 0.0f;
                for (int j = 0; j < 128; ++j)
                    mx = std::max(mx, std::fabs(bf2f(h2[(size_t)t * H + kb * 128 + j])));
                const float sc = mx > 0.0f ? mx * (1.0f / 448.0f) : 1.0f;
                ref_s[(size_t)t * nkb + kb] = sc;
                const float inv = 1.0f / sc;
                for (int j = 0; j < 128; ++j) {
                    const float v = bf2f(h2[(size_t)t * H + kb * 128 + j]);
                    const float cl = std::min(std::max(v * inv, -448.0f), 448.0f);
                    ref_q[(size_t)t * H + kb * 128 + j] = ref_f32_to_e4m3_rtne(cl);
                }
            }
        }

        DevBuf<uint16_t> d_x(x), d_d(delta), d_b(base);
        DevBuf<uint8_t> d_q0((size_t)T * H), d_q1((size_t)T * H);
        DevBuf<float> d_s0((size_t)T * nkb), d_s1((size_t)T * nkb);
        for (int ch : { 0, 1 }) {
            RadTensor ts[5] = {
                mk_t(d_x.ptr, RAD_BF16, { T, H }),
                mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch),
                mk_t(d_b.ptr, RAD_BF16, { 4, H }),
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_F8E4M3, { T, H }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { T, nkb }),
            };
            RadParam ps[] = {
                RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
                RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", bsz),
                RAD_INT("group", 128), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 5, ps, 9, nullptr, 0 };
            check(pk.dflash_conv_quant_fp8->launch(&a, nullptr) == RAD_OK,
                  "dflash_conv_quant_fp8 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
        const auto s0 = d_s0.to_host(), s1 = d_s1.to_host();
        check(q0 == q1 && s0 == s1, "dflash_conv_quant_fp8 chain=0 == chain=1 bit-exact");
        int fp8_bad = 0;
        for (size_t i = 0; i < ref_q.size(); ++i) {
            const uint8_t a = q0[i], b = ref_q[i];
            if (a == b) continue;
            if ((a & 0x7Fu) == 0u && (b & 0x7Fu) == 0u) continue;
            if ((a & 0x80u) != (b & 0x80u) ||
                std::abs((int)(a & 0x7Fu) - (int)(b & 0x7Fu)) > 1)
                ++fp8_bad;
        }
        check(fp8_bad == 0 && s0 == ref_s, "dflash_conv_quant_fp8 matches host E4M3 ref");
        check(s0[0] == 1.0f && (q0[0] & 0x7Fu) == 0u,
              "dflash_conv_quant_fp8 zero row scale == 1.0");
        std::printf("  ok dflash_conv_quant_fp8 T=%d H=%d bsz=%d bad=%d\n",
                    T, H, bsz, fp8_bad);
    }

    /* 3. dflash_conv_add_rmsnorm: THR 1024/512/256 (T=16, 64, 65, 128), f32 & bf16 gain, finish slice. */
    for (auto [T, H, bsz, wf32] : { std::tuple<int,int,int,bool>{16, 5120, 16, true},
                                    std::tuple<int,int,int,bool>{64, 512, 16, false},
                                    std::tuple<int,int,int,bool>{65, 512, 16, true},
                                    std::tuple<int,int,int,bool>{128, 512, 4, true} }) {
        const int NG = H / 16, dpitch = 2 * 4 * NG, half = 4 * NG;
        const float eps = 1e-6f, wadd = wf32 ? 0.0f : 1.0f, mult = wf32 ? 1.0f : 0.5f;
        std::vector<uint16_t> src((size_t)T * H), delta((size_t)T * dpitch), base(4 * H),
                              x_in((size_t)T * H), h2((size_t)T * H),
                              ref_x((size_t)T * H), ref_y((size_t)T * H);
        std::vector<float> wf(H);
        std::vector<uint16_t> wb(H);
        for (auto& v : src) v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : delta) v = f2bf(rndf(-0.25f, 0.25f));
        for (auto& v : base) v = f2bf(rndf(-0.5f, 0.5f));
        for (auto& v : x_in) v = f2bf(rndf(-1.0f, 1.0f));
        for (int i = 0; i < H; ++i) {
            wf[i] = rndf(0.5f, 1.5f);
            wb[i] = f2bf(wf[i]);
        }
        ref_dflash_conv(src.data(), delta.data() + half, base.data(), h2.data(), T, H, dpitch, NG, bsz);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) {
                const uint16_t xn = f2bf(bf2f(x_in[(size_t)t * H + i]) + bf2f(h2[(size_t)t * H + i]));
                ref_x[(size_t)t * H + i] = xn;
                const float fv = bf2f(xn);
                ss += (double)fv * (double)fv;
            }
            const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)H) + eps);
            for (int i = 0; i < H; ++i) {
                const float gw = wf32 ? wf[i] : bf2f(wb[i]);
                ref_y[(size_t)t * H + i] =
                    f2bf(bf2f(ref_x[(size_t)t * H + i]) * inv_rms * (gw + wadd) * mult);
            }
        }

        DevBuf<uint16_t> d_src(src), d_d(delta), d_b(base);
        DevBuf<uint16_t> d_x0(x_in), d_x1(x_in), d_y0((size_t)T * H), d_y1((size_t)T * H);
        DevBuf<float> d_wf(wf);
        DevBuf<uint16_t> d_wb(wb);
        for (int ch : { 0, 1 }) {
            RadTensor ts[6] = {
                mk_t(d_src.ptr, RAD_BF16, { T, H }),
                mk_t_pitch2(d_d.ptr + half, RAD_BF16, T, 4 * NG, dpitch),
                mk_t(d_b.ptr, RAD_BF16, { 4, H }),
                mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { T, H }),
                wf32 ? mk_t(d_wf.ptr, RAD_F32, { H }) : mk_t(d_wb.ptr, RAD_BF16, { H }),
                mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { T, H }),
            };
            RadParam ps[] = {
                RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
                RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", bsz),
                RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                RAD_F64("wadd", wadd), RAD_F64("mult", mult), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 6, ps, 11, nullptr, 0 };
            check(pk.dflash_conv_add_rmsnorm->launch(&a, nullptr) == RAD_OK,
                  "dflash_conv_add_rmsnorm launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto x0 = d_x0.to_host(), x1 = d_x1.to_host();
        const auto y0 = d_y0.to_host(), y1 = d_y1.to_host();
        check(x0 == x1 && y0 == y1, "dflash_conv_add_rmsnorm chain=0 == chain=1 bit-exact");
        check(x0 == ref_x, "dflash_conv_add_rmsnorm residual x bit-exact");
        int32_t max_ulp = 0;
        for (size_t i = 0; i < ref_y.size(); ++i)
            max_ulp = std::max(max_ulp, bf16_ulp_diff_u(y0[i], ref_y[i]));
        check(max_ulp <= 1, "dflash_conv_add_rmsnorm y matches host FP32 ref within 1 ULP");
        std::printf("  ok dflash_conv_add_rmsnorm T=%d H=%d bsz=%d wf32=%d max_ulp=%d\n",
                    T, H, bsz, (int)wf32, max_ulp);
    }

    /* 4. Launch-shim refusals for fused DFlash2 kernels. */
    {
        const int T = 4, H = 256, NG = H / 16, dpitch = 2 * 4 * NG;
        DevBuf<uint16_t> d_x((size_t)T * H), d_d((size_t)T * dpitch), d_b(4 * H), d_y((size_t)T * H);
        DevBuf<uint8_t> d_q((size_t)T * H);
        DevBuf<float> d_s((size_t)T * (H / 128)), d_w(H);

        /* dflash_conv_quant_fp8 refuses group=256 and wrong q dtype. */
        RadTensor ts_fp8[5] = {
            mk_t(d_x.ptr, RAD_BF16, { T, H }),
            mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch),
            mk_t(d_b.ptr, RAD_BF16, { 4, H }),
            mk_t(d_q.ptr, RAD_F8E4M3, { T, H }),
            mk_t(d_s.ptr, RAD_F32, { T, H / 128 }),
        };
        RadParam ps_bad_grp[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
            RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 16),
            RAD_INT("group", 256), RAD_STR("dtype", "bf16"),
        };
        RadArgs a_bg{ ts_fp8, 5, ps_bad_grp, 8, nullptr, 0 };
        check(pk.dflash_conv_quant_fp8->launch(&a_bg, nullptr) == RAD_E_SHAPE,
              "dflash_conv_quant_fp8 group=256 refused");
        ts_fp8[3].dtype = RAD_I8;
        RadParam ps_ok[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
            RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 16),
            RAD_INT("group", 128), RAD_STR("dtype", "bf16"),
        };
        RadArgs a_dt{ ts_fp8, 5, ps_ok, 8, nullptr, 0 };
        check(pk.dflash_conv_quant_fp8->launch(&a_dt, nullptr) == RAD_E_DTYPE,
              "dflash_conv_quant_fp8 i8 q dtype refused");

        /* dflash_conv_add_rmsnorm refuses aliasing src==x or x==y. */
        RadTensor ts_an[6] = {
            mk_t(d_x.ptr, RAD_BF16, { T, H }),
            mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch),
            mk_t(d_b.ptr, RAD_BF16, { 4, H }),
            mk_t(d_x.ptr, RAD_BF16, { T, H }),
            mk_t(d_w.ptr, RAD_F32, { H }),
            mk_t(d_y.ptr, RAD_BF16, { T, H }),
        };
        RadParam ps_an[] = {
            RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
            RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 16),
            RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16"),
        };
        RadArgs a_an{ ts_an, 6, ps_an, 8, nullptr, 0 };
        check(pk.dflash_conv_add_rmsnorm->launch(&a_an, nullptr) == RAD_E_INVAL,
              "dflash_conv_add_rmsnorm src==x alias refused");
    }
}

void test_chain_parity_and_refusals(const PluginKernels& pk) {
    std::printf("[GPU] chain=0 vs chain=1 parity & launch-shim refusals...\n");
    /* 1. Chained vs unchained bit-identical parity at M <= 64 (vec8 + scalar) and M = 65 fallback */
    for (auto [M, H, unalign] : { std::tuple<int,int,bool>{16, 5120, false},
                                  std::tuple<int,int,bool>{64, 5120, false},
                                  std::tuple<int,int,bool>{65, 5120, false},
                                  std::tuple<int,int,bool>{16, 132, false},
                                  std::tuple<int,int,bool>{16, 128, true} }) {
        std::vector<uint16_t> vr((size_t)M * H + 2), nm((size_t)M * H + 2);
        for (auto& v : vr) v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : nm) v = f2bf(rndf(-1.0f, 1.0f));
        const int off = unalign ? 1 : 0;
        DevBuf<uint16_t> d_vr(vr), d_nm(nm), d_o0((size_t)M * H + 2), d_o1((size_t)M * H + 2);
        std::vector<float> lf{ 0.35f };
        DevBuf<float> d_lf(lf);
        for (int ch : { 0, 1 }) {
            RadTensor ts[4] = {
                mk_t(d_vr.ptr + off, RAD_BF16, { M, H }), mk_t(d_nm.ptr + off, RAD_BF16, { M, H }),
                mk_t(d_lf.ptr, RAD_F32, { 1 }), mk_t((ch ? d_o1.ptr : d_o0.ptr) + off, RAD_BF16, { M, H }),
            };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("hidden", H), RAD_STR("dtype", "bf16"),
                              RAD_INT("chain", ch) };
            RadArgs a{ ts, 4, ps, 4, nullptr, 0 };
            check(pk.valres_lerp->launch(&a, nullptr) == RAD_OK, "valres chain parity launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto h0 = d_o0.to_host();
        const auto h1 = d_o1.to_host();
        check(std::equal(h0.begin() + off, h0.begin() + off + (size_t)M * H, h1.begin() + off),
              "valres_lerp chain=0 == chain=1 bit-exact");
    }
    {
        const int T = 64, H = 256, NG = 16, dpitch = 2 * 4 * NG;
        std::vector<uint16_t> x((size_t)T * H), delta((size_t)T * dpitch), base(4 * H);
        for (auto& v : x) v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : delta) v = f2bf(rndf(-0.2f, 0.2f));
        for (auto& v : base) v = f2bf(rndf(-0.5f, 0.5f));
        DevBuf<uint16_t> d_x(x), d_d(delta), d_b(base), d_o0((size_t)T * H), d_o1((size_t)T * H);
        for (int ch : { 0, 1 }) {
            RadTensor ts[4] = {
                mk_t(d_x.ptr, RAD_BF16, { T, H }),
                mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch),
                mk_t(d_b.ptr, RAD_BF16, { 4, H }),
                mk_t(ch ? d_o1.ptr : d_o0.ptr, RAD_BF16, { T, H }),
            };
            RadParam ps[] = {
                RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
                RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 16),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 4, ps, 8, nullptr, 0 };
            check(pk.dflash_conv->launch(&a, nullptr) == RAD_OK, "dflash_conv chain parity launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_o0.to_host() == d_o1.to_host(), "dflash_conv chain=0 == chain=1 bit-exact");
    }
    /* attn_paged and attn_paged_qrow (bf16 + i8) chain=0 == chain=1 at M = 64 (4 seqs x 16) */
    for (bool is_i8 : { false, true }) {
        for (bool is_qrow : { false, true }) {
            const int hd = 128, gqa = 10, kvh = 2, n_head = 20, n_seq = 4, q_len = 16, ctx = 128;
            const int total_q = n_seq * q_len, max_blocks = ctx / 16, total_blocks = n_seq * max_blocks;
            const int64_t q_rs = (int64_t)(is_qrow ? 3 : 1) * n_head * hd;
            std::vector<uint16_t> q((size_t)total_q * q_rs, 0);
            for (int t = 0; t < total_q; ++t)
                for (int d = 0; d < n_head * hd; ++d)
                    q[(size_t)t * q_rs + d] = f2bf(rndf(-0.5f, 0.5f));
            const int slot_e = is_i8 ? (2 * hd + 4) : (2 * hd);
            const size_t kv_bytes = (size_t)total_blocks * kvh * 16 * slot_e * (is_i8 ? 1 : 2);
            std::vector<uint8_t> kv(kv_bytes, 0);
            if (is_i8) {
                for (int b = 0; b < total_blocks; ++b)
                    for (int kh = 0; kh < kvh; ++kh)
                        for (int off = 0; off < 16; ++off) {
                            int8_t* sl = (int8_t*)kv.data() + ((int64_t)b * kvh + kh) * 16 * slot_e +
                                         off * slot_e;
                            for (int d = 0; d < 2 * hd; ++d) sl[d] = (int8_t)((int)(rnd() % 61) - 30);
                            uint16_t ks = f2h_bits(0.02f), vs = f2h_bits(0.02f);
                            std::memcpy(sl + 2 * hd, &ks, 2);
                            std::memcpy(sl + 2 * hd + 2, &vs, 2);
                        }
            } else {
                uint16_t* kv16 = (uint16_t*)kv.data();
                for (size_t i = 0; i < kv_bytes / 2; ++i) kv16[i] = f2bf(rndf(-0.5f, 0.5f));
            }
            std::vector<int32_t> bt((size_t)n_seq * max_blocks), su(n_seq, ctx);
            for (size_t i = 0; i < bt.size(); ++i) bt[i] = (int32_t)i;
            DevBuf<uint16_t> d_q(q), d_o0((size_t)total_q * n_head * hd), d_o1((size_t)total_q * n_head * hd);
            DevBuf<uint8_t> d_kv(kv);
            DevBuf<int32_t> d_bt(bt), d_su(su);
            const RadKernelInfo* ki = is_qrow
                ? (is_i8 ? pk.attn_qrow_i8 : pk.attn_qrow_bf16)
                : (is_i8 ? pk.attn_i8 : pk.attn_bf16);
            const int64_t sb = ki->scratch(nullptr);
            DevBuf<uint8_t> d_scr(sb);
            for (int ch : { 0, 1 }) {
                RadTensor ts[8] = {
                    is_qrow ? mk_t_pitch2(d_q.ptr, RAD_BF16, total_q, n_head * hd, q_rs)
                            : mk_t(d_q.ptr, RAD_BF16, { total_q, n_head, hd }),
                    mk_t(d_kv.ptr, is_i8 ? RAD_I8 : RAD_BF16, { total_blocks, kvh, 16, slot_e }),
                    mk_t(d_bt.ptr, RAD_I32, { n_seq, max_blocks }),
                    mk_t(d_su.ptr, RAD_I32, { n_seq }),
                    RadTensor{}, RadTensor{}, RadTensor{},
                    mk_t(ch ? d_o1.ptr : d_o0.ptr, RAD_BF16, { total_q, n_head, hd }),
                };
                RadParam ps[] = {
                    RAD_INT("q_len", q_len), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
                    RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
                    RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", is_i8 ? "i8" : "bf16"),
                    RAD_INT("max_ctx", ctx), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 8, ps, 10, d_scr.ptr, sb };
                check(ki->launch(&a, nullptr) == RAD_OK, "attn chain parity launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            check(d_o0.to_host() == d_o1.to_host(),
                  "attn_paged/qrow bf16/i8 chain=0 == chain=1 bit-exact");
        }
    }

    /* 2. Launch-shim negative/refusal tests */
    check(pk.attn_bf16->launch(nullptr, nullptr) == RAD_E_INVAL, "attn null args refused");
    check(pk.dflash_conv->launch(nullptr, nullptr) == RAD_E_INVAL, "dflash_conv null args refused");
    check(pk.valres_lerp->launch(nullptr, nullptr) == RAD_E_INVAL, "valres_lerp null args refused");

    {
        const int T = 4, H = 128, NG = 8, dpitch = 2 * 4 * NG;
        DevBuf<uint16_t> d_x((size_t)T * H), d_d((size_t)T * dpitch), d_b(4 * H), d_o((size_t)T * H);
        auto launch_dc = [&](RadTensor dt_d, int64_t T_p, int64_t bsz, int64_t taps, void* out_ptr,
                             int64_t grp = 16, int64_t ng_p = NG) {
            RadTensor ts[4] = {
                mk_t(d_x.ptr, RAD_BF16, { T_p, H }), dt_d,
                mk_t(d_b.ptr, RAD_BF16, { 4, H }), mk_t(out_ptr, RAD_BF16, { T_p, H }),
            };
            RadParam ps[] = {
                RAD_INT("T", T_p), RAD_INT("hidden_size", H), RAD_INT("taps", taps),
                RAD_INT("group_size", grp), RAD_INT("NG", ng_p), RAD_INT("block_size", bsz),
                RAD_STR("dtype", "bf16"),
            };
            RadArgs a{ ts, 4, ps, 7, nullptr, 0 };
            return pk.dflash_conv->launch(&a, nullptr);
        };
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T, 4, 4, d_x.ptr) ==
                  RAD_E_INVAL,
              "dflash_conv alias x==out refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T - 1, 4 * NG, dpitch), T, 4, 4, d_o.ptr) ==
                  RAD_E_SHAPE,
              "dflash_conv delta rows < T refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 2 * NG, dpitch), T, 4, 4, d_o.ptr) ==
                  RAD_E_SHAPE,
              "dflash_conv delta width < taps*NG refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, 70000, 4 * NG, dpitch), 70000, 4, 4, d_o.ptr) ==
                  RAD_E_SHAPE,
              "dflash_conv T > 65535 refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T, 6, 4, d_o.ptr) ==
                  RAD_E_INVAL,
              "dflash_conv non-pow2 block_size refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T, 4, 2, d_o.ptr) ==
                  RAD_E_INVAL,
              "dflash_conv taps != 4 refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T, 4,
                        0x100000004LL, d_o.ptr) == RAD_E_INVAL,
              "dflash_conv 64-bit truncated taps=0x100000004LL refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T,
                        0x100000010LL, 4, d_o.ptr) == RAD_E_INVAL,
              "dflash_conv 64-bit truncated block_size=0x100000010LL refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T, 4, 4, d_o.ptr,
                        0x100000010LL, NG) == RAD_E_INVAL,
              "dflash_conv 64-bit truncated group_size=0x100000010LL refused");
        check(launch_dc(mk_t_pitch2(d_d.ptr, RAD_BF16, T, 4 * NG, dpitch), T, 4, 4, d_o.ptr,
                        16, 0x100000008LL) == RAD_E_INVAL,
              "dflash_conv 64-bit truncated NG=0x100000008LL refused");
        {
            /* H > 8,388,608 (20-bit saddr wrap bound) refused with RAD_E_SHAPE. */
            const int64_t big_H = 8388608LL + 128LL;
            const int64_t big_NG = big_H / 16;
            RadTensor big_ts[4] = {
                mk_t(d_x.ptr, RAD_BF16, { 1, big_H }),
                mk_t_pitch2(d_d.ptr, RAD_BF16, 1, 4 * big_NG, 2 * 4 * big_NG),
                mk_t(d_b.ptr, RAD_BF16, { 4, big_H }),
                mk_t(d_o.ptr, RAD_BF16, { 1, big_H }),
            };
            RadParam big_ps[] = {
                RAD_INT("T", 1), RAD_INT("hidden_size", big_H), RAD_INT("taps", 4),
                RAD_INT("group_size", 16), RAD_INT("NG", big_NG), RAD_INT("block_size", 4),
                RAD_STR("dtype", "bf16"),
            };
            RadArgs big_a{ big_ts, 4, big_ps, 7, nullptr, 0 };
            check(pk.dflash_conv->launch(&big_a, nullptr) == RAD_E_SHAPE,
                  "dflash_conv H > 8388608 refused");
        }
        {
            /* NaN input in dflash_conv must remain a BF16 NaN (never corrupt to +-0 or +-Inf). */
            std::vector<uint16_t> hx((size_t)T * H, f2bf(1.0f));
            std::vector<uint16_t> hd((size_t)T * dpitch, f2bf(0.0f));
            std::vector<uint16_t> hb(4 * H, f2bf(1.0f));
            hx[0] = 0x7fffu;
            hx[1] = 0xffffu;
            hx[2] = 0x7f81u;
            DevBuf<uint16_t> d_nx(hx), d_nd(hd), d_nb(hb), d_no((size_t)T * H);
            RadTensor nts[4] = {
                mk_t(d_nx.ptr, RAD_BF16, { T, H }),
                mk_t_pitch2(d_nd.ptr, RAD_BF16, T, 4 * NG, dpitch),
                mk_t(d_nb.ptr, RAD_BF16, { 4, H }),
                mk_t(d_no.ptr, RAD_BF16, { T, H }),
            };
            RadParam nps[] = {
                RAD_INT("T", T), RAD_INT("hidden_size", H), RAD_INT("taps", 4),
                RAD_INT("group_size", 16), RAD_INT("NG", NG), RAD_INT("block_size", 4),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
            };
            RadArgs na{ nts, 4, nps, 8, nullptr, 0 };
            check(pk.dflash_conv->launch(&na, nullptr) == RAD_OK, "dflash_conv NaN launch");
            HIPCHECK(hipDeviceSynchronize());
            const auto got = d_no.to_host();
            check((got[0] & 0x7fffu) > 0x7f80u && (got[1] & 0x7fffu) > 0x7f80u &&
                  (got[2] & 0x7fffu) > 0x7f80u,
                  "dflash_conv preserves BF16 NaN bit patterns");
        }
    }
    {
        const int M = 4, H = 128;
        DevBuf<uint16_t> d_vr(M * H), d_nm(M * H), d_o(M * H);
        DevBuf<int32_t> d_bad_lam(1);
        RadTensor ts[4] = { mk_t(d_vr.ptr, RAD_BF16, { M, H }), mk_t(d_nm.ptr, RAD_BF16, { M, H }),
                            mk_t(d_bad_lam.ptr, RAD_I32, { 1 }), mk_t(d_o.ptr, RAD_BF16, { M, H }) };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("hidden", H), RAD_STR("dtype", "bf16") };
        RadArgs a{ ts, 4, ps, 3, nullptr, 0 };
        check(pk.valres_lerp->launch(&a, nullptr) == RAD_E_DTYPE, "valres_lerp i32 lambda refused");
        ts[2] = mk_t(d_bad_lam.ptr, RAD_F32, { 1 });
        ts[0] = mk_t(d_vr.ptr, RAD_BF16, { M - 1, H });
        check(pk.valres_lerp->launch(&a, nullptr) == RAD_E_SHAPE, "valres_lerp M_vr < M_o refused");

        /* Misaligned RAD_F32 lambda (+2B) refused with RAD_E_ALIGN. */
        DevBuf<uint16_t> d_lam_buf(4);
        ts[0] = mk_t(d_vr.ptr, RAD_BF16, { M, H });
        ts[2] = mk_t(d_lam_buf.ptr + 1, RAD_F32, { 1 });
        check(pk.valres_lerp->launch(&a, nullptr) == RAD_E_ALIGN,
              "valres_lerp misaligned f32 lambda refused");

        /* Non-contiguous 3D tensor refused with RAD_E_STRIDE. */
        RadTensor nc3{};
        nc3.data = d_vr.ptr; nc3.dtype = RAD_BF16; nc3.rank = 3;
        nc3.shape[0] = 2; nc3.shape[1] = 2; nc3.shape[2] = H;
        nc3.stride[0] = 1000; nc3.stride[1] = H; nc3.stride[2] = 1;
        ts[0] = nc3;
        ts[2] = mk_t(d_bad_lam.ptr, RAD_F32, { 1 });
        check(pk.valres_lerp->launch(&a, nullptr) == RAD_E_STRIDE,
              "valres_lerp non-contiguous 3D tensor refused");

        /* In-place out == vr and out == nm match out-of-place bit-for-bit. */
        std::vector<uint16_t> h_vr(M * H), h_nm(M * H);
        for (auto& v : h_vr) v = f2bf(rndf(-1.5f, 1.5f));
        for (auto& v : h_nm) v = f2bf(rndf(-1.5f, 1.5f));
        std::vector<float> h_lf{ -0.75f };
        DevBuf<float> d_lf(h_lf);
        DevBuf<uint16_t> d_vr0(h_vr), d_nm0(h_nm), d_ref(M * H);
        DevBuf<uint16_t> d_vr_ip(h_vr), d_nm_ip(h_nm);
        RadTensor tref[4] = { mk_t(d_vr0.ptr, RAD_BF16, { M, H }),
                              mk_t(d_nm0.ptr, RAD_BF16, { M, H }),
                              mk_t(d_lf.ptr, RAD_F32, { 1 }),
                              mk_t(d_ref.ptr, RAD_BF16, { M, H }) };
        RadArgs aref{ tref, 4, ps, 3, nullptr, 0 };
        check(pk.valres_lerp->launch(&aref, nullptr) == RAD_OK, "valres_lerp ref launch");
        RadTensor tip1[4] = { mk_t(d_vr_ip.ptr, RAD_BF16, { M, H }),
                              mk_t(d_nm0.ptr, RAD_BF16, { M, H }),
                              mk_t(d_lf.ptr, RAD_F32, { 1 }),
                              mk_t(d_vr_ip.ptr, RAD_BF16, { M, H }) };
        RadArgs aip1{ tip1, 4, ps, 3, nullptr, 0 };
        check(pk.valres_lerp->launch(&aip1, nullptr) == RAD_OK, "valres_lerp in-place out==vr");
        RadTensor tip2[4] = { mk_t(d_vr0.ptr, RAD_BF16, { M, H }),
                              mk_t(d_nm_ip.ptr, RAD_BF16, { M, H }),
                              mk_t(d_lf.ptr, RAD_F32, { 1 }),
                              mk_t(d_nm_ip.ptr, RAD_BF16, { M, H }) };
        RadArgs aip2{ tip2, 4, ps, 3, nullptr, 0 };
        check(pk.valres_lerp->launch(&aip2, nullptr) == RAD_OK, "valres_lerp in-place out==nm");
        HIPCHECK(hipDeviceSynchronize());
        const auto vref = d_ref.to_host();
        check(d_vr_ip.to_host() == vref, "valres_lerp in-place out==vr bit-exact");
        check(d_nm_ip.to_host() == vref, "valres_lerp in-place out==nm bit-exact");
    }
    {
        /* attn_paged [n_seq, 0] block_table refused cleanly with RAD_E_SHAPE (no SIGFPE). */
        const int hd = 128, kvh = 1, n_head = 10;
        DevBuf<uint16_t> d_q(n_head * hd), d_kv(kvh * 16 * 2 * hd), d_o(n_head * hd);
        DevBuf<int32_t> d_bt(1), d_su(1);
        RadTensor bt0{};
        bt0.data = d_bt.ptr; bt0.dtype = RAD_I32; bt0.rank = 2;
        bt0.shape[0] = 1; bt0.shape[1] = 0;
        bt0.stride[0] = 0; bt0.stride[1] = 1;
        RadTensor ts[8] = {
            mk_t(d_q.ptr, RAD_BF16, { 1, n_head, hd }),
            mk_t(d_kv.ptr, RAD_BF16, { 1, kvh, 16, 2 * hd }),
            bt0,
            mk_t(d_su.ptr, RAD_I32, { 1 }),
            RadTensor{}, RadTensor{}, RadTensor{},
            mk_t(d_o.ptr, RAD_BF16, { 1, n_head, hd }),
        };
        RadParam ps[] = {
            RAD_INT("q_len", 1), RAD_INT("head_dim", hd), RAD_INT("gqa", 10),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "bf16"),
        };
        RadArgs a{ ts, 8, ps, 8, nullptr, 0 };
        check(pk.attn_bf16->launch(&a, nullptr) == RAD_E_SHAPE,
              "attn_paged [n_seq, 0] block_table refused");
    }

    /* swiglu_clamped: vec8, scalar odd n, pitched rows, exact-limit/NaN clamping, chain=0 vs
     * chain=1 and vec8 vs scalar bit-exact parity, in-place & partial-overlap safety, refusals. */
    {
        auto bf16_ord = [](uint16_t h) -> int32_t {
            return (h & 0x8000u) ? (int32_t)(0x8000u - (h & 0x7fffu)) : (int32_t)(h + 0x8000u);
        };
        auto bf16_ulp_diff = [&](uint16_t a, uint16_t b) -> int32_t {
            if (a == b) return 0;
            const bool a_nan = (a & 0x7fffu) > 0x7f80u;
            const bool b_nan = (b & 0x7fffu) > 0x7f80u;
            if (a_nan && b_nan) return 0;
            if (a_nan || b_nan) return 999999;
            return std::abs(bf16_ord(a) - bf16_ord(b));
        };
        auto ref_elem = [](uint16_t gh, uint16_t uh, float limit) -> uint16_t {
            const float gf = bf2f(gh);
            const float uf = bf2f(uh);
            const float g = std::fmin(gf, limit);
            const float u = std::fmin(std::fmax(uf, -limit), limit);
            return f2bf((g / (1.0f + std::exp(-g))) * u);
        };
        auto run_sc = [&](int M, int n, int gp, int yp, float limit, int ch, const char* tag)
            -> std::vector<uint16_t> {
            std::vector<uint16_t> h_gu((size_t)M * gp, 0), h_ref((size_t)M * yp, 0);
            const float edge_vals[] = { -limit * 2.0f, -limit, -0.5f, 0.0f, 0.5f, limit,
                                        limit * 2.0f, NAN };
            for (int r = 0; r < M; ++r) {
                for (int i = 0; i < n; ++i) {
                    const float gv = (r == 0 && i < 8) ? edge_vals[i] : rndf(-30.0f, 30.0f);
                    const float uv = (r == 0 && i < 8) ? edge_vals[7 - i] : rndf(-30.0f, 30.0f);
                    h_gu[(size_t)r * gp + i] = f2bf(gv);
                    h_gu[(size_t)r * gp + n + i] = f2bf(uv);
                    h_ref[(size_t)r * yp + i] = ref_elem(h_gu[(size_t)r * gp + i],
                                                         h_gu[(size_t)r * gp + n + i], limit);
                }
            }
            DevBuf<uint16_t> d_gu(h_gu), d_y((size_t)M * yp);
            RadTensor ts[2] = { mk_t_pitch2(d_gu.ptr, RAD_BF16, M, 2 * n, gp),
                                mk_t_pitch2(d_y.ptr, RAD_BF16, M, n, yp) };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("limit", limit),
                              RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a{ ts, 2, ps, 5, nullptr, 0 };
            check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_OK, tag);
            HIPCHECK(hipDeviceSynchronize());
            const auto got = d_y.to_host();
            int bad = 0;
            for (int r = 0; r < M; ++r)
                for (int i = 0; i < n; ++i)
                    if (bf16_ulp_diff(got[(size_t)r * yp + i], h_ref[(size_t)r * yp + i]) > 1)
                        ++bad;
            check(bad == 0, tag);
            return got;
        };

        /* Deterministic host-ref checks across vec8, odd scalar, M=64 chain boundary, M=65 unchained,
         * and M=65535 / M=65537 grid-stride rows (vec8 + scalar). */
        run_sc(16, 2048, 4096, 2048, 20.0f, 0, "swiglu_clamped vec8 M=16 chain=0");
        run_sc(16, 2048, 4096, 2048, 20.0f, 1, "swiglu_clamped vec8 M=16 chain=1");
        run_sc(64, 256, 512, 256, 20.0f, 1, "swiglu_clamped vec8 M=64 chain=1");
        run_sc(65, 256, 512, 256, 20.0f, 1, "swiglu_clamped vec8 M=65 unchained fallback");
        run_sc(5, 131, 272, 144, 7.0f, 1, "swiglu_clamped scalar odd n pitched chain=1");
        {
            const int M = 5, n = 131, gp = 272, yp = 144;
            std::vector<uint16_t> h_gu((size_t)M * gp, 0);
            for (int r = 0; r < M; ++r)
                for (int i = 0; i < 2 * n; ++i)
                    h_gu[(size_t)r * gp + i] = f2bf(rndf(-25.0f, 25.0f));
            DevBuf<uint16_t> d_gu(h_gu), d_y0((size_t)M * yp), d_y1((size_t)M * yp);
            for (int ch : { 0, 1 }) {
                RadTensor ts[2] = { mk_t_pitch2(d_gu.ptr, RAD_BF16, M, 2 * n, gp),
                                    mk_t_pitch2(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, M, n, yp) };
                RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("limit", 7.0),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                RadArgs a{ ts, 2, ps, 5, nullptr, 0 };
                check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_OK,
                      "swiglu_clamped scalar odd n chain parity launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            const auto y0 = d_y0.to_host();
            const auto y1 = d_y1.to_host();
            bool same = true;
            for (int r = 0; r < M && same; ++r)
                for (int i = 0; i < n && same; ++i)
                    if (y0[(size_t)r * yp + i] != y1[(size_t)r * yp + i]) same = false;
            check(same, "swiglu_clamped scalar odd n chain=0 == chain=1 bit-exact");
        }
        run_sc(65535, 16, 32, 16, 20.0f, 0, "swiglu_clamped vec8 M=65535 cliff guard");
        run_sc(65537, 16, 32, 16, 20.0f, 0, "swiglu_clamped vec8 M=65537 grid-stride");
        run_sc(65537, 13, 26, 13, 20.0f, 0, "swiglu_clamped scalar M=65537 grid-stride");

        /* Bit-exact 0-diff parity: chain=0 vs chain=1, vec8 vs +2B misaligned scalar,
         * in-place (y == gu), and partially overlapping slice (y == gu + n at M=1, n%8==0). */
        {
            const int M = 16, n = 256;
            std::vector<uint16_t> h_gu((size_t)M * 2 * n);
            for (auto& v : h_gu) v = f2bf(rndf(-30.0f, 30.0f));
            DevBuf<uint16_t> d_gu(h_gu), d_y0((size_t)M * n), d_y1((size_t)M * n);
            DevBuf<uint16_t> d_ys((size_t)M * n + 2);
            for (int ch : { 0, 1 }) {
                RadTensor ts[2] = { mk_t(d_gu.ptr, RAD_BF16, { M, 2 * n }),
                                    mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { M, n }) };
                RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("limit", 20.0),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                RadArgs a{ ts, 2, ps, 5, nullptr, 0 };
                check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_OK,
                      "swiglu_clamped chain parity launch");
            }
            {
                /* +2 byte offset forces scalar fallback path; output must match vec8 bit-for-bit. */
                RadTensor ts[2] = { mk_t(d_gu.ptr, RAD_BF16, { M, 2 * n }),
                                    mk_t(d_ys.ptr + 1, RAD_BF16, { M, n }) };
                RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("limit", 20.0),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
                RadArgs a{ ts, 2, ps, 5, nullptr, 0 };
                check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_OK,
                      "swiglu_clamped misaligned scalar launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            const auto y0 = d_y0.to_host();
            const auto y1 = d_y1.to_host();
            const auto ys_raw = d_ys.to_host();
            std::vector<uint16_t> ys(ys_raw.begin() + 1, ys_raw.begin() + 1 + (size_t)M * n);
            check(y0 == y1, "swiglu_clamped chain=0 == chain=1 bit-exact");
            check(y0 == ys, "swiglu_clamped vec8 == scalar (+2B misaligned) bit-exact");

            /* In-place y == gu (M=1, n=256) and partial overlap y == gu + n (16B aligned). */
            std::vector<uint16_t> h_row(h_gu.begin(), h_gu.begin() + 2 * n);
            std::vector<uint16_t> y0_row(y0.begin(), y0.begin() + n);
            {
                DevBuf<uint16_t> d_ip(h_row);
                RadTensor ts[2] = { mk_t(d_ip.ptr, RAD_BF16, { 1, 2 * n }),
                                    mk_t(d_ip.ptr, RAD_BF16, { 1, n }) };
                RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_F64("limit", 20.0),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
                RadArgs a{ ts, 2, ps, 5, nullptr, 0 };
                check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_OK, "swiglu_clamped in-place");
                HIPCHECK(hipDeviceSynchronize());
                const auto got = d_ip.to_host();
                check(std::vector<uint16_t>(got.begin(), got.begin() + n) == y0_row,
                      "swiglu_clamped in-place y==gu bit-exact");
            }
            {
                DevBuf<uint16_t> d_ov(h_row);
                RadTensor ts[2] = { mk_t(d_ov.ptr, RAD_BF16, { 1, 2 * n }),
                                    mk_t(d_ov.ptr + n, RAD_BF16, { 1, n }) };
                RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_F64("limit", 20.0),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
                RadArgs a{ ts, 2, ps, 5, nullptr, 0 };
                check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_OK,
                      "swiglu_clamped partial overlap y==gu+n");
                HIPCHECK(hipDeviceSynchronize());
                const auto got = d_ov.to_host();
                check(std::vector<uint16_t>(got.begin() + n, got.begin() + 2 * n) == y0_row,
                      "swiglu_clamped partial overlap y==gu+n bit-exact");
            }
        }

        DevBuf<uint16_t> d_gu(64), d_y(32);
        RadTensor ts[2] = { mk_t(d_gu.ptr, RAD_BF16, { 1, 64 }), mk_t(d_y.ptr, RAD_BF16, { 1, 32 }) };
        for (double lim : { 0.0, -1.0, (double)NAN, (double)INFINITY }) {
            RadParam bad_lim[] = { RAD_INT("M", 1), RAD_INT("n", 32), RAD_F64("limit", lim),
                                   RAD_STR("dtype", "bf16") };
            RadArgs a{ ts, 2, bad_lim, 4, nullptr, 0 };
            check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_E_SHAPE,
                  "swiglu_clamped invalid limit refused");
        }
        {
            /* Scalar gridDim.y > 65535 (n = 20000001, not divisible by 8) refused with RAD_E_SHAPE. */
            const int64_t big_n = 20000001;
            RadTensor big_ts[2] = { mk_t(d_gu.ptr, RAD_BF16, { 1, 2 * big_n }),
                                    mk_t(d_y.ptr, RAD_BF16, { 1, big_n }) };
            RadParam big_p[] = { RAD_INT("M", 1), RAD_INT("n", big_n), RAD_F64("limit", 20.0),
                                 RAD_STR("dtype", "bf16") };
            RadArgs a{ big_ts, 2, big_p, 4, nullptr, 0 };
            check(pk.swiglu_clamped->launch(&a, nullptr) == RAD_E_SHAPE,
                  "swiglu_clamped gridDim.y > 65535 refused");
        }
    }
}

void run_bench(const PluginKernels& pk) {
    std::printf("[BENCH] RDNA 4 kernel microbenchmarks (mean us over 50 iters)...\n");
    hipEvent_t t0, t1;
    HIPCHECK(hipEventCreate(&t0));
    HIPCHECK(hipEventCreate(&t1));
    auto bench_fn = [&](const char* label, auto&& fn) {
        for (int i = 0; i < 10; ++i) fn();
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipEventRecord(t0, nullptr));
        for (int i = 0; i < 50; ++i) fn();
        HIPCHECK(hipEventRecord(t1, nullptr));
        HIPCHECK(hipEventSynchronize(t1));
        float ms = 0.0f;
        HIPCHECK(hipEventElapsedTime(&ms, t0, t1));
        std::printf("  %-40s %8.2f us\n", label, (double)ms * 1000.0 / 50.0);
    };

    /* 1. valres_lerp H=5120 across M = 1..2048 */
    {
        const int H = 5120, max_M = 2048;
        DevBuf<uint16_t> d_vr((size_t)max_M * H), d_nm((size_t)max_M * H), d_o((size_t)max_M * H);
        DevBuf<float> d_lam(1);
        for (int M : { 1, 4, 8, 16, 64, 128, 256, 257, 512, 1024, 2048 }) {
            for (int ch : { 0, 1 }) {
                if (ch && M > 128) continue;
                RadTensor ts[4] = { mk_t(d_vr.ptr, RAD_BF16, { M, H }),
                                    mk_t(d_nm.ptr, RAD_BF16, { M, H }),
                                    mk_t(d_lam.ptr, RAD_F32, { 1 }),
                                    mk_t(d_o.ptr, RAD_BF16, { M, H }) };
                RadParam ps[] = { RAD_INT("M", M), RAD_INT("hidden", H),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                RadArgs a{ ts, 4, ps, 4, nullptr, 0 };
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "valres_lerp M=%d H=%d chain=%d", M, H, ch);
                bench_fn(lbl, [&] { pk.valres_lerp->launch(&a, nullptr); });
            }
        }
    }

    /* 2. attn_paged bf16/i8 decode (M=1, ctx=2048), verify (M=80, ctx=2048), WMMA (M=512, ctx=2048) */
    {
        const int hd = 128, gqa = 10, kvh = 4, n_head = kvh * gqa, ctx = 2048;
        const int max_blocks = ctx / 16, n_seq_max = 8, total_blocks = n_seq_max * max_blocks;
        const int q_max_tok = 512;
        std::vector<int32_t> bt_h((size_t)n_seq_max * max_blocks);
        for (size_t i = 0; i < bt_h.size(); ++i) bt_h[i] = (int32_t)i;
        std::vector<int32_t> su_h(n_seq_max, ctx);
        DevBuf<int32_t> d_bt(bt_h), d_su(su_h);
        DevBuf<uint16_t> d_q((size_t)q_max_tok * n_head * hd), d_o((size_t)q_max_tok * n_head * hd);
        DevBuf<uint8_t> d_kv((size_t)total_blocks * kvh * 16 * (2 * hd + 4) * 2);
        const int64_t sb = pk.attn_bf16->scratch(nullptr);
        DevBuf<uint8_t> d_scr(sb);

        for (bool is_i8 : { false, true }) {
            const RadKernelInfo* ki = is_i8 ? pk.attn_i8 : pk.attn_bf16;
            const int slot_e = is_i8 ? (2 * hd + 4) : (2 * hd);
            for (auto [ns, ql] : { std::pair<int,int>{1, 1}, std::pair<int,int>{5, 16},
                                   std::pair<int,int>{1, 512} }) {
                RadTensor ts[8] = {
                    mk_t(d_q.ptr, RAD_BF16, { ns * ql, n_head, hd }),
                    mk_t(d_kv.ptr, is_i8 ? RAD_I8 : RAD_BF16, { total_blocks, kvh, 16, slot_e }),
                    mk_t(d_bt.ptr, RAD_I32, { ns, max_blocks }),
                    mk_t(d_su.ptr, RAD_I32, { ns }),
                    RadTensor{}, RadTensor{}, RadTensor{},
                    mk_t(d_o.ptr, RAD_BF16, { ns * ql, n_head, hd }),
                };
                RadParam ps[] = {
                    RAD_INT("q_len", ql), RAD_INT("head_dim", hd), RAD_INT("gqa", gqa),
                    RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
                    RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", is_i8 ? "i8" : "bf16"),
                    RAD_INT("max_ctx", ctx), RAD_INT("chain", 0),
                };
                RadArgs a{ ts, 8, ps, 10, d_scr.ptr, sb };
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "attn_%s ns=%d ql=%d kvh=%d ctx=%d",
                              is_i8 ? "i8" : "bf16", ns, ql, kvh, ctx);
                bench_fn(lbl, [&] { ki->launch(&a, nullptr); });
            }
        }
    }
    HIPCHECK(hipEventDestroy(t0));
    HIPCHECK(hipEventDestroy(t1));
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_ricursive.so [--bench]\n", argv[0]);
        return 2;
    }
    bool do_bench = false;
    for (int i = 2; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;

    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    if (ndev <= 0) {
        std::fprintf(stderr, "No HIP devices visible\n");
        return 2;
    }
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    const PluginKernels pk = load_plugin(argv[1]);
    test_attn_suite(pk);
    test_dflash_conv_suite(pk);
    test_dflash_conv_fused_suite(pk);
    test_valres_suite(pk);
    test_chain_parity_and_refusals(pk);
    if (do_bench) run_bench(pk);

    dlclose(pk.handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_ricursive_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_ricursive_gpu_test: all checks passed\n");
    return 0;
}
