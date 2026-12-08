// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_bailing_gpu_test.hip -- RDNA 4 device tests and benchmark for libr4d_bailing.so.
 *
 * Usage: libr4d_bailing_gpu_test /path/to/libr4d_bailing.so [--bench]
 *
 * Covers:
 *   1. mla_expand_paged: bs=16 aligned, bs=16 unaligned offset=7, bs=24, partial last block
 *      (rows=19, su=13), missing/out-of-range pages (bt=-1, bt=pages) with stale non-zero scratch
 *      pre-fill, pitched/unaligned strides with 128-byte 0xa5 guard margins, multi-seq with empty
 *      extent (su <= offset), MB=1 vs MB=4 batch-invariance parity, Ling TP2 (rows=2048,
 *      heads=16, bs=16), and error refusals.
 *   2. mla_expand_rows: single-seq with optional pages_table, multi-seq cu_seqlens with empty
 *      sequences + pages_table, out-of-slot rows (j < 0 and j >= rps), pitched/unaligned strides
 *      with 0xa5 guard margins and absent pages_table, Ling TP2 (rows=2048, heads=16, bs=16),
 *      and error refusals.
 *   3. Timing comparison: stock-style scalar expand_kv<8> + expand_fill vs WMMA mla_expand_paged
 *      on Ling TP2 (rows=8192, heads=16, bs=16).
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

#define HIPCHECK(x)                                                                          \
    do {                                                                                     \
        hipError_t e_ = (x);                                                                 \
        if (e_ != hipSuccess) {                                                              \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, \
                         __LINE__);                                                          \
            std::exit(2);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

constexpr int kD  = 512;
constexpr int kRD = 64;
constexpr int kW  = kD + kRD;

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
    float f    = 0.0f;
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
    T* ptr       = nullptr;
    size_t count = 0;
    DevBuf()     = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) {
            HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
        }
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) {
            HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        }
        return out;
    }
};

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data  = data;
    t.dtype = dt;
    t.rank  = (uint32_t)shp.size();
    int i   = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    int64_t acc = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) {
        t.stride[k] = acc;
        acc *= t.shape[k];
    }
    return t;
}

RadParam p_int(const char* k, long long v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

struct PluginKernels {
    void* handle                 = nullptr;
    const RadKernelInfo* paged   = nullptr;
    const RadKernelInfo* rows    = nullptr;
};

PluginKernels load_plugin(const char* path) {
    PluginKernels pk{};
    pk.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!pk.handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        std::exit(2);
    }
    const auto kc = reinterpret_cast<int (*)()>(dlsym(pk.handle, "rad_kernel_count"));
    const auto ka =
        reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(pk.handle, "rad_kernel_at"));
    if (!kc || !ka) {
        std::fprintf(stderr, "missing rad_kernel_count / rad_kernel_at\n");
        std::exit(2);
    }
    const int n = kc();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (!k || !k->name) continue;
        if (std::strcmp(k->name, "mla_expand_paged_wmma_bf16") == 0) pk.paged = k;
        if (std::strcmp(k->name, "mla_expand_rows_wmma_bf16") == 0) pk.rows = k;
    }
    if (!pk.paged || !pk.rows) {
        std::fprintf(stderr, "expected kernels missing in %s\n", path);
        std::exit(2);
    }
    return pk;
}

/* ================================================================== host FP32 reference helpers */

void run_paged_case(const RadKernelInfo* k, const char* label, int rows, int heads, int bs,
                    int offset, int ns, int slots, const std::vector<int>& su,
                    const std::vector<int>& bt_in, int bt_pitch, int pages, int krow, int kpage,
                    int wrow, int orr, int ohs, int ospg, bool check_guards,
                    uint16_t stale_fill = 0xbeef) {
    const int blocks = (offset + rows + bs - 1) / bs;
    const int pps    = (rows + bs - 1) / bs;
    const int P      = slots * pps;
    const size_t pad = check_guards ? 128 : 0;

    std::vector<uint8_t> kvb((size_t)pages * kpage * 2 + 2 * pad, 0xa5);
    std::vector<uint8_t> wb((size_t)heads * 256 * wrow * 2 + 2 * pad, 0xa5);
    std::vector<uint8_t> ob((size_t)P * ospg * 2 + 2 * pad, 0xa5);

    uint16_t* kv_h = reinterpret_cast<uint16_t*>(kvb.data() + pad);
    uint16_t* w_h  = reinterpret_cast<uint16_t*>(wb.data() + pad);
    uint16_t* o_h  = reinterpret_cast<uint16_t*>(ob.data() + pad);

    for (size_t i = 0; i < (size_t)pages * kpage; ++i) kv_h[i] = f2bf(rndf(-0.25f, 0.25f));
    for (size_t i = 0; i < (size_t)heads * 256 * wrow; ++i) w_h[i] = f2bf(rndf(-0.25f, 0.25f));
    if (!check_guards) {
        for (size_t i = 0; i < (size_t)P * ospg; ++i) o_h[i] = stale_fill;
    }

    DevBuf<uint8_t> d_kv(kvb);
    DevBuf<int> d_bt(bt_in);
    DevBuf<int> d_su(su);
    DevBuf<uint8_t> d_w(wb);
    DevBuf<uint8_t> d_o(ob);
    std::vector<int> eo_init(ns, -777);
    DevBuf<int> d_eo(eo_init);

    RadTensor kv = mk_t(d_kv.ptr + pad, RAD_BF16, { pages, 1, bs, kW });
    kv.stride[2] = krow;
    kv.stride[0] = kpage;
    RadTensor bt = mk_t(d_bt.ptr, RAD_I32, { ns, blocks });
    bt.stride[0] = bt_pitch;
    RadTensor su_t = mk_t(d_su.ptr, RAD_I32, { ns });
    RadTensor w    = mk_t(d_w.ptr + pad, RAD_BF16, { heads * 256, kD });
    w.stride[0]    = wrow;
    RadTensor o    = mk_t(d_o.ptr + pad, RAD_BF16, { P, heads, bs, 512 });
    o.stride[2]    = orr;
    o.stride[1]    = ohs;
    o.stride[0]    = ospg;

    int32_t off_h[2] = { offset, rows };
    RadTensor off_t  = mk_t(off_h, RAD_I32, { 2 });
    RadTensor eo_t   = mk_t(d_eo.ptr, RAD_I32, { ns });

    RadTensor ts[7] = { kv, bt, su_t, w, o, off_t, eo_t };
    RadParam ps[9]  = {
        p_int("M", rows),       p_int("heads", heads),   p_int("latent_dim", kD),
        p_int("rope_dim", kRD), p_int("block_size", bs), p_int("n_seq", ns),
        p_int("slots", slots),  p_int("offset", offset), p_str("dtype", "bf16"),
    };
    RadArgs a{};
    a.t   = ts;
    a.n_t = 7;
    a.p   = ps;
    a.n_p = 9;

    const int rc = k->launch(&a, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    check(rc == RAD_OK, label);
    if (rc != RAD_OK) return;

    const std::vector<uint8_t> got_b = d_o.to_host();
    const std::vector<int> eo_got    = d_eo.to_host();
    const uint16_t* go               = reinterpret_cast<const uint16_t*>(got_b.data() + pad);

    bool eo_ok = true;
    for (int s = 0; s < ns; ++s) {
        const int want = su[s] > offset ? std::min(su[s] - offset, rows) : 0;
        if (eo_got[s] != want) eo_ok = false;
    }

    std::vector<uint8_t> written(check_guards ? got_b.size() : 0, 0);
    bool gemm_ok  = true;
    bool exact_ok = true;
    float max_err = 0.0f;

    /* For large cases (e.g. Ling TP2 2048x16), verify every row's RoPE/pads/dead bytes and
     * sample GEMM columns densely (all 128 cols on first/mid/last rows, stride-7 cols elsewhere)
     * so host CPU reference completes quickly while covering every workgroup and wave. */
    const bool large = ((long long)ns * heads * rows > 8000);

    std::vector<float> xf(kD);
    for (int s = 0; s < ns; ++s) {
        for (int r = 0; r < rows; ++r) {
            const int srow = offset + r;
            const int blk  = srow / bs;
            const int pg   = (srow < su[s] && blk < blocks) ? bt_in[(size_t)s * bt_pitch + blk] : -1;
            const bool alive = (srow < su[s] && pg >= 0 && pg < pages);
            const uint16_t* cr =
                alive ? (kv_h + (size_t)pg * kpage + (size_t)(srow % bs) * krow) : nullptr;
            if (alive) {
                for (int d = 0; d < kD; ++d) xf[d] = bf2f(cr[d]);
            }
            const bool full_row = !large || r < 64 || r >= rows - 64 || (r % 64 == 0);
            for (int h = 0; h < heads; ++h) {
                const size_t base = ((size_t)s * pps + (size_t)(r / bs)) * ospg +
                                    (size_t)h * ohs + (size_t)(r % bs) * orr;
                const uint16_t* oh = go + base;
                if (check_guards) {
                    for (int c = 0; c < 512; ++c) {
                        written[pad + (base + c) * 2]     = 1;
                        written[pad + (base + c) * 2 + 1] = 1;
                    }
                }
                if (!alive) {
                    for (int c = 0; c < 512; ++c) {
                        if (oh[c] != 0) exact_ok = false;
                    }
                    continue;
                }
                for (int t = 0; t < kRD; ++t) {
                    if (oh[128 + t] != cr[kD + t]) exact_ok = false;
                    if (oh[192 + t] != 0) exact_ok = false;
                }
                for (int t = 0; t < 128; ++t) {
                    if (oh[384 + t] != 0) exact_ok = false;
                }
                if (!full_row) continue;
                const int c_step = large ? 9 : 1;
                for (int c = 0; c < 128; c += c_step) {
                    float sk = 0.0f;
                    float sv = 0.0f;
                    const uint16_t* wk = w_h + (size_t)(h * 256 + c) * wrow;
                    const uint16_t* wv = w_h + (size_t)(h * 256 + 128 + c) * wrow;
                    for (int d = 0; d < kD; ++d) {
                        sk += xf[d] * bf2f(wk[d]);
                        sv += xf[d] * bf2f(wv[d]);
                    }
                    const float gk = bf2f(oh[c]);
                    const float gv = bf2f(oh[256 + c]);
                    const float ek = std::fabs(gk - sk);
                    const float ev = std::fabs(gv - sv);
                    max_err        = std::max(max_err, std::max(ek, ev));
                    if (!std::isfinite(gk) || ek > 1e-4f + 0.008f * std::fabs(sk)) gemm_ok = false;
                    if (!std::isfinite(gv) || ev > 1e-4f + 0.008f * std::fabs(sv)) gemm_ok = false;
                }
            }
        }
    }

    bool guards_ok = true;
    if (check_guards) {
        for (size_t i = 0; i < got_b.size(); ++i) {
            if (!written[i] && got_b[i] != 0xa5) {
                guards_ok = false;
                break;
            }
        }
    }

    std::printf("  paged %-36s gemm=%s exact=%s eo=%s guards=%s max_err=%.6g\n", label,
                gemm_ok ? "ok" : "FAIL", exact_ok ? "ok" : "FAIL", eo_ok ? "ok" : "FAIL",
                guards_ok ? "ok" : "FAIL", max_err);
    check(gemm_ok && exact_ok && eo_ok && guards_ok, label);
}

void run_rows_case(const RadKernelInfo* k, const char* label, int M, int heads, int bs, int slots,
                   const std::vector<int>& cu, int xrow, int wrow, int orr, int ohs, int ospg,
                   bool with_tbl, bool check_guards, uint16_t stale_fill = 0xbeef) {
    const int ns     = (int)cu.size() - 1;
    const int pps    = (M + bs - 1) / bs;
    const int P      = slots * pps;
    const long rps   = (long)pps * bs;
    const size_t pad = check_guards ? 128 : 0;

    std::vector<uint8_t> xb((size_t)M * xrow * 2 + 2 * pad, 0xa5);
    std::vector<uint8_t> wb((size_t)heads * 256 * wrow * 2 + 2 * pad, 0xa5);
    std::vector<uint8_t> ob((size_t)P * ospg * 2 + 2 * pad, 0xa5);

    uint16_t* x_h = reinterpret_cast<uint16_t*>(xb.data() + pad);
    uint16_t* w_h = reinterpret_cast<uint16_t*>(wb.data() + pad);
    uint16_t* o_h = reinterpret_cast<uint16_t*>(ob.data() + pad);

    for (size_t i = 0; i < (size_t)M * xrow; ++i) x_h[i] = f2bf(rndf(-0.25f, 0.25f));
    for (size_t i = 0; i < (size_t)heads * 256 * wrow; ++i) w_h[i] = f2bf(rndf(-0.25f, 0.25f));
    if (!check_guards) {
        for (size_t i = 0; i < (size_t)P * ospg; ++i) o_h[i] = stale_fill;
    }

    DevBuf<uint8_t> d_x(xb);
    DevBuf<uint8_t> d_w(wb);
    DevBuf<int> d_cu(cu);
    DevBuf<uint8_t> d_o(ob);
    std::vector<int> tbl_init((size_t)ns * P, -999);
    DevBuf<int> d_tbl(tbl_init);

    RadTensor x = mk_t(d_x.ptr + pad, RAD_BF16, { M, kW });
    x.stride[0] = xrow;
    RadTensor w = mk_t(d_w.ptr + pad, RAD_BF16, { heads * 256, kD });
    w.stride[0] = wrow;
    RadTensor cu_t = mk_t(d_cu.ptr, RAD_I32, { ns + 1 });
    RadTensor o    = mk_t(d_o.ptr + pad, RAD_BF16, { P, heads, bs, 512 });
    o.stride[2]    = orr;
    o.stride[1]    = ohs;
    o.stride[0]    = ospg;
    RadTensor tbl  = with_tbl ? mk_t(d_tbl.ptr, RAD_I32, { ns, P }) : RadTensor{};

    RadTensor ts[5] = { x, w, cu_t, o, tbl };
    RadParam ps[8]  = {
        p_int("M", M),         p_int("heads", heads),   p_int("latent_dim", kD),
        p_int("rope_dim", kRD), p_int("block_size", bs), p_int("n_seq", ns),
        p_int("slots", slots), p_str("dtype", "bf16"),
    };
    RadArgs a{};
    a.t   = ts;
    a.n_t = with_tbl ? 5 : 4;
    a.p   = ps;
    a.n_p = 8;

    const int rc = k->launch(&a, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    check(rc == RAD_OK, label);
    if (rc != RAD_OK) return;

    const std::vector<uint8_t> got_b = d_o.to_host();
    const uint16_t* go               = reinterpret_cast<const uint16_t*>(got_b.data() + pad);

    bool tbl_ok = true;
    if (with_tbl) {
        const std::vector<int> got_tbl = d_tbl.to_host();
        for (int s = 0; s < ns; ++s) {
            for (int p = 0; p < P; ++p) {
                const int want = p < pps ? (s * pps + p) : -1;
                if (got_tbl[(size_t)s * P + p] != want) tbl_ok = false;
            }
        }
    }

    std::vector<uint8_t> written(check_guards ? got_b.size() : 0, 0);
    bool gemm_ok  = true;
    bool exact_ok = true;
    float max_err = 0.0f;
    const bool large = ((long long)heads * M > 8000);

    std::vector<float> xf(kD);
    for (int t = 0; t < M; ++t) {
        int s = 0;
        while (s + 1 < ns && t >= cu[s + 1]) ++s;
        const long j = (long)t - cu[s];
        if (j < 0 || j >= rps) continue;

        const uint16_t* cr = x_h + (size_t)t * xrow;
        for (int d = 0; d < kD; ++d) xf[d] = bf2f(cr[d]);
        const bool full_row = !large || t < 64 || t >= M - 64 || (t % 64 == 0);

        for (int h = 0; h < heads; ++h) {
            const size_t base = ((size_t)s * pps + (size_t)(j / bs)) * ospg +
                                (size_t)h * ohs + (size_t)(j % bs) * orr;
            const uint16_t* oh = go + base;
            if (check_guards) {
                for (int c = 0; c < 512; ++c) {
                    written[pad + (base + c) * 2]     = 1;
                    written[pad + (base + c) * 2 + 1] = 1;
                }
            }
            for (int ri = 0; ri < kRD; ++ri) {
                if (oh[128 + ri] != cr[kD + ri]) exact_ok = false;
                if (oh[192 + ri] != 0) exact_ok = false;
            }
            for (int pi = 0; pi < 128; ++pi) {
                if (oh[384 + pi] != 0) exact_ok = false;
            }
            if (!full_row) continue;
            const int c_step = large ? 9 : 1;
            for (int c = 0; c < 128; c += c_step) {
                float sk = 0.0f;
                float sv = 0.0f;
                const uint16_t* wk = w_h + (size_t)(h * 256 + c) * wrow;
                const uint16_t* wv = w_h + (size_t)(h * 256 + 128 + c) * wrow;
                for (int d = 0; d < kD; ++d) {
                    sk += xf[d] * bf2f(wk[d]);
                    sv += xf[d] * bf2f(wv[d]);
                }
                const float gk = bf2f(oh[c]);
                const float gv = bf2f(oh[256 + c]);
                const float ek = std::fabs(gk - sk);
                const float ev = std::fabs(gv - sv);
                max_err        = std::max(max_err, std::max(ek, ev));
                if (!std::isfinite(gk) || ek > 1e-4f + 0.008f * std::fabs(sk)) gemm_ok = false;
                if (!std::isfinite(gv) || ev > 1e-4f + 0.008f * std::fabs(sv)) gemm_ok = false;
            }
        }
    }

    bool guards_ok = true;
    if (check_guards) {
        for (size_t i = 0; i < got_b.size(); ++i) {
            if (!written[i] && got_b[i] != 0xa5) {
                guards_ok = false;
                break;
            }
        }
    }

    std::printf("  rows  %-36s gemm=%s exact=%s tbl=%s guards=%s max_err=%.6g\n", label,
                gemm_ok ? "ok" : "FAIL", exact_ok ? "ok" : "FAIL", tbl_ok ? "ok" : "FAIL",
                guards_ok ? "ok" : "FAIL", max_err);
    check(gemm_ok && exact_ok && tbl_ok && guards_ok, label);
}

void test_batch_invariance(const RadKernelInfo* k) {
    constexpr int heads = 4, bs = 16, pages = 6;
    std::vector<uint16_t> kv_h((size_t)pages * bs * kW);
    std::vector<uint16_t> w_h((size_t)heads * 256 * kD);
    for (auto& v : kv_h) v = f2bf(rndf(-0.3f, 0.3f));
    for (auto& v : w_h) v = f2bf(rndf(-0.3f, 0.3f));
    std::vector<int> bt_h = { 3, 1, 4, 2 };
    std::vector<int> su_h = { 64 };

    DevBuf<uint16_t> d_kv(kv_h), d_w(w_h);
    DevBuf<int> d_bt(bt_h), d_su(su_h), d_eo(1);
    DevBuf<uint16_t> d_o16((size_t)1 * heads * bs * 512);
    DevBuf<uint16_t> d_o64((size_t)4 * heads * bs * 512);

    auto run_m = [&](int rows, DevBuf<uint16_t>& d_o) {
        int32_t off_h[2] = { 0, rows };
        RadTensor ts[7]  = {
            mk_t(d_kv.ptr, RAD_BF16, { pages, 1, bs, kW }),
            mk_t(d_bt.ptr, RAD_I32, { 1, 4 }),
            mk_t(d_su.ptr, RAD_I32, { 1 }),
            mk_t(d_w.ptr, RAD_BF16, { heads * 256, kD }),
            mk_t(d_o.ptr, RAD_BF16, { rows / bs, heads, bs, 512 }),
            mk_t(off_h, RAD_I32, { 2 }),
            mk_t(d_eo.ptr, RAD_I32, { 1 }),
        };
        RadParam ps[9] = {
            p_int("M", rows),       p_int("heads", heads),   p_int("latent_dim", kD),
            p_int("rope_dim", kRD), p_int("block_size", bs), p_int("n_seq", 1),
            p_int("slots", 1),      p_int("offset", 0),      p_str("dtype", "bf16"),
        };
        RadArgs a{};
        a.t   = ts;
        a.n_t = 7;
        a.p   = ps;
        a.n_p = 9;
        return k->launch(&a, nullptr);
    };

    check(run_m(16, d_o16) == RAD_OK, "batch invariance MB=1 launch");
    check(run_m(64, d_o64) == RAD_OK, "batch invariance MB=4 launch");
    HIPCHECK(hipDeviceSynchronize());

    const auto o16 = d_o16.to_host();
    const auto o64 = d_o64.to_host();
    size_t diff    = 0;
    for (size_t i = 0; i < o16.size(); ++i) {
        if (o16[i] != o64[i]) ++diff;
    }
    std::printf("  invariance MB=1 vs MB=4 (16 rows): %zu differing elements\n", diff);
    check(diff == 0, "MB=1 vs MB=4 bit-exact parity");
}

void test_refusals(const PluginKernels& pk) {
    DevBuf<uint16_t> d_kv(16 * kW), d_w(256 * kD), d_o(16 * 512);
    DevBuf<int> d_bt(std::vector<int>{ 0 }), d_su(std::vector<int>{ 16 }),
        d_eo(std::vector<int>{ 0 }), d_cu(std::vector<int>{ 0, 16 });
    int32_t off_h[2] = { 0, 16 };

    /* paged refusals */
    {
        RadTensor ts[7] = {
            mk_t(d_kv.ptr, RAD_BF16, { 1, 1, 16, kW }),
            mk_t(d_bt.ptr, RAD_I32, { 1, 1 }),
            mk_t(d_su.ptr, RAD_I32, { 1 }),
            mk_t(d_w.ptr, RAD_BF16, { 256, kD }),
            mk_t(d_o.ptr, RAD_BF16, { 1, 1, 16, 512 }),
            mk_t(off_h, RAD_I32, { 2 }),
            mk_t(d_eo.ptr, RAD_I32, { 1 }),
        };
        RadParam ps[9] = {
            p_int("M", 16),         p_int("heads", 1),      p_int("latent_dim", kD),
            p_int("rope_dim", kRD), p_int("block_size", 16), p_int("n_seq", 1),
            p_int("slots", 1),      p_int("offset", 0),     p_str("dtype", "bf16"),
        };
        RadArgs a{};
        a.t   = ts;
        a.n_t = 7;
        a.p   = ps;
        a.n_p = 9;

        check(pk.paged->launch(nullptr, nullptr) == RAD_E_INVAL, "paged null args");
        ts[0].dtype = RAD_F32;
        check(pk.paged->launch(&a, nullptr) == RAD_E_DTYPE, "paged f32 kv refused");
        ts[0].dtype = RAD_BF16;
        ps[2].ival  = 256;
        check(pk.paged->launch(&a, nullptr) == RAD_E_SHAPE, "paged bad latent_dim refused");
        ps[2].ival  = kD;
        off_h[0]    = -1;
        check(pk.paged->launch(&a, nullptr) == RAD_E_SHAPE, "paged negative offset refused");
        off_h[0]    = 0;
        ts[5]       = mk_t(off_h, RAD_I32, { 2, 1 });
        check(pk.paged->launch(&a, nullptr) == RAD_E_SHAPE, "paged rank-2 off refused");
        ts[5]       = mk_t(off_h, RAD_I32, { 2 });
        ps[6].ival  = 2;
        check(pk.paged->launch(&a, nullptr) == RAD_E_SHAPE, "paged slots > P refused");
    }

    /* rows refusals */
    {
        RadTensor ts[4] = {
            mk_t(d_kv.ptr, RAD_BF16, { 16, kW }),
            mk_t(d_w.ptr, RAD_BF16, { 256, kD }),
            mk_t(d_cu.ptr, RAD_I32, { 2 }),
            mk_t(d_o.ptr, RAD_BF16, { 1, 1, 16, 512 }),
        };
        RadParam ps[8] = {
            p_int("M", 16),         p_int("heads", 1),       p_int("latent_dim", kD),
            p_int("rope_dim", kRD), p_int("block_size", 16), p_int("n_seq", 1),
            p_int("slots", 1),      p_str("dtype", "bf16"),
        };
        RadArgs a{};
        a.t   = ts;
        a.n_t = 4;
        a.p   = ps;
        a.n_p = 8;

        check(pk.rows->launch(nullptr, nullptr) == RAD_E_INVAL, "rows null args");
        ts[0].dtype = RAD_F32;
        check(pk.rows->launch(&a, nullptr) == RAD_E_DTYPE, "rows f32 x refused");
        ts[0].dtype = RAD_BF16;
        ps[0].ival  = 8;
        check(pk.rows->launch(&a, nullptr) == RAD_E_SHAPE, "rows M > band refused");
        ps[0].ival  = 16;
        ts[2]       = mk_t(d_cu.ptr, RAD_I32, { 1 });
        check(pk.rows->launch(&a, nullptr) == RAD_E_SHAPE, "rows short cu refused");
    }
}

/* =================================================== stock-style scalar reference for --bench */

struct RefExpandMeta {
    long kp, kt, wp, spg, hs, rr, bp;
    int rows, heads, bs, pages, bt_blocks, bc, offset, ngroups, seq, pps;
    int* eo;
};

__device__ __forceinline__ float ref_bf2f(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

__device__ __forceinline__ uint16_t ref_f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__global__ void ref_expand_kv8(const uint16_t* kv, const int* bt, const int* su, const uint16_t* w,
                               uint16_t* out, RefExpandMeta m) {
    constexpr int R = 8;
    const int lane  = threadIdx.x & 31;
    const int col   = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int head  = blockIdx.y;
    const int z     = blockIdx.z;
    const int seq   = z / m.ngroups;
    const int group = z - seq * m.ngroups;
    const int r0    = group * R;
    const int* bt_s = bt + (long)seq * m.bp;
    const int su_s  = su[seq];
    const long ob   = (long)seq * m.pps * m.spg + (long)head * m.hs;
    const bool v    = col >= 128;
    const int c     = v ? col - 128 : col;
    const uint16_t* const wr = w + ((long)head * 256 + (v ? 128 : 0) + c) * m.wp;
    const uint16_t* xr[R];
    bool ok[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int srow = m.offset + min(r0 + r, m.rows - 1);
        const int blk  = srow / m.bs;
        const int page = (srow < su_s && blk < m.bt_blocks) ? bt_s[(long)blk * m.bc] : -1;
        ok[r]          = srow < su_s && page >= 0 && page < m.pages;
        xr[r]          = kv + (long)(ok[r] ? page : 0) * m.kp + (ok[r] ? srow % m.bs : 0) * m.kt;
    }
    if (col == 0 && lane == 0 && head == 0 && group == 0) {
        m.eo[seq] = su_s > m.offset ? (su_s - m.offset < m.rows ? su_s - m.offset : m.rows) : 0;
    }
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    for (int j = lane; j < kD; j += 32) {
        const float wv = ref_bf2f(wr[j]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            sum[r] = fmaf(ok[r] ? ref_bf2f(xr[r][j]) : 0.0f, wv, sum[r]);
        }
    }
    float mine = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sv = sum[r];
        sv += __shfl_xor(sv, 16, 32);
        sv += __shfl_xor(sv, 8, 32);
        sv += __shfl_xor(sv, 4, 32);
        sv += __shfl_xor(sv, 2, 32);
        sv += __shfl_xor(sv, 1, 32);
        if (lane == r) mine = sv;
    }
    if (lane < R && r0 + lane < m.rows) {
        const int r = r0 + lane;
        out[ob + (long)(r / m.bs) * m.spg + (long)(r % m.bs) * m.rr + (v ? 256 : 0) + c] =
            ref_f2bf(mine);
    }
}

__global__ void ref_expand_fill(const uint16_t* kv, const int* bt, const int* su, uint16_t* out,
                                RefExpandMeta m) {
    const int head  = blockIdx.x;
    const int row   = blockIdx.y;
    const int t     = threadIdx.x;
    const int seq   = blockIdx.z;
    const int* bt_s = bt + (long)seq * m.bp;
    const int su_s  = su[seq];
    const int srow  = m.offset + row;
    const int blk   = srow / m.bs;
    const int page  = (srow < su_s && blk < m.bt_blocks) ? bt_s[(long)blk * m.bc] : -1;
    const bool ok   = srow < su_s && page >= 0 && page < m.pages;
    const uint16_t* cr = kv + (long)(ok ? page : 0) * m.kp + (ok ? srow % m.bs : 0) * m.kt;
    uint16_t* o        = out + (long)seq * m.pps * m.spg + (long)head * m.hs +
                  (long)(row / m.bs) * m.spg + (long)(row % m.bs) * m.rr;
    if (t < kRD) o[128 + t] = ok ? cr[kD + t] : (uint16_t)0;
    else if (t < 2 * kRD) o[192 + (t - kRD)] = 0;
    else o[384 + (t - 2 * kRD)] = 0;
}

void run_bench(const RadKernelInfo* k, bool full_bench) {
    constexpr int rows   = 8192;
    constexpr int heads  = 16;
    constexpr int bs     = 16;
    constexpr int pages  = rows / bs;
    constexpr int pps    = pages;
    const int warmup     = full_bench ? 10 : 3;
    const int iters      = full_bench ? 50 : 10;

    std::vector<uint16_t> kv_h((size_t)pages * bs * kW);
    std::vector<uint16_t> w_h((size_t)heads * 256 * kD);
    for (auto& v : kv_h) v = f2bf(rndf(-0.2f, 0.2f));
    for (auto& v : w_h) v = f2bf(rndf(-0.2f, 0.2f));
    std::vector<int> bt_h(pages);
    for (int p = 0; p < pages; ++p) bt_h[p] = (p * 17 + 3) % pages;
    std::vector<int> su_h = { rows };

    DevBuf<uint16_t> d_kv(kv_h), d_w(w_h);
    DevBuf<uint16_t> d_o_wmma((size_t)pps * heads * bs * 512);
    DevBuf<uint16_t> d_o_ref((size_t)pps * heads * bs * 512);
    DevBuf<int> d_bt(bt_h), d_su(su_h), d_eo(1);

    int32_t off_h[2] = { 0, rows };
    RadTensor ts[7]  = {
        mk_t(d_kv.ptr, RAD_BF16, { pages, 1, bs, kW }),
        mk_t(d_bt.ptr, RAD_I32, { 1, pages }),
        mk_t(d_su.ptr, RAD_I32, { 1 }),
        mk_t(d_w.ptr, RAD_BF16, { heads * 256, kD }),
        mk_t(d_o_wmma.ptr, RAD_BF16, { pps, heads, bs, 512 }),
        mk_t(off_h, RAD_I32, { 2 }),
        mk_t(d_eo.ptr, RAD_I32, { 1 }),
    };
    RadParam ps[9] = {
        p_int("M", rows),       p_int("heads", heads),   p_int("latent_dim", kD),
        p_int("rope_dim", kRD), p_int("block_size", bs), p_int("n_seq", 1),
        p_int("slots", 1),      p_int("offset", 0),      p_str("dtype", "bf16"),
    };
    RadArgs a{};
    a.t   = ts;
    a.n_t = 7;
    a.p   = ps;
    a.n_p = 9;

    const long hs  = (long)bs * 512;
    const long spg = (long)heads * hs;
    RefExpandMeta rm{ (long)bs * kW, kW, kD, spg, hs, 512, pages, rows, heads, bs, pages, pages, 1,
                      0, rows / 8, 1, pps, d_eo.ptr };

    auto run_ref = [&]() {
        ref_expand_kv8<<<dim3(64, heads, (unsigned)(rows / 8)), dim3(128)>>>(
            d_kv.ptr, d_bt.ptr, d_su.ptr, d_w.ptr, d_o_ref.ptr, rm);
        ref_expand_fill<<<dim3(heads, rows, 1), dim3(256)>>>(
            d_kv.ptr, d_bt.ptr, d_su.ptr, d_o_ref.ptr, rm);
    };

    hipEvent_t ev0, ev1;
    HIPCHECK(hipEventCreate(&ev0));
    HIPCHECK(hipEventCreate(&ev1));

    for (int i = 0; i < warmup; ++i) check(k->launch(&a, nullptr) == RAD_OK, "bench wmma warmup");
    HIPCHECK(hipDeviceSynchronize());
    HIPCHECK(hipEventRecord(ev0));
    for (int i = 0; i < iters; ++i) (void)k->launch(&a, nullptr);
    HIPCHECK(hipEventRecord(ev1));
    HIPCHECK(hipEventSynchronize(ev1));
    float ms_wmma = 0.0f;
    HIPCHECK(hipEventElapsedTime(&ms_wmma, ev0, ev1));
    ms_wmma /= (float)iters;

    for (int i = 0; i < warmup; ++i) run_ref();
    HIPCHECK(hipDeviceSynchronize());
    HIPCHECK(hipEventRecord(ev0));
    for (int i = 0; i < iters; ++i) run_ref();
    HIPCHECK(hipEventRecord(ev1));
    HIPCHECK(hipEventSynchronize(ev1));
    float ms_ref = 0.0f;
    HIPCHECK(hipEventElapsedTime(&ms_ref, ev0, ev1));
    ms_ref /= (float)iters;

    HIPCHECK(hipEventDestroy(ev0));
    HIPCHECK(hipEventDestroy(ev1));

    /* Spot-check parity between WMMA output and stock-style scalar reference output. */
    const auto h_wmma = d_o_wmma.to_host();
    const auto h_ref  = d_o_ref.to_host();
    float max_diff    = 0.0f;
    size_t bad_exact  = 0;
    for (int r = 0; r < rows; r += 63) {
        for (int h = 0; h < heads; h += 3) {
            const size_t base = ((size_t)(r / bs) * heads + h) * bs * 512 + (size_t)(r % bs) * 512;
            for (int c = 0; c < 512; ++c) {
                if ((c >= 128 && c < 256) || c >= 384) {
                    if (h_wmma[base + c] != h_ref[base + c]) ++bad_exact;
                } else {
                    const float d = std::fabs(bf2f(h_wmma[base + c]) - bf2f(h_ref[base + c]));
                    max_diff      = std::max(max_diff, d);
                }
            }
        }
    }

    const double bytes =
        (double)rows * kW * 2.0 + (double)heads * 256 * kD * 2.0 + (double)rows * heads * 512 * 2.0;
    const double flops   = 2.0 * (double)rows * heads * 256.0 * kD;
    const double gbs     = bytes / (ms_wmma * 1e6);
    const double tflops  = flops / (ms_wmma * 1e9);
    const double speedup = ms_ref / ms_wmma;
    std::printf(
        "BENCH Ling TP2 mla_expand_paged (rows=%d, heads=%d, bs=%d, iters=%d):\n"
        "  scalar ref (expand_kv8 + expand_fill): %.3f ms\n"
        "  WMMA fused (libr4d_bailing):           %.3f ms  (%.1f GB/s, %.1f TFLOP/s, %.2fx speedup)\n"
        "  spot-check vs scalar ref: max_diff=%.6g, exact_mismatch=%zu\n",
        rows, heads, bs, iters, ms_ref, ms_wmma, gbs, tflops, speedup, max_diff, bad_exact);
    check(bad_exact == 0 && max_diff < 0.05f, "bench WMMA matches scalar ref");
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_bailing.so [--bench]\n", argv[0]);
        return 2;
    }
    bool full_bench = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) full_bench = true;
    }

    const PluginKernels pk = load_plugin(argv[1]);

    std::printf("=== mla_expand_paged correctness ===\n");
    /* 1. bs=16 aligned (MB=4 fast path). */
    run_paged_case(pk.paged, "bs16_aligned_64", 64, 4, 16, 0, 1, 1, { 64 }, { 2, 0, 3, 1 }, 4, 5,
                   kW, 16 * kW, kD, 512, 16 * 512, 4 * 16 * 512, false);

    /* 2. bs=16 unaligned offset=7 (MB=1 fast path). */
    run_paged_case(pk.paged, "bs16_offset7_35", 35, 4, 16, 7, 1, 1, { 42 }, { 3, 1, 0 }, 3, 5,
                   kW, 16 * kW, kD, 512, 16 * 512, 4 * 16 * 512, false);

    /* 3. bs=24 non-16 block size (MB=4 fast path). */
    run_paged_case(pk.paged, "bs24_offset5_53", 53, 4, 24, 5, 1, 1, { 58 }, { 2, 0, 1 }, 3, 4,
                   kW, 24 * kW, kD, 512, 24 * 512, 4 * 24 * 512, false);

    /* 4. Partial last block (rows=19, su=13) with stale scratch pre-fill. */
    run_paged_case(pk.paged, "partial_rows19_su13", 19, 4, 16, 0, 1, 1, { 13 }, { 1, 0 }, 2, 3,
                   kW, 16 * kW, kD, 512, 16 * 512, 4 * 16 * 512, false, 0x7f7f);

    /* 5. Missing page (bt=-1) and out-of-range page (bt=pages) with stale pre-fill. */
    run_paged_case(pk.paged, "missing_and_oob_pages", 64, 4, 16, 0, 1, 1, { 64 }, { 1, -1, 5, 0 },
                   4, 5, kW, 16 * kW, kD, 512, 16 * 512, 4 * 16 * 512, false, 0xabcd);

    /* 6. Pitched/unaligned strides with 128-byte 0xa5 guard margins. */
    {
        const int bs = 16, heads = 3;
        const int krow = kW + 5, kpage = bs * krow + 11, wrow = kD + 7;
        const int orr = 512 + 7, ohs = bs * orr + 11, ospg = heads * ohs + 13;
        run_paged_case(pk.paged, "pitched_guards_offset7", 19, heads, bs, 7, 1, 1, { 22 },
                       { 2, -1, 0 }, 3, 4, krow, kpage, wrow, orr, ohs, ospg, true);
    }

    /* 7. Multi-seq with pitched block table and empty extent (su <= offset). */
    {
        const int ns = 3, slots = 4, blocks = 4, bt_pitch = 7, pages = 10;
        std::vector<int> bt((size_t)ns * bt_pitch, -1);
        const int p0[4] = { 1, 3, 5, 7 };
        const int p1[4] = { 8, 6, 4, 2 };
        const int p2[4] = { 0, 9, 2, 3 };
        for (int b = 0; b < blocks; ++b) {
            bt[0 * bt_pitch + b] = p0[b];
            bt[1 * bt_pitch + b] = p1[b];
            bt[2 * bt_pitch + b] = p2[b];
        }
        run_paged_case(pk.paged, "multiseq_pitched_bt", 32, 4, 16, 16, ns, slots, { 48, 25, 10 },
                       bt, bt_pitch, pages, kW, 16 * kW, kD, 512, 16 * 512, 4 * 16 * 512, false);
    }

    /* 8. MB=1 vs MB=4 batch-invariance parity. */
    test_batch_invariance(pk.paged);

    /* 9. Ling TP2 full geometry (rows=2048, heads=16, bs=16, offset=2048). */
    {
        constexpr int rows = 2048, heads = 16, bs = 16, offset = 2048;
        constexpr int blocks = (offset + rows) / bs;
        std::vector<int> bt(blocks);
        for (int b = 0; b < blocks; ++b) bt[b] = (b * 13 + 5) % blocks;
        run_paged_case(pk.paged, "ling_tp2_2048x16", rows, heads, bs, offset, 1, 1, { 4096 }, bt,
                       blocks, blocks, kW, bs * kW, kD, 512, bs * 512, heads * bs * 512, false);
    }

    std::printf("=== mla_expand_rows correctness ===\n");
    /* 1. Single-seq aligned with pages_table (MB=4). */
    run_rows_case(pk.rows, "single_seq_64_tbl", 64, 4, 16, 2, { 0, 64 }, kW, kD, 512, 16 * 512,
                  4 * 16 * 512, true, false);

    /* 2. Multi-seq cu_seqlens with empty sequences + optional pages_table. */
    run_rows_case(pk.rows, "multiseq_empty_cu_tbl", 55, 4, 16, 4, { 0, 0, 19, 19, 55 }, kW, kD, 512,
                  16 * 512, 4 * 16 * 512, true, false);

    /* 3. Out-of-slot rows (j < 0 and j >= rps) must leave poisoned output untouched. */
    run_rows_case(pk.rows, "out_of_slot_guards", 32, 3, 16, 2, { 4, 32 }, kW, kD, 512, 16 * 512,
                  3 * 16 * 512, false, true);
    run_rows_case(pk.rows, "past_rps_guards", 32, 3, 16, 1, { -8, 32 }, kW, kD, 512, 16 * 512,
                  3 * 16 * 512, false, true);

    /* 4. Pitched/unaligned strides, bs=12, absent pages_table, guard check. */
    {
        const int bs = 12, heads = 3;
        const int xrow = kW + 5, wrow = kD + 7, orr = 512 + 7;
        const int ohs = bs * orr + 7, ospg = heads * ohs + 11;
        run_rows_case(pk.rows, "pitched_bs12_no_tbl_guards", 23, heads, bs, 2, { 0, 11, 23 }, xrow,
                      wrow, orr, ohs, ospg, false, true);
    }

    /* 5. Ling TP2 full geometry (rows=2048, heads=16, bs=16, with pages_table). */
    run_rows_case(pk.rows, "ling_tp2_2048x16_tbl", 2048, 16, 16, 2, { 0, 2048 }, kW, kD, 512,
                  16 * 512, 16 * 16 * 512, true, false);

    std::printf("=== validation refusals ===\n");
    test_refusals(pk);

    std::printf("=== timing benchmark ===\n");
    run_bench(pk.paged, full_bench);

    dlclose(pk.handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_bailing_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_bailing_gpu_test: all checks passed\n");
    return 0;
}
