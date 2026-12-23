// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// SPDX-FileCopyrightText: Copyright 2026 Sergey7210
/* libr4d_qwen4moe_gpu_test.hip -- RDNA 4 device tests for libr4d_qwen4moe.so.
 *
 * Usage: libr4d_qwen4moe_gpu_test /path/to/libr4d_qwen4moe.so [/path/to/stock/libr4d.so]
 *
 * Opt-in benchmark mode (zero impact on default ctest):
 *   RADIANCE_QWEN4_BENCH_QSA=1 [RADIANCE_STOCK_LIBR4D=/path/to/libr4d.so] \
 *     libr4d_qwen4moe_gpu_test /path/to/libr4d_qwen4moe.so
 *
 * Covers:
 *   1. Plugin ABI open and rad_kernel_chain == 2 contract across all 23 exported kernels.
 *   2. qsa_score_bf16_h16 parity, chain=0/1 bit-exactness, refusals, and opt-in A/B bench.
 *   3. BF16 HyperConn junctions: gather_hc_write_bf16, gather_hc_write_read_bf16,
 *      ar_hc_write_read_bf16[_host], and ar_gather_hc_write_read_bf16[_host] (P2P + host mailbox).
 *   4. F32 router ops: router_topk_f32, router_topk_scatter_f32,
 *      router_gemm_topk_scatter_f32 (bf16-collision, EP/protect, chain=0/1, refusals).
 *   5. Opt-in f32-residual ops: hc_{enter,write,read,write_read}_f32 (chunk invariance),
 *      gather_hc_write[_read]_f32, ar_[gather_]hc_write_read_f32 (P2P + host mailbox),
 *      ple_gate_f32, add_f32_bf16, and gather_rows_f32.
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

template <class Fn>
float time_gpu_us(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    HIPCHECK(hipDeviceSynchronize());
    hipEvent_t e0{}, e1{};
    HIPCHECK(hipEventCreate(&e0));
    HIPCHECK(hipEventCreate(&e1));
    HIPCHECK(hipEventRecord(e0, nullptr));
    for (int i = 0; i < iters; ++i) fn();
    HIPCHECK(hipEventRecord(e1, nullptr));
    HIPCHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIPCHECK(hipEventElapsedTime(&ms, e0, e1));
    HIPCHECK(hipEventDestroy(e0));
    HIPCHECK(hipEventDestroy(e1));
    return (ms * 1000.0f) / (float)iters;
}

/* Opt-in A/B benchmark for qsa_score_bf16_h16 (RADIANCE_QWEN4_BENCH_QSA=1).
 * Compares OOT Wave32 WMMA qsa_score_bf16_h16 against stock libr4d.so LDS-staged
 * qsa_score_bf16_h16 (when stock_so_path is passed via argv[2] or RADIANCE_STOCK_LIBR4D)
 * across Qwen 4 dense indexer geometry (H=16, n=256, ratio=4) for decode/verify/prefill
 * M in {1, 4, 16, 128, 1024, 4096} and ctx in {2K, 16K, 64K}. */
void run_qsa_score_h16_bench(const RadKernelInfo* oot_qsa, const char* stock_so_path) {
    const char* env = std::getenv("RADIANCE_QWEN4_BENCH_QSA");
    if (!env || env[0] != '1' || env[1] != '\0') return;
    if (!oot_qsa || !oot_qsa->launch) return;

    void* stock_h = nullptr;
    const RadKernelInfo* stock_qsa = nullptr;
    int stock_chain = -1;
    if (stock_so_path && stock_so_path[0]) {
        stock_h = dlopen(stock_so_path, RTLD_NOW | RTLD_LOCAL);
        if (!stock_h) {
            std::fprintf(stderr, "FAIL [qsa_bench]: dlopen(%s) failed: %s\n",
                         stock_so_path, dlerror());
            ++g_fails;
            return;
        }
        auto s_open = reinterpret_cast<int (*)()>(dlsym(stock_h, "rad_plugin_open"));
        auto s_kc   = reinterpret_cast<int (*)()>(dlsym(stock_h, "rad_kernel_count"));
        auto s_ka   = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(stock_h, "rad_kernel_at"));
        auto s_ch   = reinterpret_cast<int (*)(int)>(dlsym(stock_h, "rad_kernel_chain"));
        if (s_open && s_open() != RAD_OK) {
            std::fprintf(stderr, "FAIL [qsa_bench]: stock rad_plugin_open failed\n");
            ++g_fails;
            dlclose(stock_h);
            return;
        }
        if (s_kc && s_ka) {
            const int n = s_kc();
            for (int i = 0; i < n; ++i) {
                const RadKernelInfo* k = s_ka(i);
                if (k && k->name && std::strcmp(k->name, "qsa_score_bf16_h16") == 0) {
                    stock_qsa = k;
                    stock_chain = s_ch ? s_ch(i) : 0;
                    break;
                }
            }
        }
        if (!stock_qsa || !stock_qsa->launch) {
            std::fprintf(stderr, "FAIL [qsa_bench]: qsa_score_bf16_h16 not found in %s\n",
                         stock_so_path);
            ++g_fails;
            dlclose(stock_h);
            return;
        }
        std::printf("[BENCH] qsa_score_bf16_h16 overlap audit:\n");
        std::printf("  OOT   name=%s op=%s prio=%d constraints=%d chain=2\n",
                    oot_qsa->name, oot_qsa->op, oot_qsa->priority, oot_qsa->n_constraints);
        std::printf("  Stock name=%s op=%s prio=%d constraints=%d chain=%d (%s)\n",
                    stock_qsa->name, stock_qsa->op, stock_qsa->priority, stock_qsa->n_constraints,
                    stock_chain, stock_so_path);
    }

    constexpr int kH = 16;
    constexpr int kN = 256;
    constexpr int kRatio = 4;
    constexpr int kMaxM = 4096;
    constexpr int kMaxCtx = 65536;
    constexpr int kMaxNb = kMaxCtx / kRatio; /* 16384 blocks */

    std::vector<uint16_t> h_q((size_t)kMaxM * kH * kN);
    std::vector<uint16_t> h_bk((size_t)kMaxNb * kN);
    std::vector<int32_t>  h_bt((size_t)kMaxNb);
    for (auto& v : h_q)  v = f2bf(rndf(-0.75f, 0.75f));
    for (auto& v : h_bk) v = f2bf(rndf(-0.75f, 0.75f));
    for (int b = 0; b < kMaxNb; ++b) h_bt[b] = (b % 31 == 17) ? -1 : ((b * 7 + 3) % kMaxNb);

    DevBuf<uint16_t> d_q(h_q), d_bk(h_bk);
    DevBuf<int32_t>  d_bt(h_bt), d_cu(2), d_nc(1);
    DevBuf<float>    d_out_oot((size_t)kMaxM * kMaxNb);
    DevBuf<float>    d_out_stk(stock_qsa ? ((size_t)kMaxM * kMaxNb) : 1);

    auto launch_one = [&](const RadKernelInfo* ki, int M, int nb, float* out_ptr, int ch) -> int {
        RadTensor ts[6] = {
            mk_t(d_q.ptr, RAD_BF16, { M, kH * kN }),
            mk_t(d_bk.ptr, RAD_BF16, { kMaxNb, kN }),
            mk_t(d_bt.ptr, RAD_I32, { 1, nb }),
            mk_t(d_cu.ptr, RAD_I32, { 2 }),
            mk_t(d_nc.ptr, RAD_I32, { 1 }),
            mk_t(out_ptr, RAD_F32, { M, nb }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", kN), RAD_INT("heads", kH),
            RAD_INT("blocks", nb), RAD_INT("seqs", 1),
            RAD_STR("dtype", "bf16"), RAD_INT("ratio", kRatio), RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 6, ps, 8, nullptr, 0, nullptr };
        return ki->launch(&a, nullptr);
    };

    /* Direct OOT vs Stock parity check (chain=0 and chain=1) before timing. */
    if (stock_qsa) {
        std::printf("[BENCH] qsa_score_bf16_h16 OOT vs Stock parity (H=%d n=%d)...\n", kH, kN);
        for (int M : { 1, 4, 16, 128 }) {
            const int nb = 512;
            const int32_t cu_v[2] = { 0, M };
            const int32_t nc_v[1] = { nb };
            HIPCHECK(hipMemcpy(d_cu.ptr, cu_v, sizeof(cu_v), hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(d_nc.ptr, nc_v, sizeof(nc_v), hipMemcpyHostToDevice));

            DevBuf<float> d_o1((size_t)M * nb), d_s1((size_t)M * nb);
            check(launch_one(oot_qsa,   M, nb, d_out_oot.ptr, 0) == RAD_OK, "bench parity oot ch0");
            check(launch_one(oot_qsa,   M, nb, d_o1.ptr,      1) == RAD_OK, "bench parity oot ch1");
            check(launch_one(stock_qsa, M, nb, d_out_stk.ptr, 0) == RAD_OK, "bench parity stk ch0");
            check(launch_one(stock_qsa, M, nb, d_s1.ptr,      1) == RAD_OK, "bench parity stk ch1");
            HIPCHECK(hipDeviceSynchronize());

            std::vector<float> vo0((size_t)M * nb), vs0((size_t)M * nb);
            HIPCHECK(hipMemcpy(vo0.data(), d_out_oot.ptr, vo0.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(vs0.data(), d_out_stk.ptr, vs0.size() * sizeof(float), hipMemcpyDeviceToHost));
            const auto vo1 = d_o1.to_host(), vs1 = d_s1.to_host();
            const bool oot_ch = (std::memcmp(vo0.data(), vo1.data(), vo0.size() * sizeof(float)) == 0);
            const bool stk_ch = (std::memcmp(vs0.data(), vs1.data(), vs0.size() * sizeof(float)) == 0);
            float max_diff = 0.0f;
            int bad = 0;
            for (size_t i = 0; i < vo0.size(); ++i) {
                if (std::isinf(vs0[i]) && vs0[i] < 0.0f) {
                    if (!(std::isinf(vo0[i]) && vo0[i] < 0.0f)) ++bad;
                } else {
                    const float d = std::fabs(vo0[i] - vs0[i]);
                    if (d > max_diff) max_diff = d;
                    if (!std::isfinite(vo0[i]) || d > 2e-3f) ++bad;
                }
            }
            check(oot_ch && stk_ch && bad == 0, "qsa_score_bf16_h16 OOT vs Stock parity");
            std::printf("  parity M=%3d nb=%4d max_diff=%.6f bad=%d oot_ch=%d stk_ch=%d\n",
                        M, nb, max_diff, bad, (int)oot_ch, (int)stk_ch);
        }
    }

    std::printf("[BENCH] qsa_score_bf16_h16 latency sweep (H=%d n=%d ratio=%d, chain=0):\n",
                kH, kN, kRatio);
    if (stock_qsa) {
        std::printf("  %-6s  %-5s  %-4s  %10s  %10s  %9s\n",
                    "ctx", "nb", "M", "oot_us", "stock_us", "speedup");
    } else {
        std::printf("  %-6s  %-5s  %-4s  %10s\n", "ctx", "nb", "M", "oot_us");
    }

    for (int ctx : { 2048, 16384, 65536 }) {
        const int nb = ctx / kRatio;
        const int32_t nc_v[1] = { nb };
        HIPCHECK(hipMemcpy(d_nc.ptr, nc_v, sizeof(nc_v), hipMemcpyHostToDevice));
        for (int M : { 1, 4, 16, 128, 1024, 4096 }) {
            const int32_t cu_v[2] = { 0, M };
            HIPCHECK(hipMemcpy(d_cu.ptr, cu_v, sizeof(cu_v), hipMemcpyHostToDevice));
            const int warmup = (M >= 1024) ? 3 : 5;
            const int iters  = (M >= 1024) ? 10 : 30;
            const float oot_us = time_gpu_us([&] {
                check(launch_one(oot_qsa, M, nb, d_out_oot.ptr, 0) == RAD_OK, "bench oot qsa launch");
            }, warmup, iters);
            if (stock_qsa) {
                const float stk_us = time_gpu_us([&] {
                    check(launch_one(stock_qsa, M, nb, d_out_stk.ptr, 0) == RAD_OK, "bench stock qsa launch");
                }, warmup, iters);
                const float spd = (oot_us > 0.0f) ? (stk_us / oot_us) : 0.0f;
                std::printf("  %-6d  %-5d  %-4d  %10.2f  %10.2f  %8.2fx\n",
                            ctx, nb, M, oot_us, stk_us, spd);
            } else {
                std::printf("  %-6d  %-5d  %-4d  %10.2f\n", ctx, nb, M, oot_us);
            }
        }
    }

    if (!stock_qsa) {
        std::printf("  note: pass RADIANCE_STOCK_LIBR4D=/path/to/libr4d.so (or argv[2]) for paired stock A/B\n");
    }
    HIPCHECK(hipDeviceSynchronize());
    if (stock_h) dlclose(stock_h);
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

void ref_moe_gather_w(const std::vector<uint16_t>& ye,
                      const std::vector<uint16_t>* ew_bf16, const std::vector<float>* ew_f32,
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
                const float x = bf2f(ye[(size_t)inv[j] * n + c]);
                if (ew_f32) acc = std::fmaf((*ew_f32)[(size_t)m * top_k + j], x, acc);
                else        acc += bf2f((*ew_bf16)[(size_t)m * top_k + j]) * x;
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

void ref_moe_gather(const std::vector<uint16_t>& ye, const std::vector<uint16_t>& ew,
                    const std::vector<int32_t>& sorted, const std::vector<uint16_t>* sh,
                    const std::vector<uint16_t>* sg, bool sig,
                    std::vector<uint16_t>& y, int M, int n, int top_k) {
    ref_moe_gather_w(ye, &ew, nullptr, sorted, sh, sg, sig, y, M, n, top_k);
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

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    auto to_ord = [](uint16_t h) -> int32_t {
        if (h == 0x8000u) h = 0u;
        return (h & 0x8000u) ? -(int32_t)(h & 0x7fffu) : (int32_t)h;
    };
    const int32_t d = to_ord(a) - to_ord(b);
    return d < 0 ? -d : d;
}

int max_bf16_ulp(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int mu = 0;
    for (size_t i = 0; i < a.size(); ++i) mu = std::max(mu, bf16_ulp_diff(a[i], b[i]));
    return mu;
}

/* ================================================================ HyperConn GPU tests */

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


/* Guard multi-rank spin-wait AR loops against oversubscribing fewer GPUs than ranks (Issue #474). */
static bool gpu_test_allow_ranks(int need_ranks, int ndev, const char* what) {
    if (ndev >= need_ranks) return true;
    const char* ov = std::getenv("KTQ_GPU_TEST_ALLOW_OVERSUBSCRIBE");
    if (ov && std::strcmp(ov, "1") == 0) return true;
    std::printf("  [SKIP] %s (needs %d GPUs, visible=%d; set KTQ_GPU_TEST_ALLOW_OVERSUBSCRIBE=1 to force)\n",
                what, need_ranks, ndev);
    return false;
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

void run_ar_gather_hc_write_read_bf16_case(const RadKernelInfo* ki, const char* tag,
                                           long long tp_group, int M, int n, int hc, int top_k,
                                           int lowrank, bool has_shared, int inject, int group,
                                           int rotate, bool f32_w) {
    const int hn = hc * n;
    const int ng = (group > 0) ? (n / group) : 0;
    const float eps = 1e-6f, wadd = 1.0f;

    std::vector<uint16_t> h_ye[2], h_sh[2];
    std::vector<uint16_t> h_ew_bf((size_t)M * top_k), h_sg((size_t)M);
    std::vector<float>    h_ew_f32((size_t)M * top_k);
    std::vector<int32_t>  h_sorted((size_t)M * top_k);
    for (int i = 0; i < M * top_k; ++i) h_sorted[i] = i;
    for (int i = M * top_k - 1; i > 0; --i) {
        const int j = (int)(rnd() % (uint32_t)(i + 1));
        std::swap(h_sorted[i], h_sorted[j]);
    }
    if (M * top_k > 4) h_sorted[0] = -1;

    for (size_t i = 0; i < h_ew_bf.size(); ++i) {
        const float wv = rndf(0.02f, 0.35f);
        h_ew_bf[i]  = f2bf(wv);
        h_ew_f32[i] = wv;
    }
    for (auto& v : h_sg) v = f2bf(rndf(-1.5f, 1.5f));
    for (int r = 0; r < 2; ++r) {
        h_ye[r].resize((size_t)M * top_k * n);
        h_sh[r].resize((size_t)M * n);
        for (auto& v : h_ye[r]) v = f2bf(rndf(-0.5f, 0.5f));
        for (auto& v : h_sh[r]) v = f2bf(rndf(-0.4f, 0.4f));
    }

    std::vector<uint16_t> h_inj_in((size_t)M * hc), h_init((size_t)M * hn);
    std::vector<float>    h_wn((size_t)hn);
    std::vector<uint16_t> h_wd((size_t)lowrank * hn), h_wu((size_t)hn * lowrank),
                          h_wi((size_t)hc * hn);
    for (auto& v : h_inj_in) v = f2bf(rndf(0.1f, 1.9f));
    for (auto& v : h_init)   v = f2bf(rndf(-1.0f, 1.0f));
    for (auto& v : h_wn)     v = rndf(-0.25f, 0.25f);
    for (auto& v : h_wd)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wu)     v = f2bf(rndf(-0.15f, 0.15f));
    for (auto& v : h_wi)     v = f2bf(rndf(-0.15f, 0.15f));

    std::vector<uint16_t> y0_ref, y1_ref;
    ref_moe_gather_w(h_ye[0], f32_w ? nullptr : &h_ew_bf, f32_w ? &h_ew_f32 : nullptr, h_sorted,
                     has_shared ? &h_sh[0] : nullptr, has_shared ? &h_sg : nullptr, has_shared,
                     y0_ref, M, n, top_k);
    ref_moe_gather_w(h_ye[1], f32_w ? nullptr : &h_ew_bf, f32_w ? &h_ew_f32 : nullptr, h_sorted,
                     has_shared ? &h_sh[1] : nullptr, has_shared ? &h_sg : nullptr, has_shared,
                     y1_ref, M, n, top_k);
    std::vector<uint16_t> ref_ysum((size_t)M * n);
    for (size_t i = 0; i < ref_ysum.size(); ++i)
        ref_ysum[i] = f2bf(bf2f(y0_ref[i]) + bf2f(y1_ref[i]));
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
    for (int r = 0; r < 2; ++r)
        t_init[r] = std::thread([&, r]() { rc_init[r] = ki->init(ps_init, 5, r, 2, &inst[r]); });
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
    RadArgs a_sc{ nullptr, 0, ps_sc, 4, nullptr, 0, nullptr };
    const int64_t sb = ki->scratch(&a_sc);

    DevBuf<uint16_t> d_ye[2] = { DevBuf<uint16_t>(h_ye[0]), DevBuf<uint16_t>(h_ye[1]) };
    DevBuf<uint16_t> d_sh[2] = { DevBuf<uint16_t>(h_sh[0]), DevBuf<uint16_t>(h_sh[1]) };
    DevBuf<uint16_t> d_ew_bf(h_ew_bf), d_sg(h_sg), d_inj_in(h_inj_in);
    DevBuf<float>    d_ew_f32(h_ew_f32), d_wn(h_wn);
    DevBuf<int32_t>  d_sorted(h_sorted);
    DevBuf<uint16_t> d_wd(h_wd), d_wu(h_wu), d_wi(h_wi);

    DevBuf<uint16_t> d_y[2][2] = {
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
    };
    DevBuf<uint16_t> d_h[2][2] = {
        { DevBuf<uint16_t>(h_init), DevBuf<uint16_t>(h_init) },
        { DevBuf<uint16_t>(h_init), DevBuf<uint16_t>(h_init) },
    };
    DevBuf<uint16_t> d_x[2][2] = {
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
        { DevBuf<uint16_t>((size_t)M * n), DevBuf<uint16_t>((size_t)M * n) },
    };
    DevBuf<uint16_t> d_io[2][2] = {
        { DevBuf<uint16_t>((size_t)M * hc), DevBuf<uint16_t>((size_t)M * hc) },
        { DevBuf<uint16_t>((size_t)M * hc), DevBuf<uint16_t>((size_t)M * hc) },
    };
    const size_t q_cnt  = group ? ((size_t)M * n) : 1;
    const size_t qs_cnt = group ? ((size_t)M * std::max(ng, 1)) : 1;
    DevBuf<int8_t> d_q[2][2] = {
        { DevBuf<int8_t>(q_cnt), DevBuf<int8_t>(q_cnt) },
        { DevBuf<int8_t>(q_cnt), DevBuf<int8_t>(q_cnt) },
    };
    DevBuf<float> d_qs[2][2] = {
        { DevBuf<float>(qs_cnt), DevBuf<float>(qs_cnt) },
        { DevBuf<float>(qs_cnt), DevBuf<float>(qs_cnt) },
    };
    DevBuf<int8_t> d_rq[2][2] = {
        { DevBuf<int8_t>(q_cnt), DevBuf<int8_t>(q_cnt) },
        { DevBuf<int8_t>(q_cnt), DevBuf<int8_t>(q_cnt) },
    };
    DevBuf<float> d_rqs[2][2] = {
        { DevBuf<float>(qs_cnt), DevBuf<float>(qs_cnt) },
        { DevBuf<float>(qs_cnt), DevBuf<float>(qs_cnt) },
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
                RadTensor sg_t = mk_none();
                if (has_shared) {
                    sg_t = (M & 1) ? mk_t(d_sg.ptr, RAD_BF16, { M })
                                   : mk_t(d_sg.ptr, RAD_BF16, { M, 1 });
                }
                RadTensor ts[18] = {
                    mk_t(d_ye[r].ptr, RAD_BF16, { M * top_k, n }),
                    f32_w ? mk_t(d_ew_f32.ptr, RAD_F32, { M, top_k })
                          : mk_t(d_ew_bf.ptr, RAD_BF16, { M, top_k }),
                    mk_t(d_sorted.ptr, RAD_I32, { M * top_k }),
                    has_shared ? mk_t(d_sh[r].ptr, RAD_BF16, { M, n }) : mk_none(),
                    sg_t,
                    mk_t(d_y[r][ch].ptr, RAD_BF16, { M, n }),
                    mk_t(d_inj_in.ptr, RAD_BF16, { M, hc }),
                    mk_t(d_h[r][ch].ptr, RAD_BF16, { M, hn }),
                    mk_t(d_wn.ptr, RAD_F32, { hn }),
                    mk_t(d_wd.ptr, RAD_BF16, { lowrank, hn }),
                    mk_t(d_wu.ptr, RAD_BF16, { hn, lowrank }),
                    inject ? mk_t(d_wi.ptr, RAD_BF16, { hc, hn }) : mk_none(),
                    mk_t(d_x[r][ch].ptr, RAD_BF16, { M, n }),
                    inject ? mk_t(d_io[r][ch].ptr, RAD_BF16, { M, hc }) : mk_none(),
                    group ? mk_t(d_q[r][ch].ptr, RAD_I8, { M, n }) : mk_none(),
                    group ? mk_t(d_qs[r][ch].ptr, RAD_F32, { M, ng }) : mk_none(),
                    (group && rotate) ? mk_t(d_rq[r][ch].ptr, RAD_I8, { M, n }) : mk_none(),
                    (group && rotate) ? mk_t(d_rqs[r][ch].ptr, RAD_F32, { M, ng }) : mk_none(),
                };
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("top_k", top_k),
                    RAD_INT("lowrank", lowrank), RAD_INT("world_size", 2), RAD_F64("eps", eps),
                    RAD_STR("dtype", "bf16"), RAD_STR("act", has_shared ? "sigmoid" : "none"),
                    RAD_INT("wire", 0), RAD_F64("wadd", wadd), RAD_INT("inject", inject),
                    RAD_INT("group", group), RAD_INT("rotate", rotate), RAD_STR("mix", "bf16"),
                    RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 18, ps, 16, d_sc[r].ptr, sb, inst[r] };
                rc_run[r] = ki->launch(&a, (RadStream)st[r]);
            });
        }
        tr[0].join();
        tr[1].join();
        HIPCHECK(hipStreamSynchronize(st[0]));
        HIPCHECK(hipStreamSynchronize(st[1]));
        if (rc_run[0] != RAD_OK || rc_run[1] != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=(%d,%d)\n",
                         tag, ch, rc_run[0], rc_run[1]);
            ++g_fails;
            break;
        }
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    ki->fini(inst[0]);
    ki->fini(inst[1]);

    const auto y0 = d_y[0][0].to_host(), y1 = d_y[0][1].to_host(), yr1 = d_y[1][0].to_host();
    const auto h0 = d_h[0][0].to_host(), h1 = d_h[0][1].to_host(), hr1 = d_h[1][0].to_host();
    const auto x0 = d_x[0][0].to_host(), x1 = d_x[0][1].to_host(), xr1 = d_x[1][0].to_host();

    bool ch_eq = (y0 == y1) && (h0 == h1) && (x0 == x1);
    bool rk_eq = (y0 == yr1) && (h0 == hr1) && (x0 == xr1);
    float di = 0.0f;
    if (inject) {
        const auto i0 = d_io[0][0].to_host(), i1 = d_io[0][1].to_host(), ir1 = d_io[1][0].to_host();
        ch_eq = ch_eq && (i0 == i1);
        rk_eq = rk_eq && (i0 == ir1);
        di = max_bf16_diff(i0, ref_inj);
    }

    float dq_err = 0.0f, drq_err = 0.0f;
    if (group) {
        const auto q0 = d_q[0][0].to_host(), q1 = d_q[0][1].to_host(), qr1 = d_q[1][0].to_host();
        const auto s0 = d_qs[0][0].to_host(), s1 = d_qs[0][1].to_host(), sr1 = d_qs[1][0].to_host();
        ch_eq = ch_eq && (q0 == q1) && (s0 == s1);
        rk_eq = rk_eq && (q0 == qr1) && (s0 == sr1);
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g) {
                const float sc = s0[(size_t)m * ng + g];
                for (int k = 0; k < group; ++k) {
                    const float rec = (float)q0[(size_t)m * n + g * group + k] * sc;
                    const float xv  = bf2f(x0[(size_t)m * n + g * group + k]);
                    dq_err = std::max(dq_err, std::fabs(rec - xv) - 0.6f * sc);
                }
            }
        }
        if (rotate) {
            const auto rq0 = d_rq[0][0].to_host(), rq1 = d_rq[0][1].to_host(),
                       rqr1 = d_rq[1][0].to_host();
            const auto rs0 = d_rqs[0][0].to_host(), rs1 = d_rqs[0][1].to_host(),
                       rsr1 = d_rqs[1][0].to_host();
            ch_eq = ch_eq && (rq0 == rq1) && (rs0 == rs1);
            rk_eq = rk_eq && (rq0 == rqr1) && (rs0 == rsr1);
            for (int m = 0; m < M; ++m) {
                for (int g = 0; g < ng; ++g) {
                    float tmp[128];
                    for (int k = 0; k < 128; ++k) tmp[k] = bf2f(x0[(size_t)m * n + g * 128 + k]);
                    ref_fwht128(tmp);
                    const float sc = rs0[(size_t)m * ng + g];
                    for (int k = 0; k < 128; ++k) {
                        const float rec = (float)rq0[(size_t)m * n + g * 128 + k] * sc;
                        drq_err = std::max(drq_err, std::fabs(rec - tmp[k]) - 0.6f * sc);
                    }
                }
            }
        }
    }

    const int y_ulp = max_bf16_ulp(y0, ref_ysum);
    const int h_ulp = max_bf16_ulp(h0, ref_h);
    const bool yh_ok = has_shared ? (y_ulp <= 1 && h_ulp <= 2) : (y_ulp == 0 && h_ulp == 0);
    const float dx = max_bf16_diff(x0, ref_x);
    const bool q_ok = (!group || (dq_err <= 1e-4f && (!rotate || drq_err <= 1e-4f)));

    if (!yh_ok || !ch_eq || !rk_eq || dx > 2e-2f || di > 2e-2f || !q_ok) {
        std::fprintf(stderr,
                     "FAIL [%s]: y_ulp=%d h_ulp=%d ch_eq=%d rk_eq=%d dx=%g di=%g dq=%g drq=%g\n",
                     tag, y_ulp, h_ulp, (int)ch_eq, (int)rk_eq, dx, di, dq_err, drq_err);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%2d n=%4d k=%2d y_ulp=%d h_ulp=%d dx=%.5f ch=1 rk=1\n",
                    tag, M, n, top_k, y_ulp, h_ulp, dx);
    }
}

void test_ar_gather_hc_bf16_refusals(const RadKernelInfo* k_p2p, const RadKernelInfo* k_host) {
    for (const RadKernelInfo* ki : { k_p2p, k_host }) {
        if (!ki || !ki->init) continue;
        void* inst = nullptr;
        RadParam ps_w4[] = {
            RAD_RANGE("M", 1, 4), RAD_INT("n", 2048), RAD_INT("world_size", 4),
            RAD_INT("wire", 0), RAD_INT("tp_group", 9090),
        };
        check(ki->init(ps_w4, 5, 0, 4, &inst) == RAD_E_SHAPE && inst == nullptr,
              "ar_gather_hc_write_read_bf16 refuses world_size != 2");
        RadParam ps_w1[] = {
            RAD_RANGE("M", 1, 4), RAD_INT("n", 2048), RAD_INT("world_size", 2),
            RAD_INT("wire", 1), RAD_INT("tp_group", 9091),
        };
        check(ki->init(ps_w1, 5, 0, 2, &inst) == RAD_E_UNSUPPORTED && inst == nullptr,
              "ar_gather_hc_write_read_bf16 refuses wire != 0");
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
        std::fprintf(stderr, "usage: %s /path/to/libr4d_qwen4moe.so [/path/to/stock/libr4d.so]\n",
                     argv[0]);
        return 2;
    }
    const char* stock_so = (argc >= 3 && argv[2][0]) ? argv[2]
                                                     : std::getenv("RADIANCE_STOCK_LIBR4D");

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
    const RadKernelInfo* k_argwr   = find_k("ar_gather_hc_write_read_bf16");
    const RadKernelInfo* k_argwrh  = find_k("ar_gather_hc_write_read_bf16_host");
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
    check(qsa_h16 && k_gw && k_gwr && k_arwr && k_arwrh && k_argwr && k_argwrh &&
          k_rt && k_rts && k_rgts &&
          k_hce_f && k_hcw_f && k_hcr_f && k_hcwr_f &&
          k_gwf && k_gwrf && k_arwrf && k_arwrfh && k_argwrf && k_argwrfh &&
          k_ple_f && k_add_f && k_gr_f,
          "all 23 pure delta BF16, f32-router, and f32-residual kernels resolved");

    if (qsa_h16) {
        std::printf("[GPU] qsa_score_bf16_h16 parity & chain suite...\n");
        run_qsa_case(qsa_h16, "M1_H16_n256_kvec4",     16, 256, 40, 24, { 1 },          { 37 },           0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M4_H9_n32_kvec1",        9,  32, 35, 20, { 1, 3 },       { 12, 35 },       0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M16_H12_n64_kvec2_pad", 12,  64, 48, 32, { 5, 4, 7 },    { 48, 0, 29 },    8, 2, 4, 5);
        run_qsa_case(qsa_h16, "M64_H16_n128_ragged",   16, 128, 64, 48, { 17, 23, 24 }, { 64, 33, 50 },   0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M65_H13_n192_kvec2",    13, 192, 40, 32, { 31, 34 },     { 40, 21 },       0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M128_H16_n256_wide",    16, 256, 72, 64, { 40, 44, 44 }, { 72, 55, 68 },   0, 0, 0, 0);
        test_qsa_score_refusals(qsa_h16);
        run_qsa_score_h16_bench(qsa_h16, stock_so);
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

    const bool run_ar2 = gpu_test_allow_ranks(2, ndev, "qwen4moe_2rank_ar_collectives");

    if (run_ar2 && k_arwr && k_arwrh) {
        std::printf("[GPU] ar_hc_write_read_bf16 (P2P + host) parity & chain suite...\n");
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M1_n2048_lr320",  9001,  1, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M16_n2048_lr320", 9002, 16, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M32_n2048_lr320", 9003, 32, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwr,  "arwr_p2p_M64_n2048_lr320", 9004, 64, 2048, 4, 320, 1);
        run_ar_hc_write_read_case(k_arwrh, "arwr_host_M16_n2048_lr320",9005, 16, 2048, 4, 320, 1);
    }

    if (k_argwr && k_argwrh) {
        if (run_ar2) {
            std::printf("[GPU] ar_gather_hc_write_read_bf16 (P2P + host) parity & chain suite...\n");
            run_ar_gather_hc_write_read_bf16_case(
                k_argwr,  "argwr_p2p_M1_n2048_k8_sh1",       9011,  1, 2048, 4, 8, 320, true,  1,   0, 0, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwr,  "argwr_p2p_M4_n2048_k8_sh1_rot",   9012,  4, 2048, 4, 8, 320, true,  1, 128, 1, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwr,  "argwr_p2p_M6_n2048_k8_sh0_f32w",  9013,  6, 2048, 4, 8, 256, false, 0,   0, 0, true);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwr,  "argwr_p2p_M16_n2048_k8_sh1_rot",  9014, 16, 2048, 4, 8, 320, true,  1, 128, 1, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwr,  "argwr_p2p_M32_n2048_k8_sh1",      9015, 32, 2048, 4, 8, 320, true,  1,   0, 0, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwr,  "argwr_p2p_M4_n2560_k8_sh1_loop",  9016,  4, 2560, 4, 8, 320, true,  1,   0, 0, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwrh, "argwr_host_M1_n2048_k8_sh1",      9017,  1, 2048, 4, 8, 320, true,  1,   0, 0, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwrh, "argwr_host_M4_n2048_k8_sh0_rot",  9018,  4, 2048, 4, 8, 256, false, 1, 128, 1, false);
            run_ar_gather_hc_write_read_bf16_case(
                k_argwrh, "argwr_host_M16_n2048_k8_sh1_f32w",9019, 16, 2048, 4, 8, 320, true,  1, 128, 1, true);
        }
        test_ar_gather_hc_bf16_refusals(k_argwr, k_argwrh);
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

    if (run_ar2 && k_arwrf && k_arwrfh) {
        std::printf("[GPU] f32-residual ar_hc_write_read_f32 (P2P + host) suite...\n");
        run_ar_hc_write_read_f32_case(k_arwrf,  "arwrf_p2p_M1_n2048_lr320",  9101,  1, 2048, 4, 320, 1);
        run_ar_hc_write_read_f32_case(k_arwrf,  "arwrf_p2p_M6_n2048_lr320",  9106,  6, 2048, 4, 320, 1);
        run_ar_hc_write_read_f32_case(k_arwrf,  "arwrf_p2p_M16_n2048_lr320", 9102, 16, 2048, 4, 320, 1);
        run_ar_hc_write_read_f32_case(k_arwrfh, "arwrf_host_M16_n2048_lr320",9103, 16, 2048, 4, 320, 1);
    }

    if (run_ar2 && k_argwrf && k_argwrfh) {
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
