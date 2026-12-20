// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_muse_ar_sandwich.hip -- chained TP2 collective all-reduce + Gemma-2 sandwich-norm fusions
 * for Muse Glimmer 1.0 / 1.5 (gfx1201):
 *   - muse_ar_post_norm_add:  branch = AR(branch);
 *                             x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, post_eps)))
 *   - muse_ar_sandwich_norm:  branch = AR(branch);
 *                             x = bf16(x + bf16(rmsnorm(branch, w_post, wadd, post_eps)));
 *                             h_out = bf16(rmsnorm(x, w_pre, wadd, pre_eps))
 *
 * Eliminates all 104 unchained TP2 all-reduce chain breaks per decode/verify step (M <= 64):
 *   - At T=2..16 (single-stream DFlash-2 verify, KtqAq off): 4 ops -> 1 chained collective launch
 *     per junction (-309 launches/step on Muse Glimmer 1.5 30B).
 *   - At T=1 and T=17..64 (KtqAq on) plus Layer 51 close: 3 ops -> 1 chained collective launch
 *     per junction (-208 launches/step).
 *
 * Supports both lossless exact BF16 wire (WIRE=0) and rotated 6-bit WHT6 wire (WIRE=6, when
 * exact=0, n % 512 == 0, n <= 16384, and message bytes >= min_bytes), as well as both fine-grained
 * P2P BAR VRAM (RAD_FACT_P2P=1) and coherent host-mailbox fallback (RAD_FACT_P2P=0 _host twins,
 * or explicit p2p=0 in unit tests). Must compile with -ffp-contract=off so both ranks produce
 * bit-identical sums.
 */
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4d_ar_seq.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int      kArMaxBlocks = 64;
constexpr long     kWakeBytes   = 64;
constexpr uint32_t kArThr       = 256u;
constexpr uint32_t kArWaves     = kArThr / 32u;
constexpr uint32_t kArMaxVec    = 4u;  /* up to 256 * 4 * 8 = 8192 elems register-staged */

/* WHT6 wire geometry (matches stock r4d_ar_ln_had_quant_i8.hip: 64-elem groups, 8 groups/chunk). */
constexpr int kW6Group  = 64;
constexpr int kW6Bits   = 6;
constexpr int kW6Epl    = 8;
constexpr int kW6Lpg    = kW6Group / kW6Epl;                      /* 8 lanes/group */
constexpr int kW6Wave   = 32;
constexpr int kW6Gpw    = (kW6Wave * kW6Epl) / kW6Group;          /* 4 groups/wave/iter */
constexpr int kW6Cg     = 8;                                      /* 8 groups = 512 elems/chunk */
constexpr int kW6Ce     = kW6Cg * kW6Group;                       /* 512 elems */
constexpr int kW6Iters  = kW6Ce / (kW6Wave * kW6Epl);             /* 2 iters/chunk */
constexpr int kW6Nword  = (kW6Iters * kW6Epl * kW6Bits) / 32;     /* 3 dwords/lane/chunk */
constexpr int kW6Cbytes = (kW6Ce * kW6Bits) / 8;                  /* 384 wire bytes/chunk */
constexpr int kW6Qmax   = (1 << (kW6Bits - 1)) - 1;               /* 31 */
constexpr int kW6Qmin   = -(1 << (kW6Bits - 1));                  /* -32 */
constexpr unsigned int kW6Mask = (1u << kW6Bits) - 1u;

inline long align16(long v) { return (v + 15L) & ~15L; }
inline long seq_words(long nbw) { return 2L * nbw + 32L; }

#define MUSE_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

long muse_ipc_alloc(long size, int finegrained) {
    void* p = nullptr;
    if (finegrained) MUSE_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             MUSE_HIPOK(hipMalloc(&p, size));
    MUSE_HIPOK(hipMemset(p, 0, size));
    MUSE_HIPOK(hipStreamSynchronize(nullptr));
    return (long)(uintptr_t)p;
}
void muse_ipc_free(long p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

long muse_host_alloc(long size) {
    void* p = nullptr;
    MUSE_HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
                                       hipHostMallocPortable));
    std::memset(p, 0, (size_t)size);
    void* d = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
    if (e != hipSuccess || d != p) {
        (void)hipHostFree(p);
        throw std::runtime_error("host mailbox: device pointer mismatch");
    }
    return (long)(uintptr_t)p;
}
void muse_host_free(long p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

void muse_enable_peer(int peer) {
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
    if (e != hipSuccess)
        throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

struct MuseArInst {
    long long group        = 0;
    int       rank         = 0;
    int       world        = 2;
    int       host         = 0;
    long      max_numel    = 0;
    long      slot_bytes   = 0;
    long      slot16       = 0;
    int       max_blocks   = kArMaxBlocks;
    long      my_scratch   = 0;
    long      my_flags     = 0;
    long      my_seq       = 0;
    long      gate_ctr     = 0;
    long      my_stage     = 0;
    long      peer_scratch = 0;
    long      peer_flags   = 0;
};

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int  arrived    = 0;
    int  epoch      = 0;
    long scratch[2] = { 0, 0 };
    long flags[2]   = { 0, 0 };
    int  dev[2]     = { 0, 0 };
};

struct RvKey {
    long long group     = 0;
    long long max_numel = 0;
    int       host      = 0;
    bool operator<(const RvKey& o) const {
        if (group != o.group) return group < o.group;
        if (max_numel != o.max_numel) return max_numel < o.max_numel;
        return host < o.host;
    }
};

std::mutex                                      g_rv_mu;
std::map<RvKey, std::unique_ptr<Rendezvous>>    g_rvs;

Rendezvous& rv_for(const RvKey& key) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[key];
    if (!r) r.reset(new Rendezvous());
    return *r;
}

int rv_barrier(Rendezvous& rv) {
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    if (++rv.arrived == 2) {
        rv.arrived = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) --rv.arrived;
    return ok ? RAD_OK : RAD_E_STATE;
}

void free_inst(MuseArInst* in) {
    if (!in) return;
    if (in->host) {
        muse_host_free(in->my_scratch);
        muse_host_free(in->my_flags);
    } else {
        muse_ipc_free(in->my_scratch);
        muse_ipc_free(in->my_flags);
    }
    muse_ipc_free(in->my_seq);
    muse_ipc_free(in->my_stage);
    in->my_scratch = in->my_flags = in->my_seq = in->gate_ctr = in->my_stage = 0;
}

int build_inst(MuseArInst* in, long long group, int rank, long long max_numel, int host) {
    if (rank < 0 || rank >= 2 || max_numel <= 0) return RAD_E_INVAL;
    in->group      = group;
    in->rank       = rank;
    in->world      = 2;
    in->host       = host;
    in->max_numel  = (long)max_numel;
    in->slot_bytes = align16((long)max_numel * 2L);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = kArMaxBlocks;

    int dev = 0;
    try {
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        const long flag_bytes = (long)(3 * in->max_blocks) * 4L + kWakeBytes;
        if (host) {
            in->my_scratch = muse_host_alloc(2L * in->slot_bytes);
            in->my_flags   = muse_host_alloc(flag_bytes);
            in->my_stage   = muse_ipc_alloc(2L * in->slot_bytes, 0);
        } else {
            in->my_scratch = muse_ipc_alloc(2L * in->slot_bytes, 1);
            in->my_flags   = muse_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq   = muse_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
        in->gate_ctr = in->my_seq + 2L * (long)in->max_blocks * 4L;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_museglimmer] ar_sandwich init failed: %s\n", e.what());
        return RAD_E_DEVICE;
    }

    Rendezvous& rv = rv_for(RvKey{ group, max_numel, host });
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = in->my_scratch;
        rv.flags[rank]   = in->my_flags;
        rv.dev[rank]     = dev;
    }
    auto clear_rv = [&]() {
        std::lock_guard<std::mutex> lk(rv.m);
        if (rv.scratch[rank] == in->my_scratch) rv.scratch[rank] = 0;
        if (rv.flags[rank] == in->my_flags)     rv.flags[rank] = 0;
    };
    int rc = rv_barrier(rv);
    if (rc != RAD_OK) { clear_rv(); return rc; }

    const int peer = 1 - rank;
    if (!rv.scratch[peer] || !rv.flags[peer]) { clear_rv(); return RAD_E_STATE; }
    in->peer_scratch = rv.scratch[peer];
    in->peer_flags   = rv.flags[peer];
    if (!host && rv.dev[peer] != dev) {
        try { muse_enable_peer(rv.dev[peer]); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "[libr4d_museglimmer] enable_peer failed: %s\n", e.what());
            clear_rv();
            return RAD_E_DEVICE;
        }
    }
    rc = rv_barrier(rv);
    if (rc != RAD_OK) clear_rv();
    return rc;
}

struct CacheKey {
    long long group;
    int       rank;
    long long numel;
    int       host;
    bool operator==(const CacheKey& o) const {
        return group == o.group && rank == o.rank && numel == o.numel && host == o.host;
    }
};
struct CacheSlot {
    CacheKey    key;
    MuseArInst* in = nullptr;
    int         refs = 0;
};
std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire_inst(const CacheKey& k, MuseArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    MuseArInst* in = new (std::nothrow) MuseArInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = build_inst(in, k.group, k.rank, k.numel, k.host);
    if (rc != RAD_OK) { free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release_inst(MuseArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (long)i);
            break;
        }
    }
    free_inst(in);
    delete in;
}

long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

/* ---- device WHT6 and norm helpers ----------------------------------------------------------- */

__device__ __forceinline__ float muse_ar_gain_at(const void* w, uint32_t i, int wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

__device__ __forceinline__ void muse_ar_load_gain8(const void* __restrict__ w, uint32_t q, int wf32,
                                                   float (&g)[8]) {
    if (wf32) {
        const float4* const w4 = reinterpret_cast<const float4*>(w);
        const float4 lo = w4[2u * q];
        const float4 hi = w4[2u * q + 1u];
        g[0] = lo.x; g[1] = lo.y; g[2] = lo.z; g[3] = lo.w;
        g[4] = hi.x; g[5] = hi.y; g[6] = hi.z; g[7] = hi.w;
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(w)[q];
        g[0] = bf16w_lo(v.x); g[1] = bf16w_hi(v.x);
        g[2] = bf16w_lo(v.y); g[3] = bf16w_hi(v.y);
        g[4] = bf16w_lo(v.z); g[5] = bf16w_hi(v.z);
        g[6] = bf16w_lo(v.w); g[7] = bf16w_hi(v.w);
    }
}

__device__ __forceinline__ float muse_ar_sumsq_u4(uint4 v) {
    const float f0 = bf16w_lo(v.x), f1 = bf16w_hi(v.x);
    const float f2 = bf16w_lo(v.y), f3 = bf16w_hi(v.y);
    const float f4 = bf16w_lo(v.z), f5 = bf16w_hi(v.z);
    const float f6 = bf16w_lo(v.w), f7 = bf16w_hi(v.w);
    return ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) +
           ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
}

__device__ __forceinline__ uint4 muse_ar_add_bf16x8(uint4 a, uint4 b) {
    return make_uint4(
        bf16x2_rne_nan(bf16w_lo(a.x) + bf16w_lo(b.x), bf16w_hi(a.x) + bf16w_hi(b.x)),
        bf16x2_rne_nan(bf16w_lo(a.y) + bf16w_lo(b.y), bf16w_hi(a.y) + bf16w_hi(b.y)),
        bf16x2_rne_nan(bf16w_lo(a.z) + bf16w_lo(b.z), bf16w_hi(a.z) + bf16w_hi(b.z)),
        bf16x2_rne_nan(bf16w_lo(a.w) + bf16w_lo(b.w), bf16w_hi(a.w) + bf16w_hi(b.w)));
}

__device__ __forceinline__ float w6_bf16_round(float v) {
    unsigned int u = __float_as_uint(v);
    const unsigned int lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}

template <int M>
__device__ __forceinline__ void w6_xstage(float* v, int lig) {
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < kW6Epl; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

__device__ __forceinline__ void w6_wht(float* v, int lig) {
#pragma unroll
    for (int h = 1; h < kW6Epl; h <<= 1)
#pragma unroll
        for (int i = 0; i < kW6Epl; ++i)
            if ((i & h) == 0) {
                const float x = v[i], y = v[i ^ h];
                v[i] = x + y;
                v[i ^ h] = x - y;
            }
    w6_xstage<1>(v, lig);
    w6_xstage<2>(v, lig);
    w6_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)kW6Group);
#pragma unroll
    for (int i = 0; i < kW6Epl; ++i) v[i] *= nrm;
}

/* ---- Exact BF16 wire (WIRE=0): zero dynamic LDS, bit-exact across ranks ---- */

template <bool WITH_PRE, bool VEC8>
__device__ __forceinline__ void muse_ar_sandwich_exact_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, long stage,
    long long* gate, unsigned int* gate_ctr) {
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;
    __shared__ float        s_lds[kArWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t wpr  = n >> 3;
    const long long link_w = r4d_ar_link_word(gate, tid);
    if (tid == 0u) s_gate_word = link_w;

    const uint16_t* const brr = br + (size_t)row * br_ld;
    uint16_t* const xr        = x + (size_t)row * x_ld;
    uint16_t* const hr        = WITH_PRE ? (h_out + (size_t)row * h_ld) : nullptr;
    const int4* const br4     = reinterpret_cast<const int4*>(brr);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16 + (size_t)row * wpr;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16 + (size_t)row * wpr;
    const unsigned int e0 = 4u * row * wpr;

    if constexpr (VEC8) {
        /* Register-staged 128-bit fast path (n <= 8192, covering Muse Glimmer n=6656):
         *   - Reads br ONCE (128-bit) and holds it in v_br[k]
         *   - Prefetches residual x (128-bit) into v_x[k] behind the PCIe round-trip
         *   - Reads fine-grained/host peer scratch ONCE (128-bit) inside rehash into v_peer[k],
         *     eliminating 2nd/3rd peer reads and my_stage copy + fence on _host twins.
         */
        uint4* const x4 = reinterpret_cast<uint4*>(xr);
        uint4* const h4 = WITH_PRE ? reinterpret_cast<uint4*>(hr) : nullptr;
        uint4 v_br[kArMaxVec];
        uint4 v_x[kArMaxVec];
        uint4 v_peer[kArMaxVec];

        r4d_ar_word_handshake_prefetch(
            peer_flags, my_flags, nbw, s_slot, row, sq,
            [&](unsigned int& hh) {
#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        const int4 v = br4[q];
                        v_br[k] = make_uint4((uint32_t)v.x, (uint32_t)v.y,
                                             (uint32_t)v.z, (uint32_t)v.w);
                        ps[q] = v;
                        hh += r4d_archk_u4(v, e0 + 4u * q);
                    }
                }
            },
            [&]() {
#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) v_x[k] = x4[q];
                }
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (uint32_t k = 0; k < kArMaxVec; ++k) {
                    const uint32_t q = tid + k * kArThr;
                    if (q < wpr) {
                        const int4 v = ms[q];
                        v_peer[k] = make_uint4((uint32_t)v.x, (uint32_t)v.y,
                                               (uint32_t)v.z, (uint32_t)v.w);
                        hh += r4d_archk_u4(v, e0 + 4u * q);
                    }
                }
            });

        /* All peer bytes for this row have landed: release the engine's PCIe link gate early
         * before local Pass 1/2/3 sandwich norms run. */
        r4d_ar_link_landed(gate, (tid == 0u) ? s_gate_word : 0LL, gate_ctr, gridDim.x, tid);

        /* Pass 1 (pure registers): commutative bf16(mine + peer) + sum-of-squares. */
        float ss1 = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kArMaxVec; ++k) {
            const uint32_t q = tid + k * kArThr;
            if (q < wpr) {
                const uint4 bv = muse_ar_add_bf16x8(v_br[k], v_peer[k]);
                v_br[k] = bv;
                ss1 += muse_ar_sumsq_u4(bv);
            }
        }
        ss1 = r4d_wave_sum(ss1);
        if (lane == 0u) s_lds[wave] = ss1;
        lds_barrier();
        float tot1 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
        const float inv1 = rsqrtf(tot1 / (float)n + post_eps);

        /* Pass 2: post_norm(v_br) + v_x -> x_new stored (128-bit) and kept in v_x[k]. */
        float ss2 = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kArMaxVec; ++k) {
            const uint32_t q = tid + k * kArThr;
            if (q < wpr) {
                float gp[8];
                muse_ar_load_gain8(w_post, q, wp_f32, gp);
                const uint4 vb = v_br[k];
                const uint4 vx = v_x[k];
                const uint32_t db[4] = { vb.x, vb.y, vb.z, vb.w };
                const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                uint32_t dn[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p0 = bf16_to_f32(f32_to_bf16((bf16w_lo(db[j]) * inv1) * (gp[2 * j] + wadd)));
                    const float p1 = bf16_to_f32(f32_to_bf16((bf16w_hi(db[j]) * inv1) * (gp[2 * j + 1] + wadd)));
                    dn[j] = bf16x2_rne_nan(bf16w_lo(dx[j]) + p0, bf16w_hi(dx[j]) + p1);
                }
                const uint4 vxn = make_uint4(dn[0], dn[1], dn[2], dn[3]);
                x4[q] = vxn;
                if constexpr (WITH_PRE) {
                    v_x[k] = vxn;
                    ss2 += muse_ar_sumsq_u4(vxn);
                }
            }
        }

        if constexpr (WITH_PRE) {
            ss2 = r4d_wave_sum(ss2);
            lds_barrier();
            if (lane == 0u) s_lds[wave] = ss2;
            lds_barrier();
            float tot2 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
            const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

            /* Pass 3: pre_norm(v_x, w_pre, pre_eps) -> h_out (128-bit store, zero re-read). */
#pragma unroll
            for (uint32_t k = 0; k < kArMaxVec; ++k) {
                const uint32_t q = tid + k * kArThr;
                if (q < wpr) {
                    float gg[8];
                    muse_ar_load_gain8(w_pre, q, wg_f32, gg);
                    const uint4 vx = v_x[k];
                    const uint32_t dx[4] = { vx.x, vx.y, vx.z, vx.w };
                    uint32_t dh[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dh[j] = bf16x2_rne_nan((bf16w_lo(dx[j]) * inv2) * (gg[2 * j] + wadd),
                                               (bf16w_hi(dx[j]) * inv2) * (gg[2 * j + 1] + wadd));
                    }
                    h4[q] = make_uint4(dh[0], dh[1], dh[2], dh[3]);
                }
            }
        }
        return;
    }

    /* Scalar fallback for n > 8192 or unaligned x / h_out / gain pointers. */
    const long md = r4d_archk_md(stage, my_base);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) {
            for (uint32_t q = tid; q < wpr; q += kArThr) {
                const int4 v = br4[q];
                ps[q] = v;
                hh += r4d_archk_u4(v, e0 + 4u * q);
            }
        },
        [&](unsigned int& hh) {
            for (uint32_t q = tid; q < wpr; q += kArThr) {
                const int4 v = r4d_archk_keep(&ms[q], md);
                hh += r4d_archk_u4(v, e0 + 4u * q);
            }
        });

    if (md) {
        __threadfence_block();
        __syncthreads();
    }
    r4d_ar_link_landed(gate, (tid == 0u) ? s_gate_word : 0LL, gate_ctr, gridDim.x, tid);
    const uint16_t* const prr = reinterpret_cast<const uint16_t*>(r4d_archk_moved(ms, md));

    float ss1 = 0.0f;
    for (uint32_t i = tid; i < n; i += kArThr) {
        const uint16_t bv = f32_to_bf16(bf16_to_f32(brr[i]) + bf16_to_f32(prr[i]));
        const float    vf = bf16_to_f32(bv);
        ss1 += vf * vf;
    }
    ss1 = r4d_wave_sum(ss1);
    if (lane == 0u) s_lds[wave] = ss1;
    lds_barrier();
    float tot1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
    const float inv1 = rsqrtf(tot1 / (float)n + post_eps);

    float ss2 = 0.0f;
    for (uint32_t i = tid; i < n; i += kArThr) {
        const uint16_t bv     = f32_to_bf16(bf16_to_f32(brr[i]) + bf16_to_f32(prr[i]));
        const float    gp     = muse_ar_gain_at(w_post, i, wp_f32) + wadd;
        const uint16_t post_h = f32_to_bf16((bf16_to_f32(bv) * inv1) * gp);
        const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
        xr[i] = xn_h;
        if constexpr (WITH_PRE) {
            const float vf = bf16_to_f32(xn_h);
            ss2 += vf * vf;
        }
    }

    if constexpr (WITH_PRE) {
        ss2 = r4d_wave_sum(ss2);
        lds_barrier();
        if (lane == 0u) s_lds[wave] = ss2;
        lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
        const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

        for (uint32_t i = tid; i < n; i += kArThr) {
            const float gg = muse_ar_gain_at(w_pre, i, wg_f32) + wadd;
            hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
        }
    }
}

template <bool WITH_PRE, bool VEC8, class CH>
__global__ __launch_bounds__(kArThr) void muse_ar_sandwich_exact_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, long stage,
    long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_ar_sandwich_exact_body<WITH_PRE, VEC8>(
        x, br, w_post, w_pre, h_out, n, x_ld, br_ld, h_ld,
        post_eps, pre_eps, wadd, wp_f32, wg_f32,
        peer_base, my_base, peer_flags, my_flags, seq_ctrs, slot_stride16, nbw, stage,
        gate, gate_ctr);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- Rotated 6-bit WHT6 wire (WIRE=6, n % 512 == 0, n <= 16384): 2.6x less PCIe traffic ---- */

template <bool WITH_PRE>
__device__ __forceinline__ void muse_ar_sandwich_wht6_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, long stage,
    long long* gate, unsigned int* gate_ctr) {
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    extern __shared__ unsigned char s_dyn[];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;
    __shared__ float        s_lds[kArWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const long long link_w = r4d_ar_link_word(gate, tid);
    if (tid == 0u) s_gate_word = link_w;
    const int      lig  = (int)(lane & (kW6Lpg - 1));
    const int      gw   = (int)(lane / kW6Lpg);
    const int      cpr  = (int)(n / kW6Ce);
    const int      c0   = (int)row * cpr;

    const uint16_t* const brr = br + (size_t)row * br_ld;
    uint16_t* const xr        = x + (size_t)row * x_ld;
    uint16_t* const hr        = WITH_PRE ? (h_out + (size_t)row * h_ld) : nullptr;

    uint16_t*     const s_br = reinterpret_cast<uint16_t*>(s_dyn);
    unsigned int* const l_pk = reinterpret_cast<unsigned int*>(s_dyn + (size_t)n * 2u);
    float*        const l_sc = reinterpret_cast<float*>(l_pk + (size_t)cpr * kW6Wave * kW6Nword);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps  = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms  = my_base   + (size_t)s_slot * slot_stride16;
    const long        md  = r4d_archk_md(stage, my_base);

    char*           const p_pay = reinterpret_cast<char*>(ps);
    const char*     const m_pay = reinterpret_cast<const char*>(ms);
    unsigned short* const p_sc  = reinterpret_cast<unsigned short*>(
        reinterpret_cast<char*>(ps) + (size_t)(slot_stride16 >> 1) * 16u);
    const unsigned short* const m_sc = reinterpret_cast<const unsigned short*>(
        reinterpret_cast<const char*>(ms) + (size_t)(slot_stride16 >> 1) * 16u);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) {
            for (int ci = (int)wave; ci < cpr; ci += (int)kArWaves) {
                const int c = c0 + ci;
                unsigned int acc[kW6Nword];
#pragma unroll
                for (int w = 0; w < kW6Nword; ++w) acc[w] = 0u;
#pragma unroll
                for (int t = 0; t < kW6Iters; ++t) {
                    const int gl  = t * kW6Gpw + gw;
                    const int off = (ci * kW6Cg + gl) * kW6Group + lig * kW6Epl;
                    float v[kW6Epl];
#pragma unroll
                    for (int i = 0; i < kW6Epl; ++i) v[i] = bf16_to_f32(brr[off + i]);
                    w6_wht(v, lig);
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < kW6Epl; ++i) am = fmaxf(am, fabsf(v[i]));
                    am = fmaxf(am, r4d_xor_lane<1>(am));
                    am = fmaxf(am, r4d_xor_lane<2>(am));
                    am = fmaxf(am, r4d_xor_lane<4>(am));
                    float scl = (am > 0.0f) ? w6_bf16_round(am * (1.0f / (float)kW6Qmax)) : 1.0f;
                    if (!(scl > 0.0f)) scl = 1.0f;
                    if (lig == 0) {
                        const unsigned short sc16 = (unsigned short)(__float_as_uint(scl) >> 16);
                        p_sc[c * kW6Cg + gl] = sc16;
                        l_sc[(size_t)ci * kW6Cg + gl] = scl;
                        hh += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned int)(c * kW6Cg + gl));
                    }
                    const float inv = 1.0f / scl;
#pragma unroll
                    for (int i = 0; i < kW6Epl; ++i) {
                        const unsigned int sym =
                            (unsigned int)(min(max((int)rintf(v[i] * inv), kW6Qmin), kW6Qmax) - kW6Qmin);
                        const int bit = (t * kW6Epl + i) * kW6Bits;
                        const int wi = bit >> 5, bo = bit & 31;
                        acc[wi] |= sym << bo;
                        if (bo + kW6Bits > 32) acc[wi + 1] |= sym >> (32 - bo);
                    }
                }
                char* const pb = p_pay + (size_t)c * kW6Cbytes;
                const unsigned int cd = (unsigned int)c * (unsigned int)(kW6Cbytes / 4);
                *reinterpret_cast<uint2*>(pb + lane * 8u) = make_uint2(acc[0], acc[1]);
                *reinterpret_cast<unsigned int*>(pb + 2u * 4u * kW6Wave + lane * 4u) = acc[2];
                hh += r4d_archk_mix(acc[0], cd + 2u * lane) +
                      r4d_archk_mix(acc[1], cd + 2u * lane + 1u) +
                      r4d_archk_mix(acc[2], cd + 2u * kW6Wave + lane);
#pragma unroll
                for (int w = 0; w < kW6Nword; ++w)
                    l_pk[((size_t)ci * kW6Nword + w) * kW6Wave + lane] = acc[w];
            }
        },
        [&](unsigned int& hh) {
            for (int ci = (int)wave; ci < cpr; ci += (int)kArWaves) {
                const int c = c0 + ci;
                const char* const pb = m_pay + (size_t)c * kW6Cbytes;
                const unsigned int cd = (unsigned int)c * (unsigned int)(kW6Cbytes / 4);
                const uint2 u01 = r4d_archk_keep(reinterpret_cast<const uint2*>(pb + lane * 8u), md);
                const unsigned int u2 = r4d_archk_keep(
                    reinterpret_cast<const unsigned int*>(pb + 2u * 4u * kW6Wave + lane * 4u), md);
                hh += r4d_archk_mix(u01.x, cd + 2u * lane) +
                      r4d_archk_mix(u01.y, cd + 2u * lane + 1u) +
                      r4d_archk_mix(u2, cd + 2u * kW6Wave + lane);
#pragma unroll
                for (int t = 0; t < kW6Iters; ++t) {
                    const int gl = t * kW6Gpw + gw;
                    if (lig == 0) {
                        const unsigned short sc16 = r4d_archk_keep(&m_sc[c * kW6Cg + gl], md);
                        hh += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned int)(c * kW6Cg + gl));
                    }
                }
            }
        });

    if (md) {
        /* Make my_stage scale stores from lane lig==0 visible to lanes lig=1..7. */
        __threadfence_block();
        __syncthreads();
    }
    /* Peer WHT6 payload + scales have landed in local VRAM: release DMA link gate early. */
    r4d_ar_link_landed(gate, (tid == 0u) ? s_gate_word : 0LL, gate_ctr, gridDim.x, tid);
    const char* const mp_v = r4d_archk_moved(m_pay, md);
    const unsigned short* const ms_v = r4d_archk_moved(m_sc, md);

    /* Unpack both halves, add in f32 (commutative), inverse-WHT, stage reduced bf16 row in LDS. */
    for (int ci = (int)wave; ci < cpr; ci += (int)kArWaves) {
        const int c = c0 + ci;
        const char* const pb = mp_v + (size_t)c * kW6Cbytes;
        const uint2 pu01 = *reinterpret_cast<const uint2*>(pb + lane * 8u);
        const unsigned int pac[kW6Nword] = {
            pu01.x,
            pu01.y,
            *reinterpret_cast<const unsigned int*>(pb + 2u * 4u * kW6Wave + lane * 4u)
        };
        unsigned int lac[kW6Nword];
#pragma unroll
        for (int w = 0; w < kW6Nword; ++w)
            lac[w] = l_pk[((size_t)ci * kW6Nword + w) * kW6Wave + lane];
#pragma unroll
        for (int t = 0; t < kW6Iters; ++t) {
            const int gl  = t * kW6Gpw + gw;
            const int off = (ci * kW6Cg + gl) * kW6Group + lig * kW6Epl;
            const float lsc = l_sc[(size_t)ci * kW6Cg + gl];
            const float psc = bf16_to_f32(ms_v[c * kW6Cg + gl]);
            float v[kW6Epl];
#pragma unroll
            for (int i = 0; i < kW6Epl; ++i) {
                const int bit = (t * kW6Epl + i) * kW6Bits;
                const int wi = bit >> 5, bo = bit & 31;
                unsigned int ls = (lac[wi] >> bo);
                unsigned int ps_s = (pac[wi] >> bo);
                if (bo + kW6Bits > 32) {
                    ls   |= lac[wi + 1] << (32 - bo);
                    ps_s |= pac[wi + 1] << (32 - bo);
                }
                const int ql = (int)(ls & kW6Mask) + kW6Qmin;
                const int qp = (int)(ps_s & kW6Mask) + kW6Qmin;
                v[i] = (float)ql * lsc + (float)qp * psc;
            }
            w6_wht(v, lig);
#pragma unroll
            for (int i = 0; i < kW6Epl; ++i) s_br[off + i] = f32_to_bf16(v[i]);
        }
    }
    lds_barrier();

    /* Pass 1: exact 256-lane sum-of-squares from LDS. */
    float ss1 = 0.0f;
    for (uint32_t i = tid; i < n; i += kArThr) {
        const float vf = bf16_to_f32(s_br[i]);
        ss1 += vf * vf;
    }
    ss1 = r4d_wave_sum(ss1);
    if (lane == 0u) s_lds[wave] = ss1;
    lds_barrier();
    float tot1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kArWaves; ++w) tot1 += s_lds[w];
    const float inv1 = rsqrtf(tot1 / (float)n + post_eps);

    /* Pass 2: post_norm(s_br) + x -> x_new stored in-place; accumulate ss2 for next pre_norm. */
    float ss2 = 0.0f;
    for (uint32_t i = tid; i < n; i += kArThr) {
        const float gp        = muse_ar_gain_at(w_post, i, wp_f32) + wadd;
        const uint16_t post_h = f32_to_bf16((bf16_to_f32(s_br[i]) * inv1) * gp);
        const uint16_t xn_h   = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(post_h));
        xr[i] = xn_h;
        if constexpr (WITH_PRE) {
            const float vf = bf16_to_f32(xn_h);
            ss2 += vf * vf;
        }
    }

    if constexpr (WITH_PRE) {
        ss2 = r4d_wave_sum(ss2);
        lds_barrier();
        if (lane == 0u) s_lds[wave] = ss2;
        lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kArWaves; ++w) tot2 += s_lds[w];
        const float inv2 = rsqrtf(tot2 / (float)n + pre_eps);

        /* Pass 3: pre_norm(x_new, w_pre, pre_eps) -> h_out. */
        for (uint32_t i = tid; i < n; i += kArThr) {
            const float gg = muse_ar_gain_at(w_pre, i, wg_f32) + wadd;
            hr[i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv2) * gg);
        }
    }
}

template <bool WITH_PRE, class CH>
__global__ __launch_bounds__(kArThr) void muse_ar_sandwich_wht6_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ br,
    const void* __restrict__ w_post, const void* __restrict__ w_pre,
    uint16_t* __restrict__ h_out,
    uint32_t n, uint32_t x_ld, uint32_t br_ld, uint32_t h_ld,
    float post_eps, float pre_eps, float wadd, int wp_f32, int wg_f32,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, long stage,
    long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    muse_ar_sandwich_wht6_body<WITH_PRE>(
        x, br, w_post, w_pre, h_out, n, x_ld, br_ld, h_ld,
        post_eps, pre_eps, wadd, wp_f32, wg_f32,
        peer_base, my_base, peer_flags, my_flags, seq_ctrs, slot_stride16, nbw, stage,
        gate, gate_ctr);
    if constexpr (CH::on) r4d_chain_done();
}

int launch_ar_sandwich(const RadArgs* a, RadStream stream, bool with_pre) {
    MuseArInst* in = static_cast<MuseArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < (with_pre ? 5 : 3)) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tbr = r4d_opt(a, 1);
    const RadTensor* twp = r4d_opt(a, 2);
    const RadTensor* twg = with_pre ? r4d_opt(a, 3) : nullptr;
    const RadTensor* th  = with_pre ? r4d_opt(a, 4) : nullptr;
    if (!tx || !tbr || !twp || !tx->data || !tbr->data || !twp->data) return R4D_NO(RAD_E_INVAL);
    if (with_pre && (!twg || !th || !twg->data || !th->data)) return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || tbr->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (twp->dtype != RAD_F32 && twp->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (with_pre && ((twg->dtype != RAD_F32 && twg->dtype != RAD_BF16) || th->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n < 64 || (n & 63) != 0 || r4d_numel(twp) != n || (with_pre && r4d_numel(twg) != n))
        return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mb = 0, Mh = 0;
    const long long x_ld  = r4d_rows_pitch(tx, n, &Mx);
    const long long br_ld = r4d_rows_pitch(tbr, n, &Mb);
    const long long h_ld  = with_pre ? r4d_rows_pitch(th, n, &Mh) : 0;
    if (x_ld < 0 || br_ld < 0 || (with_pre && h_ld < 0)) return R4D_NO(RAD_E_STRIDE);
    if (Mx < 1 || Mx > in->max_blocks || Mb != Mx || (with_pre && Mh != Mx) ||
        Mx * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if ((((uintptr_t)tbr->data & 15u) != 0u) || ((br_ld & 7) != 0))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const float post_eps = (float)r4d_getf(a, "post_eps", 1e-8);
    const float pre_eps  = (float)r4d_getf(a, "pre_eps", 1e-5);
    const float wadd     = (float)r4d_getf(a, "wadd", 1.0);
    if (!(post_eps > 0.0f) || (with_pre && !(pre_eps > 0.0f))) return R4D_NO(RAD_E_INVAL);

    const int  wp_f32    = twp->dtype == RAD_F32 ? 1 : 0;
    const int  wg_f32    = (with_pre && twg->dtype == RAD_F32) ? 1 : 0;
    const bool chain     = r4d_geti_or(a, "chain", 0) != 0;
    const long long ex   = r4d_geti_or(a, "exact", 1);
    const long long minb = r4d_geti_or(a, "min_bytes", 0);
    const long long msgb = Mx * n * 2LL;
    const bool use_wht6  = (ex == 0) && ((n % kW6Ce) == 0) && (n <= 16384) && (msgb >= minb);

    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->max_blocks;
    long long g_raw = 0;
    const long gate_addr = rad_args_geti(a, "link_gate", &g_raw) ? (long)g_raw : 0L;
    const long early = in->host ? 0L : gate_addr;
    long long*    const gate_p = reinterpret_cast<long long*>(early);
    unsigned int* const gctr_p = early ? reinterpret_cast<unsigned int*>(in->gate_ctr) : nullptr;

    int rc = RAD_OK;
    if (use_wht6) {
        const uint32_t cpr = (uint32_t)(n / kW6Ce);
        const uint32_t lds = (uint32_t)(n * 2LL + (long long)cpr * kW6Wave * kW6Nword * 4LL +
                                        (long long)cpr * kW6Cg * 4LL);
#define EMIT_W6(P_, CH_)                                                                       \
    R4D_EMIT(stream, (muse_ar_sandwich_wht6_kernel<P_, CH_>), dim3((uint32_t)Mx),              \
             dim3(kArThr), lds,                                                                \
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, with_pre ? (uint16_t*)th->data : nullptr,         \
             (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,                     \
             post_eps, pre_eps, wadd, wp_f32, wg_f32,                                          \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, gate_p, gctr_p)
        if (with_pre) rc = chain ? EMIT_W6(true, r4dchain)  : EMIT_W6(true, R4dUnchained);
        else          rc = chain ? EMIT_W6(false, r4dchain) : EMIT_W6(false, R4dUnchained);
#undef EMIT_W6
        return (rc == RAD_OK) ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;
    }

    const bool vec8 = (n <= (long long)(kArThr * kArMaxVec * 8u)) &&
                      ((x_ld & 7) == 0) && (!with_pre || (h_ld & 7) == 0) &&
                      (((uintptr_t)tx->data & 15u) == 0u) &&
                      (((uintptr_t)twp->data & 15u) == 0u) &&
                      (!with_pre || ((((uintptr_t)twg->data & 15u) == 0u) &&
                                     (((uintptr_t)th->data & 15u) == 0u)));

#define EMIT_EX(P_, V_, CH_)                                                                   \
    R4D_EMIT(stream, (muse_ar_sandwich_exact_kernel<P_, V_, CH_>), dim3((uint32_t)Mx),         \
             dim3(kArThr), 0,                                                                  \
             (uint16_t*)tx->data, (const uint16_t*)tbr->data, twp->data,                       \
             with_pre ? twg->data : nullptr, with_pre ? (uint16_t*)th->data : nullptr,         \
             (uint32_t)n, (uint32_t)x_ld, (uint32_t)br_ld, (uint32_t)h_ld,                     \
             post_eps, pre_eps, wadd, wp_f32, wg_f32,                                          \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, gate_p, gctr_p)
    if (with_pre) {
        if (vec8) rc = chain ? EMIT_EX(true, true, r4dchain)  : EMIT_EX(true, true, R4dUnchained);
        else      rc = chain ? EMIT_EX(true, false, r4dchain) : EMIT_EX(true, false, R4dUnchained);
    } else {
        if (vec8) rc = chain ? EMIT_EX(false, true, r4dchain)  : EMIT_EX(false, true, R4dUnchained);
        else      rc = chain ? EMIT_EX(false, false, r4dchain) : EMIT_EX(false, false, R4dUnchained);
    }
#undef EMIT_EX
    return (rc == RAD_OK) ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;
}

int init_muse_ar(const RadParam* p, int n_p, int rank, int world_size,
                 void** out_inst, int host) {
    if (!out_inst) return RAD_E_INVAL;
    const long long world = pgeti_hi(p, n_p, "world_size", world_size);
    const long long max_m = pgeti_hi(p, n_p, "M", 0);
    const long long n     = pgeti_hi(p, n_p, "n", 0);
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    if (world != 2 || world_size != 2 || rank < 0 || rank >= 2 ||
        max_m <= 0 || max_m > kArMaxBlocks || n < 64 || (n & 63) != 0)
        return RAD_E_UNSUPPORTED;

    const long long max_numel = max_m * n;
    MuseArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, rank, max_numel, host }, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_muse_ar_init(const RadParam* p, int n_p,
                                    int rank, int world_size, void** out_inst) {
    const int host = (pgeti_hi(p, n_p, "p2p", 1) == 0) ? 1 : 0;
    return init_muse_ar(p, n_p, rank, world_size, out_inst, host);
}

extern "C" int r4d_rad_muse_ar_host_init(const RadParam* p, int n_p,
                                         int rank, int world_size, void** out_inst) {
    return init_muse_ar(p, n_p, rank, world_size, out_inst, 1);
}

extern "C" void r4d_rad_muse_ar_fini(void* inst) {
    release_inst(static_cast<MuseArInst*>(inst));
}

extern "C" int r4d_rad_muse_ar_post_norm_add(const RadArgs* a, RadStream stream) {
    return launch_ar_sandwich(a, stream, false);
}

extern "C" int r4d_rad_muse_ar_sandwich_norm(const RadArgs* a, RadStream stream) {
    return launch_ar_sandwich(a, stream, true);
}
