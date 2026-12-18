// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_ar_wres_write.hip -- TP2 exact-wire (wire=0) chained 100% lossless BF16 Wide-Residual
 * all-reduce + write fusion for NemoChonk (gfx1201):
 *   ar_wres_write: reduces partial `u` across 2 ranks (P2P word-handshake or host-mailbox),
 *   optionally adds replicated `u2` (for shortcut-MoE: `u` = sharded shared expert, `u2` =
 *   replicated routed expert), and updates all `streams` of `s` in place:
 *     uv = u2 ? rnd(reduce(u) + u2) : reduce(u)
 *     s[k] = rne(rnd(s[k] * gamma_k) + uv * beta_k)
 *
 * Preloads `s[0..streams-1]` and `u2` into registers BEFORE the PCIe P2P handshake so HBM read
 * latency hides completely behind the P2P round-trip (n = 3072 -> 384 16B words/row, 2 rows/block
 * at 768 threads -> only 2 PCIe handshakes at M=3 decode/verify!).
 * Replaces all 80 (all_reduce + wres_write) pairs per step with 1 chained op.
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
#include <stdexcept>
#include <string>
#include <vector>

#include "r4d_ar_seq.h"
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int  kMaxStreams   = 8;
constexpr int  kArMaxBlocks  = 64;     /* covers M <= 128 on P2P reg path (2 rows/block) */
constexpr long kWakeBytes    = 64;
constexpr uint32_t kRegThreads = 768;  /* 2 rows x 384 words (n = 3072) */
constexpr uint32_t kLoopThreads = 256;

inline long align16(long v) { return (v + 15L) & ~15L; }
inline long seq_words(long nbw) { return 2L * nbw + 32L; }

#define NEMO_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

long nemo_ipc_alloc(long size, int finegrained) {
    void* p = nullptr;
    if (finegrained) NEMO_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             NEMO_HIPOK(hipMalloc(&p, size));
    NEMO_HIPOK(hipMemset(p, 0, size));
    NEMO_HIPOK(hipStreamSynchronize(nullptr));
    return (long)(uintptr_t)p;
}
void nemo_ipc_free(long p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

long nemo_host_alloc(long size) {
    void* p = nullptr;
    NEMO_HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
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
void nemo_host_free(long p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

void nemo_enable_peer(int peer) {
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
    if (e != hipSuccess)
        throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

struct NemoArInst {
    long long group       = 0;
    int       rank        = 0;
    int       world       = 2;
    int       host        = 0;
    long      max_numel   = 0;
    long      slot_bytes  = 0;
    long      slot16      = 0;
    int       max_blocks  = kArMaxBlocks;
    long      my_scratch  = 0;
    long      my_flags    = 0;
    long      my_seq      = 0;
    long      my_stage    = 0;
    long      peer_scratch = 0;
    long      peer_flags  = 0;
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

std::mutex                                       g_rv_mu;
std::map<long long, std::unique_ptr<Rendezvous>> g_rvs;

Rendezvous& rv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[group];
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

void free_inst(NemoArInst* in) {
    if (!in) return;
    if (in->host) {
        nemo_host_free(in->my_scratch);
        nemo_host_free(in->my_flags);
    } else {
        nemo_ipc_free(in->my_scratch);
        nemo_ipc_free(in->my_flags);
    }
    nemo_ipc_free(in->my_seq);
    nemo_ipc_free(in->my_stage);
    in->my_scratch = in->my_flags = in->my_seq = in->my_stage = 0;
}

int build_inst(NemoArInst* in, long long group, int rank, long long max_numel, int host) {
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
            in->my_scratch = nemo_host_alloc(2L * in->slot_bytes);
            in->my_flags   = nemo_host_alloc(flag_bytes);
            in->my_stage   = nemo_ipc_alloc(2L * in->slot_bytes, 0);
        } else {
            in->my_scratch = nemo_ipc_alloc(2L * in->slot_bytes, 1);
            in->my_flags   = nemo_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq = nemo_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_nemochonk] ar_wres_write init failed: %s\n", e.what());
        return RAD_E_DEVICE;
    }

    Rendezvous& rv = rv_for(group);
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
        try { nemo_enable_peer(rv.dev[peer]); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "[libr4d_nemochonk] enable_peer failed: %s\n", e.what());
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
    NemoArInst* in = nullptr;
    int         refs = 0;
};
std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire_inst(const CacheKey& k, NemoArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    NemoArInst* in = new (std::nothrow) NemoArInst();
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

void release_inst(NemoArInst* in) {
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

/* ---------------------------------------------------------------------- device arithmetic */

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float rnd_bf16(float f) {
    return bf_f32(rne_bf16(f));
}
__device__ __forceinline__ float sigm_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float coef_f32(const void* p, int is_bf16, long st, int k) {
    return is_bf16 ? bf_f32(((const uint16_t*)p)[(long)k * st])
                   : ((const float*)p)[(long)k * st];
}

__device__ __forceinline__ int4 fold2_bf16(const int4 a, const int4 b) {
    const uint32_t wa[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
    const uint32_t wb[4] = { (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[k] = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(wa[k]) + bf16w_lo(wb[k])),
                            bf16_hi_rne_nan(bf16w_hi(wa[k]) + bf16w_hi(wb[k])));
    }
    return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

__device__ __forceinline__ void apply_wres_word8(
    const int4 u_sum, bool has_u2, const uint4 u2_pre,
    uint16_t* srow, uint32_t col, uint32_t n, int ns,
    const uint4 (&s_pre)[4], const float (&gamma)[kMaxStreams], const float (&beta)[kMaxStreams])
{
    const uint32_t wa[4] = { (uint32_t)u_sum.x, (uint32_t)u_sum.y,
                             (uint32_t)u_sum.z, (uint32_t)u_sum.w };
    float uv[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = bf_f32((uint16_t)wa[q]);
        uv[2 * q + 1] = bf_f32((uint16_t)(wa[q] >> 16));
    }
    if (has_u2) {
        const uint32_t wb[4] = { u2_pre.x, u2_pre.y, u2_pre.z, u2_pre.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uv[2 * q]     = rnd_bf16(uv[2 * q]     + bf_f32((uint16_t)wb[q]));
            uv[2 * q + 1] = rnd_bf16(uv[2 * q + 1] + bf_f32((uint16_t)(wb[q] >> 16)));
        }
    }
    for (int k = 0; k < ns; ++k) {
        const uint4 in = (k < 4) ? s_pre[k] : *(const uint4*)(srow + (long)k * n + col);
        const uint32_t w[4] = { in.x, in.y, in.z, in.w };
        const float g = gamma[k], b = beta[k];
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float k0 = rnd_bf16(bf_f32((uint16_t)w[q]) * g);
            const float k1 = rnd_bf16(bf_f32((uint16_t)(w[q] >> 16)) * g);
            o[q] = (uint32_t)rne_bf16(k0 + uv[2 * q] * b)
                 | ((uint32_t)rne_bf16(k1 + uv[2 * q + 1] * b) << 16);
        }
        *(uint4*)(srow + (long)k * n + col) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

/* Fast P2P register-preloaded 2-rank AR + wres_write (n = 3072, wpr = 384, rpb = 2 rows/block):
 * 768 threads/block -> each thread owns 1 16B word; preloads u, u2, and s[0..ns-1] BEFORE
 * r4d_ar_word_handshake so all HBM read latency hides behind the PCIe P2P round-trip. */
template <class CH>
__global__ __launch_bounds__(kRegThreads)
void ar_wres_write_2rank_reg_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    uint32_t M, uint32_t n, int ns, uint32_t rpb,
    long u2_ld, long s_ld,
    int w_bf16, long w_st, int r_bf16, long r_st, float mf,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw)
{
    if constexpr (CH::on) r4d_chain_wait();
    r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];

    const uint32_t bk   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wpr  = n >> 3;
    const uint32_t row0 = bk * rpb;

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
    }

    const uint32_t nrow    = (row0 < M) ? ((M - row0 < rpb) ? (M - row0) : rpb) : 0u;
    const uint32_t local_r = tid / wpr;
    const uint32_t q       = tid - local_r * wpr;
    const bool     live    = (local_r < nrow);
    const uint32_t row     = row0 + (live ? local_r : 0u);
    const uint32_t qq      = live ? q : 0u;
    const uint32_t k       = row * wpr + qq;

    int4* const u4 = reinterpret_cast<int4*>(u);
    uint16_t* const srow = S + (long)row * s_ld;

    /* Preload u, optional u2, and up to 4 streams of S BEFORE PCIe handshake. */
    int4 v = live ? u4[k] : make_int4(0, 0, 0, 0);
    uint4 u2_pre = (live && u2) ? *(const uint4*)(u2 + (long)row * u2_ld + 8u * qq)
                                : make_uint4(0u, 0u, 0u, 0u);
    uint4 s_pre[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (live && s < ns) s_pre[s] = *(const uint4*)(srow + (long)s * n + 8u * qq);
        else                s_pre[s] = make_uint4(0u, 0u, 0u, 0u);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            if (live) { ps[k] = v; hh = r4d_archk_u4(v, 4u * k); }
        },
        [&](unsigned int& hh) {
            if (live) { m = ms[k]; hh += r4d_archk_u4(m, 4u * k); }
        });

    if (live) {
        float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
        for (int s = 0; s < kMaxStreams; ++s) {
            beta[s]  = (s < ns) ? s_beta[s]  : 0.0f;
            gamma[s] = (s < ns) ? s_gamma[s] : 0.0f;
        }
        const int4 u_sum = fold2_bf16(v, m);
        apply_wres_word8(u_sum, u2 != nullptr, u2_pre, srow, 8u * qq, n, ns, s_pre, gamma, beta);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* General 2-rank AR + wres_write fallback (host mailbox or arbitrary M / n). */
template <class CH>
__global__ __launch_bounds__(kLoopThreads)
void ar_wres_write_2rank_loop_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    uint32_t M, uint32_t n, int ns,
    long u2_ld, long s_ld,
    int w_bf16, long w_st, int r_bf16, long r_st, float mf,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, long stage)
{
    if constexpr (CH::on) r4d_chain_wait();
    r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];

    const uint32_t bk  = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t total_words = M * wpr;

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4*       ms = my_base   + (size_t)s_slot * slot_stride16;
    const long        md = r4d_archk_md(stage, my_base);

    const uint32_t k0 = (uint32_t)(((uint64_t)bk * total_words) / nbw);
    const uint32_t k1 = (uint32_t)(((uint64_t)(bk + 1u) * total_words) / nbw);
    int4* const u4 = reinterpret_cast<int4*>(u);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads) {
                const int4 v = u4[k];
                ps[k] = v;
                hh += r4d_archk_u4(v, 4u * k);
            }
        },
        [&](unsigned int& hh) {
            if (md) {
                int4* const dst = reinterpret_cast<int4*>(stage + (size_t)s_slot * slot_stride16 * 16);
                for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads) {
                    const int4 m = ms[k];
                    dst[k] = m;
                    hh += r4d_archk_u4(m, 4u * k);
                }
            } else {
                for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads)
                    hh += r4d_archk_u4(ms[k], 4u * k);
            }
        });

    const int4* const msrc = md ? reinterpret_cast<const int4*>(stage + (size_t)s_slot * slot_stride16 * 16) : ms;
    float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
    for (int s = 0; s < kMaxStreams; ++s) {
        beta[s]  = (s < ns) ? s_beta[s]  : 0.0f;
        gamma[s] = (s < ns) ? s_gamma[s] : 0.0f;
    }
    for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads) {
        const uint32_t row = k / wpr;
        const uint32_t qq  = k - row * wpr;
        const int4 u_sum = fold2_bf16(u4[k], msrc[k]);
        uint16_t* const srow = S + (long)row * s_ld;
        const uint4 u2_pre = u2 ? *(const uint4*)(u2 + (long)row * u2_ld + 8u * qq)
                                : make_uint4(0u, 0u, 0u, 0u);
        uint4 s_pre[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < ns) s_pre[s] = *(const uint4*)(srow + (long)s * n + 8u * qq);
            else        s_pre[s] = make_uint4(0u, 0u, 0u, 0u);
        }
        apply_wres_word8(u_sum, u2 != nullptr, u2_pre, srow, 8u * qq, n, ns, s_pre, gamma, beta);
    }

    if constexpr (CH::on) r4d_chain_done();
}

int coef_ok(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (long)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_wres_write_init(const RadParam* p, int n_p,
                                               int rank, int world_size, void** out_inst) {
    if (!out_inst) return RAD_E_INVAL;
    const long long world = pgeti_hi(p, n_p, "world_size", world_size);
    const long long max_m = pgeti_hi(p, n_p, "M", 0);
    const long long n     = pgeti_hi(p, n_p, "n", 0);
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    const int       host  = (pgeti_hi(p, n_p, "p2p", 1) == 0) ? 1 : 0;
    if (world != 2 || world_size != 2 || rank < 0 || rank >= 2 || max_m <= 0 || n <= 0)
        return RAD_E_UNSUPPORTED;

    const long long max_numel = max_m * n;
    NemoArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, rank, max_numel, host }, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_ar_wres_write_fini(void* inst) {
    release_inst(static_cast<NemoArInst*>(inst));
}

extern "C" int r4d_rad_nemo_ar_wres_write(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);

    const RadTensor* tu  = r4d_opt(a, 0);
    const RadTensor* tu2 = r4d_opt(a, 1);
    const RadTensor* twl = r4d_opt(a, 2);
    const RadTensor* trl = r4d_opt(a, 3);
    const RadTensor* ts  = r4d_opt(a, 4);
    if (!tu || !twl || !trl || !ts || !tu->data || !twl->data || !trl->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 ||
        (tu2 && tu2->data && tu2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t = (long)tu->shape[0];
    const long M   = std::min<long>(M_t, (long)r4d_geti_or(a, "M", M_t));
    const long n   = (long)r4d_geti_or(a, "n", (long)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);

    if (M < 1 || n < 8 || (n & 7) != 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    if (M * n > in->max_numel) return R4D_NO(RAD_E_SHAPE);
    /* u must be unpitched contiguous [M, n] for 16B P2P word exchange. */
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (long)ts->shape[1] < (long)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    long u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (long)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (long)tu2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0; long w_st = 1, r_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    int4*       const pb = reinterpret_cast<int4*>(in->peer_scratch);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq = reinterpret_cast<unsigned int*>(in->my_seq);

    /* Fast P2P register-preloaded path when P2P is active, n/8 divides kRegThreads, and blocks fit. */
    const uint32_t wpr = (uint32_t)(n >> 3);
    const uint32_t rpb = (wpr > 0 && wpr <= kRegThreads) ? (kRegThreads / wpr) : 0u;
    const uint32_t reg_blocks = (rpb > 0u) ? (((uint32_t)M + rpb - 1u) / rpb) : 0u;
    if (!in->host && rpb > 0u && reg_blocks >= 1u && reg_blocks <= (uint32_t)in->max_blocks) {
        const uint32_t blk_t = rpb * wpr;
        if (ch)
            return R4D_EMIT(st, (ar_wres_write_2rank_reg_kernel<r4dchain>),
                            dim3(reg_blocks), dim3(blk_t), 0,
                            (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                            (uint32_t)M, (uint32_t)n, ns, rpb, u2_ld, (long)ts->stride[0],
                            w_bf16, w_st, r_bf16, r_st, mf,
                            pb, mb, pf, mfl, sq, (int)in->slot16, reg_blocks);
        return R4D_EMIT(st, (ar_wres_write_2rank_reg_kernel<R4dUnchained>),
                        dim3(reg_blocks), dim3(blk_t), 0,
                        (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                        (uint32_t)M, (uint32_t)n, ns, rpb, u2_ld, (long)ts->stride[0],
                        w_bf16, w_st, r_bf16, r_st, mf,
                        pb, mb, pf, mfl, sq, (int)in->slot16, reg_blocks);
    }

    const uint32_t total_w = (uint32_t)(M * wpr);
    uint32_t nbw = (total_w + kLoopThreads - 1u) / kLoopThreads;
    if (nbw < 1u) nbw = 1u;
    if (nbw > (uint32_t)in->max_blocks) nbw = (uint32_t)in->max_blocks;
    if (ch)
        return R4D_EMIT(st, (ar_wres_write_2rank_loop_kernel<r4dchain>),
                        dim3(nbw), dim3(kLoopThreads), 0,
                        (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                        (uint32_t)M, (uint32_t)n, ns, u2_ld, (long)ts->stride[0],
                        w_bf16, w_st, r_bf16, r_st, mf,
                        pb, mb, pf, mfl, sq, (int)in->slot16, nbw, in->my_stage);
    return R4D_EMIT(st, (ar_wres_write_2rank_loop_kernel<R4dUnchained>),
                    dim3(nbw), dim3(kLoopThreads), 0,
                    (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                    (uint32_t)M, (uint32_t)n, ns, u2_ld, (long)ts->stride[0],
                    w_bf16, w_st, r_bf16, r_st, mf,
                    pb, mb, pf, mfl, sq, (int)in->slot16, nbw, in->my_stage);
}
