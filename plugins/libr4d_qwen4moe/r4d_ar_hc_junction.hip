// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
// r4d_ar_hc_junction.hip -- TP2 exact-wire (wire=0) chained 100% lossless BF16 HyperConn
// write-read junctions:
//   - ar_hc_write_read        (2-rank exact AR -> hc_write -> fast chained BF16 hc_read)
//   - ar_gather_hc_write_read (moe_gather -> 2-rank exact AR -> hc_write -> fast chained BF16 hc_read)
//
// Both P2P (device.p2p == 1) and pinned-host mailbox (device.p2p == 0) transports are supported.
// P2P uses the fast register-preloaded word handshake (r4d_ar_link_wake + preloaded h/inj +
// r4d_ar_word_handshake) when n <= 2048 and hc <= 4, with zero dynamic LDS and zero norm overhead.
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
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gdn_wmma.h"
#include "r4d_hc_common.h"
#include "r4d_plugin.h"

namespace {

using namespace r4d_hc;

constexpr int  kArMaxBlocks = 64; /* covers M <= 64 */
constexpr long kWakeBytes   = 64;

inline long align16(long v) { return (v + 15L) & ~15L; }
inline long seq_words(long nbw) { return 2L * nbw + 32L; }

#define Q4_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

long q4_ipc_alloc(long size, int finegrained) {
    void* p = nullptr;
    if (finegrained) Q4_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             Q4_HIPOK(hipMalloc(&p, size));
    Q4_HIPOK(hipMemset(p, 0, size));
    Q4_HIPOK(hipStreamSynchronize(nullptr));
    return (long)(uintptr_t)p;
}

void q4_ipc_free(long p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

long q4_host_alloc(long size) {
    void* p = nullptr;
    Q4_HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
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

void q4_host_free(long p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

void q4_enable_peer(int peer) {
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
    if (e != hipSuccess)
        throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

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

struct Q4ArInst {
    int       rank = 0, world = 2, host = 0;
    long long group = 0;
    long      my_scratch = 0, my_flags = 0, my_seq = 0, my_stage = 0;
    long      peer_scratch = 0, peer_flags = 0;
    long      slot_bytes = 0, slot16 = 0, max_numel = 0;
    int       max_blocks = kArMaxBlocks;
};

void free_inst(Q4ArInst* in) {
    if (!in) return;
    if (in->host) {
        q4_host_free(in->my_scratch);
        q4_host_free(in->my_flags);
    } else {
        q4_ipc_free(in->my_scratch);
        q4_ipc_free(in->my_flags);
    }
    q4_ipc_free(in->my_seq);
    q4_ipc_free(in->my_stage);
    in->my_scratch = in->my_flags = in->my_seq = in->my_stage = 0;
}

int build_inst(Q4ArInst* in, long long group, int rank, long long max_numel, int host) {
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
            in->my_scratch = q4_host_alloc(2L * in->slot_bytes);
            in->my_flags   = q4_host_alloc(flag_bytes);
            in->my_stage   = q4_ipc_alloc(2L * in->slot_bytes, 0);
        } else {
            in->my_scratch = q4_ipc_alloc(2L * in->slot_bytes, 1);
            in->my_flags   = q4_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq = q4_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[r4d_qwen4moe] ar init failed: %s\n", e.what());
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
        try { q4_enable_peer(rv.dev[peer]); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "[r4d_qwen4moe] enable_peer failed: %s\n", e.what());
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
    CacheKey  key;
    Q4ArInst* in   = nullptr;
    int       refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire_inst(const CacheKey& k, Q4ArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    Q4ArInst* in = new (std::nothrow) Q4ArInst();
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

void release_inst(Q4ArInst* in) {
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

/* ---------------------------------------------------------------------- device fold & gather */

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

template <bool F32W>
__device__ __forceinline__ float ar_load_ew(const void* ew, uint64_t idx) {
    if constexpr (F32W) return ((const float*)ew)[idx];
    else return bf2f(((const uint16_t*)ew)[idx]);
}

template <bool F32W>
__device__ __forceinline__ float ar_gather_mac(float wj, float x, float acc) {
    if constexpr (F32W) return fmaf(wj, x, acc);
    else return acc + wj * x;
}

struct ArGatherDesc {
    const uint16_t* ye;
    const void*     ew;
    const int32_t*  sorted;
    const uint16_t* sh;
    const uint16_t* sg;
    uint64_t        ye_ld;
    uint64_t        ew_ld;
    uint64_t        sh_ld;
    uint64_t        sg_ld;
    uint32_t        top_k;
    int32_t         sig;
};
static_assert(sizeof(ArGatherDesc) == 9 * 8 + 2 * 4, "ArGatherDesc carries no padding");

template <bool F32W>
__device__ __forceinline__ int4 ar_gather_word8(
    const ArGatherDesc& gd, const int32_t* s_i, const float* s_w,
    const uint16_t* __restrict__ sh_row, float gate, uint32_t q) {
    const uint32_t c = 8u * q;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    constexpr uint32_t kU = 4;
    for (uint32_t j0 = 0; j0 < gd.top_k; j0 += kU) {
        uint4 v[kU];
        int32_t ii[kU];
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            ii[u] = (j0 + u < gd.top_k) ? s_i[j0 + u] : -1;
            const uint64_t r = (uint64_t)(ii[u] < 0 ? 0 : ii[u]);
            v[u] = *(const uint4*)(gd.ye + r * gd.ye_ld + c);
        }
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            if (ii[u] < 0) continue;
            const float wj = s_w[j0 + u];
            float ev[8];
            unpack8(v[u], ev);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = ar_gather_mac<F32W>(wj, ev[e], acc[e]);
        }
    }
    uint16_t o[8];
    if (sh_row) {
        float sv[8];
        unpack8(*(const uint4*)(sh_row + c), sv);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t g = f32_to_bf16(acc[e]);
            const uint16_t p = f32_to_bf16(sv[e] * gate);
            o[e] = f32_to_bf16(bf2f(p) + bf2f(g));
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = f32_to_bf16(acc[e]);
    }
    const uint4 pk = pack8(o);
    return make_int4((int)pk.x, (int)pk.y, (int)pk.z, (int)pk.w);
}

/* Fast P2P register-preloaded 2-rank AR (+ optional MoE gather) + hc_write (n <= 2048, hc <= 4):
 * packs up to 4 rows per 1024-thread block (matching stock tAr block counts: 1 block at M<=4,
 * 2 blocks at M=8, 8 blocks at M=32) so PCIe handshakes drop 4x while every thread still owns one
 * 16B word with h[0..hc-1] and inj preloaded ahead of r4d_ar_word_handshake. */
constexpr uint32_t kArRegMaxRows = 4;

template <bool GATHER, bool F32W>
__device__ __forceinline__ void ar_hc_write_2rank_reg_body(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ inj_in,
    uint16_t* __restrict__ h, uint32_t M, uint32_t n, uint32_t hc, uint32_t rpb,
    uint64_t inj_ld, uint64_t h_ld,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, int slot_stride16,
    unsigned int nbw, ArGatherDesc gd) {
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float        s_inj[kArRegMaxRows * 4];
    __shared__ int32_t      s_i[GATHER ? (kArRegMaxRows * kHcGatherMaxK) : 1];
    __shared__ float        s_w[GATHER ? (kArRegMaxRows * kHcGatherMaxK) : 1];
    __shared__ float        s_g[GATHER ? kArRegMaxRows : 1];

    const uint32_t bk   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nt   = blockDim.x;
    const uint32_t wpr  = n >> 3;
    const uint32_t row0 = bk * rpb;
    if (row0 >= M) return;
    const uint32_t nrow = (M - row0 < rpb) ? (M - row0) : rpb;

    const uint32_t local_r = tid / wpr;
    const uint32_t q       = tid - local_r * wpr;
    const bool     live    = (local_r < nrow);
    const uint32_t lr_ok   = live ? local_r : 0u;
    const uint32_t row     = row0 + lr_ok;
    const uint32_t qq      = live ? q : 0u;
    const uint32_t k       = row * wpr + qq;

    int4* const y4 = reinterpret_cast<int4*>(y);
    uint16_t* __restrict__ hr = h + (uint64_t)row * h_ld;

    /* Preload inj, y (non-gather), and all hc streams of h before the PCIe handshake. */
    if (tid < nrow * hc) {
        const uint32_t rr = tid / hc;
        const uint32_t ss = tid - rr * hc;
        s_inj[rr * 4u + ss] = bf2f(inj_in[(uint64_t)(row0 + rr) * inj_ld + ss]);
    }
    int4 v = make_int4(0, 0, 0, 0);
    if constexpr (!GATHER) v = y4[k];
    uint4 h_pre[4];
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        if (s < hc) h_pre[s] = *(const uint4*)(hr + (uint64_t)s * n + 8u * qq);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base + (size_t)s_slot * slot_stride16;

    if constexpr (GATHER) {
        const uint32_t K = gd.top_k;
        const uint32_t nk = nrow * K;
        for (uint32_t j = tid; j < nk; j += nt) s_i[j] = -1;
        r4d_lds_barrier();
        const int32_t lo = (int32_t)(row0 * K);
        const int32_t hi = lo + (int32_t)nk;
        const uint32_t total = M * K;
        for (uint32_t idx = tid; idx < total; idx += nt) {
            const int32_t f = gd.sorted[idx];
            if (f >= lo && f < hi) s_i[f - lo] = (int32_t)idx;
        }
        for (uint32_t j = tid; j < nk; j += nt) {
            const uint32_t rr = j / K;
            const uint32_t jj = j - rr * K;
            s_w[j] = ar_load_ew<F32W>(gd.ew, (uint64_t)(row0 + rr) * gd.ew_ld + jj);
        }
        if (gd.sh && gd.sg && tid < nrow) {
            const float v0 = bf2f(gd.sg[(uint64_t)(row0 + tid) * gd.sg_ld]);
            s_g[tid] = gd.sig ? sigmoid(v0) : v0;
        }
        r4d_lds_barrier();
        if (live) {
            const uint16_t* __restrict__ sh_row =
                (gd.sh && gd.sg) ? (gd.sh + (uint64_t)row * gd.sh_ld) : nullptr;
            const float gate = (gd.sh && gd.sg) ? s_g[lr_ok] : 0.0f;
            v = ar_gather_word8<F32W>(gd, s_i + lr_ok * K, s_w + lr_ok * K, sh_row, gate, qq);
        }
    }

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
        const int4 sum = fold2_bf16(v, m);
        y4[k] = sum;
        float yf[8];
        unpack8(make_uint4((uint32_t)sum.x, (uint32_t)sum.y, (uint32_t)sum.z, (uint32_t)sum.w), yf);
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            if (s >= hc) break;
            const float p = s_inj[lr_ok * 4u + s];
            float hf[8];
            unpack8(h_pre[s], hf);
            uint16_t b[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) b[e] = f2bf(hf[e] + p * yf[e]);
            *(uint4*)(hr + (uint64_t)s * n + 8u * qq) = pack8(b);
        }
    }
}

template <bool GATHER, bool F32W, class CH>
__global__ __launch_bounds__(1024) void ar_hc_write_2rank_reg_kernel(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ inj_in,
    uint16_t* __restrict__ h, uint32_t M, uint32_t n, uint32_t hc, uint32_t rpb,
    uint64_t inj_ld, uint64_t h_ld,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, int slot_stride16,
    unsigned int nbw, ArGatherDesc gd) {
    if constexpr (CH::on) R4D_CHAIN_PREWAIT_FLUSH();
    r4d_ar_link_wake(peer_flags, nbw);
    if constexpr (CH::on) r4d_chain_wait();
    ar_hc_write_2rank_reg_body<GATHER, F32W>(
        y, inj_in, h, M, n, hc, rpb, inj_ld, h_ld,
        peer_base, my_base, peer_flags, my_flags, seq_ctrs, slot_stride16, nbw, gd);
    if constexpr (CH::on) r4d_chain_done();
}

/* General 2-rank AR (+ optional MoE gather) + hc_write for host-mailbox (stage != 0) or wide
 * n > 2048 / hc > 4: zero dynamic LDS, zero norm stage, exact BF16 fold + hc_write. */
template <bool GATHER, bool F32W>
__device__ __forceinline__ void ar_hc_write_2rank_loop_body(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ inj_in,
    uint16_t* __restrict__ h, uint32_t M, uint32_t n, uint32_t hc,
    uint64_t inj_ld, uint64_t h_ld,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, int slot_stride16,
    unsigned int nbw, long stage, ArGatherDesc gd) {
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float        s_inj[8];
    __shared__ int32_t      s_i[GATHER ? kHcGatherMaxK : 1];
    __shared__ float        s_w[GATHER ? kHcGatherMaxK : 1];

    const uint32_t bk  = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t row = bk;
    const uint32_t k0  = row * wpr;
    const uint32_t k1  = k0 + wpr;

    int4* const y4 = reinterpret_cast<int4*>(y);
    if (tid < hc) s_inj[tid] = bf2f(inj_in[(uint64_t)row * inj_ld + tid]);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4*       ms = my_base + (size_t)s_slot * slot_stride16;
    const long        md = r4d_archk_md(stage, my_base);

    float gate = 0.0f;
    const uint16_t* __restrict__ sh_row = nullptr;
    if constexpr (GATHER) {
        for (uint32_t j = tid; j < gd.top_k; j += kHcThreads) s_i[j] = -1;
        __syncthreads();
        const int32_t lo = (int32_t)(row * gd.top_k);
        const int32_t hi = lo + (int32_t)gd.top_k;
        const uint32_t total = M * gd.top_k;
        for (uint32_t idx = tid; idx < total; idx += kHcThreads) {
            const int32_t f = gd.sorted[idx];
            if (f >= lo && f < hi) s_i[f - lo] = (int32_t)idx;
        }
        for (uint32_t j = tid; j < gd.top_k; j += kHcThreads)
            s_w[j] = ar_load_ew<F32W>(gd.ew, (uint64_t)row * gd.ew_ld + j);
        __syncthreads();
        if (gd.sh && gd.sg) {
            sh_row = gd.sh + (uint64_t)row * gd.sh_ld;
            const float v0 = bf2f(gd.sg[(uint64_t)row * gd.sg_ld]);
            gate = gd.sig ? sigmoid(v0) : v0;
        }
    }

    unsigned int hck = 0u;
    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        int4 v;
        if constexpr (GATHER) {
            v = ar_gather_word8<F32W>(gd, s_i, s_w, sh_row, gate, q);
            y4[k0 + q] = v;
        } else {
            v = y4[k0 + q];
        }
        const uint32_t k = k0 + q;
        ps[k] = v;
        hck += r4d_archk_u4(v, 4u * k);
    }

    r4d_archk_put(hck, peer_flags, nbw, s_slot, bk, sq);
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        __hip_atomic_store(&peer_flags[bk], sq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        unsigned long long z = 0, t0 = 0ull;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[bk], __ATOMIC_ACQUIRE,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            if (++z > R4D_AR_SPIN_MAX || r4d_ar_spin_late(z, t0)) __builtin_trap();
        }
    }
    __syncthreads();
    r4d_archk_wait(my_flags, nbw, s_slot, bk, sq, [&](unsigned int& hsum) {
        for (uint32_t k = k0 + tid; k < k1; k += kHcThreads) {
            hsum += r4d_archk_u4(r4d_archk_keep(&ms[k], md), 4u * k);
        }
    });
    ms = r4d_archk_moved(ms, md);

    uint16_t* __restrict__ hr = h + (uint64_t)row * h_ld;
    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        const uint32_t k = k0 + q;
        const int4 sum = fold2_bf16(y4[k], ms[k]);
        y4[k] = sum;
        float yf[8];
        unpack8(make_uint4((uint32_t)sum.x, (uint32_t)sum.y, (uint32_t)sum.z, (uint32_t)sum.w), yf);
        for (uint32_t s = 0; s < hc; ++s) {
            const float p = s_inj[s];
            float hf[8];
            unpack8(*(const uint4*)(hr + (uint64_t)s * n + 8u * q), hf);
            uint16_t b[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) b[e] = f2bf(hf[e] + p * yf[e]);
            *(uint4*)(hr + (uint64_t)s * n + 8u * q) = pack8(b);
        }
    }
}

template <bool GATHER, bool F32W, class CH>
__global__ __launch_bounds__(kHcThreads) void ar_hc_write_2rank_loop_kernel(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ inj_in,
    uint16_t* __restrict__ h, uint32_t M, uint32_t n, uint32_t hc,
    uint64_t inj_ld, uint64_t h_ld,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, int slot_stride16,
    unsigned int nbw, long stage, ArGatherDesc gd) {
    if constexpr (CH::on) r4d_chain_wait();
    ar_hc_write_2rank_loop_body<GATHER, F32W>(
        y, inj_in, h, M, n, hc, inj_ld, h_ld,
        peer_base, my_base, peer_flags, my_flags, seq_ctrs, slot_stride16, nbw, stage, gd);
    if constexpr (CH::on) r4d_chain_done();
}

int ar_init_common(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    if (world != 2) return RAD_E_SHAPE;
    if (pgeti_hi(p, n_p, "world_size", world) != world) return RAD_E_SHAPE;
    if (pgeti_hi(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    long long M = pgeti_hi(p, n_p, "M", 0);
    if (M > (long long)kHcMaxRows) M = (long long)kHcMaxRows;
    const long long n = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_INVAL;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    Q4ArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, rank, M * n, host }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

}  // namespace

/* ---------------------------------------------------------------------- public entry points */

extern "C" int r4d_rad_q4_ar_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init_common(p, n_p, rank, world, 0, out);
}

extern "C" int r4d_rad_q4_ar_host_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_init_common(p, n_p, rank, world, 1, out);
}

extern "C" void r4d_rad_q4_ar_fini(void* instance) {
    release_inst((Q4ArInst*)instance);
}

extern "C" int r4d_rad_ar_hc_write_read(const RadArgs* a, RadStream s) {
    const Q4ArInst* in = (const Q4ArInst*)(a ? a->instance : nullptr);
    if (!in || in->world != 2) return R4D_NO(RAD_E_STATE);
    if (r4d_geti_or(a, "wire", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* y      = r4d_opt(a, 0);
    const RadTensor* inj_in = r4d_opt(a, 1);
    const RadTensor* h      = r4d_opt(a, 2);
    if (!y || !inj_in || !h) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(y) || !is_bf16(inj_in) || !is_bf16(h)) return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, mi = 0, mh = 0;
    const long long y_ld   = r4d_rows_pitch(y, n, &M);
    const long long inj_ld = r4d_rows_pitch(inj_in, hc, &mi);
    const long long h_ld   = r4d_rows_pitch(h, hc * n, &mh);
    if (y_ld < 0 || inj_ld < 0 || h_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (y_ld != n) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > (long long)kHcMaxRows || M > in->max_blocks || mi != M || mh != M)
        return R4D_NO(RAD_E_SHAPE);
    if (M * n > in->max_numel || (M * n / 8) > in->slot16) return R4D_NO(RAD_E_SHAPE);
    if (!vec16_ok(y->data, (uint64_t)y_ld) || !vec16_ok(h->data, (uint64_t)h_ld))
        return R4D_NO(RAD_E_ALIGN);

    ArGatherDesc gd{};
    std::memset(&gd, 0, sizeof(gd));

    const bool chain   = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t wpr = (uint32_t)(n >> 3);
    const bool use_reg = (in->my_stage == 0) && (wpr <= kHcThreads) && (hc <= 4);
    int rc1 = RAD_OK;
    if (use_reg) {
        uint32_t rpb = 1024u / wpr;
        if (rpb > kArRegMaxRows) rpb = kArRegMaxRows;
        if (rpb > (uint32_t)M)   rpb = (uint32_t)M;
        if (rpb < 1u)            rpb = 1u;
        const uint32_t nt = ((rpb * wpr + 31u) / 32u) * 32u;
        const dim3 grid(((uint32_t)M + rpb - 1u) / rpb);
#define EMIT_AR_REG(C_)                                                                           \
    R4D_EMIT(s, (ar_hc_write_2rank_reg_kernel<false, false, C_>), grid, dim3(nt), 0,              \
             (uint16_t*)y->data, (const uint16_t*)inj_in->data, (uint16_t*)h->data,               \
             (uint32_t)M, (uint32_t)n, (uint32_t)hc, rpb, (uint64_t)inj_ld, (uint64_t)h_ld,       \
             (int4*)(uintptr_t)in->peer_scratch, (const int4*)(uintptr_t)in->my_scratch,          \
             (unsigned int*)(uintptr_t)in->peer_flags, (unsigned int*)(uintptr_t)in->my_flags,    \
             (unsigned int*)(uintptr_t)in->my_seq, (int)in->slot16,                               \
             (unsigned int)in->max_blocks, gd)
        rc1 = chain ? EMIT_AR_REG(r4dchain) : EMIT_AR_REG(R4dUnchained);
#undef EMIT_AR_REG
    } else {
        const dim3 grid((uint32_t)M);
#define EMIT_AR_LOOP(C_)                                                                          \
    R4D_EMIT(s, (ar_hc_write_2rank_loop_kernel<false, false, C_>), grid, dim3(kHcThreads), 0,     \
             (uint16_t*)y->data, (const uint16_t*)inj_in->data, (uint16_t*)h->data,               \
             (uint32_t)M, (uint32_t)n, (uint32_t)hc, (uint64_t)inj_ld, (uint64_t)h_ld,            \
             (int4*)(uintptr_t)in->peer_scratch, (const int4*)(uintptr_t)in->my_scratch,          \
             (unsigned int*)(uintptr_t)in->peer_flags, (unsigned int*)(uintptr_t)in->my_flags,    \
             (unsigned int*)(uintptr_t)in->my_seq, (int)in->slot16,                               \
             (unsigned int)in->max_blocks, in->my_stage, gd)
        rc1 = chain ? EMIT_AR_LOOP(r4dchain) : EMIT_AR_LOOP(R4dUnchained);
#undef EMIT_AR_LOOP
    }
    if (rc1 != RAD_OK) return rc1;
    return hc_read_bf16_exec(a, 3, h, nullptr, s);
}

extern "C" int r4d_rad_ar_gather_hc_write_read(const RadArgs* a, RadStream s) {
    const Q4ArInst* in = (const Q4ArInst*)(a ? a->instance : nullptr);
    if (!in || in->world != 2) return R4D_NO(RAD_E_STATE);
    if (r4d_geti_or(a, "wire", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* ye     = r4d_opt(a, 0);
    const RadTensor* ew     = r4d_opt(a, 1);
    const RadTensor* sorted = r4d_opt(a, 2);
    const RadTensor* sh     = r4d_opt(a, 3);
    const RadTensor* sg     = r4d_opt(a, 4);
    const RadTensor* y      = r4d_opt(a, 5);
    const RadTensor* inj_in = r4d_opt(a, 6);
    const RadTensor* h      = r4d_opt(a, 7);

    if (!ye || !ew || !sorted || !y || !inj_in || !h) return R4D_NO(RAD_E_INVAL);
    if ((sh != nullptr) != (sg != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(ye) || !is_bf16(y) || !is_bf16(inj_in) || !is_bf16(h)) return R4D_NO(RAD_E_DTYPE);
    if (sorted->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    if (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (sh && (!is_bf16(sh) || !is_bf16(sg))) return R4D_NO(RAD_E_DTYPE);

    const long long n     = r4d_geti_or(a, "n", 0);
    const long long hc    = r4d_geti_or(a, "hc", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8 ||
        top_k < 1 || top_k > (long long)kHcGatherMaxK)
        return R4D_NO(RAD_E_SHAPE);

    const char* act = r4d_gets(a, "act");
    int sig = 0;
    if (act && act[0]) {
        if (std::strcmp(act, "sigmoid") == 0) sig = 1;
        else if (std::strcmp(act, "none") == 0) sig = 0;
        else return R4D_NO(RAD_E_INVAL);
    }

    long long M = 0, mye = 0, my = 0, mi = 0, mh = 0;
    const long long ew_ld  = r4d_rows_pitch(ew, top_k, &M);
    const long long ye_ld  = r4d_rows_pitch(ye, n, &mye);
    const long long y_ld   = r4d_rows_pitch(y, n, &my);
    const long long inj_ld = r4d_rows_pitch(inj_in, hc, &mi);
    const long long h_ld   = r4d_rows_pitch(h, hc * n, &mh);
    if (ew_ld < 0 || ye_ld < 0 || y_ld < 0 || inj_ld < 0 || h_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (y_ld != n) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > (long long)kHcMaxRows || M > in->max_blocks ||
        my != M || mi != M || mh != M || mye < M * top_k)
        return R4D_NO(RAD_E_SHAPE);
    if (M * n > in->max_numel || (M * n / 8) > in->slot16) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(sorted) < M * top_k || !r4d_contig(sorted)) return R4D_NO(RAD_E_SHAPE);

    long long sh_ld = 0, sg_ld = 0;
    if (sh) {
        long long msh = 0;
        sh_ld = r4d_rows_pitch(sh, n, &msh);
        if (sh_ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (msh != M) return R4D_NO(RAD_E_SHAPE);
        if (!vec16_ok(sh->data, (uint64_t)sh_ld)) return R4D_NO(RAD_E_ALIGN);
        if (sg->rank == 1 && sg->shape[0] == M) sg_ld = sg->stride[0];
        else if (sg->rank == 2 && sg->shape[0] == M && sg->shape[1] == 1) sg_ld = sg->stride[0];
        else return R4D_NO(RAD_E_SHAPE);
        if (sg_ld < 1) return R4D_NO(RAD_E_STRIDE);
    }

    if (!vec16_ok(ye->data, (uint64_t)ye_ld) || !vec16_ok(y->data, (uint64_t)y_ld) ||
        !vec16_ok(h->data, (uint64_t)h_ld))
        return R4D_NO(RAD_E_ALIGN);

    ArGatherDesc gd{};
    std::memset(&gd, 0, sizeof(gd));
    gd.ye     = (const uint16_t*)ye->data;
    gd.ew     = ew->data;
    gd.sorted = (const int32_t*)sorted->data;
    gd.sh     = sh ? (const uint16_t*)sh->data : nullptr;
    gd.sg     = sg ? (const uint16_t*)sg->data : nullptr;
    gd.ye_ld  = (uint64_t)ye_ld;
    gd.ew_ld  = (uint64_t)ew_ld;
    gd.sh_ld  = (uint64_t)sh_ld;
    gd.sg_ld  = (uint64_t)sg_ld;
    gd.top_k  = (uint32_t)top_k;
    gd.sig    = sig;

    const bool chain   = r4d_geti_or(a, "chain", 0) != 0;
    const bool f32_w   = (ew->dtype == RAD_F32);
    const uint32_t wpr = (uint32_t)(n >> 3);
    const bool use_reg = (in->my_stage == 0) && (wpr <= kHcThreads) && (hc <= 4);
    int rc1 = RAD_OK;
    if (use_reg) {
        uint32_t rpb = 1024u / wpr;
        if (rpb > kArRegMaxRows) rpb = kArRegMaxRows;
        if (rpb > (uint32_t)M)   rpb = (uint32_t)M;
        if (rpb < 1u)            rpb = 1u;
        const uint32_t nt = ((rpb * wpr + 31u) / 32u) * 32u;
        const dim3 grid(((uint32_t)M + rpb - 1u) / rpb);
#define EMIT_ARG_REG(F_, C_)                                                                      \
    R4D_EMIT(s, (ar_hc_write_2rank_reg_kernel<true, F_, C_>), grid, dim3(nt), 0,                  \
             (uint16_t*)y->data, (const uint16_t*)inj_in->data, (uint16_t*)h->data,               \
             (uint32_t)M, (uint32_t)n, (uint32_t)hc, rpb, (uint64_t)inj_ld, (uint64_t)h_ld,       \
             (int4*)(uintptr_t)in->peer_scratch, (const int4*)(uintptr_t)in->my_scratch,          \
             (unsigned int*)(uintptr_t)in->peer_flags, (unsigned int*)(uintptr_t)in->my_flags,    \
             (unsigned int*)(uintptr_t)in->my_seq, (int)in->slot16,                               \
             (unsigned int)in->max_blocks, gd)
        rc1 = chain
            ? (f32_w ? EMIT_ARG_REG(true, r4dchain) : EMIT_ARG_REG(false, r4dchain))
            : (f32_w ? EMIT_ARG_REG(true, R4dUnchained) : EMIT_ARG_REG(false, R4dUnchained));
#undef EMIT_ARG_REG
    } else {
        const dim3 grid((uint32_t)M);
#define EMIT_ARG_LOOP(F_, C_)                                                                     \
    R4D_EMIT(s, (ar_hc_write_2rank_loop_kernel<true, F_, C_>), grid, dim3(kHcThreads), 0,         \
             (uint16_t*)y->data, (const uint16_t*)inj_in->data, (uint16_t*)h->data,               \
             (uint32_t)M, (uint32_t)n, (uint32_t)hc, (uint64_t)inj_ld, (uint64_t)h_ld,            \
             (int4*)(uintptr_t)in->peer_scratch, (const int4*)(uintptr_t)in->my_scratch,          \
             (unsigned int*)(uintptr_t)in->peer_flags, (unsigned int*)(uintptr_t)in->my_flags,    \
             (unsigned int*)(uintptr_t)in->my_seq, (int)in->slot16,                               \
             (unsigned int)in->max_blocks, in->my_stage, gd)
        rc1 = chain
            ? (f32_w ? EMIT_ARG_LOOP(true, r4dchain) : EMIT_ARG_LOOP(false, r4dchain))
            : (f32_w ? EMIT_ARG_LOOP(true, R4dUnchained) : EMIT_ARG_LOOP(false, R4dUnchained));
#undef EMIT_ARG_LOOP
    }
    if (rc1 != RAD_OK) return rc1;
    return hc_read_bf16_exec(a, 8, h, nullptr, s);
}
