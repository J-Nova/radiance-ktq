// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_ar_sandwich.hip -- chained TP2 and TP4 collective all-reduce + Gemma 4 sandwich-norm
 * kernels for RDNA 4 (gfx1201):
 *   1. g4_ar_sandwich_rmsnorm (op "ar_sandwich_rmsnorm", world_size=2 and world_size=4):
 *      Exact BF16 AR (updating x in place) + optional [post-norm + residual add + scalar] +
 *      next pre-RMSNorm -> bf16 y. Zero dead q8/s8 writes. Chained across M=1..64 at both
 *      THR=256 and THR=512; chunks M > 128 in bounded scratch.
 *   2. g4_ar_sandwich_rmsnorm_rot (op "g4_ar_sandwich_rmsnorm_rot", world_size=2 and world_size=4):
 *      Exact BF16 AR + sandwich RMSNorm + 1..4 plane suh + FWHT128 FP16 rotation in one launch.
 *   3. g4_ar_rmsnorm_quant_i8_4rank (op "ar_rmsnorm_quant_i8", world_size=4, M=1..4):
 *      Chained one-shot 4-rank exact AR + sandwich norm + per-row w4a8 fragment-order int8 quant
 *      (eliminates TP4 M=1..4 wide chain breaks).
 *
 * Supports both fine-grained P2P BAR VRAM (RAD_FACT_P2P=1, releasing link_gate early with
 * RAD_LINK_ENDED) and coherent pinned host-mailbox twins (RAD_FACT_P2P=0, returning RAD_OK).
 * Must compile with -ffp-contract=off so all ranks produce bit-identical sums.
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
#include <type_traits>
#include <vector>

#include "r4d_ar_seq.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int      kG4ArChunkM         = 128;
constexpr int      kG4ArPrefillChunkM  = 1024;
constexpr int      kG4ArMaxBlocks256   = 32;   /* 32 * 8 = 256 waves (bounded chain_room) */
constexpr int      kG4ArMaxBlocks512   = 16;   /* 16 * 16 = 256 waves (bounded chain_room) */
constexpr int      kG4ArMaxBlocksUnb   = 128;  /* 128 * 8 = 1024 waves (= kG4ArChunkM) */
constexpr int      kG4MaxArPeers       = 3;
constexpr int      kG4Ar4TwoShotMinM   = 5;    /* TP4: one-shot M<=4, per-row two-shot M>=5 */
constexpr long     kG4WakeBytes        = 64;
constexpr uint32_t kG4Wave             = 32u;

inline long g4_align16(long v) { return (v + 15L) & ~15L; }
inline long g4_seq_words(long nbw) { return 2L * nbw + 32L; }

#define G4_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

long g4_ipc_alloc(long size, int finegrained) {
    void* p = nullptr;
    if (finegrained) G4_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             G4_HIPOK(hipMalloc(&p, size));
    G4_HIPOK(hipMemset(p, 0, size));
    G4_HIPOK(hipStreamSynchronize(nullptr));
    return (long)(uintptr_t)p;
}
void g4_ipc_free(long p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

long g4_host_alloc(long size) {
    void* p = nullptr;
    G4_HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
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
void g4_host_free(long p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

int g4_enable_peer(int peer) {
    int self = 0, can = 0;
    if (hipGetDevice(&self) != hipSuccess) return RAD_E_DEVICE;
    if (self == peer) return RAD_OK;
    if (hipDeviceCanAccessPeer(&can, self, peer) != hipSuccess || !can) return RAD_E_UNSUPPORTED;
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return RAD_OK; }
    if (e != hipSuccess) { (void)hipGetLastError(); return RAD_E_DEVICE; }
    return RAD_OK;
}

struct G4ArPeers4 {
    int4*         scratch[3];
    unsigned int* flags[3];
    int           rank[3];
    int           _pad;
};

struct G4ArInst {
    long long group        = 0;
    int       rank         = 0;
    int       world        = 2;
    int       host         = 0;
    long      chunk_m      = 0;
    long      max_numel    = 0;
    long      slot_bytes   = 0;
    long      slot16       = 0;
    int       max_blocks   = kG4ArMaxBlocks256;
    long      my_scratch   = 0;
    long      my_flags     = 0;
    long      my_seq       = 0;
    long      gate_ctr     = 0;
    long      my_stage     = 0;
    long      peer_scratch[kG4MaxArPeers] = { 0, 0, 0 };
    long      peer_flags[kG4MaxArPeers]   = { 0, 0, 0 };
    int       peer_rank[kG4MaxArPeers]    = { 0, 0, 0 };
};

struct G4Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int      world        = 2;
    uint32_t arrived_mask = 0;
    int      epoch        = 0;
    int      failed       = 0;
    int      failed_epoch = -1;
    long     scratch[4]   = { 0, 0, 0, 0 };
    long     flags[4]     = { 0, 0, 0, 0 };
    int      dev[4]       = { 0, 0, 0, 0 };
};

struct G4RvKey {
    long long group     = 0;
    int       world     = 2;
    long long max_numel = 0;
    int       host      = 0;
    bool operator<(const G4RvKey& o) const {
        if (group != o.group) return group < o.group;
        if (world != o.world) return world < o.world;
        if (max_numel != o.max_numel) return max_numel < o.max_numel;
        return host < o.host;
    }
};

std::mutex                                       g_rv_mu;
std::map<G4RvKey, std::unique_ptr<G4Rendezvous>> g_rvs;

G4Rendezvous& g4_rv_for(const G4RvKey& key) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[key];
    if (!r) {
        r.reset(new G4Rendezvous());
        r->world = key.world;
    }
    return *r;
}

int g4_rv_barrier(G4Rendezvous& rv, int rank) {
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)rv.world) - 1u;
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        const bool bad = rv.failed != 0;
        if (bad) rv.failed_epoch = e;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return bad ? RAD_E_STATE : RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) {
        rv.arrived_mask &= ~bit;
        return RAD_E_STATE;
    }
    return rv.failed_epoch == e ? RAD_E_STATE : RAD_OK;
}

void g4_rv_fail(G4Rendezvous& rv, int rank) {
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)rv.world) - 1u;
    std::lock_guard<std::mutex> lk(rv.m);
    rv.failed = 1;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        rv.failed_epoch = rv.epoch;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
    }
}

struct G4RvGuard {
    G4Rendezvous* rv;
    int           rank;
    G4RvGuard(G4Rendezvous& r, int rk) : rv(&r), rank(rk) {}
    void disarm() { rv = nullptr; }
    ~G4RvGuard() { if (rv) g4_rv_fail(*rv, rank); }
};

void g4_free_inst(G4ArInst* in) {
    if (!in) return;
    if (in->host) {
        g4_host_free(in->my_scratch);
        g4_host_free(in->my_flags);
    } else {
        g4_ipc_free(in->my_scratch);
        g4_ipc_free(in->my_flags);
    }
    g4_ipc_free(in->my_seq);
    g4_ipc_free(in->my_stage);
    in->my_scratch = in->my_flags = in->my_seq = in->gate_ctr = in->my_stage = 0;
}

int g4_build_inst(G4ArInst* in, long long group, int world, int rank,
                  long long chunk_m, long long max_numel, int host) {
    if ((world != 2 && world != 4) || rank < 0 || rank >= world || max_numel <= 0 || chunk_m <= 0)
        return RAD_E_INVAL;
    in->group      = group;
    in->rank       = rank;
    in->world      = world;
    in->host       = host;
    in->chunk_m    = (long)chunk_m;
    in->max_numel  = (long)max_numel;
    in->slot_bytes = g4_align16((long)max_numel * 2L);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = (r4d_chain_unbounded() || chunk_m > kG4ArChunkM)
        ? kG4ArMaxBlocksUnb : kG4ArMaxBlocks256;

    G4Rendezvous& rv = g4_rv_for(G4RvKey{ group, world, max_numel, host });
    G4RvGuard guard(rv, rank);

    int dev = 0;
    try {
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        const long scratch_bytes = (world == 2)
            ? (2L * in->slot_bytes)
            : (2L * (long)world * in->slot_bytes);
        const long flag_bytes = (world == 2)
            ? ((long)(3 * in->max_blocks) * 4L + kG4WakeBytes)
            : ((long)(world * in->max_blocks) * 4L + kG4WakeBytes);
        if (host) {
            in->my_scratch = g4_host_alloc(scratch_bytes);
            in->my_flags   = g4_host_alloc(flag_bytes);
        } else {
            in->my_scratch = g4_ipc_alloc(scratch_bytes, 1);
            in->my_flags   = g4_ipc_alloc(flag_bytes, 1);
        }
        /* Coarse-grained MALL-cached mirror for TP2 (avoids re-reading uncached fine-grained
         * my_scratch or pinned host mailbox after the checksum pass). */
        if (world == 2) in->my_stage = g4_ipc_alloc(scratch_bytes, 0);
        in->my_seq   = g4_ipc_alloc(g4_seq_words(in->max_blocks) * 4L, 0);
        in->gate_ctr = in->my_seq + 2L * (long)in->max_blocks * 4L;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_gemma4] ar init failed: %s\n", e.what());
        return RAD_E_DEVICE;
    }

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
    int rc = g4_rv_barrier(rv, rank);
    if (rc != RAD_OK) { guard.disarm(); clear_rv(); return rc; }

    int pi = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) { clear_rv(); return RAD_E_STATE; }
        in->peer_scratch[pi] = rv.scratch[r];
        in->peer_flags[pi]   = rv.flags[r];
        in->peer_rank[pi]    = r;
        ++pi;
        if (!host && rv.dev[r] != dev) {
            const int prc = g4_enable_peer(rv.dev[r]);
            if (prc != RAD_OK) {
                std::fprintf(stderr, "[libr4d_gemma4] enable_peer(%d -> %d) failed (%d)\n",
                             dev, rv.dev[r], prc);
                clear_rv();
                return prc;
            }
        }
    }
    rc = g4_rv_barrier(rv, rank);
    guard.disarm();
    if (rc != RAD_OK) clear_rv();
    return rc;
}

struct G4CacheKey {
    long long group;
    int       world;
    int       rank;
    long long chunk_m;
    long long numel;
    int       host;
    bool operator==(const G4CacheKey& o) const {
        return group == o.group && world == o.world && rank == o.rank &&
               chunk_m == o.chunk_m && numel == o.numel && host == o.host;
    }
};
struct G4CacheSlot {
    G4CacheKey key;
    G4ArInst*  in   = nullptr;
    int        refs = 0;
};
std::mutex               g_cache_mu;
std::vector<G4CacheSlot> g_cache;

int g4_acquire_inst(const G4CacheKey& k, G4ArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (G4CacheSlot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    G4ArInst* in = new (std::nothrow) G4ArInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = g4_build_inst(in, k.group, k.world, k.rank, k.chunk_m, k.numel, k.host);
    if (rc != RAD_OK) { g4_free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(G4CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void g4_release_inst(G4ArInst* in) {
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
    g4_free_inst(in);
    delete in;
}

long long g4_pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

/* ================================================================== POD kernarg structs */

struct G4RotArgs {
    const uint16_t* suh[4];
    uint16_t*       aq_out;
    uint32_t        aq_ld;
    int             planes;
};

struct G4Ar2Args {
    uint16_t*     x;
    uint16_t*     res;
    const void*   w;
    const void*   wp;
    const void*   sc;
    uint16_t*     y;
    int4*         peer_base;
    const int4*   my_base;
    unsigned int* peer_flags;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    long long*    gate;
    unsigned int* gate_ctr;
    long          stage;
    G4RotArgs     rot;
    uint32_t      M;
    uint32_t      n;
    uint32_t      r_ld;
    uint32_t      y_ld;
    uint32_t      sc_f32;
    uint32_t      slot_stride16;
    uint32_t      nbw;
    uint32_t      host;
    float         eps;
    float         wadd;
};
static_assert(std::is_trivially_copyable_v<G4Ar2Args>, "G4Ar2Args must be POD");
static_assert(sizeof(G4Ar2Args) <= RAD_CHAIN_KARG_OFF, "G4Ar2Args exceeds chain kernarg budget");

struct G4Ar4Args {
    uint16_t*     x;
    uint16_t*     res;
    const void*   w;
    const void*   wp;
    const void*   sc;
    signed char*  q;
    float*        S;
    uint16_t*     y;
    G4ArPeers4    peers;
    int4*         my_base;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    long long*    gate;
    unsigned int* gate_ctr;
    G4RotArgs     rot;
    uint32_t      M;
    uint32_t      n;
    uint32_t      r_ld;
    uint32_t      y_ld;
    uint32_t      sc_f32;
    uint32_t      slot_stride16;
    uint32_t      nbw;
    int           rank;
    int           host;
    int           _pad0;
    float         eps;
    float         wadd;
};
static_assert(std::is_trivially_copyable_v<G4Ar4Args>, "G4Ar4Args must be POD");
static_assert(sizeof(G4Ar4Args) <= RAD_CHAIN_KARG_OFF, "G4Ar4Args exceeds chain kernarg budget");

/* ================================================================== device norm/fold helpers */

template <uint32_t NW>
__device__ __forceinline__ float g4_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kG4Wave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    if (lane == 0u) lds[wave] = v;
    lds_barrier();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ float g4_gain_at(const void* w, uint32_t i, bool wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

__device__ __forceinline__ float g4_scalar_of(const void* sc, uint32_t sc_f32) {
    return sc_f32 ? reinterpret_cast<const float*>(sc)[0]
                  : bf16_to_f32(reinterpret_cast<const uint16_t*>(sc)[0]);
}

__device__ __forceinline__ float g4_lanes_sumsq_bf16(const uint16_t* row, uint32_t n) {
    return r4d_lanes_sumsq(row, n, [](uint16_t h) { return bf16_to_f32(h); });
}

/* Exact ascending-rank (0, 1, 2, 3) FP32 fold -> single BF16 RNE rounding (bit-identical). */
__device__ __forceinline__ int4 g4_ar4_fold_word8(const int4* const src4[4], size_t k) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint4 u = *reinterpret_cast<const uint4*>(&src4[r][k]);
        acc0 += bf16w_lo(u.x); acc1 += bf16w_hi(u.x);
        acc2 += bf16w_lo(u.y); acc3 += bf16w_hi(u.y);
        acc4 += bf16w_lo(u.z); acc5 += bf16w_hi(u.z);
        acc6 += bf16w_lo(u.w); acc7 += bf16w_hi(u.w);
    }
    const uint4 out = make_uint4(bf16x2_rne_nan(acc0, acc1), bf16x2_rne_nan(acc2, acc3),
                                 bf16x2_rne_nan(acc4, acc5), bf16x2_rne_nan(acc6, acc7));
    return *reinterpret_cast<const int4*>(&out);
}

__device__ __forceinline__ void g4_ar4_handshake(const G4ArPeers4& peers, unsigned int* my_flags,
                                                 unsigned int b, int my_rank, unsigned int sq) {
    __threadfence_system();
    lds_barrier();
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            __hip_atomic_store(&peers.flags[p][(size_t)b * 4u + (size_t)my_rank], sq,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (tid < 3u) {
        const int prk = (tid == 0u) ? peers.rank[0] : ((tid == 1u) ? peers.rank[1] : peers.rank[2]);
        const unsigned int* const f = &my_flags[(size_t)b * 4u + (size_t)prk];
        unsigned long long z = 0ull, t0 = 0ull;
        while (r4d_ar_seq_behind(__hip_atomic_load(f, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > R4D_AR_SPIN_MAX || r4d_ar_spin_late(z, t0)) __builtin_trap();
        }
    }
    lds_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

/* Contiguous 128-element per-wave pre-RMSNorm + multi-plane suh + FWHT128 -> aq_f16 epilogue.
 * Reads normed source nr (from LDS ybuf, avoiding HBM re-reads), writes optional BF16 yr, and
 * emits planes in [1..4] of rotated FP16 output with wave-ballot SSUH dedup. */
template <bool WF32, uint32_t THR>
__device__ __forceinline__ void g4_rot_epilogue(
    const uint16_t* __restrict__ nr, const void* __restrict__ w,
    uint16_t* __restrict__ yr, const G4RotArgs& rot,
    uint32_t row, uint32_t n, float s2, float wadd) {
    constexpr uint32_t kNW    = THR / kG4Wave;
    const uint32_t     lane   = threadIdx.x & (kG4Wave - 1u);
    const uint32_t     wave   = threadIdx.x >> 5;
    uint16_t* const    aqr    = rot.aq_out + (size_t)row * rot.aq_ld;
    const int          planes = (int)__builtin_amdgcn_readfirstlane((uint32_t)rot.planes);
    const uint16_t* const suh0 = rot.suh[0];
    const uint32_t     n_blks = n >> 7;
    for (uint32_t blk = wave; blk < n_blks; blk += kNW) {
        const uint32_t off = (blk << 7) + (lane << 2);
        const uint2 vx = *reinterpret_cast<const uint2*>(nr + off);
        float gg[4];
        if constexpr (WF32) {
            const float4 gp = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(w) + off);
            gg[0] = gp.x; gg[1] = gp.y; gg[2] = gp.z; gg[3] = gp.w;
        } else {
            const uint2 g2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint16_t*>(w) + off);
            gg[0] = bf16w_lo(g2.x); gg[1] = bf16w_hi(g2.x);
            gg[2] = bf16w_lo(g2.y); gg[3] = bf16w_hi(g2.y);
        }
        const uint2 h2 = make_uint2(
            bf16x2_rne_nan((bf16w_lo(vx.x) * s2) * (gg[0] + wadd),
                           (bf16w_hi(vx.x) * s2) * (gg[1] + wadd)),
            bf16x2_rne_nan((bf16w_lo(vx.y) * s2) * (gg[2] + wadd),
                           (bf16w_hi(vx.y) * s2) * (gg[3] + wadd)));
        if (yr) *reinterpret_cast<uint2*>(yr + off) = h2;

        const uint2 s0 = *reinterpret_cast<const uint2*>(suh0 + off);
        const uint2 r0 = r4d_rotate128_bf16_x4(h2, s0, (int)lane);
        *reinterpret_cast<uint2*>(aqr + off) = r0;
        uint2 s_prev = s0, r_prev = r0;
#pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < planes) {
                const uint16_t* const suhp = rot.suh[p];
                const uint2 sp = *reinterpret_cast<const uint2*>(suhp + off);
                uint2 rp;
                if (__builtin_amdgcn_ballot_w32((sp.x != s0.x) || (sp.y != s0.y)) == 0u) {
                    rp = r0;
                } else if (__builtin_amdgcn_ballot_w32((sp.x != s_prev.x) || (sp.y != s_prev.y)) == 0u) {
                    rp = r_prev;
                } else {
                    rp = r4d_rotate128_bf16_x4(h2, sp, (int)lane);
                }
                s_prev = sp;
                r_prev = rp;
                *reinterpret_cast<uint2*>(aqr + (size_t)p * n + off) = rp;
            }
        }
    }
}

/* Shared sandwich norm tail: [post-norm + residual add + scalar] + pre-norm -> bf16 y,
 * with optional w4a8 fragment-order int8 quantiser (QUANT=true) or multi-plane suh+FWHT128
 * FP16 rotation epilogue (ROT=true).
 * Uses exact kR4dSumLanes=256 sum-of-squares partition regardless of THR (256 or 512). */
template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool QUANT,
          bool ROT = false, bool SRC_IN_LDS = false>
__device__ __forceinline__ void g4_sandwich_row_tail(
    const uint16_t* __restrict__ xr, uint16_t* __restrict__ rr, const void* __restrict__ w,
    const void* __restrict__ wp, float sv, signed char* __restrict__ qr, float* __restrict__ Sr,
    uint16_t* __restrict__ yr, uint32_t row, uint32_t n, float eps, float wadd, float s1,
    uint16_t* ybuf, float* l2, float* lm, const G4RotArgs& rot = G4RotArgs{}) {
    const uint32_t tid = threadIdx.x;
    constexpr bool STAGE_LDS = (THR != kR4dSumLanes) || ROT || SRC_IN_LDS;

    float ss2 = 0.0f;
    if constexpr (SRC_IN_LDS && !RES) {
        /* ybuf already holds the reduced BF16 row from the caller. */
        ss2 = g4_lanes_sumsq_bf16(ybuf, n);
    } else if constexpr (ROT) {
        const bool vec_ok = (((uintptr_t)xr | (uintptr_t)ybuf) & 15u) == 0u && ((n & 7u) == 0u) &&
                            (!RES || (((uintptr_t)rr & 15u) == 0u)) &&
                            (!POST || (((uintptr_t)wp & 15u) == 0u));
        if (vec_ok) {
            const uint32_t wpr = n >> 3;
            const uint4*              sr4 = reinterpret_cast<const uint4*>(SRC_IN_LDS ? ybuf : xr);
            uint4*       __restrict__ rr4 = RES ? reinterpret_cast<uint4*>(rr) : nullptr;
            uint4*                    yb4 = reinterpret_cast<uint4*>(ybuf);
            for (uint32_t q = tid; q < wpr; q += THR) {
                uint4 vx = sr4[q];
                if constexpr (RES) {
                    const uint4 vr = rr4[q];
                    uint32_t sw[4] = { vx.x, vx.y, vx.z, vx.w };
                    const uint32_t rw[4] = { vr.x, vr.y, vr.z, vr.w };
                    if constexpr (POST) {
                        float gg[8];
                        if constexpr (WF32) {
                            const float4 g0 = *reinterpret_cast<const float4*>(
                                reinterpret_cast<const float*>(wp) + (q << 3));
                            const float4 g1 = *reinterpret_cast<const float4*>(
                                reinterpret_cast<const float*>(wp) + (q << 3) + 4u);
                            gg[0] = g0.x; gg[1] = g0.y; gg[2] = g0.z; gg[3] = g0.w;
                            gg[4] = g1.x; gg[5] = g1.y; gg[6] = g1.z; gg[7] = g1.w;
                        } else {
                            const uint4 g4 = *reinterpret_cast<const uint4*>(
                                reinterpret_cast<const uint16_t*>(wp) + (q << 3));
                            gg[0] = bf16w_lo(g4.x); gg[1] = bf16w_hi(g4.x);
                            gg[2] = bf16w_lo(g4.y); gg[3] = bf16w_hi(g4.y);
                            gg[4] = bf16w_lo(g4.z); gg[5] = bf16w_hi(g4.z);
                            gg[6] = bf16w_lo(g4.w); gg[7] = bf16w_hi(g4.w);
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            sw[c] = bf16x2_rne_nan(
                                bf16w_lo(sw[c]) * s1 * (gg[2 * c + 0] + wadd),
                                bf16w_hi(sw[c]) * s1 * (gg[2 * c + 1] + wadd));
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sw[c] = bf16x2_rne_nan(bf16w_lo(rw[c]) + bf16w_lo(sw[c]),
                                               bf16w_hi(rw[c]) + bf16w_hi(sw[c]));
                    }
                    if constexpr (SCL) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            sw[c] = bf16x2_rne_nan(bf16w_lo(sw[c]) * sv,
                                                   bf16w_hi(sw[c]) * sv);
                        }
                    }
                    vx = make_uint4(sw[0], sw[1], sw[2], sw[3]);
                    rr4[q] = vx;
                }
                if constexpr (!SRC_IN_LDS || RES) yb4[q] = vx;
            }
            lds_barrier();
            ss2 = g4_lanes_sumsq_bf16(ybuf, n);
        } else {
            for (uint32_t i = tid; i < n; i += THR) {
                uint16_t v = SRC_IN_LDS ? ybuf[i] : xr[i];
                if constexpr (RES) {
                    if constexpr (POST) v = f32_to_bf16(bf16_to_f32(v) * s1 * (g4_gain_at(wp, i, WF32) + wadd));
                    v = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(v));
                    if constexpr (SCL) v = f32_to_bf16(bf16_to_f32(v) * sv);
                    rr[i] = v;
                }
                if constexpr (!SRC_IN_LDS || RES) ybuf[i] = v;
            }
            lds_barrier();
            ss2 = g4_lanes_sumsq_bf16(ybuf, n);
        }
    } else {
        for (uint32_t i = tid; i < n; i += THR) {
            uint16_t v = xr[i];
            if constexpr (RES) {
                if constexpr (POST) v = f32_to_bf16(bf16_to_f32(v) * s1 * (g4_gain_at(wp, i, WF32) + wadd));
                v = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(v));
                if constexpr (SCL) v = f32_to_bf16(bf16_to_f32(v) * sv);
                rr[i] = v;
            }
            if constexpr (STAGE_LDS) ybuf[i] = v;
            if constexpr (THR == kR4dSumLanes) {
                const float f = bf16_to_f32(v);
                ss2 += f * f;
            }
        }
        if constexpr (THR != kR4dSumLanes) {
            lds_barrier();
            ss2 = g4_lanes_sumsq_bf16(ybuf, n);
        }
    }
    ss2 = g4_block_sum<THR / kG4Wave>(ss2, l2);
    const float s2 = rsqrtf(ss2 / (float)n + eps);

    const uint16_t* __restrict__ nr = STAGE_LDS ? ybuf : (RES ? rr : xr);
    if constexpr (ROT) {
        g4_rot_epilogue<WF32, THR>(nr, w, yr, rot, row, n, s2, wadd);
        return;
    }
    if constexpr (!QUANT) {
        for (uint32_t i = tid; i < n; i += THR) {
            yr[i] = f32_to_bf16(bf16_to_f32(nr[i]) * s2 * (g4_gain_at(w, i, WF32) + wadd));
        }
        return;
    }

    float m = 0.0f;
    for (uint32_t i = tid; i < n; i += THR) {
        const uint16_t yv = f32_to_bf16(bf16_to_f32(nr[i]) * s2 * (g4_gain_at(w, i, WF32) + wadd));
        ybuf[i] = yv;
        if (yr) yr[i] = yv;
        m = fmaxf(m, fabsf(bf16_to_f32(yv)));
    }
    m = r4d_wave_max(m);
    if ((tid & 31u) == 0u) lm[tid >> 5] = m;
    lds_barrier();
    m = lm[0];
#pragma unroll
    for (uint32_t wi = 1u; wi < THR / kG4Wave; ++wi) m = fmaxf(m, lm[wi]);
    const float scale = fmaxf(m, 1e-8f) / 127.0f;
    const float inv   = 1.0f / scale;
    if (tid == 0u) *Sr = scale;

    for (uint32_t i = tid; i < n; i += THR) {
        const uint32_t s   = i >> 4;
        const uint32_t j   = i & 15u;
        const uint32_t src = (s << 4) + 8u * ((j & 7u) >> 2) + 4u * (j >> 3) + (j & 3u);
        const int t = __float2int_rn(bf16_to_f32(ybuf[src]) * inv);
        qr[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
    }
}

/* ================================================================== TP2 ar_sandwich_rmsnorm */

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool ROT = false>
__device__ __forceinline__ void g4_ar2_sandwich_body(G4Ar2Args A) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float        l1[THR / kG4Wave];
    __shared__ float        l2[THR / kG4Wave];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;

    uint32_t bx_u = blockIdx.x, gx_u = gridDim.x;
    asm volatile("" : "+s"(bx_u), "+s"(gx_u));
    const uint32_t b       = bx_u;
    const uint32_t nb      = gx_u;
    const uint32_t tid     = (uint32_t)threadIdx.x;
    const uint32_t wpr     = A.n >> 3;
    const uint32_t r0      = (uint32_t)(((uint64_t)b * A.M) / nb);
    const uint32_t r1      = (uint32_t)(((uint64_t)(b + 1u) * A.M) / nb);
    const long long link_w = r4d_ar_link_word(A.gate, tid);
    if (tid == 0u) s_gate_word = link_w;

    r4d_ar_seq_take(A.seq_ctrs, A.nbw, s_seq, s_slot, 1u);
    const unsigned int sq   = s_seq;
    const unsigned int slot = s_slot;

    int4*       const ps = A.peer_base + (size_t)slot * A.slot_stride16;
    const int4* const ms = A.my_base   + (size_t)slot * A.slot_stride16;
    const long        md = r4d_archk_md(A.stage, A.my_base);
    int4*       const x4 = reinterpret_cast<int4*>(A.x);

    const uint32_t wstart = r0 * wpr;
    const uint32_t wend   = r1 * wpr;
    constexpr uint32_t kVec = (THR == 512u) ? 2u : 4u;
    const bool single_reg = (r1 - r0 == 1u) && (wpr <= THR * kVec);

    uint4 v_br[kVec];
    uint4 v_peer[kVec];
#pragma unroll
    for (uint32_t it = 0; it < kVec; ++it) {
        v_br[it]   = make_uint4(0u, 0u, 0u, 0u);
        v_peer[it] = make_uint4(0u, 0u, 0u, 0u);
    }

    if (single_reg) {
        r4d_ar_word_handshake(
            A.peer_flags, A.my_flags, A.nbw, slot, b, sq,
            [&](unsigned int& hh) {
#pragma unroll
                for (uint32_t it = 0; it < kVec; ++it) {
                    const uint32_t q = tid + it * THR;
                    if (q < wpr) {
                        const uint32_t k = wstart + q;
                        const int4 v = x4[k];
                        ps[k] = v;
                        v_br[it] = *reinterpret_cast<const uint4*>(&v);
                        hh += r4d_archk_u4(v, 4u * k);
                    }
                }
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (uint32_t it = 0; it < kVec; ++it) {
                    const uint32_t q = tid + it * THR;
                    if (q < wpr) {
                        const uint32_t k = wstart + q;
                        const int4 v = ms[k];
                        v_peer[it] = *reinterpret_cast<const uint4*>(&v);
                        hh += r4d_archk_u4(v, 4u * k);
                    }
                }
            });
    } else {
        r4d_ar_word_handshake_prefetch(
            A.peer_flags, A.my_flags, A.nbw, slot, b, sq,
            [&](unsigned int& hh) {
                for (uint32_t k = wstart + tid; k < wend; k += THR) {
                    const int4 v = x4[k];
                    ps[k] = v;
                    hh += r4d_archk_u4(v, 4u * k);
                }
            },
            [&]() {
                if constexpr (RES) {
                    /* Touch one 128 B cache line per 64 bf16 elements of A.res during PCIe wait. */
                    const uint32_t lpr = (A.n + 63u) >> 6;
                    uint32_t pf = 0u;
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint16_t* const rr = A.res + (size_t)r * A.r_ld;
                        for (uint32_t cl = tid; cl < lpr; cl += THR) {
                            pf ^= (uint32_t)rr[cl << 6];
                        }
                    }
                    asm volatile("" : : "v"(pf) : "memory");
                }
            },
            [&](unsigned int& hh) {
                for (uint32_t k = wstart + tid; k < wend; k += THR) {
                    const int4 v = r4d_archk_keep(&ms[k], md);
                    hh += r4d_archk_u4(v, 4u * k);
                }
            });
    }

    if (!single_reg && md) {
        __threadfence_block();
        __syncthreads();
    }
    /* Release the engine DMA link gate early: all remaining work is local HBM. */
    r4d_ar_link_landed(A.gate, (tid == 0u) ? s_gate_word : 0LL, A.gate_ctr, nb, tid);

    const float sv = SCL ? g4_scalar_of(A.sc, A.sc_f32) : 1.0f;
    /* Only skip A.x writeback when RES is true (A.x is scratch folded into A.res).
     * When RES is false (for example Gemma4Head::j_pre), A.x is the in-place all-reduced stream. */
    const bool skip_x = RES && ROT && (A.y == nullptr);

    if (single_reg) {
        const uint32_t row = r0;
        uint16_t* __restrict__ xr = A.x + (size_t)row * A.n;
        uint16_t* __restrict__ rr = RES ? (A.res + (size_t)row * A.r_ld) : nullptr;
        uint16_t* __restrict__ yr = A.y ? (A.y + (size_t)row * A.y_ld) : nullptr;
#pragma unroll
        for (uint32_t it = 0; it < kVec; ++it) {
            const uint32_t q = tid + it * THR;
            if (q < wpr) {
                const uint32_t bw[4] = { v_br[it].x, v_br[it].y, v_br[it].z, v_br[it].w };
                const uint32_t pw[4] = { v_peer[it].x, v_peer[it].y, v_peer[it].z, v_peer[it].w };
                uint32_t sw[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sw[c] = bf16x2_rne_nan(bf16w_lo(bw[c]) + bf16w_lo(pw[c]),
                                           bf16w_hi(bw[c]) + bf16w_hi(pw[c]));
                }
                const uint4 s4 = make_uint4(sw[0], sw[1], sw[2], sw[3]);
                if (!skip_x) *reinterpret_cast<uint4*>(&x4[wstart + q]) = s4;
                *reinterpret_cast<uint4*>(ybuf + q * 8u) = s4;
            }
        }
        lds_barrier();
        float s1 = 0.0f;
        if constexpr (POST) {
            const float ss1 = g4_lanes_sumsq_bf16(ybuf, A.n);
            s1 = rsqrtf(g4_block_sum<THR / kG4Wave>(ss1, l1) / (float)A.n + A.eps);
        }
        g4_sandwich_row_tail<WF32, RES, POST, SCL, THR, false, ROT, true>(
            ybuf, rr, A.w, A.wp, sv, nullptr, nullptr, yr,
            row, A.n, A.eps, A.wadd, s1, ybuf, l2, nullptr, A.rot);
        (void)xr;
        return;
    }

    const uint16_t* const peer_u16 = reinterpret_cast<const uint16_t*>(r4d_archk_moved(ms, md));
    for (uint32_t row = r0; row < r1; ++row) {
        uint16_t*       __restrict__ xr = A.x + (size_t)row * A.n;
        const uint16_t* __restrict__ pr = peer_u16 + (size_t)row * A.n;
        uint16_t*       __restrict__ rr = RES ? (A.res + (size_t)row * A.r_ld) : nullptr;
        uint16_t*       __restrict__ yr = A.y ? (A.y + (size_t)row * A.y_ld) : nullptr;

        if constexpr (ROT) {
            /* 128-bit uint4 fold directly into LDS ybuf; skip dead A.x writeback only when RES is true and A.y == nullptr. */
            const uint4* const xr4 = reinterpret_cast<const uint4*>(xr);
            const uint4* const pr4 = reinterpret_cast<const uint4*>(pr);
            uint4*       const yb4 = reinterpret_cast<uint4*>(ybuf);
            uint4*       const xw4 = reinterpret_cast<uint4*>(xr);
            for (uint32_t q = tid; q < wpr; q += THR) {
                const uint4 bx = xr4[q];
                const uint4 px = pr4[q];
                const uint4 s4 = make_uint4(
                    bf16x2_rne_nan(bf16w_lo(bx.x) + bf16w_lo(px.x), bf16w_hi(bx.x) + bf16w_hi(px.x)),
                    bf16x2_rne_nan(bf16w_lo(bx.y) + bf16w_lo(px.y), bf16w_hi(bx.y) + bf16w_hi(px.y)),
                    bf16x2_rne_nan(bf16w_lo(bx.z) + bf16w_lo(px.z), bf16w_hi(bx.z) + bf16w_hi(px.z)),
                    bf16x2_rne_nan(bf16w_lo(bx.w) + bf16w_lo(px.w), bf16w_hi(bx.w) + bf16w_hi(px.w)));
                if (!skip_x) xw4[q] = s4;
                yb4[q] = s4;
            }
            lds_barrier();
            float s1 = 0.0f;
            if constexpr (POST) {
                const float ss1 = g4_lanes_sumsq_bf16(ybuf, A.n);
                s1 = rsqrtf(g4_block_sum<THR / kG4Wave>(ss1, l1) / (float)A.n + A.eps);
            }
            g4_sandwich_row_tail<WF32, RES, POST, SCL, THR, false, true, true>(
                ybuf, rr, A.w, A.wp, sv, nullptr, nullptr, yr,
                row, A.n, A.eps, A.wadd, s1, ybuf, l2, nullptr, A.rot);
            if (row + 1u < r1) lds_barrier();
        } else {
            float ss1 = 0.0f;
            for (uint32_t i = tid; i < A.n; i += THR) {
                const uint16_t a = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(pr[i]));
                xr[i] = a;
                if constexpr (POST) {
                    if constexpr (THR == kR4dSumLanes) {
                        const float f = bf16_to_f32(a);
                        ss1 += f * f;
                    } else {
                        ybuf[i] = a;
                    }
                }
            }
            float s1 = 0.0f;
            if constexpr (POST) {
                if constexpr (THR != kR4dSumLanes) {
                    lds_barrier();
                    ss1 = g4_lanes_sumsq_bf16(ybuf, A.n);
                }
                s1 = rsqrtf(g4_block_sum<THR / kG4Wave>(ss1, l1) / (float)A.n + A.eps);
            }
            g4_sandwich_row_tail<WF32, RES, POST, SCL, THR, false, false, false>(
                xr, rr, A.w, A.wp, sv, nullptr, nullptr, yr,
                row, A.n, A.eps, A.wadd, s1, ybuf, l2, nullptr, A.rot);
            if (row + 1u < r1) lds_barrier();
        }
    }
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool ROT, class CH>
__global__ __launch_bounds__(THR) void g4_ar2_sandwich_kernel(G4Ar2Args A) {
#if defined(__HIP__) && defined(__GFX12__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
    if constexpr (CH::on) {
        r4d_chain_flush_scalar();
        unsigned r4d_z_ = 0u;
        asm volatile("" : "+s"(r4d_z_));
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;
    }
#endif
    if (!A.host && threadIdx.x == 0u)
        __hip_atomic_store(&A.peer_flags[3u * A.nbw], 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    if constexpr (CH::on) r4d_chain_wait();
    g4_ar2_sandwich_body<WF32, RES, POST, SCL, THR, ROT>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== TP4 ar_sandwich & quant_i8 */

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool TWO_SHOT, bool QUANT, bool ROT = false>
__device__ __forceinline__ void g4_ar4_body(G4Ar4Args A) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float        l1[THR / kG4Wave];
    __shared__ float        l2[THR / kG4Wave];
    __shared__ float        lm[QUANT ? (THR / kG4Wave) : 1];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long    s_gate_word;

    uint32_t bx4_u = blockIdx.x, gx4_u = gridDim.x;
    asm volatile("" : "+s"(bx4_u), "+s"(gx4_u));
    const uint32_t b       = bx4_u;
    const uint32_t nb      = gx4_u;
    const uint32_t tid     = (uint32_t)threadIdx.x;
    const uint32_t wpr     = A.n >> 3;
    const uint32_t r0      = (uint32_t)(((uint64_t)b * A.M) / nb);
    const uint32_t r1      = (uint32_t)(((uint64_t)(b + 1u) * A.M) / nb);
    const long long link_w = r4d_ar_link_word(A.gate, tid);
    if (tid == 0u) s_gate_word = link_w;

    r4d_ar_seq_take(A.seq_ctrs, A.nbw, s_seq, s_slot, TWO_SHOT ? 2u : 1u);
    const unsigned int sq   = s_seq;
    const unsigned int slot = s_slot;

    int4* const my_slot_base = A.my_base + (size_t)slot * 4u * A.slot_stride16;
    const int4* src4[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        src4[r] = (r == A.rank) ? reinterpret_cast<const int4*>(A.x)
                                : my_slot_base + (size_t)r * A.slot_stride16;

    const uint32_t wstart = r0 * wpr;
    const uint32_t wend   = r1 * wpr;

    if constexpr (!TWO_SHOT) {
        int4* ps[3];
#pragma unroll
        for (int p = 0; p < 3; ++p)
            ps[p] = A.peers.scratch[p] + ((size_t)slot * 4u + (size_t)A.rank) * A.slot_stride16;

        const int4* const in4 = reinterpret_cast<const int4*>(A.x);
        for (uint32_t k = wstart + tid; k < wend; k += THR) {
            const int4 v = in4[k];
#pragma unroll
            for (int p = 0; p < 3; ++p) ps[p][k] = v;
        }
        g4_ar4_handshake(A.peers, A.my_flags, b, A.rank, sq);
        r4d_ar_link_landed(A.gate, (tid == 0u) ? s_gate_word : 0LL, A.gate_ctr, nb, tid);

        int4* const out4 = reinterpret_cast<int4*>(A.x);
        for (uint32_t k = wstart + tid; k < wend; k += THR)
            out4[k] = g4_ar4_fold_word8(src4, (size_t)k);
    } else {
        /* Per-row two-shot (1.5x wire, exact ascending-rank fold):
         * Phase 1: push each peer's shard of rows [r0, r1) -> fold my shard into A.x.
         * Phase 2: push my reduced shard to all 3 peers -> copy peer reduced shards into A.x. */
        const uint32_t my_s0 = (uint32_t)(((uint64_t)A.rank * wpr) / 4u);
        const uint32_t my_s1 = (uint32_t)(((uint64_t)(A.rank + 1) * wpr) / 4u);
        const int4* const in4 = reinterpret_cast<const int4*>(A.x);

#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int prk = A.peers.rank[p];
            const uint32_t ps0 = (uint32_t)(((uint64_t)prk * wpr) / 4u);
            const uint32_t ps1 = (uint32_t)(((uint64_t)(prk + 1) * wpr) / 4u);
            int4* const dst = A.peers.scratch[p] +
                              ((size_t)slot * 4u + (size_t)A.rank) * A.slot_stride16;
            for (uint32_t row = r0; row < r1; ++row) {
                const uint32_t rbase = row * wpr;
                for (uint32_t q = ps0 + tid; q < ps1; q += THR) dst[rbase + q] = in4[rbase + q];
            }
        }
        g4_ar4_handshake(A.peers, A.my_flags, b, A.rank, sq);

        int4* const out4 = reinterpret_cast<int4*>(A.x);
        int4* ps[3];
#pragma unroll
        for (int p = 0; p < 3; ++p)
            ps[p] = A.peers.scratch[p] + ((size_t)slot * 4u + (size_t)A.rank) * A.slot_stride16;

        for (uint32_t row = r0; row < r1; ++row) {
            const uint32_t rbase = row * wpr;
            for (uint32_t q = my_s0 + tid; q < my_s1; q += THR) {
                const int4 red = g4_ar4_fold_word8(src4, (size_t)(rbase + q));
                out4[rbase + q] = red;
#pragma unroll
                for (int p = 0; p < 3; ++p) ps[p][rbase + q] = red;
            }
        }
        g4_ar4_handshake(A.peers, A.my_flags, b, A.rank, sq + 1u);
        r4d_ar_link_landed(A.gate, (tid == 0u) ? s_gate_word : 0LL, A.gate_ctr, nb, tid);

#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int prk = A.peers.rank[p];
            const uint32_t ps0 = (uint32_t)(((uint64_t)prk * wpr) / 4u);
            const uint32_t ps1 = (uint32_t)(((uint64_t)(prk + 1) * wpr) / 4u);
            const int4* const src = my_slot_base + (size_t)prk * A.slot_stride16;
            for (uint32_t row = r0; row < r1; ++row) {
                const uint32_t rbase = row * wpr;
                for (uint32_t q = ps0 + tid; q < ps1; q += THR) out4[rbase + q] = src[rbase + q];
            }
        }
    }

    __threadfence_block();
    __syncthreads();

    const float sv = SCL ? g4_scalar_of(A.sc, A.sc_f32) : 1.0f;
    for (uint32_t row = r0; row < r1; ++row) {
        const uint16_t* __restrict__ xr = A.x + (size_t)row * A.n;
        uint16_t*       __restrict__ rr = RES ? (A.res + (size_t)row * A.r_ld) : nullptr;
        uint16_t*       __restrict__ yr = A.y ? (A.y + (size_t)row * A.y_ld) : nullptr;
        signed char*    __restrict__ qr = QUANT ? (A.q + (size_t)row * A.n) : nullptr;
        float*          __restrict__ Sr = QUANT ? (A.S + row) : nullptr;

        float s1 = 0.0f;
        if constexpr (POST) {
            const float ss1 = g4_lanes_sumsq_bf16(xr, A.n);
            s1 = rsqrtf(g4_block_sum<THR / kG4Wave>(ss1, l1) / (float)A.n + A.eps);
        }
        g4_sandwich_row_tail<WF32, RES, POST, SCL, THR, QUANT, ROT>(
            xr, rr, A.w, A.wp, sv, qr, Sr, yr,
            row, A.n, A.eps, A.wadd, s1, ybuf, l2, lm, A.rot);
        if (row + 1u < r1) lds_barrier();
    }
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, bool TWO_SHOT, bool QUANT, bool ROT, class CH>
__global__ __launch_bounds__(THR) void g4_ar4_kernel(G4Ar4Args A) {
#if defined(__HIP__) && defined(__GFX12__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
    if constexpr (CH::on) {
        r4d_chain_flush_scalar();
        unsigned r4d_z_ = 0u;
        asm volatile("" : "+s"(r4d_z_));
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;
    }
#endif
    if (!A.host && threadIdx.x == 0u) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            __hip_atomic_store(&A.peers.flags[p][4u * A.nbw], 1u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if constexpr (CH::on) r4d_chain_wait();
    g4_ar4_body<WF32, RES, POST, SCL, THR, TWO_SHOT, QUANT, ROT>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== host launchers */

int init_g4_ar(const RadParam* p, int n_p, int rank, int world_size,
               void** out_inst, int host) {
    if (!out_inst) return RAD_E_INVAL;
    const long long world = g4_pgeti_hi(p, n_p, "world_size", world_size);
    const long long max_m = g4_pgeti_hi(p, n_p, "M", kG4ArChunkM);
    const long long n     = g4_pgeti_hi(p, n_p, "n", 0);
    const long long group = g4_pgeti_hi(p, n_p, "tp_group", 0);
    if ((world != 2 && world != 4) || world_size != world || rank < 0 || rank >= world ||
        max_m <= 0 || n < 16 || (n & 15) != 0 || n > 30720)
        return RAD_E_UNSUPPORTED;

    const long long cap_m     = (world == 2 && !host && max_m > kG4ArChunkM)
        ? (long long)kG4ArPrefillChunkM
        : (long long)kG4ArChunkM;
    const long long chunk_m   = (max_m < cap_m) ? max_m : cap_m;
    const long long max_numel = chunk_m * n;
    G4ArInst* in = nullptr;
    const int rc = g4_acquire_inst(G4CacheKey{ group, (int)world, rank, chunk_m, max_numel, host }, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

int launch_g4_ar_common(const RadArgs* a, RadStream stream, bool quant_i8, bool with_rot = false) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const G4ArInst* in = static_cast<const G4ArInst*>(a->instance);
    if (!in) return R4D_NO(RAD_E_STATE);
    if (quant_i8 && (with_rot || in->world != 4)) return R4D_NO(RAD_E_SHAPE);
    if (quant_i8 && r4d_geti_or(a, "sp", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* x   = r4d_opt(a, 0);
    const RadTensor* rs  = r4d_opt(a, 1);
    const RadTensor* w   = r4d_opt(a, 2);
    const RadTensor* q   = quant_i8 ? r4d_opt(a, 3) : nullptr;
    const RadTensor* s   = quant_i8 ? r4d_opt(a, 4) : nullptr;
    const RadTensor* aqo = with_rot ? r4d_opt(a, 7) : nullptr;
    const RadTensor* y   = with_rot ? r4d_opt(a, 8) : (quant_i8 ? r4d_opt(a, 5) : r4d_opt(a, 3));
    const RadTensor* wp  = with_rot ? r4d_opt(a, 9) : (quant_i8 ? r4d_opt(a, 6) : r4d_opt(a, 4));
    const RadTensor* sc  = with_rot ? r4d_opt(a, 10) : (quant_i8 ? r4d_opt(a, 7) : r4d_opt(a, 5));

    if (!x || !w || (!quant_i8 && !with_rot && !y) || (quant_i8 && (!q || !s)) ||
        (with_rot && (!aqo || !aqo->data)))
        return R4D_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (rs && rs->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (y && y->data && y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (with_rot && aqo->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (wp && wp->dtype != w->dtype) return R4D_NO(RAD_E_DTYPE);
    if (sc && sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (quant_i8 && (q->dtype != RAD_I8 || s->dtype != RAD_F32)) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(w, 0));
    if (n < (with_rot ? 128 : 16) || (n & (with_rot ? 127 : 15)) != 0 || n > 30720)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) != n || !r4d_contig(w)) return R4D_NO(RAD_E_SHAPE);
    if (wp && (r4d_numel(wp) != n || !r4d_contig(wp))) return R4D_NO(RAD_E_SHAPE);
    if (sc && r4d_numel(sc) != 1) return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mr = 0, My = 0;
    const long long xp = r4d_rows_pitch(x, n, &Mx);
    if (xp != n || Mx < 1) return R4D_NO(RAD_E_STRIDE);
    const long long M_param = r4d_geti_or(a, "M", Mx);
    const long long M = (M_param > 0 && M_param < Mx) ? M_param : Mx;
    if (quant_i8 && M > 4) return R4D_NO(RAD_E_SHAPE);
    const bool has_y = (y && y->data != nullptr);
    const long long rp = rs    ? r4d_rows_pitch(rs, n, &Mr) : n;
    const long long yp = has_y ? r4d_rows_pitch(y, n, &My)  : n;
    if (rp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    if ((rs && Mr < M) || (has_y && My < M)) return R4D_NO(RAD_E_SHAPE);
    if (quant_i8) {
        if (r4d_numel(q) < M * n || !r4d_contig(q)) return R4D_NO(RAD_E_SHAPE);
        if (r4d_numel(s) < M || !r4d_contig(s)) return R4D_NO(RAD_E_SHAPE);
    }
    if (!r4d_aligned(x->data, 16)) return R4D_NO(RAD_E_ALIGN);

    G4RotArgs rot_base{};
    if (with_rot) {
        const long long planes = r4d_geti_or(a, "planes", 1);
        if (planes < 1 || planes > 4) return R4D_NO(RAD_E_SHAPE);
        rot_base.planes = (int)planes;
        for (int p = 0; p < rot_base.planes; ++p) {
            const RadTensor* ts = r4d_opt(a, 3 + p);
            if (!ts || !ts->data) return R4D_NO(RAD_E_INVAL);
            if (ts->dtype != RAD_F16 || !r4d_contig(ts) || r4d_numel(ts) != n)
                return R4D_NO(RAD_E_SHAPE);
            if (!r4d_aligned(ts->data, 8)) return R4D_NO(RAD_E_ALIGN);
            rot_base.suh[p] = static_cast<const uint16_t*>(ts->data);
        }
        for (int p = rot_base.planes; p < 4; ++p) rot_base.suh[p] = rot_base.suh[0];
        if (aqo->rank != 2 || aqo->stride[1] != 1 || aqo->shape[0] < M ||
            aqo->shape[1] < planes * n || aqo->stride[0] < planes * n)
            return R4D_NO(RAD_E_SHAPE);
        if (!r4d_aligned(aqo->data, 16) || (aqo->stride[0] & 7) != 0)
            return R4D_NO(RAD_E_ALIGN);
        if (!r4d_aligned(w->data, (w->dtype == RAD_F32) ? 16 : 8))
            return R4D_NO(RAD_E_ALIGN);
        if (has_y && (!r4d_aligned(y->data, 8) || (yp & 3) != 0))
            return R4D_NO(RAD_E_ALIGN);
        rot_base.aq_out = static_cast<uint16_t*>(aqo->data);
        rot_base.aq_ld  = (uint32_t)aqo->stride[0];
    }

    const float eps     = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd    = (float)r4d_getf(a, "wadd", 0.0);
    const uint32_t scf  = sc ? (uint32_t)(sc->dtype == RAD_F32 ? 1u : 0u) : 0u;
    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) &&
                           (M <= (unbounded ? kG4ArChunkM : 64));

    long long gate_raw = 0;
    const bool has_gate = (!in->host) && (rad_args_geti(a, "link_gate", &gate_raw) == RAD_OK) &&
                          (gate_raw != 0);
    long long*    const gate_full = has_gate ? reinterpret_cast<long long*>((uintptr_t)gate_raw) : nullptr;
    unsigned int* const gctr_full = has_gate ? reinterpret_cast<unsigned int*>((uintptr_t)in->gate_ctr) : nullptr;

    const long long chunk_m = in->chunk_m;
    for (long long m0 = 0; m0 < M; m0 += chunk_m) {
        const long long Mc = (M - m0 < chunk_m) ? (M - m0) : chunk_m;
        if (Mc * n > in->max_numel) return R4D_NO(RAD_E_SHAPE);
        const bool last_chunk = (m0 + Mc >= M);
        long long*    const gate_p = last_chunk ? gate_full : nullptr;
        unsigned int* const gctr_p = last_chunk ? gctr_full : nullptr;

        uint16_t* const x_ptr = static_cast<uint16_t*>(x->data) + m0 * n;
        uint16_t* const r_ptr = rs    ? (static_cast<uint16_t*>(rs->data) + m0 * rp) : nullptr;
        uint16_t* const y_ptr = has_y ? (static_cast<uint16_t*>(y->data)  + m0 * yp) : nullptr;
        G4RotArgs rot_c = rot_base;
        if (with_rot) rot_c.aq_out = rot_base.aq_out + m0 * rot_base.aq_ld;

        if (in->world == 2) {
            const bool use512 = (Mc <= 16 && n >= 2048);
            const uint32_t thr = use512 ? 512u : 256u;
            int nb_cap = in->max_blocks;
            if (chain && !unbounded)
                nb_cap = use512 ? kG4ArMaxBlocks512 : kG4ArMaxBlocks256;
            uint32_t nb = (uint32_t)Mc;
            if (nb > (uint32_t)nb_cap) nb = (uint32_t)nb_cap;
            if (nb < 1u) nb = 1u;
            const bool single_reg_lds = ((uint32_t)Mc <= nb) && ((n >> 3) <= (long long)(thr * (use512 ? 2u : 4u)));
            const uint32_t lds = (use512 || with_rot || single_reg_lds)
                ? (uint32_t)((size_t)n * sizeof(uint16_t))
                : 0u;
            if (lds > 60u * 1024u) return R4D_NO(RAD_E_SHAPE);

            G4Ar2Args ka;
            std::memset(&ka, 0, sizeof(ka));
            ka.x             = x_ptr;
            ka.res           = r_ptr;
            ka.w             = w->data;
            ka.wp            = wp ? wp->data : nullptr;
            ka.sc            = sc ? sc->data : nullptr;
            ka.y             = y_ptr;
            ka.peer_base     = reinterpret_cast<int4*>((uintptr_t)in->peer_scratch[0]);
            ka.my_base       = reinterpret_cast<const int4*>((uintptr_t)in->my_scratch);
            ka.peer_flags    = reinterpret_cast<unsigned int*>((uintptr_t)in->peer_flags[0]);
            ka.my_flags      = reinterpret_cast<unsigned int*>((uintptr_t)in->my_flags);
            ka.seq_ctrs      = reinterpret_cast<unsigned int*>((uintptr_t)in->my_seq);
            ka.gate          = gate_p;
            ka.gate_ctr      = gctr_p;
            ka.stage         = in->my_stage;
            ka.rot           = rot_c;
            ka.M             = (uint32_t)Mc;
            ka.n             = (uint32_t)n;
            ka.r_ld          = (uint32_t)rp;
            ka.y_ld          = (uint32_t)yp;
            ka.sc_f32        = scf;
            ka.slot_stride16 = (uint32_t)in->slot16;
            ka.nbw           = (uint32_t)in->max_blocks;
            ka.host          = (uint32_t)in->host;
            ka.eps           = eps;
            ka.wadd          = wadd;

            int rc = RAD_OK;
#define G4_EMIT_AR2(WF, RS, PO, SC, T, RT)                                                    \
    rc = chain                                                                                \
        ? R4D_EMIT(stream, (g4_ar2_sandwich_kernel<WF, RS, PO, SC, T, RT, r4dchain>),         \
                   dim3(nb), dim3(T), lds, ka)                                                \
        : R4D_EMIT(stream, (g4_ar2_sandwich_kernel<WF, RS, PO, SC, T, RT, R4dUnchained>),     \
                   dim3(nb), dim3(T), lds, ka)
#define G4_DISP_AR2_T(WF, RS, PO, SC)                                                         \
    do { if (with_rot) {                                                                      \
             if (thr == 512u) G4_EMIT_AR2(WF, RS, PO, SC, 512u, true);                        \
             else             G4_EMIT_AR2(WF, RS, PO, SC, 256u, true);                        \
         } else {                                                                             \
             if (thr == 512u) G4_EMIT_AR2(WF, RS, PO, SC, 512u, false);                       \
             else             G4_EMIT_AR2(WF, RS, PO, SC, 256u, false);                       \
         } } while (0)
#define G4_DISP_AR2_W(WF)                                                                     \
    do { if (!rs)             G4_DISP_AR2_T(WF, false, false, false);                         \
         else if (!wp && !sc) G4_DISP_AR2_T(WF, true,  false, false);                         \
         else if (wp && !sc)  G4_DISP_AR2_T(WF, true,  true,  false);                         \
         else if (wp && sc)   G4_DISP_AR2_T(WF, true,  true,  true);                          \
         else                 G4_DISP_AR2_T(WF, true,  false, true); } while (0)
            if (w->dtype == RAD_F32) G4_DISP_AR2_W(true);
            else                     G4_DISP_AR2_W(false);
#undef G4_DISP_AR2_W
#undef G4_DISP_AR2_T
#undef G4_EMIT_AR2
            if (rc != RAD_OK) return rc;
        } else {
            /* TP4 path (world == 4): ar_sandwich_rmsnorm (quant_i8=false) or
             * ar_rmsnorm_quant_i8 M=1..4 (quant_i8=true). */
            const bool two_shot = (!quant_i8) && (Mc >= kG4Ar4TwoShotMinM) && ((n >> 3) >= 4);
            const bool use512   = (Mc <= 16 && n >= 2048);
            const uint32_t thr  = use512 ? 512u : 256u;
            int nb_cap = in->max_blocks;
            if (chain && !unbounded)
                nb_cap = use512 ? kG4ArMaxBlocks512 : kG4ArMaxBlocks256;
            uint32_t nb = (uint32_t)Mc;
            if (nb > (uint32_t)nb_cap) nb = (uint32_t)nb_cap;
            if (nb < 1u) nb = 1u;
            const uint32_t lds = (quant_i8 || use512 || with_rot)
                ? (uint32_t)((size_t)n * sizeof(uint16_t))
                : 0u;
            if (lds > 60u * 1024u) return R4D_NO(RAD_E_SHAPE);

            G4Ar4Args ka;
            std::memset(&ka, 0, sizeof(ka));
            ka.x             = x_ptr;
            ka.res           = r_ptr;
            ka.w             = w->data;
            ka.wp            = wp ? wp->data : nullptr;
            ka.sc            = sc ? sc->data : nullptr;
            ka.q             = quant_i8 ? (static_cast<signed char*>(q->data) + m0 * n) : nullptr;
            ka.S             = quant_i8 ? (static_cast<float*>(s->data) + m0) : nullptr;
            ka.y             = y_ptr;
            for (int p = 0; p < 3; ++p) {
                ka.peers.scratch[p] = reinterpret_cast<int4*>((uintptr_t)in->peer_scratch[p]);
                ka.peers.flags[p]   = reinterpret_cast<unsigned int*>((uintptr_t)in->peer_flags[p]);
                ka.peers.rank[p]    = in->peer_rank[p];
            }
            ka.my_base       = reinterpret_cast<int4*>((uintptr_t)in->my_scratch);
            ka.my_flags      = reinterpret_cast<unsigned int*>((uintptr_t)in->my_flags);
            ka.seq_ctrs      = reinterpret_cast<unsigned int*>((uintptr_t)in->my_seq);
            ka.gate          = gate_p;
            ka.gate_ctr      = gctr_p;
            ka.rot           = rot_c;
            ka.M             = (uint32_t)Mc;
            ka.n             = (uint32_t)n;
            ka.r_ld          = (uint32_t)rp;
            ka.y_ld          = (uint32_t)yp;
            ka.sc_f32        = scf;
            ka.slot_stride16 = (uint32_t)in->slot16;
            ka.nbw           = (uint32_t)in->max_blocks;
            ka.rank          = in->rank;
            ka.host          = in->host;
            ka.eps           = eps;
            ka.wadd          = wadd;

            int rc = RAD_OK;
#define G4_EMIT_AR4(WF, RS, PO, SC, T, TS, Q, RT)                                             \
    rc = chain                                                                                \
        ? R4D_EMIT(stream, (g4_ar4_kernel<WF, RS, PO, SC, T, TS, Q, RT, r4dchain>),           \
                   dim3(nb), dim3(T), lds, ka)                                                \
        : R4D_EMIT(stream, (g4_ar4_kernel<WF, RS, PO, SC, T, TS, Q, RT, R4dUnchained>),       \
                   dim3(nb), dim3(T), lds, ka)
#define G4_DISP_AR4_QT(WF, RS, PO, SC)                                                        \
    do {                                                                                      \
        if (quant_i8) {                                                                       \
            if (thr == 512u) G4_EMIT_AR4(WF, RS, PO, SC, 512u, false, true,  false);          \
            else             G4_EMIT_AR4(WF, RS, PO, SC, 256u, false, true,  false);          \
        } else if (with_rot) {                                                                \
            if (two_shot) {                                                                   \
                if (thr == 512u) G4_EMIT_AR4(WF, RS, PO, SC, 512u, true,  false, true);       \
                else             G4_EMIT_AR4(WF, RS, PO, SC, 256u, true,  false, true);       \
            } else {                                                                          \
                if (thr == 512u) G4_EMIT_AR4(WF, RS, PO, SC, 512u, false, false, true);       \
                else             G4_EMIT_AR4(WF, RS, PO, SC, 256u, false, false, true);       \
            }                                                                                 \
        } else if (two_shot) {                                                                \
            if (thr == 512u) G4_EMIT_AR4(WF, RS, PO, SC, 512u, true,  false, false);          \
            else             G4_EMIT_AR4(WF, RS, PO, SC, 256u, true,  false, false);          \
        } else {                                                                              \
            if (thr == 512u) G4_EMIT_AR4(WF, RS, PO, SC, 512u, false, false, false);          \
            else             G4_EMIT_AR4(WF, RS, PO, SC, 256u, false, false, false);          \
        }                                                                                     \
    } while (0)
#define G4_DISP_AR4_W(WF)                                                                     \
    do { if (!rs)             G4_DISP_AR4_QT(WF, false, false, false);                        \
         else if (!wp && !sc) G4_DISP_AR4_QT(WF, true,  false, false);                        \
         else if (wp && !sc)  G4_DISP_AR4_QT(WF, true,  true,  false);                        \
         else if (wp && sc)   G4_DISP_AR4_QT(WF, true,  true,  true);                         \
         else                 G4_DISP_AR4_QT(WF, true,  false, true); } while (0)
            if (w->dtype == RAD_F32) G4_DISP_AR4_W(true);
            else                     G4_DISP_AR4_W(false);
#undef G4_DISP_AR4_W
#undef G4_DISP_AR4_QT
#undef G4_EMIT_AR4
            if (rc != RAD_OK) return rc;
        }
    }
    return has_gate ? RAD_LINK_ENDED : RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_g4_ar_init(const RadParam* p, int n_p,
                                  int rank, int world_size, void** out_inst) {
    const int host = (g4_pgeti_hi(p, n_p, "p2p", 1) == 0) ? 1 : 0;
    return init_g4_ar(p, n_p, rank, world_size, out_inst, host);
}

extern "C" int r4d_rad_g4_ar_host_init(const RadParam* p, int n_p,
                                       int rank, int world_size, void** out_inst) {
    return init_g4_ar(p, n_p, rank, world_size, out_inst, 1);
}

extern "C" void r4d_rad_g4_ar_fini(void* inst) {
    g4_release_inst(static_cast<G4ArInst*>(inst));
}

extern "C" int r4d_rad_g4_ar_sandwich_rmsnorm(const RadArgs* a, RadStream stream) {
    return launch_g4_ar_common(a, stream, false, false);
}

extern "C" int r4d_rad_g4_ar_sandwich_rmsnorm_rot(const RadArgs* a, RadStream stream) {
    return launch_g4_ar_common(a, stream, false, true);
}

extern "C" int r4d_rad_g4_ar_rmsnorm_quant_i8_4rank(const RadArgs* a, RadStream stream) {
    return launch_g4_ar_common(a, stream, true, false);
}
