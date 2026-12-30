// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ar_oneshot_Nrank_exact.hip, r4d_ar_twoshot_Nrank_exact.hip, r4d_ar_mhc_pcn.hip, and kernelcommon/rad_gpu_ar_gather_Nrank.h (v2.10.1), modified for KTQ.
/* r4d_ar8_mhc.hip -- 8-rank chained P2P and host-mailbox collectives + mHC fused junctions for
 * DeepSeek-V4.1 TP8 on RDNA 4 (gfx12xx):
 *   1. `all_reduce` (world_size=8, exact=1, bf16/fp16/fp32): 1-shot & ring-pipelined 2-shot, chained.
 *   2. `all_gather` (world_size=8, bf16/fp16/f32/i32/i8/u8/fp8_e4m3): contiguous & row-interleaved, chained.
 *   3. `ar_mhc_post_collapse_rmsnorm` (world_size=8, wire=0, M=1..64): 1-shot wide + 2-shot tail, chained.
 *   4. `ar_gather_mhc_post_collapse_rmsnorm` (world_size=8, wire=0, M=1..64): 14-operand MoE gather +
 *      shared fold + 8-rank exact AR + mHC post + collapse + rmsnorm (1-shot & 2-shot tail), chained.
 *
 * Every reduction folds ranks 0..7 in ascending rank order in FP32 from 0.0f with one rounding at
 * store, guaranteeing bit-identical outputs across all 8 ranks and against unfused standalone ops. */

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <climits>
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
#include <tuple>
#include <vector>

#include "r4d_ar8_seq.h"
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int       kWs            = 8;
constexpr int       kNPeers        = kWs - 1;
constexpr long      kWakeBytes     = 64;
constexpr long long kSlotCapBytes  = 4LL << 20; /* 4 MiB/slot -> 64 MiB max standing scratch/rank */
constexpr long long kArFenceElems  = 131072LL;  /* matches stock libr4d kArFenceFromElems */
constexpr int       kMaxGatherSlot = 2048;      /* M <= 64, top_k <= 32 */
constexpr int       kOneShotGatherRows = 8;

inline long align16(long v) { return (v + 15L) & ~15L; }
inline long seq_words(long nbw) { return 2L * nbw + 32L; }
inline int ds41_ar8_drain(long long numel) { return numel >= kArFenceElems ? 1 : 3; }
inline long ds41_link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (long)g : 0L;
}
/* all_gather copies raw element bytes without interpreting values; callers frequently pass
 * same-width integer tensors (such as i32 sparse indexer tables) through the f32 4-byte band. */
inline bool ds41_ag_dtype_ok(uint32_t dt, int esize) {
    if (esize == 4) return dt == RAD_F32 || dt == RAD_I32 || dt == RAD_U32;
    if (esize == 2) return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_I16 || dt == RAD_U16;
    if (esize == 1) return dt == RAD_I8 || dt == RAD_U8 || dt == RAD_F8E4M3 ||
                           dt == RAD_F8E5M2 || dt == RAD_BOOL || dt == RAD_E8M0;
    return false;
}
inline int ds41_ar8_max_blocks() {
    if (const char* e = std::getenv("R4D_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e);
        if (cap > 0 && cap < R4D_AR8_MAX_BLOCKS) return cap;
    }
    return R4D_AR8_MAX_BLOCKS;
}

#define DS41_HIPOK(e)                                                                              \
    do {                                                                                           \
        hipError_t _e = (e);                                                                       \
        if (_e != hipSuccess)                                                                      \
            throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e));                \
    } while (0)

long ds41_ipc_alloc(long size, int finegrained) {
    void* p = nullptr;
    if (finegrained) DS41_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             DS41_HIPOK(hipMalloc(&p, size));
    DS41_HIPOK(hipMemset(p, 0, size));
    DS41_HIPOK(hipStreamSynchronize(nullptr));
    return (long)(uintptr_t)p;
}
void ds41_ipc_free(long p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

long ds41_host_alloc(long size) {
    void* p = nullptr;
    DS41_HIPOK(hipHostMalloc(&p, size,
                             hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    std::memset(p, 0, (size_t)size);
    void* d = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
    if (e != hipSuccess || d != p) {
        (void)hipHostFree(p);
        throw std::runtime_error("host mailbox: device pointer mismatch");
    }
    return (long)(uintptr_t)p;
}
void ds41_host_free(long p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

bool ds41_p2p_disabled_env() {
    const char* e = std::getenv("RAD_P2P_OFF");
    if (e && *e && *e != '0') return true;
    const char* p = std::getenv("RADIANCE_P2P");
    if (p && (!std::strcmp(p, "off") || !std::strcmp(p, "0"))) return true;
    return false;
}

int ds41_enable_peer(int peer) {
    int can = 0;
    int self = 0;
    if (hipGetDevice(&self) != hipSuccess) return RAD_E_DEVICE;
    if (self == peer) return RAD_OK;
    if (hipDeviceCanAccessPeer(&can, self, peer) != hipSuccess || !can) return RAD_E_UNSUPPORTED;
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return RAD_OK; }
    if (e != hipSuccess) { (void)hipGetLastError(); return RAD_E_UNSUPPORTED; }
    return RAD_OK;
}

/* ================================================================ 8-rank rendezvous & cache */

struct Ds41Ar8Inst {
    long long group       = 0;
    int       rank        = 0;
    int       world       = kWs;
    int       host        = 0;
    long      slot_bytes  = 0;
    long      slot16      = 0;
    int       max_blocks  = R4D_AR8_MAX_BLOCKS;
    int       n_wgp       = 32;
    long      my_scratch  = 0;
    long      my_flags    = 0;
    long      my_seq      = 0;
    long      my_tail     = 0;
    long      gate_ctr    = 0;
    long      peer_tab    = 0;
    long      peer_scratch[kNPeers] = { 0 };
    long      peer_flags[kNPeers]   = { 0 };
};

struct Ds41Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    uint32_t arrived_mask = 0;
    int      epoch        = 0;
    int      failed       = 0;
    int      failed_epoch = -1;
    long     scratch[kWs] = { 0 };
    long     flags[kWs]   = { 0 };
    int      dev[kWs]     = { 0 };
};

using RvKey = std::tuple<long long, int, long>;
std::mutex                                         g_rv_mu;
std::map<RvKey, std::unique_ptr<Ds41Rendezvous>>   g_rvs;

Ds41Rendezvous& rv_for(long long group, int host, long slot_bytes) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[RvKey(group, host, slot_bytes)];
    if (!r) r.reset(new Ds41Rendezvous());
    return *r;
}

int rv_barrier(Ds41Rendezvous& rv, int rank) {
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)kWs) - 1u;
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

void rv_fail(Ds41Rendezvous& rv, int rank) {
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)kWs) - 1u;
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

struct RvGuard {
    Ds41Rendezvous* rv;
    int             rank;
    RvGuard(Ds41Rendezvous& r, int rk) : rv(&r), rank(rk) {}
    void disarm() { rv = nullptr; }
    ~RvGuard() { if (rv) rv_fail(*rv, rank); }
};

void free_inst(Ds41Ar8Inst* in) {
    if (!in) return;
    if (in->host) {
        ds41_host_free(in->my_scratch);
        ds41_host_free(in->my_flags);
    } else {
        ds41_ipc_free(in->my_scratch);
        ds41_ipc_free(in->my_flags);
    }
    ds41_ipc_free(in->my_seq);
    ds41_ipc_free(in->my_tail);
    ds41_ipc_free(in->gate_ctr);
    ds41_ipc_free(in->peer_tab);
    in->my_scratch = in->my_flags = in->my_seq = in->my_tail = in->gate_ctr = in->peer_tab = 0;
}

int build_inst(Ds41Ar8Inst* in, long long group, int rank, long slot_bytes, int host) {
    if (rank < 0 || rank >= kWs || slot_bytes < 16) return RAD_E_INVAL;
    if (!host && ds41_p2p_disabled_env()) return RAD_E_UNSUPPORTED;

    in->group      = group;
    in->rank       = rank;
    in->world      = kWs;
    in->host       = host;
    in->slot_bytes = align16(slot_bytes);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = R4D_AR8_MAX_BLOCKS;

    Ds41Rendezvous& rv = rv_for(group, host, in->slot_bytes);
    RvGuard guard(rv, rank);

    int dev = 0;
    try {
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        int n_cu = 0;
        if (hipDeviceGetAttribute(&n_cu, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
            n_cu > 0) {
            in->n_wgp = (n_cu / 2 > 0) ? (n_cu / 2) : 1;
        }
        const long total_scratch = 2L * kWs * in->slot_bytes;
        const long flag_bytes    = (long)in->max_blocks * kWs * 4L + kWakeBytes;
        if (host) {
            in->my_scratch = ds41_host_alloc(total_scratch);
            in->my_flags   = ds41_host_alloc(flag_bytes);
        } else {
            in->my_scratch = ds41_ipc_alloc(total_scratch, 1);
            in->my_flags   = ds41_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq   = ds41_ipc_alloc(seq_words(in->max_blocks) * 4L, 0);
        in->my_tail  = ds41_ipc_alloc(64L, 0);
        in->gate_ctr = ds41_ipc_alloc(64L, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_deepseek41] ar8 init failed (rank %d, host=%d): %s\n",
                     rank, host, e.what());
        return RAD_E_DEVICE;
    }

    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = in->my_scratch;
        rv.flags[rank]   = in->my_flags;
        rv.dev[rank]     = dev;
    }

    int rc = rv_barrier(rv, rank);
    if (rc != RAD_OK) { guard.disarm(); return rc; }

    int pi = 0;
    for (int r = 0; r < kWs; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) return RAD_E_STATE;
        in->peer_scratch[pi] = rv.scratch[r];
        in->peer_flags[pi]   = rv.flags[r];
        if (!host && rv.dev[r] != dev) {
            const int prc = ds41_enable_peer(rv.dev[r]);
            if (prc != RAD_OK) return prc;
        }
        ++pi;
    }

    try {
        Ds41Ar8PeerTab htab{};
        for (int i = 0; i < kNPeers; ++i) {
            htab.scratch[i] = (int4*)(uintptr_t)in->peer_scratch[i];
            htab.flags[i]   = (unsigned int*)(uintptr_t)in->peer_flags[i];
            htab.rank[i]    = i < rank ? i : i + 1;
        }
        htab.my_base       = (int4*)(uintptr_t)in->my_scratch;
        htab.my_flags      = (unsigned int*)(uintptr_t)in->my_flags;
        htab.seq_ctrs      = (unsigned int*)(uintptr_t)in->my_seq;
        htab.tail          = (unsigned int*)(uintptr_t)in->my_tail;
        htab.gate_ctr      = (unsigned int*)(uintptr_t)in->gate_ctr;
        htab.slot_stride16 = (int)in->slot16;
        in->peer_tab = ds41_ipc_alloc((long)sizeof(Ds41Ar8PeerTab), 0);
        DS41_HIPOK(hipMemcpy((void*)(uintptr_t)in->peer_tab, &htab, sizeof(htab),
                             hipMemcpyHostToDevice));
        DS41_HIPOK(hipStreamSynchronize(nullptr));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_deepseek41] ar8 peer_tab upload failed (rank %d): %s\n",
                     rank, e.what());
        return RAD_E_DEVICE;
    }

    rc = rv_barrier(rv, rank);
    guard.disarm();
    return rc;
}

struct Ar8Key {
    long long group;
    int       rank;
    long      slot_bytes;
    int       host;
    bool operator==(const Ar8Key& o) const {
        return group == o.group && rank == o.rank && slot_bytes == o.slot_bytes && host == o.host;
    }
};
struct Ar8Slot {
    Ar8Key       key;
    Ds41Ar8Inst* in = nullptr;
    int          refs = 0;
};

std::mutex           g_cache_mu;
std::vector<Ar8Slot> g_cache;

int acquire_inst(const Ar8Key& k, Ds41Ar8Inst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (Ar8Slot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    Ds41Ar8Inst* in = new (std::nothrow) Ds41Ar8Inst();
    if (!in) return RAD_E_NOMEM;
    const int rc = build_inst(in, k.group, k.rank, k.slot_bytes, k.host);
    if (rc != RAD_OK) { free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(Ar8Slot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release_inst(Ds41Ar8Inst* in) {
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

inline const Ds41Ar8PeerTab* peer_tab_of(const Ds41Ar8Inst* in) {
    return reinterpret_cast<const Ds41Ar8PeerTab*>((uintptr_t)in->peer_tab);
}

/* ================================================================ 1. all_reduce (8-rank exact) */

template <typename T, int LANES, class CH>
__global__ __launch_bounds__(1024) void ds41_ar8_oneshot_kernel(
    const int4* __restrict__ in4, const Ds41Ar8PeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs,
    int n16, int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    __shared__ unsigned int s_seq, s_slot;
    r4d_ar8_link_wake<kWs>(ptab);
    r4d_ar8_seq_take(seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const unsigned int u_n16 = (unsigned int)n16;
    const unsigned int w = (u_n16 + nb - 1u) / nb;
    const unsigned int start = b * w;
    unsigned int end = start + w;
    if (end > u_n16) end = u_n16;

    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * (size_t)slot_stride16;
    for (unsigned int k = start + tid; k < end; k += nt) {
        const int4 v = in4[k];
#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[k] = v;
    }

    r4d_ar8_handshake<kWs>(ptab, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar8_link_landed(gate, gate_word, gate_ctr, nb, tid);

    const int4* const my_slot = my_base + (size_t)parity * kWs * (size_t)slot_stride16;
    for (unsigned int k = start + tid; k < end; k += nt)
        out4[k] = r4d_ar8_vsum_base<kWs, T, LANES>(my_slot, (size_t)slot_stride16, in4, rank, (size_t)k);

    if constexpr (CH::on) r4d_chain_done();
}

template <typename T, class CH>
__global__ __launch_bounds__(1024) void ds41_ar8_oneshot_elem_kernel(
    const T* __restrict__ in_t, const Ds41Ar8PeerTab* __restrict__ ptab,
    const T* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    T* __restrict__ out_t, unsigned int* __restrict__ seq_ctrs,
    int nelem, int slot_stride_e, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    __shared__ unsigned int s_seq, s_slot;
    r4d_ar8_link_wake<kWs>(ptab);
    r4d_ar8_seq_take(seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const unsigned int u_nelem = (unsigned int)nelem;
    const unsigned int w = (u_nelem + nb - 1u) / nb;
    const unsigned int start = b * w;
    unsigned int end = start + w;
    if (end > u_nelem) end = u_nelem;

    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * (size_t)slot_stride_e;
    for (unsigned int k = start + tid; k < end; k += nt) {
        const T v = in_t[k];
#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p)
            (reinterpret_cast<T*>(ptab->scratch[p]) + peer_off)[k] = v;
    }

    r4d_ar8_handshake<kWs>(ptab, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar8_link_landed(gate, gate_word, gate_ctr, nb, tid);

    const T* const my_slot = my_base + (size_t)parity * kWs * (size_t)slot_stride_e;
    for (unsigned int k = start + tid; k < end; k += nt) {
        float acc = 0.0f;
#pragma unroll 1
        for (int r = 0; r < kWs; ++r) {
            const T* sp = (r == rank) ? in_t : (my_slot + (size_t)r * (size_t)slot_stride_e);
            acc += r4d_ar8_to_f(sp[k]);
        }
        T o;
        r4d_ar8_from_f(acc, o);
        out_t[k] = o;
    }

    if constexpr (CH::on) r4d_chain_done();
}

template <typename T, int LANES, class CH>
__global__ __launch_bounds__(1024) void ds41_ar8_twoshot_kernel(
    const int4* __restrict__ in4, const Ds41Ar8PeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs,
    int n16, int slot_stride16, int rank, int drain, int acq, int pub, int pieces,
    long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    __shared__ unsigned int s_seq, s_slot;
    r4d_ar8_seq_take(seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
    const unsigned int v0 = 2u * s_seq - 1u;
    const int parity = (int)s_slot;

    const int base = n16 / kWs, rem = n16 % kWs;
    const unsigned int u_sh_max = (unsigned int)(base + (rem ? 1 : 0));
#define DS41_SH_OFF(o) ((o) * base + ((o) < rem ? (o) : rem))
#define DS41_SH_LEN(o) (base + ((o) < rem ? 1 : 0))

    const unsigned int w = (u_sh_max + nb - 1u) / nb;
    const unsigned int w0 = b * w;
    unsigned int w1 = w0 + w;
    if (w1 > u_sh_max) w1 = u_sh_max;
    const unsigned int pw = (w + (unsigned int)pieces - 1u) / (unsigned int)pieces;

    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * (size_t)slot_stride16;
    const int4* const my_slot = my_base + (size_t)parity * kWs * (size_t)slot_stride16;
    const int4* const self_in = in4 + (size_t)DS41_SH_OFF(rank);
    int4* const my_out = out4 + (size_t)DS41_SH_OFF(rank);

    auto push1 = [&](int j) {
        const unsigned int p0 = w0 + (unsigned int)j * pw;
        const unsigned int p1 = p0 + pw < w1 ? p0 + pw : w1;
#pragma unroll 1
        for (int i = 0; i < kNPeers; ++i) {
            const int p = (i + rank) % kNPeers;
            const int owner = ptab->rank[p];
            const int4* s1 = in4 + (size_t)DS41_SH_OFF(owner);
            int4* dst = ptab->scratch[p] + peer_off;
            const unsigned int o_len = (unsigned int)DS41_SH_LEN(owner);
            const unsigned int lim = p1 < o_len ? p1 : o_len;
            for (unsigned int k = p0 + tid; k < lim; k += nt) dst[k] = s1[k];
        }
    };

    auto reduce2 = [&](int j) {
        const unsigned int p0 = w0 + (unsigned int)j * pw;
        const unsigned int p1 = p0 + pw < w1 ? p0 + pw : w1;
        const unsigned int r_len = (unsigned int)DS41_SH_LEN(rank);
        const unsigned int my_lim = p1 < r_len ? p1 : r_len;
        for (unsigned int k = p0 + tid; k < my_lim; k += nt) {
            const int4 o = r4d_ar8_vsum_base<kWs, T, LANES>(my_slot, (size_t)slot_stride16,
                                                            self_in, rank, (size_t)k);
            my_out[k] = o;
#pragma unroll 1
            for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[u_sh_max + k] = o;
        }
    };

    auto assemble = [&](int j) {
        const unsigned int p0 = w0 + (unsigned int)j * pw;
        const unsigned int p1 = p0 + pw < w1 ? p0 + pw : w1;
#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p) {
            const int owner = ptab->rank[p];
            const int4* srcB = my_slot + (size_t)owner * (size_t)slot_stride16 + u_sh_max;
            int4* dst = out4 + (size_t)DS41_SH_OFF(owner);
            const unsigned int o_len = (unsigned int)DS41_SH_LEN(owner);
            const unsigned int lim = p1 < o_len ? p1 : o_len;
            for (unsigned int k = p0 + tid; k < lim; k += nt) dst[k] = srcB[k];
        }
    };

    push1(0);
    r4d_ar8_handshake<kWs>(ptab, my_flags, b, rank, v0, drain, acq, pub);
#pragma unroll 1
    for (int j = 0; j < pieces; ++j) {
        if (j + 1 < pieces) push1(j + 1);
        reduce2(j);
        if (j > 0) assemble(j - 1);
        r4d_ar8_handshake<kWs>(ptab, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
    r4d_ar8_link_landed(gate, gate_word, gate_ctr, nb, tid);
    assemble(pieces - 1);
#undef DS41_SH_OFF
#undef DS41_SH_LEN
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================ 2. all_gather (8-rank) */

__device__ __forceinline__ size_t ag8_dst(unsigned int k, int row16, int n16, int who, int dp16) {
    if (row16 <= 0)
        return (size_t)(unsigned int)who * (size_t)(unsigned int)(dp16 > 0 ? dp16 : n16) + (size_t)k;
    if (row16 >= n16) return (size_t)(unsigned int)who * (size_t)(unsigned int)n16 + (size_t)k;
    const unsigned int r16 = (unsigned int)row16;
    const unsigned int m = k / r16, c = k - m * r16;
    return (size_t)m * (size_t)(unsigned int)dp16 + (size_t)(unsigned int)who * (size_t)r16 + (size_t)c;
}

__device__ __forceinline__ size_t ag8_src(unsigned int k, int row16, int n16, int sp16) {
    if (row16 <= 0 || row16 >= n16 || sp16 == row16) return (size_t)k;
    const unsigned int r16 = (unsigned int)row16;
    const unsigned int m = k / r16, c = k - m * r16;
    return (size_t)m * (size_t)(unsigned int)sp16 + (size_t)c;
}

template <class CH>
__global__ __launch_bounds__(1024) void ds41_ag8_kernel(
    const int4* __restrict__ in4, const Ds41Ar8PeerTab* __restrict__ ptab,
    const int4* __restrict__ my_base, int4* __restrict__ out4,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int n16, int slot_stride16, int rank, int row16, int dp16, int sp16,
    int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    __shared__ unsigned int s_seq, s_slot;
    r4d_ar8_link_wake<kWs>(ptab);
    r4d_ar8_seq_take(seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const unsigned int u_n16 = (unsigned int)n16;
    const unsigned int w = (u_n16 + nb - 1u) / nb;
    const unsigned int start = b * w;
    unsigned int end = start + w;
    if (end > u_n16) end = u_n16;

    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * (size_t)slot_stride16;
    for (unsigned int k = start + tid; k < end; k += nt) {
        const int4 v = in4[ag8_src(k, row16, n16, sp16)];
#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[k] = v;
    }

    r4d_ar8_handshake<kWs>(ptab, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar8_link_landed(gate, gate_word, gate_ctr, nb, tid);

    const int4* const my_slot = my_base + (size_t)parity * kWs * (size_t)slot_stride16;
    for (unsigned int k = start + tid; k < end; k += nt) {
        const size_t k0 = ag8_src(k, row16, n16, sp16);
#pragma unroll 1
        for (int r = 0; r < kWs; ++r) {
            const int4* sp = (r == rank) ? in4 : (my_slot + (size_t)r * (size_t)slot_stride16);
            out4[ag8_dst(k, row16, n16, r, dp16)] = sp[r == rank ? k0 : (size_t)k];
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <typename E, class CH>
__global__ __launch_bounds__(1024) void ds41_ag8_elem_kernel(
    const E* __restrict__ in_e, const Ds41Ar8PeerTab* __restrict__ ptab,
    const E* __restrict__ my_base, E* __restrict__ out_e,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int nelem, int slot_stride_e, int rank, int row_e, int dp_e, int sp_e,
    int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
    if constexpr (CH::on) r4d_chain_wait();
    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    __shared__ unsigned int s_seq, s_slot;
    r4d_ar8_link_wake<kWs>(ptab);
    r4d_ar8_seq_take(seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const unsigned int u_nelem = (unsigned int)nelem;
    const unsigned int w = (u_nelem + nb - 1u) / nb;
    const unsigned int start = b * w;
    unsigned int end = start + w;
    if (end > u_nelem) end = u_nelem;

    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * (size_t)slot_stride_e;
    for (unsigned int k = start + tid; k < end; k += nt) {
        const E v = in_e[ag8_src(k, row_e, nelem, sp_e)];
#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p)
            (reinterpret_cast<E*>(ptab->scratch[p]) + peer_off)[k] = v;
    }

    r4d_ar8_handshake<kWs>(ptab, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar8_link_landed(gate, gate_word, gate_ctr, nb, tid);

    const E* const my_slot = my_base + (size_t)parity * kWs * (size_t)slot_stride_e;
    for (unsigned int k = start + tid; k < end; k += nt) {
        const size_t k0 = ag8_src(k, row_e, nelem, sp_e);
#pragma unroll 1
        for (int r = 0; r < kWs; ++r) {
            const E* sp = (r == rank) ? in_e : (my_slot + (size_t)r * (size_t)slot_stride_e);
            out_e[ag8_dst(k, row_e, nelem, r, dp_e)] = sp[r == rank ? k0 : (size_t)k];
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================ 3. ar_mhc_post_collapse_rmsnorm (8-rank) */

#define DS41_PCN8_DECL                                                                             \
    uint16_t* __restrict__ x, const uint16_t* __restrict__ h, int hp,                              \
    const float* __restrict__ post, const float* __restrict__ comb,                                \
    uint16_t* __restrict__ out, int op, const float* __restrict__ pre,                             \
    uint16_t* __restrict__ xc, uint32_t xc_ld, const void* __restrict__ w,                         \
    uint16_t* __restrict__ y, uint32_t y_ld, const Ds41Ar8PeerTab* __restrict__ ptab,              \
    uint32_t m_n_nbt, float eps, float wadd, float mult,                                           \
    uint32_t ar_ctrl, uint32_t pcn_st0, uint32_t pcn_st1, long long* gate

inline uint32_t ds41_pack_m_n_nbt(int M, uint32_t n, int nbt) {
    return (n & 0xffffu) | (((uint32_t)M & 0xffu) << 16) | (((uint32_t)nbt & 0xffu) << 24);
}
#define DS41_UNPACK_M_N_NBT(v)                                                                     \
    const uint32_t n = (v) & 0xffffu;                                                              \
    const int M = (int)(((v) >> 16) & 0xffu), nbt = (int)(((v) >> 24) & 0xffu)

inline uint32_t ds41_pack_u16x2(int hi, int lo) {
    return ((uint32_t)(hi & 0xffff) << 16) | (uint32_t)(lo & 0xffff);
}
#define DS41_UNPACK_PCN_ST(s0, s1)                                                                 \
    const int ptp = (int)((s0) >> 16), cbp = (int)((s0) & 0xffffu),                                \
              pp = (int)((s1) >> 16), pst = (int)((s1) & 0xffffu)

inline uint32_t ds41_pack_ar_ctrl(int hc, int rank, int drain, int acq, int pub) {
    return ((uint32_t)drain & 0xfu) | (((uint32_t)acq & 0xfu) << 4) |
           (((uint32_t)pub & 0xfu) << 8) | (((uint32_t)rank & 0xffu) << 16) |
           (((uint32_t)hc & 0xffu) << 24);
}
#define DS41_UNPACK_AR_CTRL(c)                                                                     \
    const int drain = (int)((c) & 0xfu), acq = (int)(((c) >> 4) & 0xfu),                           \
              pub = (int)(((c) >> 8) & 0xfu), rank = (int)(((c) >> 16) & 0xffu),                   \
              hc = (int)(((c) >> 24) & 0xffu)

template <bool WF32, uint32_t THR, int HCM, class CH>
__global__ __launch_bounds__(THR) void ds41_ar8_mhc_pcn_wide_kernel(DS41_PCN8_DECL) {
    if constexpr (CH::on) r4d_chain_wait();
    DS41_UNPACK_M_N_NBT(m_n_nbt);
    (void)nbt;
    DS41_UNPACK_AR_CTRL(ar_ctrl);
    DS41_UNPACK_PCN_ST(pcn_st0, pcn_st1);
    extern __shared__ __attribute__((aligned(16))) uint16_t x_lds[];
    __shared__ Ds41PcnLds pcn_lds;
    __shared__ unsigned int s_seq, s_slot;
    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    const unsigned int uM = (unsigned int)M;
    const unsigned int r0 = (b * uM) / nb, r1 = ((b + 1u) * uM) / nb;

    r4d_ar8_link_wake<kWs>(ptab);
    r4d_ar8_seq_take(ptab->seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const size_t slot_stride16 = (size_t)ptab->slot_stride16;
    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * slot_stride16;
    const unsigned int wpr = n >> 3;
    const int4* const in4 = (const int4*)x;
    for (unsigned int k = r0 * wpr + tid; k < r1 * wpr; k += THR) {
        const int4 v = in4[k];
#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[k] = v;
    }

    r4d_ar8_handshake<kWs>(ptab, ptab->my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar8_link_landed(gate, gate_word, ptab->gate_ctr, nb, tid);

    const int4* const my_slot = ptab->my_base + (size_t)parity * kWs * slot_stride16;
    int4* const lds4 = (int4*)x_lds;
    for (unsigned int row = r0; row < r1; ++row) {
        int4* const xr4 = (int4*)(x + (size_t)row * n);
        for (unsigned int k = tid; k < wpr; k += THR) {
            const int4 o = r4d_ar8_vsum_base<kWs, __hip_bfloat16, 8>(
                my_slot, slot_stride16, in4, rank, (size_t)row * (size_t)wpr + (size_t)k);
            xr4[k] = o;
            lds4[k] = o;
        }
        lds_barrier();
        ds41_ar_mhc_pcn_row<WF32, THR, HCM>(
            x_lds, h + (size_t)row * (size_t)(unsigned int)hp,
            post + (size_t)row * (size_t)(unsigned int)ptp,
            comb + (size_t)row * (size_t)(unsigned int)cbp,
            out + (size_t)row * (size_t)(unsigned int)op,
            pre + (size_t)row * (size_t)(unsigned int)pp, pst,
            xc ? xc + (size_t)row * xc_ld : nullptr, w, y + (size_t)row * y_ld,
            n, hc, eps, wadd, mult, pcn_lds);
        if (row + 1u < r1) __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <bool WF32, int HCM, class CH>
__global__ __launch_bounds__(1024) void ds41_ar8_mhc_pcn_tail_kernel(DS41_PCN8_DECL) {
    if constexpr (CH::on) r4d_chain_wait();
    DS41_UNPACK_M_N_NBT(m_n_nbt);
    DS41_UNPACK_AR_CTRL(ar_ctrl);
    DS41_UNPACK_PCN_ST(pcn_st0, pcn_st1);
    constexpr uint32_t THR = 1024;
    __shared__ Ds41PcnLds pcn_lds;
    __shared__ unsigned int s_seq, s_slot;
    const unsigned int b = blockIdx.x, u_nbt = (unsigned int)nbt;
    const unsigned int ep = gridDim.x - u_nbt, tid = threadIdx.x, nt = THR;

    r4d_ar8_seq_take_nbt(ptab->seq_ctrs, R4D_AR8_MAX_BLOCKS, nbt, s_seq, s_slot);

    if (b < u_nbt) {
        const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
        const unsigned int s = s_seq;
        const int parity = (int)s_slot;
        int4* const x4 = (int4*)x;
        const int n16 = (int)(((long)M * n) >> 3);
        const int base = n16 / kWs, rem = n16 % kWs;
        const unsigned int u_sh_max = (unsigned int)(base + (rem ? 1 : 0));
#define DS41_T_OFF(o) ((o) * base + ((o) < rem ? (o) : rem))
#define DS41_T_LEN(o) (base + ((o) < rem ? 1 : 0))
        const unsigned int wd = (u_sh_max + u_nbt - 1u) / u_nbt;
        const unsigned int w0 = b * wd;
        unsigned int w1 = w0 + wd;
        if (w1 > u_sh_max) w1 = u_sh_max;

        const size_t slot_stride16 = (size_t)ptab->slot_stride16;
        const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * slot_stride16;
        const int4* const my_slot = ptab->my_base + (size_t)parity * kWs * slot_stride16;

#pragma unroll 1
        for (int i = 0; i < kNPeers; ++i) {
            const int p = (i + rank) % kNPeers;
            const int owner = ptab->rank[p];
            const int4* src1 = x4 + (size_t)DS41_T_OFF(owner);
            int4* dst = ptab->scratch[p] + peer_off;
            const unsigned int o_len = (unsigned int)DS41_T_LEN(owner);
            const unsigned int lim = w1 < o_len ? w1 : o_len;
            for (unsigned int k = w0 + tid; k < lim; k += nt) dst[k] = src1[k];
        }
        r4d_ar8_handshake<kWs>(ptab, ptab->my_flags, b, rank, 2u * s - 1u, drain, acq, pub);

        int4* const my_out = x4 + (size_t)DS41_T_OFF(rank);
        const unsigned int r_len = (unsigned int)DS41_T_LEN(rank);
        const unsigned int my_lim = w1 < r_len ? w1 : r_len;
        for (unsigned int k = w0 + tid; k < my_lim; k += nt) {
            const int4 o = r4d_ar8_vsum_base<kWs, __hip_bfloat16, 8>(
                my_slot, slot_stride16, my_out, rank, (size_t)k);
            my_out[k] = o;
#pragma unroll 1
            for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[u_sh_max + k] = o;
        }
        r4d_ar8_handshake<kWs>(ptab, ptab->my_flags, b, rank, 2u * s, drain, acq, pub);
        r4d_ar8_link_landed(gate, gate_word, ptab->gate_ctr, u_nbt, tid);

#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p) {
            const int owner = ptab->rank[p];
            const int4* srcB = my_slot + (size_t)owner * slot_stride16 + u_sh_max;
            int4* dst = x4 + (size_t)DS41_T_OFF(owner);
            const unsigned int o_len = (unsigned int)DS41_T_LEN(owner);
            const unsigned int lim = w1 < o_len ? w1 : o_len;
            for (unsigned int k = w0 + tid; k < lim; k += nt) dst[k] = srcB[k];
        }
#undef DS41_T_OFF
#undef DS41_T_LEN
        __syncthreads();
        if (tid == 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_fetch_add(&ptab->tail[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        if (tid == 0u) {
            unsigned long long z = 0;
            while (__hip_atomic_load(&ptab->tail[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   u_nbt) {
                __builtin_amdgcn_s_sleep(1);
                if (++z > R4D_AR8_SPIN_MAX) __builtin_trap();
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const unsigned int uM = (unsigned int)M;
        for (unsigned int row = b - u_nbt; row < uM; row += ep) {
            ds41_ar_mhc_pcn_row<WF32, THR, HCM>(
                x + (size_t)row * n, h + (size_t)row * (size_t)(unsigned int)hp,
                post + (size_t)row * (size_t)(unsigned int)ptp,
                comb + (size_t)row * (size_t)(unsigned int)cbp,
                out + (size_t)row * (size_t)(unsigned int)op,
                pre + (size_t)row * (size_t)(unsigned int)pp, pst,
                xc ? xc + (size_t)row * xc_ld : nullptr, w, y + (size_t)row * y_ld,
                n, hc, eps, wadd, mult, smem.pcn);
            if (row + ep < uM) __syncthreads();
        }
        __syncthreads();
        if (tid == 0u) {
            const unsigned int prev =
                __hip_atomic_fetch_add(&ptab->tail[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == ep) {
                __hip_atomic_store(&ptab->tail[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&ptab->tail[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================ 4. ar_gather_mhc_post_collapse_rmsnorm */

struct Ds41GatherArgs {
    const uint16_t* ye;
    const void*     ew;
    const int32_t*  sorted;
    const uint16_t* sh;
    const void*     sg;
    int      ye_ld, sh_ld;
    uint32_t ew_sg_ld; /* hi16: ew_ld, lo16: sg_ld */
    uint32_t meta; /* bit0: sig, bit1: ew_f32, bit2: sg_f32, bits 8..15: top_k, bits 16..31: T */
    __device__ __forceinline__ int ew_ld()  const { return (int)(ew_sg_ld >> 16); }
    __device__ __forceinline__ int sg_ld()  const { return (int)(ew_sg_ld & 0xffffu); }
    __device__ __forceinline__ int sig()    const { return (int)(meta & 1u); }
    __device__ __forceinline__ int ew_f32() const { return (int)((meta >> 1) & 1u); }
    __device__ __forceinline__ int sg_f32() const { return (int)((meta >> 2) & 1u); }
    __device__ __forceinline__ int top_k()  const { return (int)((meta >> 8) & 0xffu); }
    __device__ __forceinline__ int T()      const { return (int)(meta >> 16); }
};

__device__ __forceinline__ int4 ds41_gather_word(
    const Ds41GatherArgs& G, const int16_t* __restrict__ s_i, const float* __restrict__ s_w,
    const float* __restrict__ s_g, unsigned int row, unsigned int r_loc, unsigned int i0) {
    const unsigned int K = (unsigned int)G.top_k();
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    constexpr unsigned int kU = 4u;
    for (unsigned int j0 = 0u; j0 < K; j0 += kU) {
        int4 v[kU];
        int  ii[kU];
#pragma unroll
        for (unsigned int u = 0u; u < kU; ++u) {
            ii[u] = (j0 + u < K) ? (int)s_i[r_loc * K + j0 + u] : -1;
            v[u]  = *reinterpret_cast<const int4*>(
                G.ye + (size_t)(unsigned int)(ii[u] < 0 ? 0 : ii[u]) * (size_t)(unsigned int)G.ye_ld +
                (size_t)i0);
        }
#pragma unroll
        for (unsigned int u = 0u; u < kU; ++u) {
            if (ii[u] < 0) continue;
            const float wj = s_w[r_loc * K + j0 + u];
            const uint16_t* ve = reinterpret_cast<const uint16_t*>(&v[u]);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += wj * bf16_to_f32(ve[e]);
        }
    }
    int4 out;
    uint16_t* oe = reinterpret_cast<uint16_t*>(&out);
    if (!G.sh) {
#pragma unroll
        for (int e = 0; e < 8; ++e) oe[e] = ds_bf16_rne(acc[e]);
    } else {
        const float gate = s_g[r_loc];
        const int4 sh4 = *reinterpret_cast<const int4*>(
            G.sh + (size_t)row * (size_t)(unsigned int)G.sh_ld + (size_t)i0);
        const uint16_t* shp = reinterpret_cast<const uint16_t*>(&sh4);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t g  = ds_bf16_rne(acc[e]);
            const uint16_t pr = ds_bf16_rne(bf16_to_f32(shp[e]) * gate);
            oe[e] = ds_bf16_rne(bf16_to_f32(pr) + bf16_to_f32(g));
        }
    }
    return out;
}

__device__ __forceinline__ void ds41_build_gather_lds(
    const Ds41GatherArgs& G, unsigned int row_lo, unsigned int nrow,
    int16_t* s_i, float* s_w, float* s_g) {
    static_assert(kMaxGatherSlot <= 32767, "gather slot index fits in int16_t");
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int K = (unsigned int)G.top_k();
    for (unsigned int i = tid; i < nrow * K; i += nt) s_i[i] = (int16_t)-1;
    lds_barrier();
    const int lo = (int)(row_lo * K), hi = (int)((row_lo + nrow) * K);
    const unsigned int total_t = (unsigned int)G.T();
    for (unsigned int i = tid; i < total_t; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = (int16_t)i;
    }
    const int is_ew32 = G.ew_f32();
    const size_t ewld = (size_t)(unsigned int)G.ew_ld();
    for (unsigned int i = tid; i < nrow * K; i += nt) {
        const unsigned int rr = row_lo + i / K, jj = i % K;
        s_w[i] = is_ew32 ? ((const float*)G.ew)[(size_t)rr * ewld + (size_t)jj]
                         : bf16_to_f32(((const uint16_t*)G.ew)[(size_t)rr * ewld + (size_t)jj]);
    }
    if (G.sh) {
        const int is_sg32 = G.sg_f32(), do_sig = G.sig();
        const size_t sgld = (size_t)(unsigned int)G.sg_ld();
        for (unsigned int r = tid; r < nrow; r += nt) {
            const unsigned int rr = row_lo + r;
            const float v0 = is_sg32 ? ((const float*)G.sg)[(size_t)rr * sgld]
                                     : bf16_to_f32(((const uint16_t*)G.sg)[(size_t)rr * sgld]);
            s_g[r] = do_sig ? (1.0f / (1.0f + expf(-v0))) : v0;
        }
    }
    lds_barrier();
}

template <bool WF32, uint32_t THR, int HCM, class CH>
__global__ __launch_bounds__(THR) void ds41_ar8_gather_mhc_pcn_wide_kernel(
    DS41_PCN8_DECL, Ds41GatherArgs G) {
    if constexpr (CH::on) r4d_chain_wait();
    DS41_UNPACK_M_N_NBT(m_n_nbt);
    (void)nbt;
    DS41_UNPACK_AR_CTRL(ar_ctrl);
    DS41_UNPACK_PCN_ST(pcn_st0, pcn_st1);
    extern __shared__ __attribute__((aligned(16))) uint16_t x_lds[];
    __shared__ Ds41PcnLds pcn_lds;
    __shared__ int16_t s_i[kOneShotGatherRows * 32];
    __shared__ float   s_w[kOneShotGatherRows * 32];
    __shared__ float   s_g[kOneShotGatherRows];
    __shared__ unsigned int s_seq, s_slot;

    const unsigned int b = blockIdx.x, nb = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
    const unsigned int uM = (unsigned int)M;
    const unsigned int r0 = (b * uM) / nb, r1 = ((b + 1u) * uM) / nb;

    r4d_ar8_link_wake<kWs>(ptab);
    r4d_ar8_seq_take(ptab->seq_ctrs, R4D_AR8_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const size_t slot_stride16 = (size_t)ptab->slot_stride16;
    const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * slot_stride16;
    const unsigned int wpr = n >> 3;
    int4* const x4 = (int4*)x;
    /* Chunk rows in slices of <= kOneShotGatherRows so s_i/s_w/s_g never overflow even when nb is
     * capped by R4D_AR_MAX_BLOCKS or WGP count. */
    for (unsigned int rc0 = r0; rc0 < r1; rc0 += (unsigned int)kOneShotGatherRows) {
        const unsigned int rc1 = (rc0 + (unsigned int)kOneShotGatherRows < r1)
                                     ? (rc0 + (unsigned int)kOneShotGatherRows)
                                     : r1;
        ds41_build_gather_lds(G, rc0, rc1 - rc0, s_i, s_w, s_g);
        for (unsigned int k = rc0 * wpr + tid; k < rc1 * wpr; k += THR) {
            const unsigned int row = k / wpr, i0 = (k - row * wpr) * 8u;
            const int4 gw = ds41_gather_word(G, s_i, s_w, s_g, row, row - rc0, i0);
            x4[k] = gw;
#pragma unroll 1
            for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[k] = gw;
        }
        if (rc1 < r1) lds_barrier();
    }

    r4d_ar8_handshake<kWs>(ptab, ptab->my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar8_link_landed(gate, gate_word, ptab->gate_ctr, nb, tid);

    const int4* const my_slot = ptab->my_base + (size_t)parity * kWs * slot_stride16;
    int4* const lds4 = (int4*)x_lds;
    for (unsigned int row = r0; row < r1; ++row) {
        int4* const xr4 = (int4*)(x + (size_t)row * n);
        for (unsigned int k = tid; k < wpr; k += THR) {
            const int4 o = r4d_ar8_vsum_base<kWs, __hip_bfloat16, 8>(
                my_slot, slot_stride16, x4, rank, (size_t)row * (size_t)wpr + (size_t)k);
            xr4[k] = o;
            lds4[k] = o;
        }
        lds_barrier();
        ds41_ar_mhc_pcn_row<WF32, THR, HCM>(
            x_lds, h + (size_t)row * (size_t)(unsigned int)hp,
            post + (size_t)row * (size_t)(unsigned int)ptp,
            comb + (size_t)row * (size_t)(unsigned int)cbp,
            out + (size_t)row * (size_t)(unsigned int)op,
            pre + (size_t)row * (size_t)(unsigned int)pp, pst,
            xc ? xc + (size_t)row * xc_ld : nullptr, w, y + (size_t)row * y_ld,
            n, hc, eps, wadd, mult, pcn_lds);
        if (row + 1u < r1) __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <bool WF32, int HCM, class CH>
__global__ __launch_bounds__(1024) void ds41_ar8_gather_mhc_pcn_tail_kernel(
    DS41_PCN8_DECL, Ds41GatherArgs G) {
    if constexpr (CH::on) r4d_chain_wait();
    DS41_UNPACK_M_N_NBT(m_n_nbt);
    constexpr uint32_t THR = 1024;
    struct TailGatherLds {
        int16_t s_i[kMaxGatherSlot];
        float   s_w[kMaxGatherSlot];
        float   s_g[64];
    };
    __shared__ union {
        Ds41PcnLds    pcn;
        TailGatherLds gather;
    } smem;
    __shared__ unsigned int s_seq, s_slot;

    const unsigned int b = blockIdx.x, u_nbt = (unsigned int)nbt;
    const unsigned int ep = gridDim.x - u_nbt, tid = threadIdx.x, nt = THR;
    r4d_ar8_seq_take_nbt(ptab->seq_ctrs, R4D_AR8_MAX_BLOCKS, nbt, s_seq, s_slot);

    if (b < u_nbt) {
        int16_t* const s_i = smem.gather.s_i;
        float* const   s_w = smem.gather.s_w;
        float* const   s_g = smem.gather.s_g;
        const unsigned int gate_word = r4d_ar8_link_word(gate, tid);
        const int drain = (int)(ar_ctrl & 0xfu), acq = (int)((ar_ctrl >> 4) & 0xfu),
                  pub = (int)((ar_ctrl >> 8) & 0xfu), rank = (int)((ar_ctrl >> 16) & 0xffu);
        ds41_build_gather_lds(G, 0u, (unsigned int)M, s_i, s_w, s_g);
        const unsigned int s = s_seq;
        const int parity = (int)s_slot;
        int4* const x4 = (int4*)x;
        const unsigned int wpr = n >> 3;
        const int n16 = (int)(((long)M * n) >> 3);
        const int base = n16 / kWs, rem = n16 % kWs;
        const unsigned int u_sh_max = (unsigned int)(base + (rem ? 1 : 0));
#define DS41_GT_OFF(o) ((o) * base + ((o) < rem ? (o) : rem))
#define DS41_GT_LEN(o) (base + ((o) < rem ? 1 : 0))
        const unsigned int wd = (u_sh_max + u_nbt - 1u) / u_nbt;
        const unsigned int w0 = b * wd;
        unsigned int w1 = w0 + wd;
        if (w1 > u_sh_max) w1 = u_sh_max;

        const size_t slot_stride16 = (size_t)ptab->slot_stride16;
        const size_t peer_off = ((size_t)parity * kWs + (size_t)rank) * slot_stride16;
        const int4* const my_slot = ptab->my_base + (size_t)parity * kWs * slot_stride16;

        /* Phase 1: gather each peer-owned shard on the fly and push directly to the owner's A slot. */
#pragma unroll 1
        for (int i = 0; i < kNPeers; ++i) {
            const int p = (i + rank) % kNPeers;
            const int owner = ptab->rank[p];
            const unsigned int ooff = (unsigned int)DS41_GT_OFF(owner);
            int4* dst = ptab->scratch[p] + peer_off;
            const unsigned int o_len = (unsigned int)DS41_GT_LEN(owner);
            const unsigned int lim = w1 < o_len ? w1 : o_len;
            for (unsigned int k = w0 + tid; k < lim; k += nt) {
                const unsigned int gk = ooff + k;
                const unsigned int row = gk / wpr, i0 = (gk - row * wpr) * 8u;
                dst[k] = ds41_gather_word(G, s_i, s_w, s_g, row, row, i0);
            }
        }
        /* Gather own shard into x4 before handshake so reduce2 reads x4 directly. */
        {
            const unsigned int roff = (unsigned int)DS41_GT_OFF(rank);
            const unsigned int r_len = (unsigned int)DS41_GT_LEN(rank);
            const unsigned int my_lim = w1 < r_len ? w1 : r_len;
            for (unsigned int k = w0 + tid; k < my_lim; k += nt) {
                const unsigned int gk = roff + k;
                const unsigned int row = gk / wpr, i0 = (gk - row * wpr) * 8u;
                x4[gk] = ds41_gather_word(G, s_i, s_w, s_g, row, row, i0);
            }
        }
        r4d_ar8_handshake<kWs>(ptab, ptab->my_flags, b, rank, 2u * s - 1u, drain, acq, pub);

        int4* const my_out = x4 + (size_t)DS41_GT_OFF(rank);
        const unsigned int r_len = (unsigned int)DS41_GT_LEN(rank);
        const unsigned int my_lim = w1 < r_len ? w1 : r_len;
        for (unsigned int k = w0 + tid; k < my_lim; k += nt) {
            const int4 o = r4d_ar8_vsum_base<kWs, __hip_bfloat16, 8>(
                my_slot, slot_stride16, my_out, rank, (size_t)k);
            my_out[k] = o;
#pragma unroll 1
            for (int p = 0; p < kNPeers; ++p) (ptab->scratch[p] + peer_off)[u_sh_max + k] = o;
        }
        r4d_ar8_handshake<kWs>(ptab, ptab->my_flags, b, rank, 2u * s, drain, acq, pub);
        r4d_ar8_link_landed(gate, gate_word, ptab->gate_ctr, u_nbt, tid);

#pragma unroll 1
        for (int p = 0; p < kNPeers; ++p) {
            const int owner = ptab->rank[p];
            const int4* srcB = my_slot + (size_t)owner * slot_stride16 + u_sh_max;
            int4* dst = x4 + (size_t)DS41_GT_OFF(owner);
            const unsigned int o_len = (unsigned int)DS41_GT_LEN(owner);
            const unsigned int lim = w1 < o_len ? w1 : o_len;
            for (unsigned int k = w0 + tid; k < lim; k += nt) dst[k] = srcB[k];
        }
#undef DS41_GT_OFF
#undef DS41_GT_LEN
        __syncthreads();
        if (tid == 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_fetch_add(&ptab->tail[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        if (tid == 0u) {
            unsigned long long z = 0;
            while (__hip_atomic_load(&ptab->tail[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   u_nbt) {
                __builtin_amdgcn_s_sleep(1);
                if (++z > R4D_AR8_SPIN_MAX) __builtin_trap();
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int hc = (int)((ar_ctrl >> 24) & 0xffu);
        DS41_UNPACK_PCN_ST(pcn_st0, pcn_st1);
        const unsigned int uM = (unsigned int)M;
        for (unsigned int row = b - u_nbt; row < uM; row += ep) {
            ds41_ar_mhc_pcn_row<WF32, THR, HCM>(
                x + (size_t)row * n, h + (size_t)row * (size_t)(unsigned int)hp,
                post + (size_t)row * (size_t)(unsigned int)ptp,
                comb + (size_t)row * (size_t)(unsigned int)cbp,
                out + (size_t)row * (size_t)(unsigned int)op,
                pre + (size_t)row * (size_t)(unsigned int)pp, pst,
                xc ? xc + (size_t)row * xc_ld : nullptr, w, y + (size_t)row * y_ld,
                n, hc, eps, wadd, mult, smem.pcn);
            if (row + ep < uM) __syncthreads();
        }
        __syncthreads();
        if (tid == 0u) {
            const unsigned int prev =
                __hip_atomic_fetch_add(&ptab->tail[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == ep) {
                __hip_atomic_store(&ptab->tail[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&ptab->tail[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

#undef DS41_PCN8_DECL

int ds41_ar8_tail_min(const RadArgs* a) {
    const long long p = r4d_geti_or(a, "tail_min", 0);
    if (p > 0) return (int)p;
    const char* e = std::getenv("RADIANCE_DS41_AR8_TAIL");
    if (e && *e) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end != e && v > 0) return (int)v;
    }
    return 4;
}

int ds41_ar8_init_common(const RadParam* p, int n_p, int rank, int world_size, int host,
                         void** out_inst) {
    if (!out_inst) return RAD_E_INVAL;
    *out_inst = nullptr;
    if (world_size != kWs) return RAD_E_SHAPE;
    const long long ws_p = pgeti_hi(p, n_p, "world_size", world_size);
    if (ws_p != world_size) return RAD_E_SHAPE;
    if (pgeti_hi(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    const char* dt_s = r4d_pgets(p, n_p, "dtype");
    int dt_code = r4d_ag_dtype_code(dt_s);
    if (dt_code < 0) dt_code = 0;
    const int esize = r4d_ag_esize(dt_code);

    long long max_numel = pgeti_hi(p, n_p, "numel", 0);
    if (max_numel <= 0) {
        const long long M = pgeti_hi(p, n_p, "M", 0);
        const long long n = pgeti_hi(p, n_p, "n", 0);
        if (M > 0 && n > 0) max_numel = M * n;
    }
    if (max_numel <= 0) return RAD_E_INVAL;

    const long long raw_bytes = max_numel * (long long)esize;
    const long slot_bytes = (long)align16(raw_bytes > kSlotCapBytes ? (long)kSlotCapBytes
                                                                    : (long)raw_bytes);
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);

    Ds41Ar8Inst* in = nullptr;
    const int rc = acquire_inst(Ar8Key{ group, rank, slot_bytes, host }, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_ds41_ar8_init(const RadParam* p, int n_p, int rank, int world_size,
                                     void** out_inst) {
    return ds41_ar8_init_common(p, n_p, rank, world_size, 0, out_inst);
}

extern "C" int r4d_rad_ds41_ar8_host_init(const RadParam* p, int n_p, int rank, int world_size,
                                          void** out_inst) {
    return ds41_ar8_init_common(p, n_p, rank, world_size, 1, out_inst);
}

extern "C" void r4d_rad_ds41_ar8_fini(void* inst) {
    release_inst(static_cast<Ds41Ar8Inst*>(inst));
}

extern "C" int r4d_rad_ds41_ar8_exact(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 1) return R4D_NO(RAD_E_INVAL);
    const Ds41Ar8Inst* in = static_cast<const Ds41Ar8Inst*>(a->instance);
    if (!in || in->world != kWs) return R4D_NO(RAD_E_STATE);

    const RadTensor* tx = r4d_opt(a, 0);
    const RadTensor* ty = (a->n_t > 1 && a->t[1].data) ? &a->t[1] : tx;
    if (!tx || !tx->data || !ty || !ty->data) return R4D_NO(RAD_E_INVAL);
    if (!r4d_contig(tx) || !r4d_contig(ty)) return R4D_NO(RAD_E_STRIDE);

    const int dt = r4d_ar_dtype_code(r4d_gets(a, "dtype"));
    if (dt < 0) return R4D_NO(RAD_E_DTYPE);
    const int esize = (dt == 2) ? 4 : 2;
    if ((dt == 0 && (tx->dtype != RAD_BF16 || ty->dtype != RAD_BF16)) ||
        (dt == 1 && (tx->dtype != RAD_F16  || ty->dtype != RAD_F16))  ||
        (dt == 2 && (tx->dtype != RAD_F32  || ty->dtype != RAD_F32)))
        return R4D_NO(RAD_E_DTYPE);

    const long long numel = r4d_numel(tx);
    if (numel <= 0 || r4d_numel(ty) < numel) return R4D_NO(RAD_E_SHAPE);
    const long long total_bytes = numel * (long long)esize;
    const long long hops = r4d_geti_or(a, "hops", 0);
    const bool single_win = total_bytes <= in->slot_bytes;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && single_win &&
                       numel <= kR4dArChainMaxElems;
    const Ds41Ar8PeerTab* const peers = peer_tab_of(in);
    const int drain = ds41_ar8_drain(numel), acq = 0, pub = 1;
    const int wgp_cap = in->n_wgp > 0 ? in->n_wgp : 16;
    const int max_blk = ds41_ar8_max_blocks() < wgp_cap ? ds41_ar8_max_blocks() : wgp_cap;
    const long gate = ds41_link_gate(a);
    const bool use_vec16 = ((total_bytes & 15LL) == 0LL) &&
                           r4d_aligned(tx->data, 16) && r4d_aligned(ty->data, 16);

    if (!use_vec16) {
        const long long max_chunk_e = in->slot_bytes / esize;
        if (max_chunk_e < 1) return R4D_NO(RAD_E_SCRATCH);
        long long done = 0;
        long last_early = 0L;
        while (done < numel) {
            const long long rem = numel - done;
            const int ne = (int)(rem > max_chunk_e ? max_chunk_e : rem);
            const bool last_win = (done + ne >= numel);
            const long early = (in->host || !last_win) ? 0L : gate;
            last_early = early;
            int nb = (ne + 1023) / 1024;
            if (nb < 1) nb = 1;
            if (nb > 8) nb = 8;
            if (nb > max_blk) nb = max_blk;
            if (nb > ne) nb = ne;
            const int nt = ne <= 256 ? 256 : (ne <= 512 ? 512 : 1024);
            int rc = RAD_OK;
            if (dt == 0)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_oneshot_elem_kernel<__hip_bfloat16, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 (const __hip_bfloat16*)tx->data + done, peers,
                                 (const __hip_bfloat16*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags,
                                 (__hip_bfloat16*)ty->data + done,
                                 (unsigned int*)(uintptr_t)in->my_seq, ne, (int)max_chunk_e,
                                 in->rank, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else if (dt == 1)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_oneshot_elem_kernel<__half, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 (const __half*)tx->data + done, peers,
                                 (const __half*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags,
                                 (__half*)ty->data + done,
                                 (unsigned int*)(uintptr_t)in->my_seq, ne, (int)max_chunk_e,
                                 in->rank, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_oneshot_elem_kernel<float, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 (const float*)tx->data + done, peers,
                                 (const float*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags,
                                 (float*)ty->data + done,
                                 (unsigned int*)(uintptr_t)in->my_seq, ne, (int)max_chunk_e,
                                 in->rank, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            if (rc != RAD_OK) return rc;
            done += ne;
        }
        return last_early ? RAD_LINK_ENDED : RAD_OK;
    }

    const long max_chunk16 = in->slot16;

    long long done16 = 0;
    const long long total16 = total_bytes / 16LL;
    long last_early = 0L;
    while (done16 < total16) {
        const long long rem16 = total16 - done16;
        const int n16 = (int)(rem16 > max_chunk16 ? max_chunk16 : rem16);
        const bool last_win = (done16 + n16 >= total16);
        const long early = (in->host || !last_win) ? 0L : gate;
        last_early = early;
        const long long chunk_bytes = (long long)n16 * 16LL;
        const int4* in4  = (const int4*)tx->data + done16;
        int4*       out4 = (int4*)ty->data + done16;
        const int sh_max = (n16 + kWs - 1) / kWs;
        const bool use_twoshot = (hops == 2 || (hops == 0 && chunk_bytes > 16384LL)) &&
                                 n16 >= kWs && (2L * sh_max <= in->slot16);
        int rc = RAD_OK;
        if (use_twoshot) {
            /* Keep 8-rank two-shot at <= 8 blocks (matching stock rad_ar_entry.h) so every
             * 1024-thread workgroup fits concurrently on 32-WGP gfx1201 with zero co-residency
             * deadlock risk and minimal PCIe flag rounds. */
            int nb = (int)(chunk_bytes / 16384LL);
            if (nb < 4) nb = 4;
            if (nb > sh_max) nb = sh_max;
            if (nb > 8) nb = 8;
            if (nb > max_blk) nb = max_blk;
            const int pieces = (chunk_bytes >= 262144LL && (sh_max / nb) >= 16) ? 4
                             : (chunk_bytes >= 65536LL  && (sh_max / nb) >= 8)  ? 2 : 1;
            const int nt = 1024;
            if (dt == 0)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_twoshot_kernel<__hip_bfloat16, 8, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 in4, peers, (const int4*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags, out4,
                                 (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                 in->rank, drain, acq, pub, pieces,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else if (dt == 1)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_twoshot_kernel<__half, 8, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 in4, peers, (const int4*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags, out4,
                                 (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                 in->rank, drain, acq, pub, pieces,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_twoshot_kernel<float, 4, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 in4, peers, (const int4*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags, out4,
                                 (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                 in->rank, drain, acq, pub, pieces,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
        } else {
            int nb = (n16 + 1023) / 1024;
            if (nb < 1) nb = 1;
            if (nb > 8) nb = 8;
            if (nb > max_blk) nb = max_blk;
            if (nb > n16) nb = n16;
            const int nt = n16 <= 256 ? 256 : (n16 <= 512 ? 512 : 1024);
            if (dt == 0)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_oneshot_kernel<__hip_bfloat16, 8, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 in4, peers, (const int4*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags, out4,
                                 (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                 in->rank, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else if (dt == 1)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_oneshot_kernel<__half, 8, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 in4, peers, (const int4*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags, out4,
                                 (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                 in->rank, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else
                rc = R4D_CH_EMIT(chain, stream, (ds41_ar8_oneshot_kernel<float, 4, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 in4, peers, (const int4*)(uintptr_t)in->my_scratch,
                                 (unsigned int*)(uintptr_t)in->my_flags, out4,
                                 (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                 in->rank, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
        }
        if (rc != RAD_OK) return rc;
        done16 += n16;
    }
    return last_early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ds41_ag8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const Ds41Ar8Inst* in = static_cast<const Ds41Ar8Inst*>(a->instance);
    if (!in || in->world != kWs) return R4D_NO(RAD_E_STATE);

    const RadTensor* tx = r4d_opt(a, 0);
    const RadTensor* ty = r4d_opt(a, 1);
    if (!tx || !ty || !tx->data || !ty->data || tx->data == ty->data) return R4D_NO(RAD_E_INVAL);

    const char* dt_s = r4d_gets(a, "dtype");
    const int dt = r4d_ag_dtype_code(dt_s);
    if (dt < 0) return R4D_NO(RAD_E_DTYPE);
    const int esize = r4d_ag_esize(dt);
    if (tx->dtype != ty->dtype || !ds41_ag_dtype_ok(tx->dtype, esize))
        return R4D_NO(RAD_E_DTYPE);
    const long long numel = r4d_numel(tx);
    if (numel <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long nbytes = numel * (long long)esize;

    const long long row_elems = r4d_geti_or(a, "row", 0);
    if (row_elems < 0) return R4D_NO(RAD_E_SHAPE);
    long long dpitch = 0, spitch = 0;
    if (row_elems > 0) {
        if ((numel % row_elems) != 0) return R4D_NO(RAD_E_SHAPE);
        const long long rows = numel / row_elems;
        long long mr = 0, mo = 0;
        spitch = r4d_rows_pitch(tx, row_elems, &mr);
        dpitch = r4d_rows_pitch(ty, kWs * row_elems, &mo);
        if (spitch < row_elems || dpitch < kWs * row_elems || mr < rows || mo < rows)
            return R4D_NO(RAD_E_STRIDE);
    } else {
        if (!r4d_contig(tx)) return R4D_NO(RAD_E_STRIDE);
        if (r4d_contig(ty)) {
            if (r4d_numel(ty) < kWs * numel) return R4D_NO(RAD_E_SHAPE);
            dpitch = numel;
        } else if (ty->rank == 2 && ty->shape[0] >= kWs && ty->shape[1] >= numel &&
                   ty->stride[1] == 1) {
            dpitch = ty->stride[0];
        } else {
            return R4D_NO(RAD_E_STRIDE);
        }
    }

    const Ds41Ar8PeerTab* const peers = peer_tab_of(in);
    const bool single_win = nbytes <= in->slot_bytes;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && single_win &&
                       numel <= kR4dArChainMaxElems;
    const int drain = ds41_ar8_drain(numel), acq = 0, pub = 1;
    const int wgp_cap = in->n_wgp > 0 ? in->n_wgp : 16;
    const int max_blk = ds41_ar8_max_blocks() < wgp_cap ? ds41_ar8_max_blocks() : wgp_cap;
    const long gate = ds41_link_gate(a);
    const bool use_vec16 =
        ((nbytes & 15LL) == 0LL) && r4d_aligned(tx->data, 16) && r4d_aligned(ty->data, 16) &&
        ((dpitch * esize) % 16 == 0) &&
        (row_elems == 0 || (((row_elems * esize) % 16 == 0) && ((spitch * esize) % 16 == 0)));

    if (!use_vec16) {
        const long long slot_e = in->slot_bytes / esize;
        if (slot_e < 1) return R4D_NO(RAD_E_SCRATCH);
        auto emit_elem = [&](long long xoff, long long yoff, int ne, int re, int dpe, int spe,
                             long early) -> int {
            int nb = (ne + 1023) / 1024;
            if (nb < 1) nb = 1;
            if (nb > 8) nb = 8;
            if (nb > max_blk) nb = max_blk;
            if (nb > ne) nb = ne;
            const int nt = ne <= 256 ? 256 : (ne <= 512 ? 512 : 1024);
            int rc = RAD_OK;
            if (esize == 1)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_elem_kernel<uint8_t, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 (const uint8_t*)tx->data + xoff, peers,
                                 (const uint8_t*)(uintptr_t)in->my_scratch,
                                 (uint8_t*)ty->data + yoff,
                                 (unsigned int*)(uintptr_t)in->my_flags,
                                 (unsigned int*)(uintptr_t)in->my_seq, ne, (int)slot_e,
                                 in->rank, re, dpe, spe, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else if (esize == 2)
                rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_elem_kernel<uint16_t, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 (const uint16_t*)tx->data + xoff, peers,
                                 (const uint16_t*)(uintptr_t)in->my_scratch,
                                 (uint16_t*)ty->data + yoff,
                                 (unsigned int*)(uintptr_t)in->my_flags,
                                 (unsigned int*)(uintptr_t)in->my_seq, ne, (int)slot_e,
                                 in->rank, re, dpe, spe, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            else
                rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_elem_kernel<uint32_t, CH>),
                                 dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                 (const uint32_t*)tx->data + xoff, peers,
                                 (const uint32_t*)(uintptr_t)in->my_scratch,
                                 (uint32_t*)ty->data + yoff,
                                 (unsigned int*)(uintptr_t)in->my_flags,
                                 (unsigned int*)(uintptr_t)in->my_seq, ne, (int)slot_e,
                                 in->rank, re, dpe, spe, drain, acq, pub,
                                 (long long*)(uintptr_t)early,
                                 early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
            if (rc != RAD_OK) return rc;
            return early ? RAD_LINK_ENDED : RAD_OK;
        };
        const long final_early = in->host ? 0L : gate;
        if (numel <= slot_e)
            return emit_elem(0, 0, (int)numel, (int)row_elems, (int)dpitch, (int)spitch, final_early);
        if (row_elems > 0) {
            const long long rows_total = numel / row_elems;
            const long long rpw = slot_e / row_elems;
            if (rpw >= 1) {
                for (long long r0 = 0; r0 < rows_total; r0 += rpw) {
                    const long long rn = (rows_total - r0 < rpw) ? (rows_total - r0) : rpw;
                    const bool last = (r0 + rn >= rows_total);
                    const int rc = emit_elem(r0 * spitch, r0 * dpitch, (int)(rn * row_elems),
                                             (int)row_elems, (int)dpitch, (int)spitch,
                                             last ? final_early : 0L);
                    if (rc < 0) return rc;
                }
                return final_early ? RAD_LINK_ENDED : RAD_OK;
            }
            for (long long m = 0; m < rows_total; ++m) {
                for (long long c0 = 0; c0 < row_elems; c0 += slot_e) {
                    const long long cw = (row_elems - c0 < slot_e) ? (row_elems - c0) : slot_e;
                    const bool last = (m + 1 >= rows_total) && (c0 + cw >= row_elems);
                    const int rc = emit_elem(m * spitch + c0, m * dpitch + c0, (int)cw,
                                             0, (int)row_elems, 0, last ? final_early : 0L);
                    if (rc < 0) return rc;
                }
            }
            return final_early ? RAD_LINK_ENDED : RAD_OK;
        }
        for (long long off = 0; off < numel; off += slot_e) {
            const long long cn = (numel - off < slot_e) ? (numel - off) : slot_e;
            const bool last = (off + cn >= numel);
            const int rc = emit_elem(off, off, (int)cn, 0, (int)dpitch, 0, last ? final_early : 0L);
            if (rc < 0) return rc;
        }
        return final_early ? RAD_LINK_ENDED : RAD_OK;
    }

    const int n16 = (int)(nbytes / 16LL);
    const int row16 = row_elems > 0 ? (int)(row_elems * esize / 16LL) : 0;
    const int dp16  = (int)(dpitch * esize / 16LL);
    const int sp16  = row_elems > 0 ? (int)(spitch * esize / 16LL) : 0;
    const long final_early = in->host ? 0L : gate;

    if (n16 <= (int)in->slot16) {
        int nb = (n16 + 1023) / 1024;
        if (nb < 1) nb = 1;
        if (nb > 8) nb = 8;
        if (nb > max_blk) nb = max_blk;
        if (nb > n16) nb = n16;
        const int nt = n16 <= 256 ? 256 : (n16 <= 512 ? 512 : 1024);
        const int rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_kernel<CH>),
                                   dim3((unsigned)nb), dim3((unsigned)nt), 0,
                                   (const int4*)tx->data, peers, (const int4*)(uintptr_t)in->my_scratch,
                                   (int4*)ty->data, (unsigned int*)(uintptr_t)in->my_flags,
                                   (unsigned int*)(uintptr_t)in->my_seq, n16, (int)in->slot16,
                                   in->rank, row16, dp16, sp16, drain, acq, pub,
                                   (long long*)(uintptr_t)final_early,
                                   final_early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
        if (rc != RAD_OK) return rc;
        return final_early ? RAD_LINK_ENDED : RAD_OK;
    }

    /* Windowed large all_gather (prefill / large table). */
    if (row16 > 0) {
        const int rows_total = n16 / row16;
        const int rpw = (int)(in->slot16 / row16);
        if (rpw >= 1) {
            for (int r0 = 0; r0 < rows_total; r0 += rpw) {
                const int rn = (rows_total - r0 < rpw) ? (rows_total - r0) : rpw;
                const int cn16 = rn * row16;
                const long early = (r0 + rn >= rows_total) ? final_early : 0L;
                int nb = (cn16 + 1023) / 1024;
                if (nb < 1) nb = 1;
                if (nb > 8) nb = 8;
                if (nb > max_blk) nb = max_blk;
                const int rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_kernel<CH>),
                                           dim3((unsigned)nb), dim3(1024), 0,
                                           (const int4*)tx->data + (size_t)r0 * sp16, peers,
                                           (const int4*)(uintptr_t)in->my_scratch,
                                           (int4*)ty->data + (size_t)r0 * dp16,
                                           (unsigned int*)(uintptr_t)in->my_flags,
                                           (unsigned int*)(uintptr_t)in->my_seq, cn16, (int)in->slot16,
                                           in->rank, row16, dp16, sp16, drain, acq, pub,
                                           (long long*)(uintptr_t)early,
                                           early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
                if (rc != RAD_OK) return rc;
            }
            return final_early ? RAD_LINK_ENDED : RAD_OK;
        }
        for (int m = 0; m < rows_total; ++m) {
            for (int c0 = 0; c0 < row16; c0 += (int)in->slot16) {
                const int cw16 = (row16 - c0 < (int)in->slot16) ? (row16 - c0) : (int)in->slot16;
                const long early = ((m + 1 >= rows_total) && (c0 + cw16 >= row16)) ? final_early : 0L;
                int nb = (cw16 + 1023) / 1024;
                if (nb < 1) nb = 1;
                if (nb > 8) nb = 8;
                if (nb > max_blk) nb = max_blk;
                const int rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_kernel<CH>),
                                           dim3((unsigned)nb), dim3(1024), 0,
                                           (const int4*)tx->data + (size_t)m * sp16 + c0, peers,
                                           (const int4*)(uintptr_t)in->my_scratch,
                                           (int4*)ty->data + (size_t)m * dp16 + c0,
                                           (unsigned int*)(uintptr_t)in->my_flags,
                                           (unsigned int*)(uintptr_t)in->my_seq, cw16, (int)in->slot16,
                                           in->rank, 0, row16, 0, drain, acq, pub,
                                           (long long*)(uintptr_t)early,
                                           early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
                if (rc != RAD_OK) return rc;
            }
        }
        return final_early ? RAD_LINK_ENDED : RAD_OK;
    }
    for (int off16 = 0; off16 < n16; off16 += (int)in->slot16) {
        const int cn16 = (n16 - off16 < (int)in->slot16) ? (n16 - off16) : (int)in->slot16;
        const long early = (off16 + cn16 >= n16) ? final_early : 0L;
        int nb = (cn16 + 1023) / 1024;
        if (nb < 1) nb = 1;
        if (nb > 8) nb = 8;
        if (nb > max_blk) nb = max_blk;
        const int rc = R4D_CH_EMIT(chain, stream, (ds41_ag8_kernel<CH>),
                                   dim3((unsigned)nb), dim3(1024), 0,
                                   (const int4*)tx->data + off16, peers,
                                   (const int4*)(uintptr_t)in->my_scratch,
                                   (int4*)ty->data + off16,
                                   (unsigned int*)(uintptr_t)in->my_flags,
                                   (unsigned int*)(uintptr_t)in->my_seq, cn16, (int)in->slot16,
                                   in->rank, 0, dp16, 0, drain, acq, pub,
                                   (long long*)(uintptr_t)early,
                                   early ? (unsigned int*)(uintptr_t)in->gate_ctr : nullptr);
        if (rc != RAD_OK) return rc;
    }
    return final_early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ds41_ar8_mhc_pcn(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const Ds41Ar8Inst* in = static_cast<const Ds41Ar8Inst*>(a->instance);
    if (!in || in->world != kWs) return R4D_NO(RAD_E_STATE);
    if (r4d_geti_or(a, "wire", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* tx   = r4d_opt(a, 0);
    const RadTensor* th   = r4d_opt(a, 1);
    const RadTensor* tpo  = r4d_opt(a, 2);
    const RadTensor* tcb  = r4d_opt(a, 3);
    const RadTensor* to   = r4d_opt(a, 4);
    const RadTensor* tpre = r4d_opt(a, 5);
    const RadTensor* txc  = r4d_opt(a, 6);
    const RadTensor* tw   = r4d_opt(a, 7);
    const RadTensor* ty   = r4d_opt(a, 8);
    if (!tx || !th || !tpo || !tcb || !to || !tpre || !txc || !tw || !ty ||
        !tx->data || !th->data || !tpo->data || !tcb->data || !to->data ||
        !tpre->data || !txc->data || !tw->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);

    const long n  = (long)r4d_geti_or(a, "n", 0);
    const long hc = (long)r4d_geti_or(a, "hc", 0);
    if (n <= 0 || n > 16384 || (n % 16) != 0 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);
    if (tx->dtype != RAD_BF16 || th->dtype != RAD_BF16 || tpo->dtype != RAD_F32 ||
        tcb->dtype != RAD_F32 || to->dtype != RAD_BF16 || tpre->dtype != RAD_F32 ||
        txc->dtype != RAD_BF16 || ty->dtype != RAD_BF16 ||
        (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const long long x_nel = r4d_numel(tx);
    if (!r4d_contig(tx) || !r4d_aligned(tx->data, 16) || x_nel <= 0 || (x_nel % n) != 0 ||
        x_nel / n > 64 || to->data == th->data || !r4d_contig(tw) || r4d_numel(tw) < n)
        return R4D_NO(RAD_E_SHAPE);
    const int M = (int)(x_nel / n);

    long long Mh = 0, Mpo = 0, Mcb = 0, Mo = 0, Mpre = 0, Mxc = 0, My = 0;
    const long long h_ld   = r4d_rows_pitch(th, hc * n, &Mh);
    const long long po_ld  = r4d_rows_pitch(tpo, hc, &Mpo);
    const long long cb_ld  = r4d_rows_pitch(tcb, hc * hc, &Mcb);
    const long long o_ld   = r4d_rows_pitch(to, hc * n, &Mo);
    const long long xc_ld  = r4d_rows_pitch(txc, n, &Mxc);
    const long long y_ld   = r4d_rows_pitch(ty, n, &My);
    long long pre_ld = -1, pre_st = 1;
    if (tpre->rank == 2 && tpre->shape[0] >= M && tpre->shape[1] == hc) {
        Mpre = tpre->shape[0];
        pre_ld = tpre->stride[0];
        pre_st = tpre->stride[1];
    } else {
        pre_ld = r4d_rows_pitch(tpre, hc, &Mpre);
    }
    if (h_ld < hc * n || Mh < M || po_ld < hc || Mpo < M || cb_ld < hc * hc || Mcb < M ||
        o_ld < hc * n || Mo < M || pre_ld < 0 || pre_st < 0 || Mpre < M ||
        xc_ld < n || Mxc < M || y_ld < n || My < M)
        return R4D_NO(RAD_E_SHAPE);

    const long n16 = ((long)M * n) >> 3;
    if (n16 > in->slot16) return R4D_NO(RAD_E_SCRATCH);

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const Ds41Ar8PeerTab* const peers = peer_tab_of(in);
    const int drain = ds41_ar8_drain((long long)M * (long long)n);
    const uint32_t ar_ctrl = ds41_pack_ar_ctrl((int)hc, in->rank, drain, 0, 1);
    if (h_ld > INT_MAX || o_ld > INT_MAX || xc_ld > UINT32_MAX || y_ld > UINT32_MAX ||
        po_ld > 65535 || cb_ld > 65535 || pre_ld > 65535 || pre_st > 65535)
        return R4D_NO(RAD_E_STRIDE);
    const uint32_t pcn_st0 = ds41_pack_u16x2((int)po_ld, (int)cb_ld);
    const uint32_t pcn_st1 = ds41_pack_u16x2((int)pre_ld, (int)pre_st);
    const int tail_min = ds41_ar8_tail_min(a);
    const long sh_max = (n16 + kWs - 1) / kWs;
    const long early = in->host ? 0L : ds41_link_gate(a);
    const int wgp_cap = in->n_wgp > 0 ? in->n_wgp : 16;
    const int max_blk = ds41_ar8_max_blocks() < wgp_cap ? ds41_ar8_max_blocks() : wgp_cap;
    int tail_cap = max_blk;
    if (in->host && tail_cap > 4) tail_cap = 4;
    if (chain && !r4d_ds41_chain_unbounded() && tail_cap > 12) tail_cap = 12; /* 12 x 32 waves = 384 fits AQL chain_room() */
    if (tail_cap > 24) tail_cap = 24;

    if (M > tail_min && M <= 64 && 2L * sh_max <= in->slot16 && tail_cap >= 2) {
        int nbt = (int)((sh_max + 255L) / 256L);
        int nbt_lim = in->host ? 2 : (tail_cap / 3);
        if (nbt_lim < 1) nbt_lim = 1;
        if (nbt_lim > 8) nbt_lim = 8;
        if (nbt_lim >= tail_cap) nbt_lim = tail_cap - 1;
        if (nbt < 1) nbt = 1;
        if (nbt > nbt_lim) nbt = nbt_lim;
        const int ep_lim = tail_cap - nbt;
        int ep = M > ep_lim ? ep_lim : M;
        if (ep < 1) ep = 1;
        const dim3 grid((unsigned)(nbt + ep));
#define DS41_PCN8_TAIL(WF, HM)                                                                     \
    do {                                                                                           \
        const int rc = R4D_CH_EMIT(                                                                \
            chain, stream, (ds41_ar8_mhc_pcn_tail_kernel<WF, HM, CH>),                             \
            grid, dim3(1024), 0,                                                                   \
            (uint16_t*)tx->data, (const uint16_t*)th->data, (int)h_ld,                             \
            (const float*)tpo->data, (const float*)tcb->data,                                      \
            (uint16_t*)to->data, (int)o_ld, (const float*)tpre->data,                              \
            (uint16_t*)txc->data, (uint32_t)xc_ld, tw->data,                                       \
            (uint16_t*)ty->data, (uint32_t)y_ld, peers,                                            \
            ds41_pack_m_n_nbt(M, (uint32_t)n, nbt), eps, wadd,                                     \
            mult, ar_ctrl, pcn_st0, pcn_st1,                                                       \
            (long long*)(uintptr_t)early);                                                         \
        return rc == RAD_OK ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;                              \
    } while (0)
        if (tw->dtype == RAD_F32) {
            if (hc <= 4) DS41_PCN8_TAIL(true, 4);
            DS41_PCN8_TAIL(true, 8);
        } else {
            if (hc <= 4) DS41_PCN8_TAIL(false, 4);
            DS41_PCN8_TAIL(false, 8);
        }
#undef DS41_PCN8_TAIL
    }

    int nb = M < 8 ? M : 8;
    if (nb > max_blk) nb = max_blk;
    if (nb < 1) nb = 1;
    const uint32_t lds_bytes = (uint32_t)((size_t)n * sizeof(uint16_t));
#define DS41_PCN8_WIDE(WF, HM)                                                                     \
    do {                                                                                           \
        const int rc = R4D_CH_EMIT(                                                                \
            chain, stream, (ds41_ar8_mhc_pcn_wide_kernel<WF, 1024, HM, CH>),                       \
            dim3((unsigned)nb), dim3(1024), lds_bytes,                                             \
            (uint16_t*)tx->data, (const uint16_t*)th->data, (int)h_ld,                             \
            (const float*)tpo->data, (const float*)tcb->data,                                      \
            (uint16_t*)to->data, (int)o_ld, (const float*)tpre->data,                              \
            (uint16_t*)txc->data, (uint32_t)xc_ld, tw->data,                                       \
            (uint16_t*)ty->data, (uint32_t)y_ld, peers,                                            \
            ds41_pack_m_n_nbt(M, (uint32_t)n, 0), eps, wadd,                                       \
            mult, ar_ctrl, pcn_st0, pcn_st1,                                                       \
            (long long*)(uintptr_t)early);                                                         \
        return rc == RAD_OK ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;                              \
    } while (0)
    if (tw->dtype == RAD_F32) {
        if (hc <= 4) DS41_PCN8_WIDE(true, 4);
        DS41_PCN8_WIDE(true, 8);
    } else {
        if (hc <= 4) DS41_PCN8_WIDE(false, 4);
        DS41_PCN8_WIDE(false, 8);
    }
#undef DS41_PCN8_WIDE
}

extern "C" int r4d_rad_ds41_ar8_gather_mhc_pcn(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 14) return R4D_NO(RAD_E_INVAL);
    const Ds41Ar8Inst* in = static_cast<const Ds41Ar8Inst*>(a->instance);
    if (!in || in->world != kWs) return R4D_NO(RAD_E_STATE);
    if (r4d_geti_or(a, "wire", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* tye  = r4d_opt(a, 0);
    const RadTensor* tew  = r4d_opt(a, 1);
    const RadTensor* tsor = r4d_opt(a, 2);
    const RadTensor* tsh  = r4d_opt(a, 3);
    const RadTensor* tsg  = r4d_opt(a, 4);
    const RadTensor* tx   = r4d_opt(a, 5);
    const RadTensor* th   = r4d_opt(a, 6);
    const RadTensor* tpo  = r4d_opt(a, 7);
    const RadTensor* tcb  = r4d_opt(a, 8);
    const RadTensor* to   = r4d_opt(a, 9);
    const RadTensor* tpre = r4d_opt(a, 10);
    const RadTensor* txc  = r4d_opt(a, 11);
    const RadTensor* tw   = r4d_opt(a, 12);
    const RadTensor* ty   = r4d_opt(a, 13);
    if (!tye || !tew || !tsor || !tx || !th || !tpo || !tcb || !to || !tpre || !txc || !tw || !ty ||
        !tye->data || !tew->data || !tsor->data || !tx->data || !th->data || !tpo->data ||
        !tcb->data || !to->data || !tpre->data || !txc->data || !tw->data || !ty->data ||
        ((tsh != nullptr) != (tsg != nullptr)))
        return R4D_NO(RAD_E_INVAL);

    const long n  = (long)r4d_geti_or(a, "n", 0);
    const long hc = (long)r4d_geti_or(a, "hc", 0);
    const long tk = (long)r4d_geti_or(a, "top_k", 0);
    const char* act = r4d_gets(a, "act");
    const bool sig = act && !std::strcmp(act, "sigmoid");
    if (act && !sig && std::strcmp(act, "none") != 0) return R4D_NO(RAD_E_INVAL);

    if (n <= 0 || n > 16384 || (n % 16) != 0 || hc < 2 || hc > 8 || tk < 1 || tk > 32)
        return R4D_NO(RAD_E_SHAPE);
    if (tye->dtype != RAD_BF16 || (tew->dtype != RAD_F32 && tew->dtype != RAD_BF16) ||
        tsor->dtype != RAD_I32 || tx->dtype != RAD_BF16 || th->dtype != RAD_BF16 ||
        tpo->dtype != RAD_F32 || tcb->dtype != RAD_F32 || to->dtype != RAD_BF16 ||
        tpre->dtype != RAD_F32 || txc->dtype != RAD_BF16 || ty->dtype != RAD_BF16 ||
        (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        (tsh && (tsh->dtype != RAD_BF16 || (tsg->dtype != RAD_BF16 && tsg->dtype != RAD_F32))))
        return R4D_NO(RAD_E_DTYPE);

    const long long x_nel = r4d_numel(tx);
    if (!r4d_contig(tx) || !r4d_aligned(tx->data, 16) || x_nel <= 0 || (x_nel % n) != 0 ||
        x_nel / n > 64 || to->data == th->data)
        return R4D_NO(RAD_E_SHAPE);
    const int M = (int)(x_nel / n);
    const int T = M * (int)tk;
    if (T > kMaxGatherSlot) return R4D_NO(RAD_E_SHAPE);

    long long Mye = 0, Mew = 0, Msh = 0, Msg = 0, My = 0;
    const long long ye_ld = r4d_rows_pitch(tye, n, &Mye);
    const long long ew_ld = r4d_rows_pitch(tew, tk, &Mew);
    const long long y_ld  = r4d_rows_pitch(ty, n, &My);
    const long long sh_ld = tsh ? r4d_rows_pitch(tsh, n, &Msh) : 0;
    const long long sg_ld = tsg ? r4d_rows_pitch(tsg, 1, &Msg) : 0;
    if (ye_ld < n || (ye_ld & 7) || !r4d_aligned(tye->data, 16) || Mye < T ||
        ew_ld < tk || Mew < M || !r4d_contig(tsor) || r4d_numel(tsor) < T ||
        y_ld < n || My < M ||
        (tsh && (sh_ld < n || (sh_ld & 7) || !r4d_aligned(tsh->data, 16) || Msh < M ||
                 sg_ld < 1 || Msg < M)))
        return R4D_NO(RAD_E_SHAPE);

    long long Mh = 0, Mpo = 0, Mcb = 0, Mo = 0, Mpre = 0, Mxc = 0;
    const long long h_ld  = r4d_rows_pitch(th, hc * n, &Mh);
    const long long po_ld = r4d_rows_pitch(tpo, hc, &Mpo);
    const long long cb_ld = r4d_rows_pitch(tcb, hc * hc, &Mcb);
    const long long o_ld  = r4d_rows_pitch(to, hc * n, &Mo);
    const long long xc_ld = r4d_rows_pitch(txc, n, &Mxc);
    long long pre_ld = -1, pre_st = 1;
    if (tpre->rank == 2 && tpre->shape[0] >= M && tpre->shape[1] == hc) {
        Mpre = tpre->shape[0];
        pre_ld = tpre->stride[0];
        pre_st = tpre->stride[1];
    } else {
        pre_ld = r4d_rows_pitch(tpre, hc, &Mpre);
    }
    if (h_ld < hc * n || Mh < M || po_ld < hc || Mpo < M || cb_ld < hc * hc || Mcb < M ||
        o_ld < hc * n || Mo < M || pre_ld < 0 || pre_st < 0 || Mpre < M ||
        xc_ld < n || Mxc < M || !r4d_contig(tw) || r4d_numel(tw) < n)
        return R4D_NO(RAD_E_SHAPE);

    const long n16 = ((long)M * n) >> 3;
    if (n16 > in->slot16) return R4D_NO(RAD_E_SCRATCH);

    if (h_ld > INT_MAX || o_ld > INT_MAX || xc_ld > UINT32_MAX || y_ld > UINT32_MAX ||
        ew_ld > 65535 || sg_ld > 65535 || po_ld > 65535 || cb_ld > 65535 ||
        pre_ld > 65535 || pre_st > 65535)
        return R4D_NO(RAD_E_STRIDE);

    Ds41GatherArgs G{};
    G.ye       = (const uint16_t*)tye->data;
    G.ew       = tew->data;
    G.sorted   = (const int32_t*)tsor->data;
    G.sh       = tsh ? (const uint16_t*)tsh->data : nullptr;
    G.sg       = tsg ? tsg->data : nullptr;
    G.ye_ld    = (int)ye_ld;
    G.sh_ld    = (int)sh_ld;
    G.ew_sg_ld = ds41_pack_u16x2((int)ew_ld, (int)sg_ld);
    G.meta     = (sig ? 1u : 0u) | (tew->dtype == RAD_F32 ? 2u : 0u) |
                 ((tsg && tsg->dtype == RAD_F32) ? 4u : 0u) |
                 (((uint32_t)tk & 0xffu) << 8) | ((uint32_t)T << 16);

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const Ds41Ar8PeerTab* const peers = peer_tab_of(in);
    const int drain = ds41_ar8_drain((long long)M * (long long)n);
    const uint32_t ar_ctrl = ds41_pack_ar_ctrl((int)hc, in->rank, drain, 0, 1);
    const uint32_t pcn_st0 = ds41_pack_u16x2((int)po_ld, (int)cb_ld);
    const uint32_t pcn_st1 = ds41_pack_u16x2((int)pre_ld, (int)pre_st);
    const int tail_min = ds41_ar8_tail_min(a);
    const long sh_max = (n16 + kWs - 1) / kWs;
    const long early = in->host ? 0L : ds41_link_gate(a);
    const int wgp_cap = in->n_wgp > 0 ? in->n_wgp : 16;
    const int max_blk = ds41_ar8_max_blocks() < wgp_cap ? ds41_ar8_max_blocks() : wgp_cap;
    int tail_cap = max_blk;
    if (in->host && tail_cap > 4) tail_cap = 4;
    if (chain && !r4d_ds41_chain_unbounded() && tail_cap > 12) tail_cap = 12; /* 12 x 32 waves = 384 fits AQL chain_room() */
    if (tail_cap > 24) tail_cap = 24;

    if (M > tail_min && M <= 64 && 2L * sh_max <= in->slot16 && tail_cap >= 2) {
        int nbt = (int)((sh_max + 255L) / 256L);
        int nbt_lim = in->host ? 2 : (tail_cap / 3);
        if (nbt_lim < 1) nbt_lim = 1;
        if (nbt_lim > 8) nbt_lim = 8;
        if (nbt_lim >= tail_cap) nbt_lim = tail_cap - 1;
        if (nbt < 1) nbt = 1;
        if (nbt > nbt_lim) nbt = nbt_lim;
        const int ep_lim = tail_cap - nbt;
        int ep = M > ep_lim ? ep_lim : M;
        if (ep < 1) ep = 1;
        const dim3 grid((unsigned)(nbt + ep));
#define DS41_GPCN8_TAIL(WF, HM)                                                                    \
    do {                                                                                           \
        const int rc = R4D_CH_EMIT(                                                                \
            chain, stream, (ds41_ar8_gather_mhc_pcn_tail_kernel<WF, HM, CH>),                      \
            grid, dim3(1024), 0,                                                                   \
            (uint16_t*)tx->data, (const uint16_t*)th->data, (int)h_ld,                             \
            (const float*)tpo->data, (const float*)tcb->data,                                      \
            (uint16_t*)to->data, (int)o_ld, (const float*)tpre->data,                              \
            (uint16_t*)txc->data, (uint32_t)xc_ld, tw->data,                                       \
            (uint16_t*)ty->data, (uint32_t)y_ld, peers,                                            \
            ds41_pack_m_n_nbt(M, (uint32_t)n, nbt), eps, wadd,                                     \
            mult, ar_ctrl, pcn_st0, pcn_st1,                                                       \
            (long long*)(uintptr_t)early, G);                                                      \
        return rc == RAD_OK ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;                              \
    } while (0)
        if (tw->dtype == RAD_F32) {
            if (hc <= 4) DS41_GPCN8_TAIL(true, 4);
            DS41_GPCN8_TAIL(true, 8);
        } else {
            if (hc <= 4) DS41_GPCN8_TAIL(false, 4);
            DS41_GPCN8_TAIL(false, 8);
        }
#undef DS41_GPCN8_TAIL
    }

    int nb = M < 8 ? M : 8;
    if (nb > max_blk) nb = max_blk;
    if (nb < 1) nb = 1;
    const uint32_t lds_bytes = (uint32_t)((size_t)n * sizeof(uint16_t));
#define DS41_GPCN8_WIDE(WF, HM)                                                                    \
    do {                                                                                           \
        const int rc = R4D_CH_EMIT(                                                                \
            chain, stream, (ds41_ar8_gather_mhc_pcn_wide_kernel<WF, 1024, HM, CH>),                \
            dim3((unsigned)nb), dim3(1024), lds_bytes,                                             \
            (uint16_t*)tx->data, (const uint16_t*)th->data, (int)h_ld,                             \
            (const float*)tpo->data, (const float*)tcb->data,                                      \
            (uint16_t*)to->data, (int)o_ld, (const float*)tpre->data,                              \
            (uint16_t*)txc->data, (uint32_t)xc_ld, tw->data,                                       \
            (uint16_t*)ty->data, (uint32_t)y_ld, peers,                                            \
            ds41_pack_m_n_nbt(M, (uint32_t)n, 0), eps, wadd,                                       \
            mult, ar_ctrl, pcn_st0, pcn_st1,                                                       \
            (long long*)(uintptr_t)early, G);                                                      \
        return rc == RAD_OK ? (early ? RAD_LINK_ENDED : RAD_OK) : rc;                              \
    } while (0)
    if (tw->dtype == RAD_F32) {
        if (hc <= 4) DS41_GPCN8_WIDE(true, 4);
        DS41_GPCN8_WIDE(true, 8);
    } else {
        if (hc <= 4) DS41_GPCN8_WIDE(false, 4);
        DS41_GPCN8_WIDE(false, 8);
    }
#undef DS41_GPCN8_WIDE
}
