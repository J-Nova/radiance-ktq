// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash, StillDeadcode/radiance (v2.13.0),
// and Pearcenator/RadianceTP4-Lab, modified for KTQ.
// r4d_ar_ihc_junction.hip -- 2-rank and 4-rank ar_rmsnorm_ihc_junction: exact all-reduce of a
// block's output fused with Hy4-flash's iHC junction (rmsnorm_ihc_junction).
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include <type_traits>
#include "r4d_chain.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_arc.h"
#include "r4d_ar_arc2.h"
#include "r4d_ar_wide.h"
#include "r4d_ihc.h"
#include "r4d_launch.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>

using namespace r4d_ihc;

namespace {

#define R4D_ARIJ_SPIN_MAX 4000000000ULL

__device__ __forceinline__ void arij_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int arij_load_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void arij_store_rel_ag(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ unsigned int arij_load_acq_ag(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ int4 arij_fold2(const int4 a, const int4 b) {
    const uint32_t wa[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
    const uint32_t wb[4] = { (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        o[k] = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(wa[k]) + bf16w_lo(wb[k])),
                            bf16_hi_rne_nan(bf16w_hi(wa[k]) + bf16w_hi(wb[k])));
    return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

template <int WS>
__device__ __forceinline__ int4 arij_foldN(const int4* a4, const int4* my_base, int parity,
                                           int slot_stride16, int rank, size_t k) {
    int4 v[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        const int4* srcr =
            (r == rank) ? a4 : my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16;
        v[r] = srcr[k];
    }
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        const uint16_t* pv = reinterpret_cast<const uint16_t*>(&v[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += bf16_to_f32(pv[j]);
    }
    int4 a;
    uint16_t* pa = reinterpret_cast<uint16_t*>(&a);
#pragma unroll
    for (int j = 0; j < 8; ++j) pa[j] = (uint16_t)(bf16_hi_rne_nan(acc[j]) >> 16);
    return a;
}

__device__ __forceinline__ int4 arij_add(const int4 a, const uint16_t* b) {
    float u[8], v[8];
    unpack8(make_uint4((uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w), u);
    unpack8(*(const uint4*)b, v);
    uint16_t o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = f32_to_bf16(u[e] + v[e]);
    const uint4 w = pack8(o);
    return make_int4((int)w.x, (int)w.y, (int)w.z, (int)w.w);
}

template <int HC, bool POST, bool TAIL, bool BATCH = false, class TArgs>
__device__ __forceinline__ void arij_rows_karg(JuncLds<HC, POST>& L, uint16_t* ybuf,
                                               const TArgs& ka_in, int r0, int r1,
                                               int lds_rows = 1) {
    const auto k0p = arij_karg(ka_in);
    const uint32_t n = k0p->r.n, wpr = n / 8u, t = threadIdx.x;
    int row = r0;
    if constexpr (TAIL && BATCH) {
        constexpr int B = (HC <= 4) ? 4 : 2;
        constexpr int R = POST ? 2 * HC : HC;
        if (lds_rows >= B) {
            __shared__ float pv_b[B][HC];
            const uint32_t pieces = (uint32_t)HC * n / 8u;
            for (; row + B <= r1; row += B) {
                {
                    const auto kn = arij_karg(ka_in);
                    uint16_t* const a = kn->a;
                    float* const post_base = kn->r.post_row;
                    const uint64_t pp = kn->pp;
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        const uint4* ar = (const uint4*)(a + (size_t)(row + b) * n);
                        uint16_t* yb = ybuf + (size_t)b * n;
                        for (uint32_t q = t; q < wpr; q += kThreads) ((uint4*)yb)[q] = ar[q];
                        if (t < (uint32_t)HC) pv_b[b][t] = (post_base + (size_t)(row + b) * pp)[t];
                    }
                    __syncthreads();
                    const float* const w_post = kn->r.w_post;
                    const float eps = kn->r.eps, wadd = kn->r.wadd, mult = kn->r.mult;
                    uint16_t* const yr_base = kn->r.yr;
                    const uint64_t yp = kn->yp;
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        uint16_t* yb = ybuf + (size_t)b * n;
                        uint16_t* yrb = yr_base ? yr_base + (size_t)(row + b) * yp : nullptr;
                        norm_row(yb, w_post, n, eps, wadd, mult, L.red1,
                                 [&](uint32_t q, uint4 w) {
                                     *(uint4*)(yb + 8u * q) = w;
                                     if (yrb) *(uint4*)(yrb + 8u * q) = w;
                                 });
                        __syncthreads();
                    }
                }
                float acc[B][R + 1];
#pragma unroll
                for (int b = 0; b < B; ++b)
#pragma unroll
                    for (int k = 0; k <= R; ++k) acc[b][k] = 0.0f;
                {
                    const auto kp = arij_karg(ka_in);
                    uint16_t* const hr_base = kp->r.hr;
                    const uint64_t hp = kp->hp;
                    const float* const fn = kp->r.fn;
                    const uint64_t fp = kp->r.fp;
                    for (uint32_t p = t; p < pieces; p += kThreads) {
                        const uint32_t c0 = 8u * p, j = c0 / n, i0 = c0 - j * n;
                        float f[B][8];
#pragma unroll
                        for (int b = 0; b < B; ++b) {
                            uint16_t* hrb = hr_base + (size_t)(row + b) * hp;
                            const uint16_t* yb = ybuf + (size_t)b * n;
                            float hf[8], yf[8];
                            unpack8(*(const uint4*)(hrb + c0), hf);
                            unpack8(*(const uint4*)(yb + i0), yf);
                            const float pj = pv_b[b][j];
                            uint16_t bb[8];
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                bb[e] = f32_to_bf16(__fadd_rn(__fmul_rn(pj, yf[e]), hf[e]));
                                f[b][e] = bf16_to_f32(bb[e]);
                            }
                            *(uint4*)(hrb + c0) = pack8(bb);
                        }
                        acc_piece_batch<R, B>(acc, f, fn, fp, c0);
                    }
                }
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const auto kt = arij_karg(ka_in);
                    JuncRow tr = arij_load_row(kt);
                    tr.post_row += (size_t)(row + b) * kt->pp;
                    tr.hr += (size_t)(row + b) * kt->hp;
                    tr.xnr += (size_t)(row + b) * kt->xnp;
                    if (tr.cq) {
                        tr.cq += (size_t)(row + b) * tr.cqp;
                        tr.cs += (size_t)(row + b) * tr.csp;
                    }
                    if (tr.yr) tr.yr += (size_t)(row + b) * kt->yp;
                    if (tr.xr) tr.xr += (size_t)(row + b) * kt->xp;
                    uint16_t* yb = ybuf + (size_t)b * n;
                    finish<HC, POST>(acc[b], L.part, L.gate, tr.scale, tr.base, tr.post_row,
                                     (uint32_t)HC * n, tr.ieps, tr.heps, tr.pmag);
                    junction_tail<HC, POST>(L, yb, tr);
                    __syncthreads();
                }
            }
        }
    }
    for (; row < r1; ++row) {
        constexpr int R = POST ? 2 * HC : HC;
        float acc[R + 1];
        {
            const auto kn = arij_karg(ka_in);
            const uint4* ar = (const uint4*)(kn->a + (size_t)row * n);
            for (uint32_t q = t; q < wpr; q += kThreads) ((uint4*)ybuf)[q] = ar[q];
            if (t < (uint32_t)HC) L.pv[t] = (kn->r.post_row + (size_t)row * kn->pp)[t];
            __syncthreads();
            uint16_t* const yrr = kn->r.yr ? kn->r.yr + (size_t)row * kn->yp : nullptr;
            norm_row(ybuf, kn->r.w_post, n, kn->r.eps, kn->r.wadd, kn->r.mult, L.red1,
                     [&](uint32_t q, uint4 w) {
                         *(uint4*)(ybuf + 8u * q) = w;
                         if (yrr) *(uint4*)(yrr + 8u * q) = w;
                     });
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k <= R; ++k) acc[k] = 0.0f;
        {
            const auto kp = arij_karg(ka_in);
            uint16_t* const hrr = kp->r.hr + (size_t)row * kp->hp;
            const float* const fn = kp->r.fn;
            const uint64_t fp = kp->r.fp;
            const uint32_t pieces = (uint32_t)HC * n / 8u;
            for (uint32_t p = t; p < pieces; p += kThreads) {
                const uint32_t c0 = 8u * p, j = c0 / n, i0 = c0 - j * n;
                float hf[8], yf[8], f[8];
                unpack8(*(const uint4*)(hrr + c0), hf);
                unpack8(*(const uint4*)(ybuf + i0), yf);
                const float pj = L.pv[j];
                uint16_t bb[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    bb[e] = f32_to_bf16(__fadd_rn(__fmul_rn(pj, yf[e]), hf[e]));
                    f[e] = bf16_to_f32(bb[e]);
                }
                *(uint4*)(hrr + c0) = pack8(bb);
                if (TAIL) acc_piece<R, true>(acc, f, 8u, fn, fp, c0);
            }
        }
        if constexpr (TAIL) {
            const auto kt = arij_karg(ka_in);
            JuncRow tr = arij_load_row(kt);
            tr.post_row += (size_t)row * kt->pp;
            tr.hr += (size_t)row * kt->hp;
            tr.xnr += (size_t)row * kt->xnp;
            if (tr.cq) { tr.cq += (size_t)row * tr.cqp; tr.cs += (size_t)row * tr.csp; }
            if (tr.yr) tr.yr += (size_t)row * kt->yp;
            if (tr.xr) tr.xr += (size_t)row * kt->xp;
            finish<HC, POST>(acc, L.part, L.gate, tr.scale, tr.base, tr.post_row,
                             (uint32_t)HC * n, tr.ieps, tr.heps, tr.pmag);
            junction_tail<HC, POST>(L, ybuf, tr);
        }
        __syncthreads();
    }
}

template <int HC, bool POST, bool TAIL>
__device__ __forceinline__ void arij_row_split(JuncLds<HC, POST>& L, uint16_t* ybuf, uint16_t* a,
                                               JuncRow r, int row, int wlo, int whi, uint64_t pp,
                                               uint64_t hp, uint64_t xnp, uint64_t yp, uint64_t xp,
                                               int parts, float* part, unsigned int* arrive,
                                               unsigned int* folded) {
    const uint32_t n = r.n, wpr = n / 8u;
    const uint4* ar = (const uint4*)(a + (size_t)row * n);
    for (uint32_t q = threadIdx.x; q < wpr; q += kThreads) ((uint4*)ybuf)[q] = ar[q];
    JuncRow t = r;
    t.post_row += (size_t)row * pp;
    t.hr += (size_t)row * hp;
    if (TAIL) t.xnr += (size_t)row * xnp;
    if (t.cq) { t.cq += (size_t)row * t.cqp; t.cs += (size_t)row * t.csp; }
    if (t.yr) t.yr += (size_t)row * yp;
    if (t.xr) t.xr += (size_t)row * xp;
    junction_row_split<HC, POST, TAIL>(L, ybuf, t, wlo, whi, parts, part, arrive, folded);
}

struct ArijPeers {
    int4* scratch[3];
    unsigned int* flags[3];
    int rank[4];
};
static_assert(sizeof(ArijPeers) == sizeof(R4DArWidePeers<int4, 3>) &&
                  std::has_unique_object_representations_v<ArijPeers>,
              "ArijPeers is a kernel argument by value and carries no padding");

struct Arij2Args {
    uint16_t* a;
    const uint16_t* b;
    uint64_t bp, pp, hp, xnp, yp, xp;
    int64_t M;
    int4* peer_base;
    const int4* my_base;
    unsigned int* peer_flags;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    int64_t stage;
    JuncSplit* jsplit;
    JuncRow r;
    int slot_stride16;
    int drain;
    int acq;
    unsigned int nbw;
    int parts;
    uint32_t pad_;
};
static_assert(sizeof(Arij2Args) == 16 * 8 + sizeof(JuncRow) + 6 * 4,
              "Arij2Args is a kernel argument by value and carries no padding");

struct Arij4Args {
    uint16_t* a;
    const uint16_t* b;
    uint64_t bp, pp, hp, xnp, yp, xp;
    int64_t M;
    const int4* my_base;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    long long* gate;
    unsigned int* gate_ctr;
    ArijPeers pa;
    JuncRow r;
    int slot_stride16;
    int rank;
    int drain;
    int acq;
    int pub;
    int lds_rows;
};
static_assert(sizeof(Arij4Args) == 14 * 8 + sizeof(ArijPeers) + sizeof(JuncRow) + 6 * 4,
              "Arij4Args is a kernel argument by value and carries no padding");

template <class T>
using ArijKargPtr =
#if defined(__HIP_DEVICE_COMPILE__)
    __attribute__((address_space(4))) const T*;
#else
    const T*;
#endif

template <class T>
__device__ __forceinline__ ArijKargPtr<T> arij_karg(const T& fallback) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)fallback;
    ArijKargPtr<T> p = (ArijKargPtr<T>)__builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(p));
    return p;
#else
    return &fallback;
#endif
}

template <class KP>
__device__ __forceinline__ JuncRow arij_load_row(KP kj) {
    JuncRow r;
    r.w_post = kj->r.w_post;
    r.post_row = kj->r.post_row;
    r.hr = kj->r.hr;
    r.fn = kj->r.fn;
    r.fp = kj->r.fp;
    r.scale = kj->r.scale;
    r.base = kj->r.base;
    r.w_next = kj->r.w_next;
    r.xnr = kj->r.xnr;
    r.yr = kj->r.yr;
    r.xr = kj->r.xr;
    r.cq = kj->r.cq;
    r.cs = kj->r.cs;
    r.cqp = kj->r.cqp;
    r.csp = kj->r.csp;
    r.n = kj->r.n;
    r.eps = kj->r.eps;
    r.ieps = kj->r.ieps;
    r.heps = kj->r.heps;
    r.pmag = kj->r.pmag;
    r.wadd = kj->r.wadd;
    r.mult = kj->r.mult;
    r.pad_ = 0u;
    return r;
}

template <int HC, bool POST, bool TAIL, bool ADD, bool CODED, bool SPLIT, class CH>
__global__ __launch_bounds__(kThreads) void ar_ihc_junction_2rank_kernel(Arij2Args ka_in) {
    if (CH::on) r4d_chain_wait();
    R4D_DYN_LDS(uint4, jbuf);
    __shared__ JuncLds<HC, POST> L;
    __shared__ unsigned int s_seq, s_slot;
    const Arij2Args* ka_unused = nullptr;
    (void)ka_unused;
    const auto ka = arij_karg(ka_in);
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int parts = SPLIT ? ka->parts : 1;
    const int64_t M = ka->M;
    const int row = SPLIT ? bk / parts : 0;
    const int pno = SPLIT ? bk - row * parts : 0;
    const int wlo = SPLIT ? pno * (kWaves / parts) : 0;
    const int whi = SPLIT ? wlo + kWaves / parts : kWaves;
    const int r0 = SPLIT ? (pno == 0 ? row : 0) : (int)(((long)bk * M) / nb);
    const int r1 = SPLIT ? (pno == 0 ? row + 1 : 0) : (int)(((long)(bk + 1) * M) / nb);
    const int wpr = (int)(ka->r.n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    int4* const a4 = (int4*)ka->a;

    const unsigned int nbw = ka->nbw;
    r4d_ar_seq_take(ka->seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int slot_stride16 = ka->slot_stride16;
    int4* const ps = ka->peer_base + (size_t)s_slot * slot_stride16;
    const int4* ms = ka->my_base + (size_t)s_slot * slot_stride16;
    const long md = CODED ? 0 : r4d_archk_md((long)ka->stage, ka->my_base);
    const int n16 = CODED ? (int)M * wpr : 0;
    const uint16_t* const b = ADD ? ka->b : nullptr;
    const uint64_t bp = ADD ? ka->bp : 0;

    unsigned int hck = 0u;
    for (int k = k0 + tid; k < k1; k += kThreads) {
        int4 v = a4[k];
        if (ADD) {
            const int kr = k / wpr, q = k - kr * wpr;
            v = arij_add(v, b + (size_t)kr * bp + 8 * q);
            a4[k] = v;
        }
        if (CODED) {
            hck += r4d_arc2_put(r4d_arc2_at(ps, n16), k - lane, v);
        } else {
            ps[k] = v;
            hck += r4d_archk_u4(v, 4u * (unsigned)k);
        }
    }
    unsigned int* const peer_flags = ka->peer_flags;
    unsigned int* const my_flags = ka->my_flags;
    const int drain = ka->drain;
    r4d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)bk, sq);
    if (drain == 1) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        arij_store_rel(&peer_flags[bk], sq);
        unsigned long long z = 0, t0 = 0ull;
        while (r4d_ar_seq_behind(arij_load_acq(&my_flags[bk]), sq))
            if (++z > R4D_ARIJ_SPIN_MAX || r4d_ar_spin_late(z, t0)) __builtin_trap();
    }
    __syncthreads();
    if (ka->acq) __threadfence_system();
    r4d_archk_wait(my_flags, nbw, s_slot, (unsigned)bk, sq, [&](unsigned int& h) {
        for (int k = k0 + tid; k < k1; k += kThreads) {
            if (CODED) h += r4d_arc2_sum(r4d_arc2_at(ms, n16), k - lane);
            else h += r4d_archk_u4(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
        }
    });
    if (!CODED) ms = r4d_archk_moved(ms, md);

    for (int k = k0 + tid; k < k1; k += kThreads) {
        const int4 pv = CODED ? r4d_arc2_get(r4d_arc2_at(ms, n16), k - lane) : ms[k];
        a4[k] = arij_fold2(a4[k], pv);
    }
    if constexpr (SPLIT) __threadfence();
    __syncthreads();
    if constexpr (SPLIT) {
        const auto kj = arij_karg(ka_in);
        JuncSplit* const jsplit = kj->jsplit;
        const int jparts = kj->parts;
        if (pno == 0) {
            if (tid == 0) arij_store_rel_ag(&jsplit->folded[s_slot][row], 1u);
        } else {
            if (tid == 0) {
                unsigned long long z = 0, t0 = 0ull;
                while (arij_load_acq_ag(&jsplit->folded[s_slot][row]) != 1u)
                    if (++z > R4D_ARIJ_SPIN_MAX || r4d_ar_spin_late(z, t0)) __builtin_trap();
            }
            __syncthreads();
            __threadfence();
        }
        const JuncRow jr = arij_load_row(kj);
        arij_row_split<HC, POST, TAIL>(L, (uint16_t*)jbuf, kj->a, jr, row, wlo, whi, kj->pp,
                                       kj->hp, kj->xnp, kj->yp, kj->xp, jparts,
                                       jsplit->part[s_slot][row][0],
                                       &jsplit->arrive[s_slot][row], &jsplit->folded[s_slot][row]);
    } else {
        arij_rows_karg<HC, POST, TAIL, false>(L, (uint16_t*)jbuf, ka_in, r0, r1, 1);
    }
    if (CH::on) r4d_chain_done();
}

template <int HC, bool POST, bool TAIL, bool ADD, class CH>
__global__ __launch_bounds__(kThreads) void ar_ihc_junction_4rank_kernel(Arij4Args ka_in) {
    constexpr int WS = 4, NPEERS = WS - 1;
    if (CH::on) r4d_chain_flush_scalar();
    __shared__ int4* s_scratch[NPEERS];
    __shared__ unsigned int* s_flags[NPEERS];
    __shared__ int s_rank[NPEERS];
    if (threadIdx.x == 0) {
        const auto kp = arij_karg(ka_in);
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
            s_scratch[p] = kp->pa.scratch[p];
            s_flags[p] = kp->pa.flags[p];
            s_rank[p] = kp->pa.rank[p];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
            __hip_atomic_store(&s_flags[p][(size_t)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS],
                               (unsigned int)blockIdx.x, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (CH::on) r4d_chain_wait();
    R4D_DYN_LDS(uint4, jbuf);
    __shared__ JuncLds<HC, POST> L;
    __shared__ unsigned int s_seq, s_slot;
    const auto ka = arij_karg(ka_in);
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x, tid = (int)threadIdx.x;
    const int64_t M = ka->M;
    const int r0 = (int)(((long)bk * M) / nb), r1 = (int)(((long)(bk + 1) * M) / nb);
    const int wpr = (int)(ka->r.n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    int4* const a4 = (int4*)ka->a;

    long long* const gate = ka->gate;
    const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
    r4d_ar_seq_take(ka->seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;
    const int rank = ka->rank;
    const int slot_stride16 = ka->slot_stride16;
    const uint16_t* const b = ADD ? ka->b : nullptr;
    const uint64_t bp = ADD ? ka->bp : 0;
    for (int k = k0 + tid; k < k1; k += kThreads) {
        int4 v = a4[k];
        if (ADD) {
            const int row = k / wpr, q = k - row * wpr;
            v = arij_add(v, b + (size_t)row * bp + 8 * q);
            a4[k] = v;
        }
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
            (s_scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16)[k] = v;
    }
    const int drain = ka->drain;
#if defined(__GFX12__)
    if (drain == 1) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    if (drain == 1) __threadfence_system();
    else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
    r4d_lds_barrier();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        if (ka->pub) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
            for (int p = 0; p < NPEERS; ++p)
                r4d_ar_store_sys_rlx(&s_flags[p][(size_t)bk * WS + rank], 2u * s);
        } else {
#pragma unroll
            for (int p = 0; p < NPEERS; ++p)
                r4d_ar_store_sys_rel(&s_flags[p][(size_t)bk * WS + rank], 2u * s);
        }
    }
    if (tid < NPEERS) {
        const unsigned int* f = &ka->my_flags[(size_t)bk * WS + s_rank[tid]];
        unsigned long long z = 0;
        unsigned long long t0 = 0;
        for (;;) {
            const unsigned int flag = r4d_ar_load_sys_rlx(f);
            if ((int)(flag - 2u * s) > 2) __builtin_trap();
            if ((int)(flag - 2u * s) >= 0) break;
            __builtin_amdgcn_s_sleep(2);
            if (r4d_ar_spin_tick(z, t0)) __builtin_trap();
        }
    }
    r4d_lds_barrier();
    r4d_ar_acquire(ka->acq);
    r4d_ar_link_landed(gate, gate_word, ka->gate_ctr, (unsigned int)nb, (unsigned int)tid);

    const int4* const my_base = ka->my_base;
    for (int k = k0 + tid; k < k1; k += kThreads)
        a4[k] = arij_foldN<WS>((const int4*)a4, my_base, parity, slot_stride16, rank, (size_t)k);
    __syncthreads();
    arij_rows_karg<HC, POST, TAIL, (HC > 4)>(L, (uint16_t*)jbuf, ka_in, r0, r1,
                                             arij_karg(ka_in)->lds_rows);
    if (CH::on) r4d_chain_done();
}

inline int arij_off_cliff(int nb) {
    while (nb > 1 && r4d_cliff_rows((uint32_t)nb, 1, kWaves) != (uint32_t)nb) --nb;
    return nb;
}

}  // namespace

extern "C" int r4d_ar_ihc_junction_2rank(long peer_scratch, long my_scratch, long peer_flags,
                                         long my_flags, long seq_ctrs, long slot_stride16,
                                         long jparts, const void* jv, long stream, int nblocks,
                                         int drain, int acq, long stage, int chain, int coded) {
    const R4dIhcJunction& j = *(const R4dIhcJunction*)jv;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (j.ap != (long long)j.r.n) return -2;
    if ((long)j.M * j.r.n / 8 > slot_stride16) return -7;
    if (coded && (j.r.n % 256 || stage)) return -3;
    const int M = (int)j.M;
    int nb = nblocks < 1 ? 1 : nblocks;
    const int nbw = r4d_ar_max_blocks();
    int parts = 1;
    if (jparts && M > 0 && M <= (int)kSplitRows && nb > M && nb % M == 0) {
        const int b = nb / M;
        if (b >= 2 && b <= (int)kWaves && (int)kWaves % b == 0 && nb <= nbw) parts = b;
    }
    if (parts == 1) {
        if (nb > M) nb = M;
        if (nb > nbw) nb = nbw;
        nb = arij_off_cliff(nb);
    }
    const bool ch = chain != 0;
    const bool add = j.b != nullptr;
    const bool split = parts > 1;
    const uint32_t lds = j.r.n * 2u;
    Arij2Args ka2;
    std::memset(&ka2, 0, sizeof ka2);
    ka2.a = j.a;
    ka2.b = j.b;
    ka2.bp = (uint64_t)j.bp;
    ka2.pp = (uint64_t)j.pp;
    ka2.hp = (uint64_t)j.hp;
    ka2.xnp = (uint64_t)j.xnp;
    ka2.yp = (uint64_t)j.yp;
    ka2.xp = (uint64_t)j.xp;
    ka2.M = (int64_t)M;
    ka2.peer_base = (int4*)peer_scratch;
    ka2.my_base = (const int4*)my_scratch;
    ka2.peer_flags = (unsigned int*)peer_flags;
    ka2.my_flags = (unsigned int*)my_flags;
    ka2.seq_ctrs = (unsigned int*)seq_ctrs;
    ka2.stage = (int64_t)stage;
    ka2.jsplit = (JuncSplit*)(uintptr_t)jparts;
    ka2.r = j.r;
    ka2.slot_stride16 = (int)slot_stride16;
    ka2.drain = drain;
    ka2.acq = acq;
    ka2.nbw = (unsigned int)nbw;
    ka2.parts = parts;
#define R4D_ARIJ2_K(HC_, PO_, TA_, AD_, CO_, SP_, CH_)                                             \
    R4D_EMIT((RadStream)stream, (ar_ihc_junction_2rank_kernel<HC_, PO_, TA_, AD_, CO_, SP_, CH_>), \
             dim3((uint32_t)nb), dim3(kThreads), lds, ka2)
#define R4D_ARIJ2_S(HC_, PO_, TA_, AD_, CO_)                                                       \
    (split ? (ch ? R4D_ARIJ2_K(HC_, PO_, TA_, AD_, CO_, true, r4dchain)                            \
                 : R4D_ARIJ2_K(HC_, PO_, TA_, AD_, CO_, true, R4dUnchained))                       \
           : (ch ? R4D_ARIJ2_K(HC_, PO_, TA_, AD_, CO_, false, r4dchain)                           \
                 : R4D_ARIJ2_K(HC_, PO_, TA_, AD_, CO_, false, R4dUnchained)))
#define R4D_ARIJ2_C(HC_, PO_, TA_, AD_)                                                            \
    (coded ? R4D_ARIJ2_S(HC_, PO_, TA_, AD_, true) : R4D_ARIJ2_S(HC_, PO_, TA_, AD_, false))
#define R4D_ARIJ2_A(HC_, PO_, TA_)                                                                 \
    (add ? R4D_ARIJ2_C(HC_, PO_, TA_, true) : R4D_ARIJ2_C(HC_, PO_, TA_, false))
#define R4D_ARIJ2_HC(HC_)                                                                          \
    rc = !j.tail ? R4D_ARIJ2_A(HC_, false, false)                                                  \
                 : j.post ? R4D_ARIJ2_A(HC_, true, true) : R4D_ARIJ2_A(HC_, false, true)
    int rc;
    switch (j.hc) {
        case 2: R4D_ARIJ2_HC(2); break;
        case 4: R4D_ARIJ2_HC(4); break;
        case 8: R4D_ARIJ2_HC(8); break;
        default: return -5;
    }
#undef R4D_ARIJ2_HC
#undef R4D_ARIJ2_A
#undef R4D_ARIJ2_C
#undef R4D_ARIJ2_S
#undef R4D_ARIJ2_K
    return rc == RAD_OK ? 0 : -4;
}

extern "C" int r4d_ar_ihc_junction_4rank(long peer_scratch0, long peer_scratch1,
                                         long peer_scratch2, long peer_flags0, long peer_flags1,
                                         long peer_flags2, long my_scratch, long my_flags,
                                         long seq_ctrs, long slot_stride16, const void* jv,
                                         int rank, long stream, int nblocks, int drain, int acq,
                                         int pub, int chain, long gate, long gate_ctr, int host) {
    constexpr int WS = 4, NPEERS = WS - 1;
    const R4dIhcJunction& j = *(const R4dIhcJunction*)jv;
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    if (!my_scratch || !my_flags || !seq_ctrs) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (j.ap != (long long)j.r.n || !j.r.n) return -2;
    if (j.M < 1 || j.M > 128) return -6;
    if ((long)j.M * j.r.n / 8 > slot_stride16) return -7;
    const int M = (int)j.M;
    ArijPeers peers;
    std::memset(&peers, 0, sizeof peers);
    for (int i = 0; i < NPEERS; ++i) {
        const int d = (rank + 1 + i) % WS;
        const int idx = d < rank ? d : d - 1;
        if (!ps[idx] || !pf[idx]) return -1;
        peers.scratch[i] = (int4*)ps[idx];
        peers.flags[i] = (unsigned int*)pf[idx];
        peers.rank[i] = d;
    }
    (void)nblocks;
    int nb = M < R4D_AR_WIDE_MAX_BLOCKS ? M : R4D_AR_WIDE_MAX_BLOCKS;
    if (nb < 1) nb = 1;
    nb = arij_off_cliff(nb);
    if (!host) {
        try {
            const long slot_bytes = 2L * WS * slot_stride16 * 16;
            const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
            const long wake_bytes =
                ((long)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS + 1) * (long)sizeof(unsigned int);
            r4d_ar_check_extent(my_scratch, slot_bytes, "ar_rmsnorm_ihc_junction", "my_scratch");
            r4d_ar_check_extent(my_flags, flag_bytes, "ar_rmsnorm_ihc_junction", "my_flags");
            r4d_ar_check_extent(seq_ctrs,
                                2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                                "ar_rmsnorm_ihc_junction", "seq_ctrs");
            for (int i = 0; i < NPEERS; ++i) {
                r4d_ar_check_extent(ps[i], slot_bytes, "ar_rmsnorm_ihc_junction", "peer scratch");
                r4d_ar_check_extent(pf[i], flag_bytes, "ar_rmsnorm_ihc_junction", "peer flags");
                r4d_ar_check_extent(pf[i], wake_bytes, "ar_rmsnorm_ihc_junction",
                                    "peer flags (wake word)");
            }
        } catch (...) {
            return -8;
        }
    }
    const bool ch = chain != 0;
    const bool add = j.b != nullptr;
    const int want_b = (j.hc <= 4) ? 4 : 2;
    int lds_rows = (j.tail && M >= nb * want_b && j.r.n <= 6144u) ? want_b : 1;
    if (lds_rows > 1) {
        const uint32_t budget_rows = (32768u - 2048u) / (2u * j.r.n);
        if (budget_rows < (uint32_t)lds_rows) lds_rows = budget_rows ? (int)budget_rows : 1;
    }
    const uint32_t lds = j.r.n * 2u * (uint32_t)lds_rows;
    Arij4Args ka4;
    std::memset(&ka4, 0, sizeof ka4);
    ka4.a = j.a;
    ka4.b = j.b;
    ka4.bp = (uint64_t)j.bp;
    ka4.pp = (uint64_t)j.pp;
    ka4.hp = (uint64_t)j.hp;
    ka4.xnp = (uint64_t)j.xnp;
    ka4.yp = (uint64_t)j.yp;
    ka4.xp = (uint64_t)j.xp;
    ka4.M = (int64_t)M;
    ka4.my_base = (const int4*)my_scratch;
    ka4.my_flags = (unsigned int*)my_flags;
    ka4.seq_ctrs = (unsigned int*)seq_ctrs;
    ka4.gate = (long long*)gate;
    ka4.gate_ctr = (unsigned int*)gate_ctr;
    ka4.pa = peers;
    ka4.r = j.r;
    ka4.slot_stride16 = (int)slot_stride16;
    ka4.rank = rank;
    ka4.drain = drain;
    ka4.acq = acq;
    ka4.pub = pub;
    ka4.lds_rows = lds_rows;
#define R4D_ARIJ4_K(HC_, PO_, TA_, AD_, CH_)                                                       \
    R4D_EMIT((RadStream)stream, (ar_ihc_junction_4rank_kernel<HC_, PO_, TA_, AD_, CH_>),          \
             dim3((uint32_t)nb), dim3(kThreads), lds, ka4)
#define R4D_ARIJ4_C(HC_, PO_, TA_, AD_)                                                            \
    (ch ? R4D_ARIJ4_K(HC_, PO_, TA_, AD_, r4dchain) : R4D_ARIJ4_K(HC_, PO_, TA_, AD_, R4dUnchained))
#define R4D_ARIJ4_A(HC_, PO_, TA_)                                                                 \
    (add ? R4D_ARIJ4_C(HC_, PO_, TA_, true) : R4D_ARIJ4_C(HC_, PO_, TA_, false))
#define R4D_ARIJ4_HC(HC_)                                                                          \
    rc = !j.tail ? R4D_ARIJ4_A(HC_, false, false)                                                  \
                 : j.post ? R4D_ARIJ4_A(HC_, true, true) : R4D_ARIJ4_A(HC_, false, true)
    int rc;
    switch (j.hc) {
        case 2: R4D_ARIJ4_HC(2); break;
        case 4: R4D_ARIJ4_HC(4); break;
        case 8: R4D_ARIJ4_HC(8); break;
        default: return -5;
    }
#undef R4D_ARIJ4_HC
#undef R4D_ARIJ4_A
#undef R4D_ARIJ4_C
#undef R4D_ARIJ4_K
    return rc == RAD_OK ? 0 : -4;
}
