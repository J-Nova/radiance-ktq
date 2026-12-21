// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// r4d_ar_ihc_junction.hip -- 2-rank ar_rmsnorm_ihc_junction: exact all-reduce of a block's output
// with Hy4-flash's iHC junction (rmsnorm_ihc_junction, r4d_ihc.h's junction_row) as its epilogue
// (4-rank is served natively by stock Radiance v2.11.0 libr4d.so). Byte-identical to `[add_bf16 ->]
// all_reduce (exact) -> rmsnorm_ihc_junction`.
//
//   * A block owns whole rows (or wave splits at M <= kSplitRows): one-shot per-block handshake,
//     double-buffered slot, device-resident sequence, and push check (r4d_ar_seq.h).
//   * With `b` (the MoE join) each block first forms its rows' a = bf16(a + b) and stores it.
//   * The fold is the exact two-rank f32 sum rounded once as (__hip_bfloat16) rounds.
//   * The exact wire's coded push (P2P, >= 512 KiB, n % 256 == 0) uses r4d_ar_arc2.h's lossless
//     chunk codec (~12.1 bits per bf16 value), producing bit-identical outputs to the raw push.
//
// 512 threads a block; LDS n bf16 + about 1 KiB.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include <type_traits>
#include "r4d_chain.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_arc.h"
#include "r4d_ar_arc2.h"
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
/* K-13: the split junction's two words are this rank's own memory, so agent scope is enough (the
 * wire's flags above cross cards and stay system wide). */
__device__ __forceinline__ void arij_store_rel_ag(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ unsigned int arij_load_acq_ag(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

// The two-rank fold of a word: mine + peer in f32, rounded as (__hip_bfloat16) rounds.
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

// add_bf16's word: bf16(f32(a) + f32(b)).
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

// The rows [r0, r1) of `a`, reduced, through the junction one by one.
template <int HC, bool POST, bool TAIL>
__device__ __forceinline__ void arij_rows(JuncLds<HC, POST>& L, uint16_t* ybuf, uint16_t* a,
                                          JuncRow r, int r0, int r1, uint64_t pp, uint64_t hp,
                                          uint64_t xnp, uint64_t yp, uint64_t xp) {
    const uint32_t n = r.n, wpr = n / 8u;
    for (int row = r0; row < r1; ++row) {
        const uint4* ar = (const uint4*)(a + (size_t)row * n);
        for (uint32_t q = threadIdx.x; q < wpr; q += kThreads) ((uint4*)ybuf)[q] = ar[q];
        JuncRow t = r;
        t.post_row += (size_t)row * pp;
        t.hr += (size_t)row * hp;
        if (TAIL) t.xnr += (size_t)row * xnp;
        if (t.cq) { t.cq += (size_t)row * t.cqp; t.cs += (size_t)row * t.csp; }
        if (t.yr) t.yr += (size_t)row * yp;
        if (t.xr) t.xr += (size_t)row * xp;
        junction_row<HC, POST, TAIL>(L, ybuf, t);
        __syncthreads();   /* ybuf and L are the next row's */
    }
}

// K-13: one row over the blocks of its split, the operands and offsets of arij_rows' row.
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

#define R4D_ARIJ_ROWPARAMS                                                                         \
    uint16_t* __restrict__ a, const uint16_t* __restrict__ b, JuncRow r, uint64_t bp, uint64_t pp, \
    uint64_t hp, uint64_t xnp, uint64_t yp, uint64_t xp, int64_t M

// ---- two ranks. CODED: the push coded (r4d_ar_arc2.h); the launcher takes it for rows of whole
// 256 values, so a block's word range is whole waves' and every lane of a wave is in each pass.
template <int HC, bool POST, bool TAIL, bool ADD, bool CODED, bool SPLIT, class CH>
__global__ __launch_bounds__(kThreads) void ar_ihc_junction_2rank_kernel(
    R4D_ARIJ_ROWPARAMS, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, int slot_stride16, int drain, int acq,
    unsigned int nbw, long stage, JuncSplit* jsplit, int parts) {
    if (CH::on) r4d_chain_wait();
    R4D_DYN_LDS(uint4, jbuf);
    __shared__ JuncLds<HC, POST> L;
    __shared__ unsigned int s_seq, s_slot;
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    /* K-13: `parts` blocks a row at decode heights (block bk = row * parts + part), each owning
     * kWaves / parts of the 16 waves; with parts == 1 a block owns the rows it always did. The wire
     * stays the row's own: only the block of part 0 pushes and folds it. Specializing on SPLIT
     * avoids inlining both epilogues together, keeping SGPR usage below the spill cliff. */
    const int row = SPLIT ? bk / parts : 0;
    const int pno = SPLIT ? bk - row * parts : 0;
    const int wlo = SPLIT ? pno * (kWaves / parts) : 0;
    const int whi = SPLIT ? wlo + kWaves / parts : kWaves;
    const int r0 = SPLIT ? (pno == 0 ? row : 0) : (int)(((long)bk * M) / nb);
    const int r1 = SPLIT ? (pno == 0 ? row + 1 : 0) : (int)(((long)(bk + 1) * M) / nb);
    const int wpr = (int)(r.n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    int4* const a4 = (int4*)a;

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   /* device-resident, replay-safe */
    const unsigned int sq = s_seq;
    int4* const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* ms = my_base + (size_t)s_slot * slot_stride16;
    const long md = CODED ? 0 : r4d_archk_md(stage, my_base);   /* the host mailbox's mirror */
    const int n16 = CODED ? M * wpr : 0;

    /* the message: my rows (after the add), pushed */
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
    r4d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)bk, sq);
    if (drain == 1) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        arij_store_rel(&peer_flags[bk], sq);
        unsigned long long z = 0, t0 = 0ull;
        while (r4d_ar_seq_behind(arij_load_acq(&my_flags[bk]), sq))
            if (++z > R4D_ARIJ_SPIN_MAX || r4d_ar_spin_late(z, t0)) __builtin_trap();
    }
    __syncthreads();
    if (acq) __threadfence_system();
    r4d_archk_wait(my_flags, nbw, s_slot, (unsigned)bk, sq, [&](unsigned int& h) {
        for (int k = k0 + tid; k < k1; k += kThreads) {
            if (CODED) h += r4d_arc2_sum(r4d_arc2_at(ms, n16), k - lane);
            else h += r4d_archk_u4(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
        }
    });
    if (!CODED) ms = r4d_archk_moved(ms, md);

    /* the fold into `a`, each thread its own words */
    for (int k = k0 + tid; k < k1; k += kThreads) {
        const int4 pv = CODED ? r4d_arc2_get(r4d_arc2_at(ms, n16), k - lane) : ms[k];
        a4[k] = arij_fold2(a4[k], pv);
    }
    if constexpr (SPLIT) __threadfence();   /* K-13: my fold device-wide before my block publishes it */
    __syncthreads();
    if constexpr (SPLIT) {
        /* K-13: the row's reduced bytes for the blocks that did not push it (agent scope: the
         * reduction is this rank's own memory). */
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
        arij_row_split<HC, POST, TAIL>(L, (uint16_t*)jbuf, a, r, row, wlo, whi, pp, hp, xnp, yp, xp,
                                       parts, jsplit->part[s_slot][row][0],
                                       &jsplit->arrive[s_slot][row], &jsplit->folded[s_slot][row]);
    } else {
        arij_rows<HC, POST, TAIL>(L, (uint16_t*)jbuf, a, r, r0, r1, pp, hp, xnp, yp, xp);
    }
    if (CH::on) r4d_chain_done();
}

// A block count off the full-card cliff (r4d_cliff_rows): one block fewer where the grid's waves
// would land on it. Blocks own whole rows by an even split, so the bytes do not depend on the count,
// and every rank derives the same count from the same M.
inline int arij_off_cliff(int nb) {
    while (nb > 1 && r4d_cliff_rows((uint32_t)nb, 1, kWaves) != (uint32_t)nb) --nb;
    return nb;
}

}  // namespace

// The two-rank launch: the IPC arguments are r4d_ar_rmsnorm_quant_i8's, `j` the checked operands
// (r4d_ihc_junction_args), `coded` the exact wire's coded push (the shim decides it from the
// floor and r4d_ar_coded2_ok; it is taken only for n % 256 == 0). Returns 0 or a negative code.
extern "C" int r4d_ar_ihc_junction_2rank(long peer_scratch, long my_scratch, long peer_flags,
                                         long my_flags, long seq_ctrs, long slot_stride16,
                                         long jparts, const void* jv, long stream, int nblocks,
                                         int drain, int acq, long stage, int chain, int coded) {
    const R4dIhcJunction& j = *(const R4dIhcJunction*)jv;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (j.ap != (long long)j.r.n) return -2;                         /* the message is tight */
    if ((long)j.M * j.r.n / 8 > slot_stride16) return -7;
    if (coded && (j.r.n % 256 || stage)) return -3;
    const int M = (int)j.M;
    int nb = nblocks < 1 ? 1 : nblocks;
    /* K-13: a count of whole multiples of M is that many blocks a row, each owning kWaves / parts of
     * the 16 waves (the shim's split at decode heights, which is the same on both ranks); any other
     * count keeps one block a row, as every height above kSplitRows does. */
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
#define R4D_ARIJ2_K(HC_, PO_, TA_, AD_, CO_, SP_, CH_)                                             \
    R4D_EMIT((RadStream)stream, (ar_ihc_junction_2rank_kernel<HC_, PO_, TA_, AD_, CO_, SP_, CH_>), \
             dim3((uint32_t)nb), dim3(kThreads), lds, j.a, j.b, j.r, (uint64_t)j.bp,               \
             (uint64_t)j.pp, (uint64_t)j.hp, (uint64_t)j.xnp, (uint64_t)j.yp, (uint64_t)j.xp,       \
             (int64_t)M, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned int*)peer_flags,              \
             (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)slot_stride16, drain, acq,    \
             (unsigned)nbw, stage, (JuncSplit*)(uintptr_t)jparts, parts)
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
