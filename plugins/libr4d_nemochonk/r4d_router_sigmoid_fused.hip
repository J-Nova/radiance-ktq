// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Derived from StillDeadcode/radiance kernels/libr4d/r4d_moe.hip, r4d_moe_sort.h, and r4d_ds41_elem.hip.
// r4d_router_sigmoid_fused.hip: Level-2 chained fused sigmoid router for NemoChonk (gfx12xx).
// Computes BF16/F32 router GEMM, sigmoid scores, bias-assisted top-k selection, renormalized
// unbiased F32 weights scaled by route_scale, and stable counting scatter in one launch (M <= 64).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_flash_compute_decl.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t  kWave         = 32;
constexpr uint32_t  kMaxExpert    = 512;
constexpr uint32_t  kScatterSmall = 1024;
constexpr uint32_t  kScatterCh    = 256;   /* M <= 8, top_k <= 32 -> 7.1 KiB LDS */
constexpr uint32_t  kScatterTiny  = 160;   /* M <= 5, top_k <= 32 -> 2.6 KiB LDS */
constexpr long long kRgMaxM       = 64;
constexpr int       kRgKU         = 8;
constexpr int       kRgKPart      = 12;

#define NEMO_ROUTER_CHK() do {                                                      \
    hipError_t e_ = hipGetLastError();                                              \
    if (e_ != hipSuccess) return -100 - (int)e_;                                    \
} while (0)

template <uint32_t NW, uint32_t CAP = kScatterSmall>
struct SigmScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1) / (NW * kWave);
    int32_t e[CAP];
    int32_t tk[CAP];
    int32_t run[CAP];
    int32_t cnt[kMaxExpert + 1];
    int32_t off[kMaxExpert + 1];
    int32_t wt[kTiles][NW];
};

__device__ __forceinline__ int32_t wave_incl_scan_i32(int32_t x, uint32_t lane, int32_t* total = nullptr) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, true);
    const int32_t lo = __builtin_amdgcn_readlane(x, 15);
    if (total) *total = lo;
    return lane >= 16u ? x + lo : x;
}

template <uint32_t NW, uint32_t CAP>
__device__ __forceinline__ void sigm_scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_local, SigmScatterLds<NW, CAP>& sl,
    int32_t* __restrict__ inv = nullptr)
{
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.tk[i] = atomicAdd(&sl.cnt[e], 1);
        else if (inv) inv[i] = -1;
    }
    lds_barrier();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_local; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_local) ? sl.cnt[e] : 0;
        const int32_t  x = wave_incl_scan_i32(v, lane);
        if (lane == kWave - 1) sl.wt[t][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_local) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_local] = carry;
    lds_barrier();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + sl.tk[i]] = (int32_t)i;
    }
    lds_barrier();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) continue;
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += sl.run[o + k] < (int32_t)i;
        sorted[o + rank] = (int32_t)i;
        if (inv) inv[i] = o + rank;
    }
}

/* Exact order-preserving key matching r4d_ds41_elem.hip / libref:
 * top 32 bits = monotone IEEE-754 f32 order map, low 32 bits = ~expert so ties go to lower id. */
__device__ __forceinline__ unsigned long long sigm_rank_key(float rank, int e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank > -INFINITY ? (((unsigned long long)k << 32) | (uint32_t)~e) : 0ull;
}

__device__ __forceinline__ unsigned long long sigm_wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = r4d_xor_lane_u64<16>(b); b = b > o ? b : o;
    o = r4d_xor_lane_u64<8>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<4>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<2>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<1>(b);  b = b > o ? b : o;
    return b;
}

template <int OWN>
__device__ __forceinline__ void router_sigmoid_topk_row(
    const float* __restrict__ lg, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ ew, int32_t* __restrict__ sl_e,
    uint32_t m, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit, uint32_t lane)
{
    const float* row = lg + (size_t)m * lg_ld;
    float p[OWN];
    unsigned long long key[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const uint32_t e  = lane + 32u * (uint32_t)i;
        const uint32_t ec = e < n_expert ? e : 0u;
        const float x  = __hip_atomic_load(&row[ec], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float bv = bias[ec];
        const float pv = e < n_expert ? (1.0f / (1.0f + __expf(-x))) : 0.0f;
        p[i]   = pv;
        key[i] = e < n_expert ? sigm_rank_key((bias_logit ? x : pv) + bv, (int)e) : 0ull;
    }

    unsigned long long below = ~0ull, mine = 0ull;
    for (uint32_t j = 0; j < top_k; ++j) {
        unsigned long long best = 0ull;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const unsigned long long c = key[i] < below ? key[i] : 0ull;
            best = c > best ? c : best;
        }
        best = sigm_wave_max_u64(best);
        if (lane == j) mine = best;
        below = best;
    }

    const int e = mine ? (int)~(uint32_t)mine : 0;
    float chosen = 0.0f;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const float v = __shfl(p[i], e & 31, 32);
        if ((e >> 5) == i) chosen = v;
    }
    float total = 0.0f;
    for (uint32_t j = 0; j < top_k; ++j)
        total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), (int)j));
    const float mult = norm ? (route_scale / (total + 1e-20f)) : route_scale;

    if (lane < top_k) {
        const size_t slot = (size_t)m * top_k + lane;
        ids[slot] = e;
        ew[slot]  = chosen * mult;
        if (sl_e) {
            const int32_t le = e - base;
            sl_e[slot] = (mine != 0ull && le >= 0 && le < (int32_t)n_local) ? le : -1;
        }
    }
}

/* ---- the ranking of the served kernels: prune, then rank by counting, in 32-bit keys.
 * T = the top_k-th largest of the 32 lanes' maxima: at least top_k experts reach T, so the best ones all do, and of 512 only about a dozen do. Those move to a lane each, in the order of their numbers, and
 * every one counts the keys in front of it. No round waits for the round before. The pruning runs on a fast sigmoid (sigm_fast) and leaves a margin for it (sigm_floor); the ranking and the weights take the
 * sigmoid of router_sigmoid_topk_row, so experts, order and weights are that function's, bit for bit, near ties included. More than 32 that reach T (many equal scores, top_k near 32): the rounds of router_sigmoid_topk_row's other form. */
template <int N>
__device__ __forceinline__ uint32_t sigm_ror(uint32_t v) {      /* lane l gets the value of lane l - N, around its row of sixteen */
    return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x120 | N, 0xF, 0xF, true);
}
template <int N>
__device__ __forceinline__ uint32_t sigm_shr(uint32_t v) {      /* .. of lane l - N, 0 where the row has none */
    return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x110 | N, 0xF, 0xF, true);
}
template <int N>
__device__ __forceinline__ uint32_t sigm_shl(uint32_t v) {      /* .. of lane l + N, 0 where the row has none */
    return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x100 | N, 0xF, 0xF, true);
}
/* how many of y's 15 other lanes in this row are above v */
template <int N = 1>
__device__ __forceinline__ uint32_t sigm_above_ror(uint32_t y, uint32_t v) {
    uint32_t n = sigm_ror<N>(y) > v;
    if constexpr (N < 15) n += sigm_above_ror<N + 1>(y, v);
    return n;
}
/* how many lanes of v's own row come before it: larger, or equal and lower; v > 0 */
template <int N = 1>
__device__ __forceinline__ uint32_t sigm_before_row(uint32_t v) {
    uint32_t n = (uint32_t)(sigm_shr<N>(v) >= v) + (uint32_t)(sigm_shl<N>(v) > v);
    if constexpr (N < 15) n += sigm_before_row<N + 1>(v);
    return n;
}

__device__ __forceinline__ uint32_t sigm_wave_max_u32(uint32_t b) {
    uint32_t o;
    o = r4d_xor_lane_u32<16>(b); b = b > o ? b : o;
    o = r4d_xor_lane_u32<8>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u32<4>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u32<2>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u32<1>(b);  b = b > o ? b : o;
    return b;
}

__device__ __forceinline__ uint32_t sigm_key32(float s) { return (uint32_t)(sigm_rank_key(s, 0) >> 32); }      /* larger = better, 0 = never chosen */

typedef uint32_t sigm_v2u __attribute__((ext_vector_type(2)));
template <class T, int OFF> struct SigmEvery16 { __device__ __forceinline__ T& operator[](uint32_t i) { return *(T*)((char*)this + 16u * i + OFF); } };
union SigmRankLds {      /* a wave's: bias and logit, then weight and expert in order; experts. A lane's two lie in one 16-byte cell: one address for both instead of one each */
    SigmEvery16<sigm_v2u, 0> kx;
    SigmEvery16<uint32_t, 8> e;
    __align__(8) uint32_t cells[32][4];
};

/* a wave's mask as each lane's own bit */
__device__ __forceinline__ bool sigm_mine(uint32_t mask, uint32_t lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)lane; return __builtin_amdgcn_inverse_ballot_w32(mask);
#else
    return (mask >> lane) & 1u;
#endif
}
/* The count of sigm_before_row for up to 16 keys (lanes 16 .. 31 hold 0) where several waves rank on each SIMD: every pair is compared once, by its higher lane, and the lower lane's answer is that mask turned
 * round and moved down by the distance, in scalar code. Distances N and 16 - N fill one mask between them: 15 comparisons and 15 sums, where sigm_before_row has 30 of each and each sum waits for its comparison. */
template <int N = 1>
__device__ __forceinline__ void sigm_beaten_masks(uint32_t v, uint32_t (&c)[16]) {      /* c[N]: the lanes whose N-th lane below is as large or larger; not for lanes 0 .. N - 1, always for 16 .. 31 */
    c[N] = (uint32_t)__ballot(sigm_shr<N>(v) >= v);
    if constexpr (N < 15) sigm_beaten_masks<N + 1>(v, c);
}
__device__ __forceinline__ uint32_t sigm_before_16(uint32_t v, uint32_t lane) {
    uint32_t c[16], n = 0;
    sigm_beaten_masks(v, c);
#pragma unroll
    for (int k = 1; k < 16; ++k) n += (uint32_t)sigm_mine(c[k] | ~(c[16 - k] >> (16 - k)), lane);      /* lanes k .. 15 | lanes 0 .. k - 1; what lands in 16 .. 31 is not used */
    return n;
}

/* the sigmoid to a few f32 roundings, for the pruning only */
__device__ __forceinline__ float sigm_fast(float x) { return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(x * -1.44269504f)); }
/* the scores and weights: as router_sigmoid_topk_row has it */
__device__ __forceinline__ float sigm_exact(float x) { return 1.0f / (1.0f + __expf(-x)); }
/* the pruning's threshold from the key T: lower by more than sigm_fast and the added bias can be off, and never as low as minus infinity */
__device__ __forceinline__ float sigm_floor(uint32_t T) {
    const float f = __uint_as_float((T & 0x80000000u) ? (T & 0x7fffffffu) : ~T);
    return __builtin_fmaxf(f - 1e-6f * (1.0f + __builtin_fabsf(f)), -3.40282347e+38f);
}

/* x, bv: row m's logits and the biases (minus infinity where there is no such expert), both asked for by the caller. Returns the lane's chosen expert as this card counts them, or -1; sl_e: the same with the row above bit 16. MASKS: up to 16 candidates are ranked by sigm_before_16 */
template <int OWN, bool MASKS = false>
__device__ __forceinline__ int32_t router_sigmoid_topk_row_ranked(
    const float* __restrict__ lg, const float (&x)[OWN], const float (&bv)[OWN],
    int32_t* __restrict__ ids, float* __restrict__ ew, int32_t* __restrict__ sl_e, SigmRankLds* lds,
    uint32_t m, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit, uint32_t lane)
{
    const char* const row = (const char*)(lg + (size_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)m) * lg_ld);
    float key[OWN];      /* the scores as they are; NaN and minus infinity are never chosen (no such expert: its bias is minus infinity). Only a lane's best and the dozen left become 32-bit keys */
    float ftop = -INFINITY;
#pragma unroll
    for (int i = 0; i < OWN; ++i) key[i] = sigm_fast(x[i]) + bv[i];
    if (__builtin_expect(bias_logit != 0, 0)) {      /* one jump a row, not a choice an expert */
#pragma unroll
        for (int i = 0; i < OWN; ++i) key[i] = x[i] + bv[i];
    }
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        ftop = __builtin_fmaxf(ftop, key[i]);      /* passes over NaN */
    }

    const uint32_t top = sigm_key32(ftop);
    const uint32_t oth = r4d_xor_lane_u32<16>(top);
    const uint32_t above = sigm_above_ror(top, top) + (uint32_t)(oth > top) + sigm_above_ror(oth, top);
    uint32_t T = above < top_k ? top : ~0u;
    T = ~sigm_wave_max_u32(~T);
    T = T > 0x00800000u ? T : 0x00800000u;      /* the key of the lowest finite number: whatever can be chosen */
    const float fT = sigm_floor(T);

    uint32_t in[OWN], at[OWN], n = 0;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        in[i] = (uint32_t)__ballot(key[i] >= fT);
        at[i] = n;
        n += (uint32_t)__builtin_popcount(in[i]);
    }

    uint32_t e = 0u;
    float    chosen = sigm_exact(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[0]), 0)));      /* a slot without an expert gets expert 0 */
    bool     mine;
    if (__builtin_expect(n <= kWave, 1)) {
#pragma unroll
        for (int i = 0; i < OWN; ++i)
            if (key[i] >= fT) {
                const uint32_t d = at[i] + (uint32_t)__builtin_popcount(in[i] & ((1u << lane) - 1u));
                lds->kx[d] = sigm_v2u{ __float_as_uint(bv[i]), __float_as_uint(x[i]) };
                lds->e[d]  = lane + 32u * (uint32_t)i;
            }
        asm volatile("s_wait_dscnt 0" ::: "memory");      /* the wave's own corner: no barrier */
        const sigm_v2u c = lds->kx[lane];
        const float    cx = __uint_as_float(c[1]), p = sigm_exact(cx);
        const uint32_t ce = lds->e[lane], v = lane < n ? sigm_key32((bias_logit ? cx : p) + __uint_as_float(c[0])) : 0u;
        /* the other row's lanes are all lower for lanes 16 .. 31 (an equal key is in front), all higher for 0 .. 15 */
        uint32_t r;
        if (MASKS && __builtin_expect(n <= 16u, 1)) {      /* mostly a dozen: one row of lanes holds them all */
            r = sigm_before_16(v, lane);
        } else {
            r = sigm_before_row(v);
            if (n > 16u) {
                const uint32_t w = r4d_xor_lane_u32<16>(v) + (lane >> 4);
                r += (uint32_t)(w > v) + sigm_above_ror(w, v);
            }
        }
        if (lane < n && r < top_k) lds->kx[r] = sigm_v2u{ __float_as_uint(p), ce };
        asm volatile("s_wait_dscnt 0" ::: "memory");
        const sigm_v2u b = lds->kx[lane];
        mine = lane < n && lane < top_k;
        if (mine) { chosen = __uint_as_float(b[0]); e = b[1]; }
    } else {
        mine = false;
        uint32_t k32[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) k32[i] = sigm_key32((bias_logit ? x[i] : sigm_exact(x[i])) + bv[i]);
        for (uint32_t j = 0; j < top_k; ++j) {
            uint32_t best = k32[0];
#pragma unroll
            for (int i = 1; i < OWN; ++i) best = k32[i] > best ? k32[i] : best;
            best = sigm_wave_max_u32(best);
            uint32_t no = ~0u;      /* the lane's lowest expert with that key */
#pragma unroll
            for (int i = 0; i < OWN; ++i) no = (no == ~0u && k32[i] == best) ? lane + 32u * (uint32_t)i : no;
            const uint32_t first = ~sigm_wave_max_u32(~no);
#pragma unroll
            for (int i = 0; i < OWN; ++i) k32[i] = (no == first && (first >> 5) == (uint32_t)i) ? 0u : k32[i];
            if (lane == j && best) { mine = true; e = first; }
        }
        chosen = sigm_exact(__hip_atomic_load((const float*)(row + 4u * e), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }

    float total = 0.0f;
    for (uint32_t j = 0; j < top_k; ++j)
        total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), (int)j));
    const float mult = norm ? (route_scale / (total + 1e-20f)) : route_scale;

    if (lane < top_k) {
        const size_t slot = (size_t)m * top_k + lane;
        ids[slot] = (int32_t)e;
        ew[slot]  = chosen * mult;
        const int32_t le = (int32_t)e - base;
        const bool here = mine && le >= 0 && le < (int32_t)n_local;
        sl_e[slot] = here ? (int32_t)((uint32_t)le | (m << 16)) : -1;
        if (here) return le;
    }
    return -1;
}
template <int OWN>
__device__ __forceinline__ int32_t router_sigmoid_topk_row_count(
    const float* __restrict__ lg, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ ew, int32_t* __restrict__ sl_e, SigmRankLds* lds,
    uint32_t m, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit, uint32_t lane)
{
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(lane));      /* the experts' numbers and offsets are made anew for each row, not kept in 48 registers across the kernel */
#endif
    /* every load is asked for before the first is waited for: a 32-bit offset a lane beside a base the wave shares. (router_sigmoid_topk_row's bias loads end up behind a branch each, and every one waits.) */
    const char* const row = (const char*)(lg + (size_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)m) * lg_ld);
    float x[OWN], bv[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const uint32_t e = lane + 32u * (uint32_t)i, at4 = e < n_expert ? 4u * e : 0u;
        x[i]  = __hip_atomic_load((const float*)(row + at4), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        bv[i] = __hip_atomic_load((const float*)((const char*)bias + at4), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SINGLETHREAD);
    }
#pragma unroll
    for (int i = 0; i < OWN; ++i)
        if (lane + 32u * (uint32_t)i >= n_expert) bv[i] = -INFINITY;
    return router_sigmoid_topk_row_ranked<OWN>(lg, x, bv, ids, ew, sl_e, lds, m, n_expert, n_local, top_k, lg_ld, norm, base, route_scale, bias_logit, lane);
}
__device__ __forceinline__ void sigm_lds_settle() { asm volatile("s_wait_dscnt 0" ::: "memory"); }      /* the wave's own stores to LDS are done */
#include "r4d_router_pair.h"
/* ---- the sort of the served kernels. A row picks an expert at most once, so an expert's slots in rising order are its rows in rising order: one bit a row says it all. The rows' waves set the bits while
 * they rank; an expert's count is its bits, a slot's place among them the bits below its row. Nothing is walked slot by slot. */
template <uint32_t NW, uint32_t CAP, class ROWS>
struct SigmRowsLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1) / (NW * kWave);
    ROWS        rows[kMaxExpert];
    SigmRankLds rank[NW];      /* a wave's corner while it ranks */
    int32_t     e[CAP];        /* a slot's expert | its row << 16, or -1 */
    int32_t     off[kMaxExpert];
    int32_t     wt[kTiles][NW];
};
/* .. of the matrix kernel, which has the biases there too */
template <uint32_t NW, bool PAIR = false>
struct SigmCloseLds {
    SigmRowsLds<NW, kScatterSmall, unsigned long long> s;
    float bias[kMaxExpert];      /* minus infinity where there is no such expert */
    SigmRankLds second[PAIR ? NW / 2 : 1];      /* PAIR, up to 48 rows on 32 waves: the first waves' corners for their second row */
};
/* an add sets a bit: a row brings an expert once */
__device__ __forceinline__ void sigm_rows_set(uint32_t* w, uint32_t m) { atomicAdd(w, 1u << m); }
__device__ __forceinline__ void sigm_rows_set(unsigned long long* w, uint32_t m) { atomicAdd(w, 1ull << m); }
__device__ __forceinline__ int32_t sigm_rows_count(uint32_t w) { return __builtin_popcount(w); }
__device__ __forceinline__ int32_t sigm_rows_count(unsigned long long w) { return __builtin_popcount((uint32_t)w) + __builtin_popcount((uint32_t)(w >> 32)); }

template <uint32_t NW, uint32_t CAP, class ROWS>
__device__ __forceinline__ void sigm_scatter_rows_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_local, SigmRowsLds<NW, CAP, ROWS>& sl)
{
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_local; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_local) ? sigm_rows_count(sl.rows[e]) : 0;
        const int32_t  x = wave_incl_scan_i32(v, lane);
        if (lane == kWave - 1) sl.wt[t][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
        if constexpr (NW == 32) {
            /* The wave totals are already in LDS.  Gather them by lane and scan once instead of every thread reading and adding all sixteen totals. */
            constexpr uint32_t active = NW < kMaxExpert / kWave ? NW : kMaxExpert / kWave;
            const int32_t loaded = sl.wt[t][lane & (active - 1)];      /* every lane loads a valid cell; inactive lanes contribute zero below */
            const int32_t v = lane < active ? loaded : 0;
            const int32_t x = wave_incl_scan_i32(v, lane, &tot);
            below = __builtin_amdgcn_readlane(x - v, (int)wave);
        } else {
#pragma unroll
            for (uint32_t k = 0; k < min(NW, kMaxExpert / kWave); ++k) {      /* waves past the last expert have nothing to add */
                const int32_t c = sl.wt[t][k];
                below += (k < wave) ? c : 0;
                tot   += c;
            }
        }
        if (e < n_local) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_local] = carry;
    lds_barrier();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += NW * kWave) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += NW * kWave) {
        const int32_t em = sl.e[i];
        if (em < 0) continue;
        const uint32_t e = (uint32_t)em & 0xffffu, m = (uint32_t)em >> 16;
        sorted[sl.off[e] + sigm_rows_count((ROWS)(sl.rows[e] & (((ROWS)1 << m) - 1)))] = (int32_t)i;
    }
}

/* ------------------------------------------------------------------ WMMA BF16 -> F32 GEMM */

typedef __bf16 srg_v2bf __attribute__((ext_vector_type(2)));
typedef __bf16 srg_v8bf __attribute__((ext_vector_type(8)));
typedef float  srg_v8f  __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const unsigned long long* srg_gu2;

__device__ __forceinline__ float srg_bfdot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(srg_v2bf, a),
                                           __builtin_bit_cast(srg_v2bf, b), acc, false);
}

__device__ __forceinline__ srg_v8f srg_mma(srg_v8bf a, srg_v8bf b, srg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ srg_v8bf srg_fragU(srg_gu2 p, int u) {
    union { unsigned long long w[2]; srg_v8bf f; } x;
    x.w[0] = p[4 * u];
    x.w[1] = p[4 * u + 2];
    return x.f;
}

__device__ __forceinline__ unsigned srg_rowGo(unsigned rowstride, int row0, int lim, int lane) {
    int r = row0 + (lane & 15);
    r = r < lim ? r : lim;
    return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}

__device__ __forceinline__ uint16_t srg_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ void srg_frag_f32_2bf(
    const float* p, srg_v8bf* hi_out, srg_v8bf* lo_out)
{
    const float4 a = *(const float4*)(p + 0);
    const float4 b = *(const float4*)(p + 8);
    const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    uint32_t hw[4], lw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float f0 = v[2 * q + 0], f1 = v[2 * q + 1];
        const uint16_t h0 = srg_rne_bf16(f0), h1 = srg_rne_bf16(f1);
        const uint16_t l0 = srg_rne_bf16(f0 - bf16_to_f32(h0));
        const uint16_t l1 = srg_rne_bf16(f1 - bf16_to_f32(h1));
        hw[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        lw[q] = (uint32_t)l0 | ((uint32_t)l1 << 16);
    }
    union { uint32_t w[4]; srg_v8bf f; } uh, ul;
    uh.w[0] = hw[0]; uh.w[1] = hw[1]; uh.w[2] = hw[2]; uh.w[3] = hw[3];
    ul.w[0] = lw[0]; ul.w[1] = lw[1]; ul.w[2] = lw[2]; ul.w[3] = lw[3];
    *hi_out = uh.f;
    *lo_out = ul.f;
}

/* One part (ks of SK) of one tile of 16 router rows, for NB bands of 16 rows of A from m0 on: the router's values are loaded once and multiplied with every band's. acc[b] = the band's sums. */
template <bool W_F32, int NB>
__device__ __forceinline__ void srg_item(const uint16_t* __restrict__ A,
                                         const void* __restrict__ W, int M, int K, int N,
                                         int n0, int m0, int ks, int SK, int lane, srg_v8f (&acc)[NB]) {
    const int Ks = K / SK, ksteps = Ks / 16, kbase = ks * Ks;
    const unsigned woff = srg_rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
    srg_gu2 pa[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
        acc[b] = (srg_v8f)(0.f);
        pa[b] = (srg_gu2)(const unsigned long long*)(A + (srg_rowGo((unsigned)K, m0 + 16 * b, M - 1, lane) + (unsigned)kbase));
    }
    if (n0 >= N) return;
    if constexpr (W_F32) {
        const float* pw = (const float*)W + woff;
        for (int s = 0; s < ksteps; ++s) {
            srg_v8bf bh, bl;
            srg_frag_f32_2bf(pw, &bh, &bl);
#pragma unroll
            for (int b = 0; b < NB; b++) {
                const srg_v8bf af = srg_fragU(pa[b], 0);
                acc[b] = srg_mma(af, bh, acc[b]);
                acc[b] = srg_mma(af, bl, acc[b]);
                pa[b] += 4;
            }
            pw += 16;
        }
    } else {
        srg_gu2 pw = (srg_gu2)(const unsigned long long*)((const uint16_t*)W + woff);
        const auto steps = [&](auto U) {      /* U::value steps, all their loads in flight together */
            constexpr int KU = decltype(U)::value;
#pragma unroll
            for (int u = 0; u < KU; u++) {
                const srg_v8bf w = srg_fragU(pw, u);
#pragma unroll
                for (int b = 0; b < NB; b++) acc[b] = srg_mma(srg_fragU(pa[b], u), w, acc[b]);
            }
            pw += KU * 4;
#pragma unroll
            for (int b = 0; b < NB; b++) pa[b] += KU * 4;
        };
        if (NB > 1 && ksteps == kRgKPart) {      /* 3,072 values in 16 parts: one trip to memory instead of two */
            steps(std::integral_constant<int, kRgKPart>{});
        } else {
            int s = 0;
            for (; s + kRgKU <= ksteps; s += kRgKU) steps(std::integral_constant<int, kRgKU>{});
            for (; s < ksteps; s++) steps(std::integral_constant<int, 1>{});
        }
    }
}

struct SrgGeom {
    uint32_t M, K, n_expert, n_local, top_k, lg_ld;
    int32_t  norm, base, bias_logit;
    float    route_scale;
    uint32_t sk, tpb, nrb;
};

/* NB: the bands of 16 rows a workgroup multiplies; gridDim.y workgroups share the rows. NW 32: a tile has 16 parts at most, so waves 16 .. 31 multiply nothing (nor do 8 .. 15 at 9 to 16 rows: NW 16, NB 1); they are there for the closing workgroup, which ranks a row a wave: up to 32 rows at once. */
template <int OWN, uint32_t NW, int NB, bool W_F32, class CH>
__global__ __launch_bounds__(NW * kWave)
void router_sigmoid_gemm_topk_scatter_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    extern __shared__ __align__(16) unsigned char srg_smem[];
    float* const red = (float*)srg_smem;
    const uint32_t tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
    const uint32_t groups = gridDim.x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : : "s"(groups));      /* no code: the grid's size lies on an argument line of its own and is asked for here, with the others, not where the last workgroup waits for it */
#endif
    /* the biases set out ahead of the weights and wait in registers, then in LDS: the closing workgroup has them without a trip of its own */
    constexpr uint32_t kBiasPer = (OWN * kWave + NW * kWave - 1) / (NW * kWave);
    float early[kBiasPer];
#pragma unroll
    for (uint32_t i = 0; i < kBiasPer; ++i) {
        const uint32_t e = tid + i * NW * kWave;
        early[i] = __hip_atomic_load((const float*)((const char*)bias + (e < g.n_expert ? 4u * e : 0u)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SINGLETHREAD);
    }

    const int      SK  = (int)g.sk;
    const uint32_t nti = g.tpb;
    const uint32_t lin = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by  = lin / g.nrb;
    const uint32_t bx  = lin - by * g.nrb;
    const uint32_t nt0 = bx * g.tpb;
    const int      m0  = (int)(by * 16u * NB);
    /* a part's sums in LDS: a line of 32 floats for every pair of rows m, m + 8 of a band, without the last band's empty ones */
    const uint32_t lines = 8u * (NB - 1) + min(8u, g.M - (uint32_t)m0 - 16u * (NB - 1));

    const uint32_t items = nti * (uint32_t)SK;
    for (uint32_t it = wave; it < items; it += NW) {
        const uint32_t j = it / (uint32_t)SK, ks = it % (uint32_t)SK;
        srg_v8f acc[NB];
        srg_item<W_F32, NB>(A, W, (int)g.M, (int)g.K, (int)g.n_expert,
                            (int)((nt0 + j) * 16u), m0, (int)ks, SK, (int)lane, acc);
        float* const slot = red + (size_t)(it * lines * kWave);
#pragma unroll
        for (uint32_t e = 0; e < 8u * NB; e++)
            if (e < lines) slot[e * kWave + lane] = acc[e >> 3][e & 7u];
    }
    lds_barrier();

    for (uint32_t idx = tid; idx < nti * lines * kWave; idx += NW * kWave) {
        const uint32_t line = idx / kWave, j = line / lines, e = line % lines;
        float v = 0.f;
        const float* const part = red + (size_t)((j * (uint32_t)SK * lines + e) * kWave + lane);
        constexpr int kParts = NB == 1 ? 8 : 16;      /* a tile's parts as served, one for each wave that multiplies */
        if (SK == kParts) {      /* all asked for at once: one trip to LDS, not one a part; added in the same order */
            float ps[kParts];
#pragma unroll
            for (int s = 0; s < kParts; s++) ps[s] = part[(uint32_t)s * lines * kWave];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(ps[0]), "+v"(ps[kParts - 1]));      /* no code: keeps the compiler from putting adds, and their waits, between the loads */
#endif
#pragma unroll
            for (int s = 0; s < kParts; s++) v += ps[s];
        } else {
            for (int s = 0; s < SK; s++) v += part[(uint32_t)s * lines * kWave];
        }
        const int n = (int)((nt0 + j) * 16u + (lane & 15u));
        const int m = m0 + (int)(16u * (e >> 3) + 8u * (lane >> 4) + (e & 7u));
        if (n < (int)g.n_expert && m < (int)g.M)
            lg[(size_t)m * g.lg_ld + (size_t)n] = v;
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    /* the arrival goes out first; the LDS is made ready beside its trip. The closing workgroup needs no barrier of its own for it */
    __shared__ unsigned int s_arrived;
    unsigned int arrived = 0;
    if (tid == 0) arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    constexpr bool kPair = NW == 32u && NB == 3;      /* 33 to 48 rows: at most two a wave, ranked side by side */
    using Lds = SigmCloseLds<NW, kPair>;
    Lds& cl = *reinterpret_cast<Lds*>(srg_smem);
    auto& sl = cl.s;
    for (uint32_t e = tid; e < g.n_local; e += NW * kWave) sl.rows[e] = 0;
#pragma unroll
    for (uint32_t i = 0; i < kBiasPer; ++i) {
        const uint32_t e = tid + i * NW * kWave;
        if (e < OWN * kWave) cl.bias[e] = e < g.n_expert ? early[i] : -INFINITY;
    }
    if (tid == 0) s_arrived = arrived;
    lds_barrier();
    if (s_arrived + 1u == groups) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        /* behind the fence, which would wait for this store's whole trip before wave 0 asks for its logits */
        if (tid == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

        uint32_t m = (uint32_t)__builtin_amdgcn_readfirstlane((int)wave);
        if (m < g.M) {
            const auto load = [&](uint32_t row, float (&v)[OWN]) {
                const char* const from = (const char*)(lg + (size_t)row * g.lg_ld);
                if (g.n_expert == OWN * kWave) {      /* as served: an expert for every lane, so one offset a lane and no comparison */
                    const char* const at = from + (size_t)(4u * lane);
#pragma unroll
                    for (int i = 0; i < OWN; ++i) v[i] = __hip_atomic_load((const float*)(at + 128 * i), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else {
#pragma unroll
                    for (int i = 0; i < OWN; ++i) {
                        const uint32_t e = lane + 32u * (uint32_t)i;
                        v[i] = __hip_atomic_load((const float*)(from + (e < g.n_expert ? 4u * e : 0u)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            };
            const auto rank = [&](const float (&x)[OWN], const float (&bv)[OWN], uint32_t row) {
                const int32_t le = router_sigmoid_topk_row_ranked<OWN, true>(lg, x, bv, ids, ew, sl.e, &sl.rank[wave], row, g.n_expert, g.n_local,
                                             g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                             g.bias_logit, lane);
                if (le >= 0) sigm_rows_set(&sl.rows[le], row);
            };
            constexpr bool kRounds = NB > 1 && NW < 16u * NB;      /* more rows than waves are possible */
            float x[OWN], next[OWN], bv[OWN];
            load(m, x);
#pragma unroll
            for (int i = 0; i < OWN; ++i) bv[i] = cl.bias[lane + 32u * (uint32_t)i];
            if constexpr (!kRounds) {
                rank(x, bv, m);
            } else {
                if constexpr (kPair)
                    if (m + NW < g.M) {
                        load(m + NW, next);
                        int32_t le[2];
                        const uint32_t row[2] = { m, m + NW };
                        const float* const xs[2] = { x, next };
                        SigmRankLds* const corner[2] = { &sl.rank[wave], &cl.second[wave] };
                        if (__builtin_expect(sigm_rank_pair<OWN>(xs, bv, row, corner, ids, ew, sl.e, g.n_local, g.top_k, g.norm, g.base, g.route_scale, g.bias_logit, lane, le), 1)) {
#pragma unroll
                            for (int r = 0; r < 2; ++r)
                                if (le[r] >= 0) sigm_rows_set(&sl.rows[le[r]], row[r]);
                            m = g.M;      /* both done */
                        }
                    }
                /* a wave's next row is on its way while it ranks this one */
                for (; m < g.M; m += NW) {
                    if (!kPair && m + NW < g.M) load(m + NW, next);
                    rank(x, bv, m);
                    if (m + NW < g.M) {
#pragma unroll
                        for (int i = 0; i < OWN; ++i) x[i] = next[i];
                    }
                }
            }
        }
        lds_barrier();
        sigm_scatter_rows_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Chained 64-WG x 4-wave (256 <= 384 chain_room) persistent decode/verify router for M = 1..8
 * and n_expert <= 512 (BF16 v_dot2_f32_bf16 or F32 float4). One WG per CU across all 64 CUs,
 * striding across experts (2 experts/wave at E=512) with zero LDS K-reduction, one agent-scope
 * arrival counter, and last-WG sigmoid top-k + counting scatter. */
template <int RM, bool W_F32, class CH>
__global__ __launch_bounds__(4 * kWave, 4)
void router_sigmoid_chained_decode_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ __align__(8) SigmRowsLds<4, kScatterCh, uint32_t> sl;
    __shared__ unsigned int s_arrived;

    using srg_v4u = uint32_t __attribute__((ext_vector_type(4)));
    using srg_v2u = uint32_t __attribute__((ext_vector_type(2)));
    using srg_v4f = float __attribute__((ext_vector_type(4)));
    using srg_gu4 = const __attribute__((address_space(1))) srg_v4u*;
    using srg_gu2_32 = const __attribute__((address_space(1))) srg_v2u*;
    using srg_gf4 = const __attribute__((address_space(1))) srg_v4f*;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t e_step = gridDim.x * 4u;

    for (uint32_t e = blockIdx.x * 4u + wave; e < g.n_expert; e += e_step) {
        float acc0[RM], acc1[RM];
#pragma unroll
        for (int m = 0; m < RM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if constexpr (W_F32) {
            const float* const wrow = (const float*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 4u; k0 < g.K; k0 += 128u) {
                const srg_v4f wv = *(srg_gf4)(wrow + k0);
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const uint32_t rm = (RM <= 4) ? (uint32_t)m : min((uint32_t)m, g.M - 1u);
                    const srg_v2u av = *(srg_gu2_32)(A + (size_t)rm * (size_t)g.K + k0);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av[0] & 0xffffu)), wv[0], acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av[0] >> 16)),     wv[1], acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av[1] & 0xffffu)), wv[2], acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av[1] >> 16)),     wv[3], acc1[m]);
                }
            }
        } else {
            const uint16_t* const wrow = (const uint16_t*)W + (size_t)e * (size_t)g.K;
            uint32_t k0 = lane * 8u;
            if constexpr (RM <= 4) {
                for (; k0 + 256u < g.K; k0 += 512u) {
                    const srg_v4u wv0 = *(srg_gu4)(wrow + k0);
                    const srg_v4u wv1 = *(srg_gu4)(wrow + k0 + 256u);
                    const uint16_t* arow = A + k0;
#pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        const srg_v4u av0 = *(srg_gu4)(arow);
                        const srg_v4u av1 = *(srg_gu4)(arow + 256u);
                        acc0[m] = srg_bfdot2(av0[0], wv0[0], acc0[m]);
                        acc1[m] = srg_bfdot2(av0[1], wv0[1], acc1[m]);
                        acc0[m] = srg_bfdot2(av0[2], wv0[2], acc0[m]);
                        acc1[m] = srg_bfdot2(av0[3], wv0[3], acc1[m]);
                        acc0[m] = srg_bfdot2(av1[0], wv1[0], acc0[m]);
                        acc1[m] = srg_bfdot2(av1[1], wv1[1], acc1[m]);
                        acc0[m] = srg_bfdot2(av1[2], wv1[2], acc0[m]);
                        acc1[m] = srg_bfdot2(av1[3], wv1[3], acc1[m]);
                        arow += g.K;
                    }
                }
            }
            for (; k0 < g.K; k0 += 256u) {
                const srg_v4u wv0 = *(srg_gu4)(wrow + k0);
                const uint16_t* arow = A + k0;
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const srg_v4u av0 = *(srg_gu4)(arow);
                    acc0[m] = srg_bfdot2(av0[0], wv0[0], acc0[m]);
                    acc1[m] = srg_bfdot2(av0[1], wv0[1], acc1[m]);
                    acc0[m] = srg_bfdot2(av0[2], wv0[2], acc0[m]);
                    acc1[m] = srg_bfdot2(av0[3], wv0[3], acc1[m]);
                    if ((uint32_t)(m + 1) < g.M) arow += g.K;
                }
            }
        }

#pragma unroll
        for (int m = 0; m < RM; ++m) {
            if (RM <= 4 || (uint32_t)m < g.M) {
                const float s = r4d_wave_sum(acc0[m] + acc1[m]);
                if (lane == 0u) lg[(size_t)m * (size_t)g.lg_ld + (size_t)e] = s;
            }
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    for (uint32_t le = tid; le < g.n_local; le += blockDim.x) sl.rows[le] = 0;
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (uint32_t m = wave; m < g.M; m += 4u) {
            const int32_t le = router_sigmoid_topk_row_count<16>(lg, bias, ids, ew, sl.e, &sl.rank[wave], m, g.n_expert, g.n_local,
                                        g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                        g.bias_logit, lane);
            if (le >= 0) sigm_rows_set(&sl.rows[le], m);
        }
        /* the counter goes back to 0 here and not in front of the fence above: the fence would wait for the store's whole trip before wave 0 asks for its logits, and all waves meet at the barrier below */
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        lds_barrier();
        sigm_scatter_rows_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* 100%-occupancy 128/256-WG direct v_dot2_f32_bf16 GEMV + sigmoid bias top-k + scatter for BF16
 * router weights at decode/verify heights (M = 1..5, K % 512 == 0). Each WG owns EPWG experts
 * with 2-way K-split and 2x K-unroll so 32-48 16B HBM weight loads stay in flight per CU. */
template <int RM, uint32_t EPWG, class CH>
__global__ __launch_bounds__((2u * EPWG) * kWave, EPWG == 2u ? 4 : 2)
void router_sigmoid_bf16_dot2_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    constexpr uint32_t kNW = 2u * EPWG;
    __shared__ SigmScatterLds<kNW, kScatterTiny> sl;
    __shared__ float s_kred[EPWG][RM];
    __shared__ unsigned int s_arrived;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t el   = wave >> 1;
    const uint32_t kh   = wave & 1u;
    const uint32_t e    = blockIdx.x * EPWG + el;

    float acc0[RM], acc1[RM];
#pragma unroll
    for (int m = 0; m < RM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if (e < g.n_expert) {
        const uint32_t half_k = g.K >> 1;
        const uint32_t k_beg  = kh * half_k + lane * 8u;
        const uint32_t k_end  = (kh + 1u) * half_k;
        const uint16_t* const wrow = W + (size_t)e * (size_t)g.K;
        uint32_t k0 = k_beg;
        for (; k0 + 256u < k_end; k0 += 512u) {
            const uint4 wv0 = *(const uint4*)(wrow + k0);
            const uint4 wv1 = *(const uint4*)(wrow + k0 + 256u);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                const uint16_t* const arow = A + (size_t)m * (size_t)g.K;
                const uint4 av0 = *(const uint4*)(arow + k0);
                const uint4 av1 = *(const uint4*)(arow + k0 + 256u);
                acc0[m] = srg_bfdot2(av0.x, wv0.x, acc0[m]);
                acc1[m] = srg_bfdot2(av0.y, wv0.y, acc1[m]);
                acc0[m] = srg_bfdot2(av0.z, wv0.z, acc0[m]);
                acc1[m] = srg_bfdot2(av0.w, wv0.w, acc1[m]);
                acc0[m] = srg_bfdot2(av1.x, wv1.x, acc0[m]);
                acc1[m] = srg_bfdot2(av1.y, wv1.y, acc1[m]);
                acc0[m] = srg_bfdot2(av1.z, wv1.z, acc0[m]);
                acc1[m] = srg_bfdot2(av1.w, wv1.w, acc1[m]);
            }
        }
        for (; k0 < k_end; k0 += 256u) {
            const uint4 wv0 = *(const uint4*)(wrow + k0);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                const uint4 av0 = *(const uint4*)(A + (size_t)m * (size_t)g.K + k0);
                acc0[m] = srg_bfdot2(av0.x, wv0.x, acc0[m]);
                acc1[m] = srg_bfdot2(av0.y, wv0.y, acc1[m]);
                acc0[m] = srg_bfdot2(av0.z, wv0.z, acc0[m]);
                acc1[m] = srg_bfdot2(av0.w, wv0.w, acc1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            const float s = r4d_wave_sum(acc0[m] + acc1[m]);
            acc0[m] = s;
            if (kh == 1u && lane == 0u) s_kred[el][m] = s;
        }
    }
    lds_barrier();
    if (e < g.n_expert && kh == 0u && lane == 0u) {
#pragma unroll
        for (int m = 0; m < RM; ++m)
            lg[(size_t)m * (size_t)g.lg_ld + (size_t)e] = acc0[m] + s_kred[el][m];
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (uint32_t le = tid; le < g.n_local; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t m = wave; m < g.M; m += kNW) {
            router_sigmoid_topk_row<16>(lg, bias, ids, ew, sl.e, m, g.n_expert, g.n_local,
                                        g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                        g.bias_logit, lane);
        }
        lds_barrier();
        sigm_scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Fast direct float4/uint4-FMA GEMV + sigmoid bias top-k + scatter for F32 or BF16 router weights
 * at decode heights (M = 1..5). Uses 8 waves/WG (64 WGs at E=512 -> 1-pass 256-thread scatter and
 * half the L2 atomic contention), tiny 2.6 KiB LDS, dual-issue accumulators, and single agent
 * release fence before ctr atomicAdd. */
template <int RM, bool W_F32, class CH>
__global__ __launch_bounds__(8 * kWave, 2)
void router_sigmoid_gemv_topk_scatter_kernel(
    const uint16_t* __restrict__ A,
    const void*     __restrict__ W,
    const float*    __restrict__ bias,
    float*          __restrict__ lg,
    int32_t*        __restrict__ ids,
    float*          __restrict__ ew,
    int32_t*        __restrict__ sorted,
    int32_t*        __restrict__ off,
    int32_t*        __restrict__ cnt,
    unsigned int*   __restrict__ ctr,
    SrgGeom g)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ SigmScatterLds<8, kScatterTiny> sl;
    __shared__ unsigned int s_arrived;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e    = blockIdx.x * 8u + wave;

    if (e < g.n_expert) {
        float acc0[RM], acc1[RM];
#pragma unroll
        for (int m = 0; m < RM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if constexpr (W_F32) {
            const float* const wrow = (const float*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 4u; k0 < g.K; k0 += 128u) {
                const float4 wv = *(const float4*)(wrow + k0);
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const uint2 av = *(const uint2*)(A + (size_t)m * (size_t)g.K + k0);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.x & 0xffffu)), wv.x, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.x >> 16)),     wv.y, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.y & 0xffffu)), wv.z, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.y >> 16)),     wv.w, acc1[m]);
                }
            }
        } else {
            const uint16_t* const wrow = (const uint16_t*)W + (size_t)e * (size_t)g.K;
            for (uint32_t k0 = lane * 8u; k0 < g.K; k0 += 256u) {
                const uint4 wv = *(const uint4*)(wrow + k0);
                const float w0 = bf16_to_f32((uint16_t)(wv.x & 0xffffu));
                const float w1 = bf16_to_f32((uint16_t)(wv.x >> 16));
                const float w2 = bf16_to_f32((uint16_t)(wv.y & 0xffffu));
                const float w3 = bf16_to_f32((uint16_t)(wv.y >> 16));
                const float w4 = bf16_to_f32((uint16_t)(wv.z & 0xffffu));
                const float w5 = bf16_to_f32((uint16_t)(wv.z >> 16));
                const float w6 = bf16_to_f32((uint16_t)(wv.w & 0xffffu));
                const float w7 = bf16_to_f32((uint16_t)(wv.w >> 16));
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    const uint4 av = *(const uint4*)(A + (size_t)m * (size_t)g.K + k0);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.x & 0xffffu)), w0, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.x >> 16)),     w1, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.y & 0xffffu)), w2, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.y >> 16)),     w3, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.z & 0xffffu)), w4, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.z >> 16)),     w5, acc1[m]);
                    acc0[m] = fmaf(bf16_to_f32((uint16_t)(av.w & 0xffffu)), w6, acc0[m]);
                    acc1[m] = fmaf(bf16_to_f32((uint16_t)(av.w >> 16)),     w7, acc1[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) {
            const float s = r4d_wave_sum(acc0[m] + acc1[m]);
            if (lane == 0u) lg[(size_t)m * (size_t)g.lg_ld + (size_t)e] = s;
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u == gridDim.x) {
        if (tid == 0u) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (uint32_t le = tid; le < g.n_local; le += blockDim.x) sl.cnt[le] = 0;
        for (uint32_t m = wave; m < g.M; m += 8u) {
            router_sigmoid_topk_row<16>(lg, bias, ids, ew, sl.e, m, g.n_expert, g.n_local,
                                        g.top_k, g.lg_ld, g.norm, g.base, g.route_scale,
                                        g.bias_logit, lane);
        }
        lds_barrier();
        sigm_scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Standalone chained sigmoid top-k supporting score-space (bias_logit=0) and logit-space
 * (bias_logit=1) selection for arbitrary M (prefill and decode). Zero LDS, 1 wave/row. */
template <int OWN, class CH>
__global__ __launch_bounds__(4 * kWave)
void router_sigmoid_topk_only_kernel(
    const float* __restrict__ lg,
    const float* __restrict__ bias,
    int32_t*     __restrict__ ids,
    float*       __restrict__ ew,
    uint32_t M, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld,
    int32_t norm, float route_scale, int32_t bias_logit)
{
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t stride = gridDim.x * 4u;
    for (uint32_t m = blockIdx.x * 4u + wave; m < M; m += stride) {
        router_sigmoid_topk_row<OWN>(lg, bias, ids, ew, nullptr, m, n_expert, 0u,
                                     top_k, lg_ld, norm, 0, route_scale, bias_logit, lane);
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* Single-WG chained sigmoid top-k + stable counting scatter (matches stock operand layout +
 * bias_logit). Optional sgate is filled with 1.0bf16 and optional inv receives inverse sort map. */
template <int OWN, uint32_t NW, uint32_t CAP, class CH>
__global__ __launch_bounds__(NW * kWave)
void router_sigmoid_topk_scatter_kernel(
    const float* __restrict__ lg,
    const float* __restrict__ bias,
    int32_t*     __restrict__ ids,
    float*       __restrict__ ew,
    int32_t*     __restrict__ sorted,
    int32_t*     __restrict__ off,
    int32_t*     __restrict__ cnt,
    uint16_t*    __restrict__ sgate,
    int32_t*     __restrict__ inv,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k,
    uint32_t lg_ld, uint32_t sgate_ld,
    int32_t norm, int32_t base, float route_scale, int32_t bias_logit)
{
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ SigmScatterLds<NW, CAP> sl;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t le = tid; le < n_local; le += blockDim.x) sl.cnt[le] = 0;
    if (sgate) {
        for (uint32_t m = tid; m < M; m += blockDim.x)
            sgate[(size_t)m * (size_t)sgate_ld] = (uint16_t)0x3F80u;
    }
    for (uint32_t m = wave; m < M; m += NW) {
        router_sigmoid_topk_row<OWN>(lg, bias, ids, ew, sl.e, m, n_expert, n_local,
                                     top_k, lg_ld, norm, base, route_scale, bias_logit, lane);
    }
    lds_barrier();
    sigm_scatter_small_place(sorted, off, cnt, M * top_k, n_local, sl, inv);
    if constexpr (CH::on) r4d_chain_done();
}

constexpr uint32_t kSrgCtrStride = 16;
constexpr uint32_t kSrgCtrSlots  = 4096;

struct SrgCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0;
    uint32_t live = 0;
};
struct SrgInst {
    int dev = 0;
    unsigned int* ctr = nullptr;
};
std::mutex g_srg_mu;
std::map<int, SrgCtrBlock> g_srg_blocks;

inline bool router_chain_unbounded() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return on;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init(
    const RadParam*, int, int, int, void** out)
{
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_srg_mu);
    SrgCtrBlock& blk = g_srg_blocks[dev];
    if (!blk.base) {
        const size_t bytes = (size_t)kSrgCtrSlots * kSrgCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        blk.base = (unsigned int*)p;
        blk.next = 0;
    }
    if (blk.next >= kSrgCtrSlots) return RAD_E_FULL;
    SrgInst* in = new SrgInst;
    in->dev = dev;
    in->ctr = blk.base + (size_t)blk.next * kSrgCtrStride;
    ++blk.next;
    ++blk.live;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini(void* inst) {
    SrgInst* in = (SrgInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_srg_mu);
    auto it = g_srg_blocks.find(in->dev);
    if (it != g_srg_blocks.end() && it->second.live > 0 && --it->second.live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(it->second.base);
        if (moved) (void)hipSetDevice(prev);
        g_srg_blocks.erase(it);
    }
    delete in;
}

extern "C" int r4d_rad_nemo_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    const RadTensor* x      = r4d_opt(a, 0);
    const RadTensor* wr     = r4d_opt(a, 1);
    const RadTensor* bias   = r4d_opt(a, 2);
    const RadTensor* lg     = r4d_opt(a, 3);
    const RadTensor* ids    = r4d_opt(a, 4);
    const RadTensor* ew     = r4d_opt(a, 5);
    const RadTensor* sorted = r4d_opt(a, 6);
    const RadTensor* off    = r4d_opt(a, 7);
    const RadTensor* cnt    = r4d_opt(a, 8);
    if (!x || !wr || !bias || !lg || !ids || !ew || !sorted || !off || !cnt)
        return R4D_NO(RAD_E_INVAL);
    if (!x->data || !wr->data || !bias->data || !lg->data || !ids->data || !ew->data ||
        !sorted->data || !off->data || !cnt->data)
        return R4D_NO(RAD_E_INVAL);

    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long n_local  = r4d_geti_or(a, "n_local", n_expert);
    const long long top_k    = r4d_geti_or(a, "top_k", 0);
    const long long norm       = r4d_geti_or(a, "norm", 1);
    const long long base       = r4d_geti_or(a, "expert_base", 0);
    const long long bias_logit = r4d_geti_or(a, "bias_logit", 0);
    const float route_scale    = (float)r4d_getf(a, "route_scale", 1.0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert ||
        top_k > (long long)kWave || n_local <= 0 || n_local > n_expert ||
        base < 0 || base + n_local > n_expert || (bias_logit != 0 && bias_logit != 1) ||
        !std::isfinite(route_scale) || route_scale <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    const bool w_f32 = (wr->dtype == RAD_F32);
    if (x->dtype != RAD_BF16 || (!w_f32 && wr->dtype != RAD_BF16) || bias->dtype != RAD_F32 ||
        lg->dtype != RAD_F32 || ew->dtype != RAD_F32 ||
        ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(x)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_geti_or(a, "K", K) != K) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > kRgMaxM || K < 16 || K >= (1LL << 31) || (K % 16) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(wr->data, 16)) return R4D_NO(RAD_E_ALIGN);
    if (r4d_numel(wr) < n_expert * K || r4d_numel(bias) < n_expert) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(lg) || r4d_numel(lg) < M * n_expert) return R4D_NO(RAD_E_STRIDE);

    const long long T = M * top_k;
    if (T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || !r4d_contig(sorted) || !r4d_contig(off) ||
        !r4d_contig(cnt))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(ids) < T || r4d_numel(ew) < T || r4d_numel(sorted) < T ||
        r4d_numel(off) < n_local + 1 || r4d_numel(cnt) < n_local)
        return R4D_NO(RAD_E_SHAPE);

    const SrgInst* const inst = (const SrgInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    unsigned int* const ctr = inst->ctr;

    const long long ntiles = (n_expert + 15) / 16;
    const uint32_t nw = M <= 16 ? 8u : 16u;      /* the waves that multiply */
    const uint32_t nwg = M > 16 && M <= 48 ? 32u : M > 8 ? 16u : nw;      /* a workgroup's: a wave a row for the ranking up to 32 rows, two rounds up to 48 */
    int sk = 1;
    for (int cand : { 16, 12, 10, 8, 6, 5, 4, 2, 1 }) {
        if (cand <= (int)nw && (K % ((long long)cand * 16LL)) == 0) {
            sk = cand;
            break;
        }
    }
    long long tpb = (ntiles >= 16) ? 1LL : ((long long)nw / (long long)sk);
    if (tpb < 1) tpb = 1;
    if (tpb > ntiles) tpb = ntiles;
    const long long nrb = (ntiles + tpb - 1) / tpb;
    /* up to 48 rows a workgroup takes all bands of 16 rows, above that two of them: the router's rows are read once, not once a band */
    const long long nb = (M + 15) / 16, bands = nb <= 3 ? nb : 2;
    size_t lds = (size_t)(tpb * sk) * (size_t)std::min(8 * bands, 8 * (nb - 1) + std::min(8LL, M - 16 * (nb - 1))) * kWave * sizeof(float);
    const size_t sort_lds = nwg == 8 ? sizeof(SigmCloseLds<8>) : nwg == 32 ? (bands == 3 ? sizeof(SigmCloseLds<32, true>) : sizeof(SigmCloseLds<32>)) : sizeof(SigmCloseLds<16>);
    lds = std::max(lds, sort_lds);

    SrgGeom g{};
    g.M           = (uint32_t)M;
    g.K           = (uint32_t)K;
    g.n_expert    = (uint32_t)n_expert;
    g.n_local     = (uint32_t)n_local;
    g.top_k       = (uint32_t)top_k;
    g.lg_ld       = (uint32_t)n_expert;
    g.norm        = (int32_t)norm;
    g.base        = (int32_t)base;
    g.bias_logit  = (int32_t)bias_logit;
    g.route_scale = route_scale;
    g.sk          = (uint32_t)sk;
    g.tpb         = (uint32_t)tpb;
    g.nrb         = (uint32_t)nrb;
    const long long gy = (nb + bands - 1) / bands;
    const long long gtot = nrb * gy;
    if (gtot < 1 || gtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)gtot);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    int emit_rc = RAD_OK;

    static const bool use_chain64 = [] {
        const char* e = std::getenv("RADIANCE_NEMO_ROUTER_CHAIN64");
        return !(e && e[0] == '0' && !e[1]);
    }();
    if (M <= 8 && (chain || use_chain64) &&
        ((w_f32 && (K % 4) == 0) || (!w_f32 && (K % 8) == 0))) {
        const unsigned wgs = std::min<unsigned>(64u, (unsigned)((n_expert + 3) / 4));
        const dim3 ggrid(wgs, 1u, 1u); /* <= 64 WGs x 4 waves = 256 <= 384 chain_room */
#define NEMO_SRG_CH(RM_, WF_, CH_)                                                               \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_chained_decode_kernel<RM_, WF_, CH_>),            \
                       ggrid, dim3(4u * kWave), 0,                                               \
                       (const uint16_t*)x->data, wr->data,                                       \
                       (const float*)bias->data, (float*)lg->data,                               \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,            \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_CHM(RM_)                                                                        \
    do {                                                                                         \
        if (w_f32) {                                                                             \
            if (chain) NEMO_SRG_CH(RM_, true,  r4dchain);                                        \
            else       NEMO_SRG_CH(RM_, true,  R4dUnchained);                                    \
        } else {                                                                                 \
            if (chain) NEMO_SRG_CH(RM_, false, r4dchain);                                        \
            else       NEMO_SRG_CH(RM_, false, R4dUnchained);                                    \
        }                                                                                        \
    } while (0)
        if      (M == 1) NEMO_SRG_CHM(1);
        else if (M == 2) NEMO_SRG_CHM(2);
        else if (M == 3) NEMO_SRG_CHM(3);
        else if (M == 4) NEMO_SRG_CHM(4);
        else             NEMO_SRG_CHM(8);
#undef NEMO_SRG_CHM
#undef NEMO_SRG_CH
        if (emit_rc != RAD_OK) return emit_rc;
        NEMO_ROUTER_CHK();
        return RAD_OK;
    }

    if (M <= 5 && !w_f32 && (K % 512) == 0 && n_expert >= 128) {
        static const bool use_128 = [] {
            const char* e128 = std::getenv("RADIANCE_NEMO_ROUTER_W128");
            return !(e128 && e128[0] == '0' && !e128[1]);
        }();
        const dim3 ggrid((unsigned)(use_128 ? ((n_expert + 3) / 4) : ((n_expert + 1) / 2)), 1u, 1u);
#define NEMO_SRG_D2(RM_, EP_, CH_)                                                               \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_bf16_dot2_kernel<RM_, EP_, CH_>),                 \
                       ggrid, dim3((2u * (EP_)) * kWave), 0,                                     \
                       (const uint16_t*)x->data, (const uint16_t*)wr->data,                      \
                       (const float*)bias->data, (float*)lg->data,                               \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,            \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_D2M(RM_)                                                                        \
    do {                                                                                         \
        if (use_128) {                                                                           \
            if (chain) NEMO_SRG_D2(RM_, 4u, r4dchain);                                           \
            else       NEMO_SRG_D2(RM_, 4u, R4dUnchained);                                       \
        } else {                                                                                 \
            if (chain) NEMO_SRG_D2(RM_, 2u, r4dchain);                                           \
            else       NEMO_SRG_D2(RM_, 2u, R4dUnchained);                                       \
        }                                                                                        \
    } while (0)
        if      (M == 1) NEMO_SRG_D2M(1);
        else if (M == 2) NEMO_SRG_D2M(2);
        else if (M == 3) NEMO_SRG_D2M(3);
        else if (M == 4) NEMO_SRG_D2M(4);
        else             NEMO_SRG_D2M(5);
#undef NEMO_SRG_D2M
#undef NEMO_SRG_D2
        if (emit_rc != RAD_OK) return emit_rc;
        NEMO_ROUTER_CHK();
        return RAD_OK;
    }

    if (M <= 5 && ((w_f32 && (K % 4) == 0) || (!w_f32 && (K % 8) == 0))) {
        const dim3 ggrid((unsigned)((n_expert + 7) / 8), 1u, 1u);
#define NEMO_SRG_V(RM_, WF_, CH_)                                                                \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_gemv_topk_scatter_kernel<RM_, WF_, CH_>),         \
                       ggrid, dim3(8u * kWave), 0,                                               \
                       (const uint16_t*)x->data, wr->data,                                       \
                       (const float*)bias->data, (float*)lg->data,                               \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,            \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_VM(RM_)                                                                         \
    do {                                                                                         \
        if (w_f32) {                                                                             \
            if (chain) NEMO_SRG_V(RM_, true,  r4dchain);                                         \
            else       NEMO_SRG_V(RM_, true,  R4dUnchained);                                     \
        } else {                                                                                 \
            if (chain) NEMO_SRG_V(RM_, false, r4dchain);                                         \
            else       NEMO_SRG_V(RM_, false, R4dUnchained);                                     \
        }                                                                                        \
    } while (0)
        if      (M == 1) NEMO_SRG_VM(1);
        else if (M == 2) NEMO_SRG_VM(2);
        else if (M == 3) NEMO_SRG_VM(3);
        else if (M == 4) NEMO_SRG_VM(4);
        else             NEMO_SRG_VM(5);
#undef NEMO_SRG_VM
#undef NEMO_SRG_V
        if (emit_rc != RAD_OK) return emit_rc;
        NEMO_ROUTER_CHK();
        return RAD_OK;
    }

    const bool ch_wmma = chain && (router_chain_unbounded() ||
                                   ((unsigned)grid.x * nwg <= 384u));
#define NEMO_SRG_E(OWN, NWV, NB, WF, CH_)                                                       \
    emit_rc = R4D_EMIT(stream, (router_sigmoid_gemm_topk_scatter_kernel<OWN, NWV, NB, WF, CH_>),\
                       grid, dim3((NWV) * kWave), lds,                                          \
                       (const uint16_t*)x->data, wr->data,                                      \
                       (const float*)bias->data, (float*)lg->data,                              \
                       (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,           \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g)
#define NEMO_SRG_L(OWN, NWV, NB)                                                                \
    do {                                                                                        \
        if (w_f32) {                                                                            \
            if (ch_wmma) NEMO_SRG_E(OWN, NWV, NB, true,  r4dchain);                             \
            else         NEMO_SRG_E(OWN, NWV, NB, true,  R4dUnchained);                         \
        } else {                                                                                \
            if (ch_wmma) NEMO_SRG_E(OWN, NWV, NB, false, r4dchain);                             \
            else         NEMO_SRG_E(OWN, NWV, NB, false, R4dUnchained);                         \
        }                                                                                       \
    } while (0)
    if (n_expert <= (long long)(8 * kWave)) {
        if (nwg == 8) NEMO_SRG_L(8, 8, 1);
        else if (nb == 1) NEMO_SRG_L(8, 16, 1);
        else if (nwg == 16) NEMO_SRG_L(8, 16, 2);
        else if (bands == 2) NEMO_SRG_L(8, 32, 2);
        else         NEMO_SRG_L(8, 32, 3);
    } else {
        if (nwg == 8) NEMO_SRG_L(16, 8, 1);
        else if (nb == 1) NEMO_SRG_L(16, 16, 1);
        else if (nwg == 16) NEMO_SRG_L(16, 16, 2);
        else if (bands == 2) NEMO_SRG_L(16, 32, 2);
        else         NEMO_SRG_L(16, 32, 3);
    }
#undef NEMO_SRG_L
#undef NEMO_SRG_E

    if (emit_rc != RAD_OK) return emit_rc;
    NEMO_ROUTER_CHK();
    return RAD_OK;
}

extern "C" int r4d_rad_nemo_router_sigmoid_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R4D_NO(RAD_E_INVAL);
    const RadTensor* lg   = r4d_opt(a, 0);
    const RadTensor* bias = r4d_opt(a, 1);
    const RadTensor* ids  = r4d_opt(a, 2);
    const RadTensor* ew   = r4d_opt(a, 3);
    if (!lg || !bias || !ids || !ew || !lg->data || !bias->data || !ids->data || !ew->data)
        return R4D_NO(RAD_E_INVAL);
    if (lg->dtype != RAD_F32 || bias->dtype != RAD_F32 || ids->dtype != RAD_I32 ||
        ew->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long n_expert   = r4d_geti_or(a, "n_expert", 0);
    const long long top_k      = r4d_geti_or(a, "top_k", 0);
    const long long norm       = r4d_geti_or(a, "norm", 1);
    const long long bias_logit = r4d_geti_or(a, "bias_logit", 0);
    const float route_scale    = (float)r4d_getf(a, "route_scale", 1.0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert ||
        top_k > (long long)kWave || (bias_logit != 0 && bias_logit != 1) ||
        !std::isfinite(route_scale) || route_scale <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    if (lg->rank != 2 || lg->stride[1] != 1 || lg->shape[1] < n_expert ||
        lg->stride[0] < n_expert || lg->stride[0] > 0xffffffffLL || r4d_numel(bias) < n_expert)
        return R4D_NO(RAD_E_SHAPE);
    const long long M_lg = lg->shape[0];
    const long long M    = std::min<long long>(M_lg, r4d_geti_or(a, "M", M_lg));
    if (M < 1 || M > 0xffffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || r4d_numel(ids) < M * top_k ||
        r4d_numel(ew) < M * top_k)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    long long wgs = (M + 3) / 4;
    if (wgs > 16384) wgs = 16384;
    if (ch && !router_chain_unbounded() && wgs > 96) wgs = 96; /* 96 * 4 = 384 stock cap */
    const dim3 grid((unsigned)wgs);
    const hipStream_t st = (hipStream_t)stream;

    int rc = RAD_OK;
    if (n_expert <= (long long)(8 * kWave)) {
        rc = ch ? R4D_EMIT(st, (router_sigmoid_topk_only_kernel<8, r4dchain>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit)
                : R4D_EMIT(st, (router_sigmoid_topk_only_kernel<8, R4dUnchained>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit);
    } else {
        rc = ch ? R4D_EMIT(st, (router_sigmoid_topk_only_kernel<16, r4dchain>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit)
                : R4D_EMIT(st, (router_sigmoid_topk_only_kernel<16, R4dUnchained>),
                           grid, dim3(4u * kWave), 0,
                           (const float*)lg->data, (const float*)bias->data,
                           (int32_t*)ids->data, (float*)ew->data,
                           (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k,
                           (uint32_t)lg->stride[0], (int32_t)norm, route_scale,
                           (int32_t)bias_logit);
    }
    if (rc != RAD_OK) return rc;
    NEMO_ROUTER_CHK();
    return RAD_OK;
}

extern "C" int r4d_rad_nemo_router_sigmoid_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const char* prot = r4d_gets(a, "protect");
    if (prot && *prot) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* lg     = r4d_opt(a, 0);
    const RadTensor* bias   = r4d_opt(a, 1);
    const RadTensor* ids    = r4d_opt(a, 2);
    const RadTensor* ew     = r4d_opt(a, 3);
    const RadTensor* sorted = r4d_opt(a, 4);
    const RadTensor* off    = r4d_opt(a, 5);
    const RadTensor* cnt    = r4d_opt(a, 6);
    const RadTensor* sgate  = (a->n_t > 7) ? r4d_opt(a, 7) : nullptr;
    const RadTensor* inv    = (a->n_t > 8) ? r4d_opt(a, 8) : nullptr;
    if (sgate && !sgate->data) sgate = nullptr;
    if (inv   && !inv->data)   inv   = nullptr;

    if (!lg || !bias || !ids || !ew || !sorted || !off || !cnt ||
        !lg->data || !bias->data || !ids->data || !ew->data ||
        !sorted->data || !off->data || !cnt->data)
        return R4D_NO(RAD_E_INVAL);
    if (lg->dtype != RAD_F32 || bias->dtype != RAD_F32 || ids->dtype != RAD_I32 ||
        ew->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (sgate && sgate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long long n_expert   = r4d_geti_or(a, "n_expert", 0);
    const long long n_local    = r4d_geti_or(a, "n_local", n_expert);
    const long long top_k      = r4d_geti_or(a, "top_k", 0);
    const long long norm       = r4d_geti_or(a, "norm", 1);
    const long long base       = r4d_geti_or(a, "expert_base", 0);
    const long long bias_logit = r4d_geti_or(a, "bias_logit", 0);
    const float route_scale    = (float)r4d_getf(a, "route_scale", 1.0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert ||
        top_k > (long long)kWave || n_local <= 0 || n_local > n_expert ||
        base < 0 || base + n_local > n_expert || (bias_logit != 0 && bias_logit != 1) ||
        !std::isfinite(route_scale) || route_scale <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    if (lg->rank != 2 || lg->stride[1] != 1 || lg->shape[1] < n_expert ||
        lg->stride[0] < n_expert || lg->stride[0] > 0xffffffffLL || r4d_numel(bias) < n_expert)
        return R4D_NO(RAD_E_SHAPE);
    const long long M_lg = lg->shape[0];
    const long long M    = std::min<long long>(M_lg, r4d_geti_or(a, "M", M_lg));
    const long long T    = M * top_k;
    if (M < 1 || T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(ew) || !r4d_contig(sorted) ||
        !r4d_contig(off) || !r4d_contig(cnt) ||
        r4d_numel(ids) < T || r4d_numel(ew) < T || r4d_numel(sorted) < T ||
        r4d_numel(off) < n_local + 1 || r4d_numel(cnt) < n_local)
        return R4D_NO(RAD_E_SHAPE);

    uint32_t sgate_ld = 1u;
    if (sgate) {
        if (sgate->rank == 2) {
            if (sgate->shape[0] < M || sgate->shape[1] < 1 ||
                sgate->stride[0] < 0 || sgate->stride[0] > 0xffffffffLL)
                return R4D_NO(RAD_E_SHAPE);
            sgate_ld = (uint32_t)sgate->stride[0];
        } else if (sgate->rank == 1) {
            if (sgate->shape[0] < M || sgate->stride[0] < 1 || sgate->stride[0] > 0xffffffffLL)
                return R4D_NO(RAD_E_SHAPE);
            sgate_ld = (uint32_t)sgate->stride[0];
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }
    }
    if (inv && (!r4d_contig(inv) || r4d_numel(inv) < T)) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)stream;
    const uint32_t lg_ld = (uint32_t)lg->stride[0];
    uint16_t* const sg_ptr  = sgate ? (uint16_t*)sgate->data : nullptr;
    int32_t*  const inv_ptr = inv ? (int32_t*)inv->data : nullptr;
    int emit_rc = RAD_OK;

#define NEMO_SRTS_EMIT(OWN_, NW_, CAP_)                                                          \
    emit_rc = ch                                                                                 \
        ? R4D_EMIT(st, (router_sigmoid_topk_scatter_kernel<OWN_, NW_, CAP_, r4dchain>),          \
                   dim3(1u), dim3((NW_) * kWave), 0,                                             \
                   (const float*)lg->data, (const float*)bias->data,                             \
                   (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,                \
                   (int32_t*)off->data, (int32_t*)cnt->data, sg_ptr, inv_ptr,                    \
                   (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,          \
                   lg_ld, sgate_ld, (int32_t)norm, (int32_t)base, route_scale,                   \
                   (int32_t)bias_logit)                                                          \
        : R4D_EMIT(st, (router_sigmoid_topk_scatter_kernel<OWN_, NW_, CAP_, R4dUnchained>),      \
                   dim3(1u), dim3((NW_) * kWave), 0,                                             \
                   (const float*)lg->data, (const float*)bias->data,                             \
                   (int32_t*)ids->data, (float*)ew->data, (int32_t*)sorted->data,                \
                   (int32_t*)off->data, (int32_t*)cnt->data, sg_ptr, inv_ptr,                    \
                   (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,          \
                   lg_ld, sgate_ld, (int32_t)norm, (int32_t)base, route_scale,                   \
                   (int32_t)bias_logit)

    const bool small_e = (n_expert <= (long long)(8 * kWave));
    if (T <= (long long)kScatterTiny) {
        if (small_e) NEMO_SRTS_EMIT(8,  8u, kScatterTiny);
        else         NEMO_SRTS_EMIT(16, 8u, kScatterTiny);
    } else if (M <= 8) {
        if (small_e) NEMO_SRTS_EMIT(8,  8u, kScatterSmall);
        else         NEMO_SRTS_EMIT(16, 8u, kScatterSmall);
    } else {
        if (small_e) NEMO_SRTS_EMIT(8,  16u, kScatterSmall);
        else         NEMO_SRTS_EMIT(16, 16u, kScatterSmall);
    }
#undef NEMO_SRTS_EMIT

    if (emit_rc != RAD_OK) return emit_rc;
    NEMO_ROUTER_CHK();
    return RAD_OK;
}
