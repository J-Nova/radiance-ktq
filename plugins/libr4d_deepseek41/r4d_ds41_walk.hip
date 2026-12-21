// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ds41_walk.hip (v2.10.1), modified for KTQ.
/* r4d_ds41_walk.hip -- chained DSpark full-vocabulary Markov walk step (`dspark_walk_step`) on
 * gfx12xx. Preserves stock form 0 and LDS-staged form 1 arithmetic bit-for-bit, adds full
 * `r4dchain` wrapping (removing 6 AQL barriers per DSpark query pass), and uses DPP+permlanex16
 * wave max reductions instead of LDS shuffles. */

#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int kWalkThreads  = 128;
constexpr int kWalkWaves    = kWalkThreads / 32;
constexpr int kWalkSeqs     = 8;
constexpr int kWalkMaxRank  = 512;
constexpr int kStageElems   = 64;
constexpr int kStagePitch   = kStageElems / 2 + 1;
constexpr int kStagePieces  = kWalkThreads * kStageElems / 8 / kWalkThreads;
constexpr int kStageMaxRank = 256;

union WalkV8 {
    r4d_u32x4 v;
    uint16_t  h[8];
};

__device__ __forceinline__ unsigned walk_ord(unsigned b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ unsigned long long walk_key(float score, int gid) {
    unsigned b = __float_as_uint(score);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0ull;
    if ((b << 1) == 0u) b = 0u;
    return ((unsigned long long)walk_ord(b) << 32) | (unsigned long long)(~(unsigned)gid);
}

__device__ __forceinline__ int walk_token(unsigned long long k) {
    return k ? (int)(~(unsigned)(k & 0xffffffffull)) : 0;
}

__device__ __forceinline__ unsigned long long walk_umax(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}

__device__ __forceinline__ unsigned long long walk_wave_max(unsigned long long k) {
    k = walk_umax(k, r4d_xor_lane_u64<16>(k));
    k = walk_umax(k, r4d_xor_lane_u64<8>(k));
    k = walk_umax(k, r4d_xor_lane_u64<4>(k));
    k = walk_umax(k, r4d_xor_lane_u64<2>(k));
    k = walk_umax(k, r4d_xor_lane_u64<1>(k));
    return k;
}

template <bool STAGED, bool HAS_MM, class CH>
__global__ __launch_bounds__(kWalkThreads) void ds41_dspark_walk_step_kernel(
    const float* __restrict__ logits, uint32_t lpitch, const int* __restrict__ anchor, uint32_t astride,
    const unsigned long long* __restrict__ prev, uint32_t ppitch, int world,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    unsigned long long* __restrict__ keys, uint32_t kpitch, int* __restrict__ tokens, uint32_t tpitch,
    int S, int step, int steps, int R, int V, int N, int voff, int succ_voff,
    const void* __restrict__ mm_r, unsigned mm_r_dt, const void* __restrict__ mm_t, unsigned mm_t_dt) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float su[kWalkSeqs * (STAGED ? kStageMaxRank : kWalkMaxRank)];
    __shared__ int sprev[kWalkSeqs];
    __shared__ unsigned long long sbest[kWalkSeqs * kWalkWaves];
    __shared__ unsigned sw[STAGED ? kWalkThreads * kStagePitch : 1];
    __shared__ float smm[HAS_MM ? 8 : 1];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const uint32_t uN = N > 0 ? (uint32_t)N : 0u;

    if constexpr (HAS_MM) {
        /* Stage mm_r/mm_t in LDS once so 8 uniform floats + 4 args stay out of SGPRs across STAGED. */
        if (tid < 4) {
            smm[tid] = mm_r_dt == RAD_F32 ? ((const float*)mm_r)[tid]
                                          : bf16_to_f32(((const uint16_t*)mm_r)[tid]);
            smm[4 + tid] = mm_t_dt == RAD_F32 ? ((const float*)mm_t)[tid]
                                              : bf16_to_f32(((const uint16_t*)mm_t)[tid]);
        }
    }

    for (int g0 = 0; g0 < S; g0 += kWalkSeqs) {
        const int ng = S - g0 < kWalkSeqs ? S - g0 : kWalkSeqs;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;
        __syncthreads();
        for (int i = tid; i < ng * R; i += kWalkThreads) {
            const int sl = i / R, r = i - sl * R;
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? bf16_to_f32(pred[(long)p * R + r]) : 0.0f;
        }
        __syncthreads();

        unsigned long long best_k[kWalkSeqs];
#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) best_k[sl] = 0ull;

        for (uint32_t base = blockIdx.x * (uint32_t)kWalkThreads; base < uN; ) {
            const uint32_t j = base + (uint32_t)tid;
            const bool live = j < uN;
            float acc[kWalkSeqs];
#pragma unroll
            for (int sl = 0; sl < kWalkSeqs; ++sl) acc[sl] = 0.0f;

            if constexpr (STAGED) {
                const uint32_t nrows = uN - base < (uint32_t)kWalkThreads ? (uN - base) : (uint32_t)kWalkThreads;
                const int nch = (R + kStageElems - 1) / kStageElems;
                r4d_u32x4 pre[kStagePieces];
                auto load = [&](int c) {
                    const int n4 = (R - c * kStageElems) / 8 < 8 ? (R - c * kStageElems) / 8 : 8;
#pragma unroll
                    for (int p = 0; p < kStagePieces; ++p) {
                        const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                        r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                        if ((uint32_t)row < nrows && c4 < n4)
                            z = *(const r4d_u32x4*)(
                                succ + (size_t)((uint32_t)succ_voff + base + (uint32_t)row) *
                                           (size_t)(uint32_t)R +
                                (size_t)(c * kStageElems + c4 * 8));
                        pre[p] = z;
                    }
                };
                load(0);
                for (int c = 0; c < nch; ++c) {
                    lds_barrier();
#pragma unroll
                    for (int p = 0; p < kStagePieces; ++p) {
                        const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                        unsigned* d = sw + row * kStagePitch + c4 * 4;
                        d[0] = pre[p][0]; d[1] = pre[p][1]; d[2] = pre[p][2]; d[3] = pre[p][3];
                    }
                    if (c + 1 < nch) load(c + 1);
                    lds_barrier();
                    if (live) {
                        const int nd = (R - c * kStageElems) / 2 < kStageElems / 2
                                           ? (R - c * kStageElems) / 2
                                           : kStageElems / 2;
                        const unsigned* wr = sw + tid * kStagePitch;
                        for (int dd = 0; dd < nd; ++dd) {
                            const unsigned w2 = wr[dd];
                            const float w0 = bf16w_lo(w2), w1 = bf16w_hi(w2);
                            const int r = c * kStageElems + 2 * dd;
#pragma unroll
                            for (int sl = 0; sl < kWalkSeqs; ++sl) {
                                if (sl < ng) {
                                    acc[sl] = __fmaf_rn(su[sl * R + r], w0, acc[sl]);
                                    acc[sl] = __fmaf_rn(su[sl * R + r + 1], w1, acc[sl]);
                                }
                            }
                        }
                    }
                }
            } else if (live) {
                const uint16_t* __restrict__ w =
                    succ + (size_t)((uint32_t)succ_voff + j) * (size_t)(uint32_t)R;
#pragma unroll 4
                for (int r0 = 0; r0 < R; r0 += 8) {
                    WalkV8 v;
                    v.v = *(const r4d_u32x4*)(w + r0);
                    float wf[8];
#pragma unroll
                    for (int q = 0; q < 8; ++q) wf[q] = bf16_to_f32(v.h[q]);
#pragma unroll
                    for (int sl = 0; sl < kWalkSeqs; ++sl) {
                        if (sl < ng) {
                            const float* u = su + sl * R + r0;
#pragma unroll
                            for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                        }
                    }
                }
            }

            if (live) {
#pragma unroll
                for (int sl = 0; sl < kWalkSeqs; ++sl) {
                    if (sl < ng) {
                        float v =
                            logits[(size_t)(uint32_t)((g0 + sl) * steps + step) * (size_t)lpitch +
                                   (size_t)j] +
                            acc[sl];
                        if constexpr (HAS_MM) {
                            const float d0 = fmaxf(0.0f, smm[0] - v);
                            const float d1 = fmaxf(0.0f, v - smm[1]);
                            const float d2 = fmaxf(0.0f, smm[2] - v);
                            const float d3 = fmaxf(0.0f, v - smm[3]);
                            v = v + smm[4] * d0 + smm[5] * d1 + smm[6] * d2 * d2 + smm[7] * d3 * d3;
                        }
                        best_k[sl] = walk_umax(best_k[sl], walk_key(v, voff + (int)j));
                    }
                }
            }
            const uint32_t sj = gridDim.x * (uint32_t)kWalkThreads;
            if (sj >= uN - base) break;
            base += sj;
        }

#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) {
            if (sl < ng) {
                const unsigned long long k = walk_wave_max(best_k[sl]);
                if (lane == 0) sbest[sl * kWalkWaves + wave] = k;
            }
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

enum { WK_LOGITS = 0, WK_ANCHOR, WK_PREV, WK_PRED, WK_SUCC, WK_KEYS, WK_TOKENS, WK_MM_R, WK_MM_T };

long long wk_u64_plane(const RadTensor* t, long long rows, long long width) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2) return -1;
    if (t->shape[0] < rows || t->shape[1] < 2 * width) return -1;
    const long long p = r4d_row_pitch(t);
    if (p < 2 * width || (p & 1) || ((uintptr_t)t->data & 7u)) return -1;
    return p / 2;
}

}  // namespace

extern "C" int r4d_rad_ds41_dspark_walk_step(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const RadTensor* logits = r4d_opt(a, WK_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WK_ANCHOR);
    const RadTensor* prev   = r4d_opt(a, WK_PREV);
    const RadTensor* pred   = r4d_opt(a, WK_PRED);
    const RadTensor* succ   = r4d_opt(a, WK_SUCC);
    const RadTensor* keys   = r4d_opt(a, WK_KEYS);
    const RadTensor* tokens = r4d_opt(a, WK_TOKENS);
    const RadTensor* mm_r   = a->n_t > WK_MM_R ? r4d_opt(a, WK_MM_R) : nullptr;
    const RadTensor* mm_t   = a->n_t > WK_MM_T ? r4d_opt(a, WK_MM_T) : nullptr;
    if (!logits || !anchor || !pred || !succ || !tokens || ((mm_r == nullptr) != (mm_t == nullptr)))
        return R4D_NO(RAD_E_INVAL);
    if (mm_r) {
        auto mm_ok = [](const RadTensor* t) {
            return (t->dtype == RAD_F32 || t->dtype == RAD_BF16) && r4d_contig(t) && r4d_numel(t) >= 4;
        };
        if (!mm_ok(mm_r) || !mm_ok(mm_t)) return R4D_NO(RAD_E_SHAPE);
    }

    const long long step   = r4d_geti_or(a, "step", -1), steps = r4d_geti_or(a, "steps", 0);
    const long long R      = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N      = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    const long long world  = r4d_geti_or(a, "world", 1), astride = r4d_geti_or(a, "anchor_stride", 1);
    const long long form   = r4d_geti_or(a, "form", 0);
    const long long sh_suc = r4d_geti_or(a, "succ_sharded", 0);
    if (form < 0 || form > 1 || sh_suc < 0 || sh_suc > 1) return R4D_NO(RAD_E_INVAL);
    if (steps < 1 || steps > INT_MAX || step < 0 || step > steps || R < 32 || R > kWalkMaxRank ||
        (R % 32) != 0 || V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V ||
        world < 1 || world > 64 || astride < 1)
        return R4D_NO(RAD_E_INVAL);

    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps)
        return R4D_NO(RAD_E_SHAPE);
    const long long S = tokens->shape[0], tpitch = r4d_row_pitch(tokens);
    if (S < 1 || S > INT_MAX / steps || tpitch < steps) return R4D_NO(RAD_E_SHAPE);
    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1)
        return R4D_NO(RAD_E_SHAPE);
    const long long succ_rows = sh_suc ? N : V;
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r4d_contig(pred) || !r4d_contig(succ) ||
        r4d_numel(pred) < V * R || r4d_numel(succ) < succ_rows * R || ((uintptr_t)succ->data & 15u))
        return R4D_NO(RAD_E_SHAPE);

    const int succ_voff = sh_suc ? 0 : (int)voff;
    long long ppitch = 0, kpitch = 0, lpitch = 0;
    if (step > 0 && (ppitch = wk_u64_plane(prev, S, 2 * world)) < 0) return R4D_NO(RAD_E_SHAPE);
    if (step < steps) {
        if ((kpitch = wk_u64_plane(keys, S, 2)) < 0) return R4D_NO(RAD_E_SHAPE);
        if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
            logits->shape[1] < N || (lpitch = r4d_row_pitch(logits)) < N || lpitch < 1)
            return R4D_NO(RAD_E_SHAPE);
    }

    const unsigned raw_blocks =
        step < steps && N > 0 ? (unsigned)((N + kWalkThreads - 1) / kWalkThreads) : 1u;
    const float* lg = (const float*)logits->data;
    const unsigned long long* pv = step > 0 ? (const unsigned long long*)prev->data : nullptr;
    unsigned long long* ks = step < steps ? (unsigned long long*)keys->data : nullptr;
    const bool staged = form == 1 && R <= kStageMaxRank;
    const bool has_mm = mm_r != nullptr && step < steps;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(S);
    const bool ch_cap = chain && !r4d_ds41_chain_unbounded();
    /* Cap chained grid to 64 blocks (256 waves <= 384 chain_room() limit on 64-CU gfx1201); the
     * column-block grid-stride loop covers any vocab shard N (TP8=16160 .. TP1=129280). Lift on
     * RADIANCE_CHAIN_UNBOUNDED=1. */
    const unsigned blocks = (ch_cap && raw_blocks > 64u) ? 64u : raw_blocks;

    if ((uint64_t)lpitch > UINT32_MAX || (uint64_t)astride > UINT32_MAX ||
        (uint64_t)ppitch > UINT32_MAX || (uint64_t)kpitch > UINT32_MAX ||
        (uint64_t)tpitch > UINT32_MAX)
        return R4D_NO(RAD_E_SHAPE);

#define DS41_WALK_GO(ST, MM)                                                                       \
    return R4D_CH_EMIT(chain, stream, (ds41_dspark_walk_step_kernel<ST, MM, CH>),                  \
                       dim3(blocks), dim3(kWalkThreads), 0,                                        \
                       lg, (uint32_t)lpitch, (const int*)anchor->data, (uint32_t)astride,          \
                       pv, (uint32_t)ppitch, (int)world,                                           \
                       (const uint16_t*)pred->data, (const uint16_t*)succ->data,                   \
                       ks, (uint32_t)kpitch, (int*)tokens->data, (uint32_t)tpitch,                 \
                       (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,                      \
                       (int)voff, succ_voff,                                                       \
                       mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,                       \
                       mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u)

    if (staged) {
        if (has_mm) DS41_WALK_GO(true, true);
        DS41_WALK_GO(true, false);
    }
    if (has_mm) DS41_WALK_GO(false, true);
    DS41_WALK_GO(false, false);
#undef DS41_WALK_GO
}
