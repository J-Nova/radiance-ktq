// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ds41_sparse.hip (v2.10.1 + PR #1371 + PR #1378), modified for KTQ.
/* r4d_ds41_sparse_fast.hip -- RDNA 4 fast decode/verify sparse-indexer kernels:
 *   1. `index_score` (H=32, D=128, M <= 48, ratio=1..2, key_format=e4m3_ue8m0_32):
 *      streamed 8-key FP8 decode kernel (PR #1371) generalized to arbitrary S >= 1, cbs, and
 *      row_part. Keeps 8 dots in flight per lane and streams 8 key elements at a time instead of
 *      holding 128 floats/lane (3.6x-4.56x faster, bit-exact with stock).
 *   2. `index_topk` (topk=512, M <= 48, ratio=1..2):
 *      register-held 8-key/thread radix select (PR #1378) for C in (2048, 8192] (single launch)
 *      and for STAGE 1 of all C > 8192 (up to 1M+); STAGE 2 uses register-held merge for
 *      C <= 131072 and cacheless SpSelShared (8.15 KiB LDS) for C > 131072, while C <= 2048
 *      uses 16.15 KiB LDS so every path stays strictly < 32 KiB LDS on gfx1201. */

#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "rad_kv_fp8.h"
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

extern __shared__ __align__(16) unsigned char r4d_ds41_sp_dyn[];

namespace {

constexpr float kSpInf      = __builtin_huge_valf();
constexpr int   kSpIdxScOff = 128;
constexpr int   kSpSelThr   = 1024;
constexpr int   kSpCache    = 2048;
constexpr int   kSpChunk    = 8192;

__device__ __forceinline__ int sp_seq_of_row(const int* cu, long cs, int S, long row) {
    int lo = 0, hi = S;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if ((long)cu[(long)mid * cs] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t sp_key(float v) {
    const uint32_t u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <bool HI>
__device__ __forceinline__ float2 sp_e4m3x2(uint32_t c) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    const auto v = __builtin_amdgcn_cvt_pk_f32_fp8((int)c, HI);
    return make_float2(v[0], v[1]);
#else
    const uint32_t s = HI ? 16u : 0u;
    return make_float2(rad_kvf_e4m3((uint8_t)(c >> s)), rad_kvf_e4m3((uint8_t)(c >> (s + 8u))));
#endif
}

__device__ __forceinline__ float sp_ue8m0s(uint32_t b) {
    return __uint_as_float((b & 0xffu) << 23);
}

struct SpScoreArgs {
    const uint16_t*      q;
    const uint16_t*      w;
    const unsigned char* kc;
    const int*           bt;
    const int*           pos;
    const int*           cu;
    const int*           keep;
    float*               sc;
    long qr, wr, wc, btr, btc, nblk, ps, cs, kr, kcs, sr, scs, row0;
    int  nbt, S, M, Mv, C, ratio, cbs, slot, block, bshift, n_cb;
    float wscale;
};

__device__ __forceinline__ const unsigned char* sp_iptr(const SpScoreArgs& a, long blk, long j) {
    const long off = (blk * a.cbs + (j * a.ratio) % a.cbs) * (long)a.slot;
    return a.kc + off;
}

/* Streamed 8-key FP8 index_score kernel (H=32, D=128) generalized to arbitrary S, cbs, row_part. */
template <bool ALIGNED_Q, class CH>
__global__ __launch_bounds__(256) void ds41_index_score_fp8_fast_kernel(SpScoreArgs a) {
    if constexpr (CH::on) r4d_chain_wait();
    constexpr int EPB = 64, N = 8;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int e = (wave >> 2) * 32 + (int)(threadIdx.x & 31u);
    const int h0 = (wave & 3) * N;
    const int flat = __builtin_amdgcn_readfirstlane((int)blockIdx.x);
    const int m_i = flat / a.n_cb;
    const int cb  = flat - m_i * a.n_cb;
    const long j = (long)cb * EPB + e;
    const long m = (long)m_i;
    const bool row_live = m < a.Mv;
    long blk = -1;
    if (row_live && j < a.C) {
        bool kept = true;
        if (a.keep) {
            const uint32_t b = a.bshift >= 0 ? (uint32_t)j >> a.bshift
                                             : (uint32_t)j / (uint32_t)a.block;
            kept = (((uint32_t)a.keep[m * a.kr + (long)(b >> 5) * a.kcs] >> (b & 31u)) & 1u) != 0u;
        }
        if (kept) {
            const long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
            const long bt_idx = (j * a.ratio) / a.cbs;
            if (j < reach && bt_idx < a.nbt) {
                const int seq = a.S > 1 ? sp_seq_of_row(a.cu, a.cs, a.S, a.row0 + m) : 0;
                blk = (long)a.bt[(long)seq * a.btr + bt_idx * a.btc];
            }
        }
    }
    const bool valid = blk >= 0 && blk < a.nblk;
    float* part = (float*)r4d_ds41_sp_dyn;
    if (valid) {
        const unsigned char* b = sp_iptr(a, blk, j);
        const uint32_t s4 = *reinterpret_cast<const uint32_t*>(b + kSpIdxScOff);
        const uint16_t* qrow = a.q + m * a.qr;
        float dots[N] = {};
#pragma unroll 1
        for (int d = 0; d < 128; d += 8) {
            const uint2 v = *reinterpret_cast<const uint2*>(b + d);
            const float scale = sp_ue8m0s(s4 >> ((d >> 5) * 8));
            const float2 lo  = sp_e4m3x2<false>(v.x), hi  = sp_e4m3x2<true>(v.x);
            const float2 lo2 = sp_e4m3x2<false>(v.y), hi2 = sp_e4m3x2<true>(v.y);
            const float k[8] = { lo.x * scale, lo.y * scale, hi.x * scale, hi.y * scale,
                                 lo2.x * scale, lo2.y * scale, hi2.x * scale, hi2.y * scale };
            uint4 qv[N];
#pragma unroll
            for (int h = 0; h < N; ++h) {
                const uint16_t* qp = qrow + (h0 + h) * 128 + d;
                if constexpr (ALIGNED_Q) {
                    qv[h] = *reinterpret_cast<const uint4*>(qp);
                } else {
                    const uint32_t* qp32 = reinterpret_cast<const uint32_t*>(qp);
                    qv[h] = make_uint4(qp32[0], qp32[1], qp32[2], qp32[3]);
                }
            }
#pragma unroll
            for (int h = 0; h < N; ++h) {
                const uint32_t qw[4] = { qv[h].x, qv[h].y, qv[h].z, qv[h].w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    dots[h] = __builtin_fmaf(bf16w_lo(qw[u]), k[2 * u], dots[h]);
                    dots[h] = __builtin_fmaf(bf16w_hi(qw[u]), k[2 * u + 1], dots[h]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < N; ++h) {
            const float dot = ds_round_bf16(dots[h]);
            const float wh = ds_round_bf16(bf16_to_f32(a.w[m * a.wr + (long)(h0 + h) * a.wc]) * a.wscale);
            part[(h0 + h) * EPB + e] = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
        }
    }
    __syncthreads();
    if (h0 == 0 && j < a.C) {
        float acc = 0.0f;
        if (valid)
            for (int h = 0; h < 32; ++h) acc += part[h * EPB + e];
        a.sc[m * a.sr + j * a.scs] = valid ? ds_round_bf16(acc) : -kSpInf;
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== index_topk (K=512) */

struct SpTopkArgs {
    const float* sc;
    const int*   keep;
    const int*   pos;
    int*         sel;
    long sr, scs, kr, kcs, ps, selr, selc;
    int  M, C, K, ratio, block, bshift;
};

struct SpSplitArgs {
    SpTopkArgs          t;
    unsigned long long* cand;
    int*                cnt;
    int                 nch, chunk;
};

__device__ __forceinline__ long sp_topk_reach(const SpTopkArgs& a, long m) {
    long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
    if (reach > a.C) reach = a.C;
    return reach < 0 ? 0 : reach;
}

struct SpTopkKey {
    const float* row;
    const int*   krow;
    long scs, kcs, j0;
    int  block, bshift;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        const long j = j0 + (long)i;
        if (krow) {
            const uint32_t b = bshift >= 0 ? (uint32_t)j >> bshift : (uint32_t)j / (uint32_t)block;
            if (!(((uint32_t)krow[(long)(b >> 5) * kcs] >> (b & 31u)) & 1u)) return 0u;
        }
        const float v = row[j * scs];
        return v > -kSpInf ? sp_key(v) : 0u;
    }
};

struct SpCandKey {
    const unsigned long long* cr;
    const int*                cn;
    uint32_t K;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        return (int)(i % K) < cn[i / K] ? (uint32_t)(cr[i] >> 32) : 0u;
    }
};

/* ---- PR #1378 register-held top-512 radix select (C in (2048, 131072]) ---- */
template <int REP>
struct SpTopkHist {
    unsigned digit[REP * 256], work[256];
    unsigned need, threshold, fp32, total;
};

template <int REP>
__device__ __forceinline__ unsigned sp_topk_bin(unsigned bin, unsigned rep) {
    return rep * 256u + (bin % 8u) * 32u + ((bin / 8u + rep) & 31u);
}

__device__ __forceinline__ unsigned sp_topk_low(unsigned key) {
    return (key & 0x80000000u) ? 0u : 65535u;
}

template <int REP>
__device__ __forceinline__ void sp_topk_descend(SpTopkHist<REP>* s, unsigned shift) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned need = s->need;
    unsigned counts[8], total = 0u;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        const unsigned bin = 255u - (8u * lane + j);
        unsigned n = 0u;
#pragma unroll
        for (unsigned rep = 0; rep < (unsigned)REP; ++rep)
            n += s->digit[sp_topk_bin<REP>(bin, rep)];
        total += n;
        counts[j] = n;
    }
    const unsigned ending = r4d_wave_prefix_u32(total, (int)lane);
    if (lane == 31u) s->total = ending;
    if (ending >= need && ending - total < need) {
        unsigned k = need - (ending - total);
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            if (k && k <= counts[j]) {
                const unsigned bin = 255u - (8u * lane + j);
                s->threshold |= bin << shift;
                s->need = k;
                k = 0u;
            } else if (k) {
                k -= counts[j];
            }
        }
    }
}

template <int NT, int REP, int U>
__device__ __forceinline__ void sp_topk_pick(const unsigned (&key)[U], SpTopkHist<REP>* s) {
    const unsigned t = threadIdx.x;
    unsigned full = 0u;
#pragma unroll
    for (int i = 0; i < U; ++i)
        if (key[i] && (key[i] & 65535u) != sp_topk_low(key[i])) full = 1u;
    if (!t) { s->fp32 = 0u; s->threshold = 0u; s->need = 512u; }
    __syncthreads();
    if (full) atomicOr(&s->fp32, 1u);
    unsigned keep = 0u;
#pragma unroll 1
    for (int sh = 24; sh >= 0; sh -= 8) {
#pragma unroll
        for (unsigned j = t; j < (unsigned)(REP * 256); j += (unsigned)NT) s->digit[j] = 0u;
        __syncthreads();
        const unsigned prefix = s->threshold;
#pragma unroll
        for (int i = 0; i < U; ++i) {
            const unsigned v = key[i];
            const unsigned b = (v >> sh) & 255u;
            if (v && (v & keep) == prefix)
                atomicAdd(&s->digit[sp_topk_bin<REP>(b, t & (REP - 1))], 1u);
        }
        __syncthreads();
        if (t < 32u) sp_topk_descend<REP>(s, (unsigned)sh);
        __syncthreads();
        if (sh == 24 && s->total <= 512u) {
            if (!t) { s->threshold = 0u; s->need = 0u; }
            __syncthreads();
            return;
        }
        if (sh == 16 && !s->fp32) {
            if (!t) s->threshold |= sp_topk_low(s->threshold);
            __syncthreads();
            return;
        }
        keep |= 255u << sh;
    }
}

template <int NT, int REP, int U, class Emit>
__device__ __forceinline__ unsigned sp_topk_emit_keys(const unsigned (&key)[U], SpTopkHist<REP>* s,
                                                      const Emit& emit) {
    constexpr unsigned NW = (unsigned)NT / 32u;
    static_assert(NW * (unsigned)U == 256u);
    const unsigned t = threadIdx.x, lane = t & 31u, wave = t >> 5;
    const unsigned threshold = s->threshold, need = s->need;
    unsigned prefix[U];
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const unsigned gt = __builtin_amdgcn_ballot_w32(key[i] > threshold);
        const unsigned eq = __builtin_amdgcn_ballot_w32(threshold && key[i] == threshold);
        const unsigned prior = (1u << lane) - 1u;
        prefix[i] = (unsigned)__builtin_popcount(gt & prior) +
                    ((unsigned)__builtin_popcount(eq & prior) << 16);
        if (!lane)
            s->work[(unsigned)i * NW + wave] = (unsigned)__builtin_popcount(gt) +
                                               ((unsigned)__builtin_popcount(eq) << 16);
    }
    __syncthreads();
    if (t < 32u) {
        unsigned v[8], sum = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = sum; sum += s->work[8u * lane + (unsigned)i]; }
        const unsigned end = r4d_wave_prefix_u32(sum, (int)lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) s->work[8u * lane + (unsigned)i] = end - sum + v[i];
        if (lane == 31u) s->total = (end & 65535u) + min(need, end >> 16);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const unsigned rank = s->work[(unsigned)i * NW + wave] + prefix[i];
        const unsigned less = rank >> 16;
        if (key[i] > threshold || (threshold && key[i] == threshold && less < need))
            emit((unsigned)i * (unsigned)NT + t, (rank & 65535u) + min(need, less), key[i]);
    }
    return s->total;
}

template <int NT, int REP, int STAGE, class CH>
__global__ __launch_bounds__(NT) void ds41_topk_select_512_kernel(SpSplitArgs a) {
    if constexpr (CH::on) r4d_chain_wait();
    constexpr int U = kSpChunk / NT;
    const unsigned flat = (unsigned)__builtin_amdgcn_readfirstlane((int)blockIdx.x);
    const unsigned m = (STAGE == 1) ? (flat / (unsigned)a.nch) : flat;
    const unsigned c = (STAGE == 1) ? (flat - m * (unsigned)a.nch) : 0u;
    const unsigned t = threadIdx.x;
    const long off = ((long)m * a.nch + (long)c) * 512L;
    const long base = (long)c * (long)kSpChunk;
    __shared__ SpTopkHist<REP> s;
    unsigned key[U];
    if constexpr (STAGE < 2) {
        const long reach = sp_topk_reach(a.t, (long)m);
        const SpTopkKey get{ a.t.sc + (long)m * a.t.sr,
                             a.t.keep ? a.t.keep + (long)m * a.t.kr : nullptr,
                             a.t.scs, a.t.kcs, base, a.t.block, a.t.bshift };
#pragma unroll
        for (int i = 0; i < U; ++i) {
            const unsigned j = (unsigned)i * (unsigned)NT + t;
            key[i] = (base + (long)j < reach) ? get(j) : 0u;
        }
    } else {
        const unsigned n = (unsigned)a.nch * 512u;
        const SpCandKey get{ a.cand + off, a.cnt + (long)m * a.nch, 512u };
#pragma unroll
        for (int i = 0; i < U; ++i) {
            const unsigned j = (unsigned)i * (unsigned)NT + t;
            key[i] = j < n ? get(j) : 0u;
        }
    }
    sp_topk_pick<NT, REP>(key, &s);
    if constexpr (STAGE == 1) {
        const unsigned n = sp_topk_emit_keys<NT, REP>(key, &s, [&](unsigned j, unsigned rank, unsigned k) {
            a.cand[off + rank] = ((unsigned long long)k << 32) | (unsigned long long)(uint32_t)(base + (long)j);
        });
        if (!t) a.cnt[(long)m * a.nch + (long)c] = (int)n;
    } else {
        int* out = a.t.sel + (long)m * a.t.selr;
        const unsigned n = sp_topk_emit_keys<NT, REP>(key, &s, [&](unsigned j, unsigned rank, unsigned) {
            const unsigned pos = STAGE == 2 ? (unsigned)a.cand[off + j] : j;
            out[(long)rank * a.t.selc] = (int)pos;
        });
        if (t >= n && t < 512u) out[(long)t * a.t.selc] = -1;
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- Stock radix select fallback for C <= 2048, STAGE 2 > 131072, or absent scratch (< 32 KiB LDS) ---- */
struct SpSelShared {
    uint32_t hist[2048];
    uint32_t ws[33];
    uint32_t prefix, need, total, all, digit;
};

__device__ __forceinline__ uint32_t sp_block_excl_scan(uint32_t v, uint32_t* ws, uint32_t* total) {
    const int lane = (int)(threadIdx.x & 31u), wave = (int)(threadIdx.x >> 5);
    const uint32_t inc = r4d_wave_prefix_u32(v, lane);
    if (lane == 31) ws[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        const uint32_t w = ws[lane];
        const uint32_t wi = r4d_wave_prefix_u32(w, lane);
        ws[lane] = wi - w;
        if (lane == 31) ws[32] = wi;
    }
    __syncthreads();
    const uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void sp_find_digit(SpSelShared* s, int nbins) {
    const int t = (int)threadIdx.x;
    const uint32_t need = s->need;
    const int r0 = 2 * t, r1 = 2 * t + 1;
    const uint32_t c0 = r0 < nbins ? s->hist[nbins - 1 - r0] : 0u;
    const uint32_t c1 = r1 < nbins ? s->hist[nbins - 1 - r1] : 0u;
    uint32_t total;
    const uint32_t above = sp_block_excl_scan(c0 + c1, s->ws, &total);
    if (c0 && above < need && need <= above + c0) {
        s->digit = (uint32_t)(nbins - 1 - r0);
        s->need = need - above;
    } else if (c1 && above + c0 < need && need <= above + c0 + c1) {
        s->digit = (uint32_t)(nbins - 1 - r1);
        s->need = need - above - c0;
    }
    if (t == 0) s->total = total;
    __syncthreads();
}

template <class Get>
__device__ void sp_select(const Get& get, uint32_t n, uint32_t K, bool use_reg, uint32_t (&rc)[2],
                          SpSelShared* s) {
    const int t = (int)threadIdx.x;
    for (int i = t; i < 2048; i += kSpSelThr) s->hist[i] = 0u;
    if (t == 0) { s->need = K; s->prefix = 0u; s->all = 0u; }
    __syncthreads();
    {
        uint32_t cur = ~0u, cnt = 0u, step = 0u;
        for (uint32_t i = (uint32_t)t; i < n; i += kSpSelThr, ++step) {
            const uint32_t key = get(i);
            if (use_reg) {
                if (step == 0u) rc[0] = key;
                else rc[1] = key;
            }
            if (key) {
                const uint32_t d = key >> 21;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
    }
    __syncthreads();
    sp_find_digit(s, 2048);
    if (s->total <= K) {
        __syncthreads();
        if (t == 0) s->all = 1u;
        __syncthreads();
        return;
    }
    uint32_t prefix = s->digit;
    for (int pass = 1; pass < 3; ++pass) {
        const int shift = pass == 1 ? 10 : 0, nbits = pass == 1 ? 11 : 10, hi = shift + nbits;
        const uint32_t mask = (1u << nbits) - 1u;
        __syncthreads();
        for (int i = t; i < 2048; i += kSpSelThr) s->hist[i] = 0u;
        __syncthreads();
        uint32_t cur = ~0u, cnt = 0u, step = 0u;
        for (uint32_t i = (uint32_t)t; i < n; i += kSpSelThr, ++step) {
            const uint32_t key = use_reg ? (step == 0u ? rc[0] : rc[1]) : get(i);
            if (key && (key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & mask;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
        __syncthreads();
        sp_find_digit(s, 1 << nbits);
        prefix = (prefix << nbits) | s->digit;
    }
    __syncthreads();
    if (t == 0) s->prefix = prefix;
    __syncthreads();
}

template <class Get, class Emit, class Finish>
__device__ void sp_emit(const Get& get, uint32_t n, bool use_reg, const uint32_t (&rc)[2],
                        SpSelShared* s, const Emit& emit, const Finish& finish) {
    const bool all = s->all != 0u;
    const uint32_t T = all ? 0u : s->prefix, need = all ? 0u : s->need;
    uint32_t base_gt = 0u, base_eq = 0u, step = 0u;
    for (uint32_t i0 = 0; i0 < n; i0 += kSpSelThr, ++step) {
        const uint32_t i = i0 + threadIdx.x;
        const uint32_t key = i < n ? (use_reg ? (step == 0u ? rc[0] : rc[1]) : get(i)) : 0u;
        const uint32_t gt = key > T ? 1u : 0u;
        const uint32_t eq = (T != 0u && key == T) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = sp_block_excl_scan(gt | (eq << 16), s->ws, &tot);
        const uint32_t eq_rank = base_eq + (ex >> 16);
        const bool take = gt || (eq && eq_rank < need);
        const uint32_t out = base_gt + (ex & 0xffffu) + min(eq_rank, need);
        if (i < n) emit(i, take, out);
        base_gt += tot & 0xffffu;
        base_eq += tot >> 16;
    }
    finish(base_gt + min(base_eq, need));
}

template <class CH>
__global__ __launch_bounds__(kSpSelThr) void ds41_topk_single_kernel(SpTopkArgs a) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ SpSelShared s;
    static_assert(kSpCache == 2 * kSpSelThr, "thread-private 2-key register cache covers kSpCache");
    const uint32_t uM = a.M > 0 ? (uint32_t)a.M : 0u;
    for (uint32_t m = blockIdx.x; m < uM; m += gridDim.x) {
        const long ml = (long)m;
        const uint32_t n = (uint32_t)sp_topk_reach(a, ml);
        const SpTopkKey get{ a.sc + ml * a.sr, a.keep ? a.keep + ml * a.kr : nullptr,
                             a.scs, a.kcs, 0, a.block, a.bshift };
        const bool use_reg = n <= (uint32_t)kSpCache;
        uint32_t rc[2] = { 0u, 0u };
        sp_select(get, n, (uint32_t)a.K, use_reg, rc, &s);
        int* srow = a.sel + ml * a.selr;
        const long selc = a.selc;
        const int K = a.K;
        sp_emit(get, n, use_reg, rc, &s,
                [&](uint32_t i, bool take, uint32_t out) { if (take) srow[(long)out * selc] = (int)i; },
                [&](uint32_t tot) {
                    for (long t = (long)tot + (long)threadIdx.x; t < K; t += kSpSelThr)
                        srow[t * selc] = -1;
                });
        __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kSpSelThr) void ds41_topk_split2_kernel(SpSplitArgs a) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ SpSelShared s;
    const uint32_t uM = a.t.M > 0 ? (uint32_t)a.t.M : 0u;
    for (uint32_t m = blockIdx.x; m < uM; m += gridDim.x) {
        const long ml = (long)m;
        const unsigned long long* cr = a.cand + ml * (long)a.nch * (long)a.t.K;
        const uint32_t n = (uint32_t)a.nch * (uint32_t)a.t.K;
        const SpCandKey get{ cr, a.cnt + ml * a.nch, (uint32_t)a.t.K };
        uint32_t rc[2] = { 0u, 0u };
        sp_select(get, n, (uint32_t)a.t.K, false, rc, &s);
        int* srow = a.t.sel + ml * a.t.selr;
        const long selc = a.t.selc;
        const int K = a.t.K;
        sp_emit(get, n, false, rc, &s,
                [&](uint32_t i, bool take, uint32_t out) {
                    if (take) srow[(long)out * selc] = (int)(uint32_t)(cr[i] & 0xffffffffull);
                },
                [&](uint32_t tot) {
                    for (long t = (long)tot + (long)threadIdx.x; t < K; t += kSpSelThr)
                        srow[t * selc] = -1;
                });
        __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

long sp_lin_stride(const RadTensor& t) {
    if (t.rank == 1) return (long)t.stride[0];
    if (rad_tensor_is_contiguous(&t)) return 1;
    return -1;
}

int64_t sp_keep_words(int64_t width, int64_t block) {
    const int64_t nb = (width + block - 1) / block;
    return (nb + 31) / 32;
}

int64_t sp_topk_split_bytes(int64_t M, int64_t C, int64_t K) {
    if (M < 1 || C <= kSpChunk || K < 1) return 0;
    const int64_t nch = (C + kSpChunk - 1) / kSpChunk;
    return M * nch * K * 8 + M * nch * 4;
}

}  // namespace

extern "C" int r4d_rad_ds41_index_score_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7 || !a->t) return R4D_NO(RAD_E_INVAL);
    const RadTensor &q = a->t[0], &w = a->t[1], &kc = a->t[2], &bt = a->t[3];
    const RadTensor &pos = a->t[4], &cu = a->t[5], &sc = a->t[6];
    const RadTensor* keep = (a->n_t >= 8 && a->t[7].data) ? &a->t[7] : nullptr;
    const long long H     = r4d_geti_or(a, "heads", 0);
    const long long Dm    = r4d_geti_or(a, "dim", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    const long long part  = r4d_geti_or(a, "row_part", -1);
    const long long block = r4d_geti_or(a, "block", 0);
    const float wscale    = (float)r4d_getf(a, "wscale", 0.0);
    const int kf          = rad_kvf_parse(r4d_gets(a, "key_format"));
    if (kf != RAD_KVF_E4M3_UE8M0_32 || H != 32 || Dm != 128 || ratio < 1 || ratio > 2)
        return R4D_NO(RAD_E_UNSUPPORTED);
    const long long kslots = rad_kvf_bytes(kf, Dm);
    for (int i = 0; i < 7; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    long long q_rows = 0;
    const long long q_ld = r4d_rows_pitch(&q, H * Dm, &q_rows);
    if (kslots < 1 || (kslots % ratio) != 0 || !std::isfinite(wscale) ||
        q_ld < H * Dm || q_rows < 1 ||
        w.rank != 2 || w.shape[0] != q_rows || w.shape[1] != H ||
        kc.rank != 4 || kc.shape[0] < 1 || kc.shape[1] != 1 || kc.shape[2] < ratio ||
        kc.shape[3] * ratio != kslots || (kc.shape[2] % ratio) != 0 ||
        !r4d_contig(&kc) || bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 ||
        r4d_numel(&pos) < q_rows || r4d_numel(&cu) < 2 ||
        sc.rank != 2 || sc.shape[0] < 1 || sc.shape[0] > 48 ||
        (part < 0 && sc.shape[0] != q_rows) || sc.shape[1] < 1 ||
        (keep && (block < 1 || block > INT_MAX || keep->rank != 2 ||
                  keep->shape[0] != sc.shape[0] ||
                  keep->shape[1] != sp_keep_words(sc.shape[1], block))))
        return R4D_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_BF16 || w.dtype != RAD_BF16 || kc.dtype != RAD_F8E4M3 ||
        bt.dtype != RAD_I32 || pos.dtype != RAD_I32 || cu.dtype != RAD_I32 || sc.dtype != RAD_F32 ||
        (keep && keep->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long ps = sp_lin_stride(pos), cs = sp_lin_stride(cu);
    if (ps < 0 || cs < 0 || (q_ld & 1) || !r4d_aligned(q.data, 4) ||
        !r4d_aligned(kc.data, 16) || sc.shape[1] > INT_MAX / 2 || r4d_numel(&cu) - 1 > INT_MAX ||
        bt.shape[1] > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);

    const long row0 = part > 0 ? (long)part * (long)sc.shape[0] : 0;
    const long Mv = row0 < (long)q_rows
                        ? ((long)q_rows - row0 < (long)sc.shape[0] ? (long)q_rows - row0
                                                                   : (long)sc.shape[0])
                        : 0;
    const long r0 = Mv > 0 ? row0 : 0;

    SpScoreArgs s{};
    s.q      = (const uint16_t*)q.data + r0 * (long)q_ld;
    s.w      = (const uint16_t*)w.data + r0 * (long)w.stride[0];
    s.kc     = (const unsigned char*)kc.data;
    s.bt     = (const int*)bt.data;
    s.pos    = (const int*)pos.data + r0 * ps;
    s.cu     = (const int*)cu.data;
    s.keep   = keep ? (const int*)keep->data : nullptr;
    s.sc     = (float*)sc.data;
    s.row0   = row0;
    s.qr     = (long)q_ld;
    s.wr     = (long)w.stride[0];
    s.wc     = (long)w.stride[1];
    s.btr    = (long)bt.stride[0];
    s.btc    = (long)bt.stride[1];
    s.nblk   = (long)kc.shape[0];
    s.ps     = ps;
    s.cs     = cs;
    s.kr     = keep ? (long)keep->stride[0] : 0;
    s.kcs    = keep ? (long)keep->stride[1] : 0;
    s.sr     = (long)sc.stride[0];
    s.scs    = (long)sc.stride[1];
    s.nbt    = (int)bt.shape[1];
    s.S      = (int)(r4d_numel(&cu) - 1);
    s.M      = (int)sc.shape[0];
    s.Mv     = (int)Mv;
    s.C      = (int)sc.shape[1];
    s.ratio  = (int)ratio;
    s.cbs    = (int)kc.shape[2];
    s.slot   = (int)(kslots / ratio);
    s.block  = keep ? (int)block : 1;
    s.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)s.block) s.bshift = sh;
    s.wscale = wscale;

    const int n_cb = (s.C + 63) / 64;
    const long long grid_blocks = (long long)n_cb * (long long)s.M;
    if (grid_blocks <= 0 || grid_blocks > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    s.n_cb = n_cb;
    const dim3 grid((unsigned)grid_blocks);
    constexpr unsigned lds = 32u * 64u * (unsigned)sizeof(float);
    /* 256 threads = 8 waves/block -> <= 48 blocks stays within 384-wave chain_room() budget
     * (lifted when RADIANCE_CHAIN_UNBOUNDED=1). */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(s.M) &&
                       (r4d_ds41_chain_unbounded() || grid_blocks <= 48LL);
    const bool alq = (s.qr % 8) == 0 && r4d_aligned(s.q, 16);
    if (alq)
        return R4D_CH_EMIT(chain, stream, (ds41_index_score_fp8_fast_kernel<true, CH>),
                           grid, dim3(256), lds, s);
    return R4D_CH_EMIT(chain, stream, (ds41_index_score_fp8_fast_kernel<false, CH>),
                       grid, dim3(256), lds, s);
}

extern "C" int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long long M = r4d_geti_or(a, "M", 0);
    const long long C = r4d_geti_or(a, "width", 0);
    const long long K = r4d_geti_or(a, "topk", 0);
    if (M < 1 || M > 48 || C <= kSpChunk || K < 1) return 0;
    return sp_topk_split_bytes(M, C, K);
}

extern "C" int r4d_rad_ds41_index_topk_512(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4 || !a->t) return R4D_NO(RAD_E_INVAL);
    const RadTensor &sc = a->t[0], &pos = a->t[2], &sel = a->t[3];
    const RadTensor* keep = a->t[1].data ? &a->t[1] : nullptr;
    const long long topk  = r4d_geti_or(a, "topk", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    const long long block = r4d_geti_or(a, "block", 0);
    if (topk != 512 || ratio < 1 || ratio > 2) return R4D_NO(RAD_E_UNSUPPORTED);
    if (!sc.data || !pos.data || !sel.data || sc.rank != 2 || sc.shape[0] < 1 || sc.shape[0] > 48 ||
        r4d_numel(&pos) < sc.shape[0] || sel.rank != 2 || sel.shape[0] != sc.shape[0] ||
        sel.shape[1] != topk ||
        (keep && (block < 1 || block > INT_MAX || keep->rank != 2 || keep->shape[0] != sc.shape[0] ||
                  keep->shape[1] != sp_keep_words(sc.shape[1], block))))
        return R4D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || sel.dtype != RAD_I32 ||
        (keep && keep->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long ps = sp_lin_stride(pos);
    if (ps < 0 || sc.shape[1] < 0 || sc.shape[1] > INT_MAX / 2) return R4D_NO(RAD_E_SHAPE);

    SpTopkArgs t{};
    t.sc     = (const float*)sc.data;
    t.keep   = keep ? (const int*)keep->data : nullptr;
    t.pos    = (const int*)pos.data;
    t.sel    = (int*)sel.data;
    t.sr     = (long)sc.stride[0];
    t.scs    = (long)sc.stride[1];
    t.kr     = keep ? (long)keep->stride[0] : 0;
    t.kcs    = keep ? (long)keep->stride[1] : 0;
    t.ps     = ps;
    t.selr   = (long)sel.stride[0];
    t.selc   = (long)sel.stride[1];
    t.M      = (int)sc.shape[0];
    t.C      = (int)sc.shape[1];
    t.K      = 512;
    t.ratio  = (int)ratio;
    t.block  = keep ? (int)block : 1;
    t.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)t.block) t.bshift = sh;

    const bool want_chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(t.M);
    const bool unb = want_chain && r4d_ds41_chain_unbounded();
    /* Each topk block uses 1024 threads (32 waves). Gate chaining at <= 12 blocks (384 waves) so
     * AQL chain_room() actually drops barriers on 64-CU gfx1201 (lifted when
     * RADIANCE_CHAIN_UNBOUNDED=1). */
    const bool chain_1s = want_chain && (unb || t.M <= 12);
    if (t.C > 2048 && t.C <= kSpChunk) {
        SpSplitArgs sp{ t, nullptr, nullptr, 1, kSpChunk };
        return R4D_CH_EMIT(chain_1s, stream, (ds41_topk_select_512_kernel<1024, 4, 0, CH>),
                           dim3((unsigned)t.M), dim3(1024), 0, sp);
    }

    const int64_t need = sp_topk_split_bytes(t.M, t.C, t.K);
    if (need > 0 && a->scratch && a->scratch_bytes >= need && r4d_aligned(a->scratch, 8)) {
        SpSplitArgs sp{};
        sp.t     = t;
        sp.chunk = kSpChunk;
        sp.nch   = (t.C + kSpChunk - 1) / kSpChunk;
        sp.cand  = (unsigned long long*)a->scratch;
        sp.cnt   = (int*)((unsigned char*)a->scratch + (int64_t)t.M * sp.nch * t.K * 8);
        const long long g1_blocks = (long long)sp.nch * (long long)t.M;
        if (g1_blocks <= 0 || g1_blocks > INT_MAX) return R4D_NO(RAD_E_SHAPE);
        const bool chain_2s = want_chain && (unb || ((long long)(sp.nch + 1) * (long long)t.M <= 12LL));
        const dim3 g1((unsigned)g1_blocks);
        const int rc = R4D_CH_EMIT(chain_2s, stream, (ds41_topk_select_512_kernel<1024, 4, 1, CH>),
                                   g1, dim3(1024), 0, sp);
        if (rc != RAD_OK) return rc;
        if (sp.nch <= 16) {
            const dim3 g2((unsigned)t.M);
            return R4D_CH_EMIT(chain_2s, stream, (ds41_topk_select_512_kernel<1024, 4, 2, CH>),
                               g2, dim3(1024), 0, sp);
        }
        const dim3 g2((unsigned)t.M);
        return R4D_CH_EMIT(chain_2s, stream, (ds41_topk_split2_kernel<CH>),
                           g2, dim3(kSpSelThr), 0, sp);
    }

    return R4D_CH_EMIT(chain_1s, stream, (ds41_topk_single_kernel<CH>),
                       dim3((unsigned)t.M), dim3(kSpSelThr), 0, t);
}
