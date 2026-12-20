// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_gemm_i8a8_nemo.hip -- Chained paired 2-tile-per-wave K-parallel int8 WMMA decode GEMMs
 * (gfx1201, dtype = "i8a8h", group = 128, M = 1..32) staying inside v2.11.0 chain_room
 * (blocks <= 96 < 128, waves <= 320 < 384, LDS <= 6 KiB < 32 KiB):
 *
 *   - fc2 / ffn_latent_out (N = 3072, K = 384, ngrp = 3, NP = 1, KW = 3, 96x3 = 288 waves).
 *   - gdp_out (N = 3072, K = 768, ngrp = 6, NP = 1, KW = 3, 96x3 = 288 waves).
 *   - Extended N >= 2048 shapes (M = 1..8, RADIANCE_NEMO_I8KPAR2_EXT=0 disables for isolated A/B;
 *     capped at M <= 8 so c=8 M = 17..32 stays on stock libr4d):
 *     * p1: N 2048..3072 (% 32), K 1024..12288 (% 128), NP = 1 (32 rows/blk, KW = 4 or 3).
 *       Covers TP2 shared.up (2048x3072), sdsa.qkv (2560x3072), sdsa.wo/shared.down (3072x2048),
 *       dense.down/eh_proj (3072x6144), sharded eh_proj (3072x3072), and TP4/TP1 N=3072 shapes.
 *     * p2: N 4096..6144 (% 64), K 1024..12288 (% 128), NP = 2 (64 rows/blk, KW = 4 or 3).
 *       Covers TP2 dense.up (6144x3072), TP1 shared.up (4096x3072), TP1 sdsa.qkv/TP4 gdp_in (4608x3072).
 *     * p3: N 6240..9216 (% 96), K 1024..12288 (% 128), NP = 3 (96 rows/blk, KW = 3).
 *       Covers TP2 gdp_in (9216x3072, 96x3 = 288 waves).
 *     * p4: N 9344..12288 (% 128), K 1024..12288 (% 128), NP = 4 (128 rows/blk, KW = 3).
 *       Covers TP1 dense.up (12288x3072, 96x3 = 288 waves).
 *
 * Weight layout tags ("r4d.i8h.w.frag64" and "r4d.i8.s.t16") match stock libr4d byte-for-byte so
 * decode (M <= 32) and prefill (M > 32, stock gemm_i8a8_tiled) share one weight allocation.
 */

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kWave       = 32u;
constexpr uint32_t kBlock      = 128u;
constexpr uint32_t kSuperK     = 64u;
constexpr uint32_t kTileBytes  = 1024u;
constexpr uint32_t kLaneBytes  = 32u;
constexpr int      kRbBias     = 0x4B400000;
constexpr float    kRbBiasF    = 12582912.0f;

typedef int      i2v         __attribute__((ext_vector_type(2)));
typedef int      i8v         __attribute__((ext_vector_type(8)));
typedef float    f8v         __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4_a8    __attribute__((ext_vector_type(4), aligned(8)));

struct Stage8 {
    r4d_u32x4 v;
    r4d_u32x4 w;
};

__device__ __forceinline__ f8v mma_i8(i2v a, i2v b, f8v c) {
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                       true, a, true, b, __builtin_bit_cast(i8v, c), false));
}

__device__ __forceinline__ f8v acc_zero() {
    f8v z;
#pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = 0.0f;
    return z;
}

__device__ __forceinline__ f8v rb_bias_init() {
    i8v b;
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = kRbBias;
    return __builtin_bit_cast(f8v, b);
}

__device__ __forceinline__ uint32_t frag_c(uint32_t lane) {
    return lane & 15u;
}

__device__ __forceinline__ uint32_t acc_row(uint32_t lane, uint32_t j) {
    return (lane >> 4) * 8u + j;
}

__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint32_t lo = (t == 0u) ? s.v[0] : (t == 1u) ? s.v[2] : (t == 2u) ? s.w[0] : s.w[2];
    const uint32_t hi = (t == 0u) ? s.v[1] : (t == 1u) ? s.v[3] : (t == 2u) ? s.w[1] : s.w[3];
    i2v f;
    f[0] = (int)lo;
    f[1] = (int)hi;
    return f;
}

__device__ __forceinline__ void kpar_unpack_b(const r4d_u32x4 (&v)[4], uint32_t h, i2v (&bf)[8]) {
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t s0 = h ? v[p][0] : v[p][2];
        const uint32_t s1 = h ? v[p][1] : v[p][3];
        const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
        const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
        bf[2u * p][0]      = (int)(h ? r0 : v[p][0]);
        bf[2u * p][1]      = (int)(h ? r1 : v[p][1]);
        bf[2u * p + 1u][0] = (int)(h ? v[p][2] : r0);
        bf[2u * p + 1u][1] = (int)(h ? v[p][3] : r1);
    }
}

template <bool INIT>
__device__ __forceinline__ void kpar_fold_128(f8v& dst, const f8v& raw, const r4d_u32x4& q,
                                              float as) {
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const float s0 = __uint_as_float(q[t] << 16) * as;
        const float s1 = __uint_as_float(q[t] & 0xFFFF0000u) * as;
        const float r0 = raw[2u * t] - kRbBiasF;
        const float r1 = raw[2u * t + 1u] - kRbBiasF;
        dst[2u * t]      = __builtin_fmaf(r0, s0, INIT ? 0.0f : dst[2u * t]);
        dst[2u * t + 1u] = __builtin_fmaf(r1, s1, INIT ? 0.0f : dst[2u * t + 1u]);
    }
}

/* Paired 2-tile-per-wave K-parallel accumulation (KW = 3, group = 128, K = 384 or 768). */
template <uint32_t KW, uint32_t NT, bool SINGLE>
__device__ __forceinline__ void nemo_kpar2_accum(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t*  __restrict__ Bp, const float*    __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt0, uint32_t kw_id, uint32_t lane,
    f8v (&out0)[NT], f8v (&out1)[NT])
{
    const uint32_t ngrp   = cols / kBlock;
    const uint32_t ksuper = cols / kSuperK;
    const uint32_t col    = frag_c(lane);
    const uint32_t h      = lane >> 4;
    const uint32_t aoff   = lane * kLaneBytes;
    const uint32_t saoff  = acc_row(lane, 0) * (uint32_t)sizeof(uint16_t);

    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j]  = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld;
    }

    const uint8_t*  const abase0  = Ap + (size_t)rt0 * ksuper * kTileBytes;
    const uint8_t*  const abase1  = abase0 + (size_t)ksuper * kTileBytes;
    const uint16_t* const sabase0 = Sa + (size_t)rt0 * ngrp * 16u;
    const uint16_t* const sabase1 = sabase0 + (size_t)ngrp * 16u;

    auto aload = [&](const uint8_t* abase, uint32_t u, Stage8 (&a)[2]) {
        const uint8_t* const base = abase + (size_t)(2u * u) * kTileBytes;
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint8_t* const src = base + (size_t)p * kTileBytes + aoff;
            a[p].v = __builtin_nontemporal_load((const r4d_u32x4*)src);
            a[p].w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));
        }
    };
    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const u32x4_a8 ld = *(const u32x4_a8*)(base + xoff[j] + p * 32u);
            b[p] = r4d_u32x4{ ld[0], ld[1], ld[2], ld[3] };
        }
    };
    auto saload = [&](const uint16_t* sabase, uint32_t g) -> r4d_u32x4 {
        const uint8_t* const sa_g = (const uint8_t*)(sabase + (size_t)g * 16u);
        return *(const r4d_u32x4*)(sa_g + saoff);
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j)
            as[j] = Sb[(size_t)xsoff[j] + g];
    };

    if constexpr (SINGLE) {
        constexpr uint32_t kBQ = NT > 1u ? 2u : 1u;
        Stage8 a0[2], a1[2];
        r4d_u32x4 bq[kBQ][4];
        float asc[NT];
        aload(abase0, kw_id, a0);
        const r4d_u32x4 q0 = saload(sabase0, kw_id);
        aload(abase1, kw_id, a1);
        const r4d_u32x4 q1 = saload(sabase1, kw_id);
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asc);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, kw_id, bq[(j + 1u) & 1u]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[j & 1u], h, bf);
            f8v r0 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(a0[ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<true>(out0[j], r0, q0, asc[j]);
            f8v r1 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r1 = mma_i8(frag_of(a1[ks >> 2], ks & 3u), bf[ks], r1);
            kpar_fold_128<true>(out1[j], r1, q1, asc[j]);
        }
        return;
    }

#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        out0[j] = acc_zero();
        out1[j] = acc_zero();
    }

    /* ngrp == 6, KW == 3: exact 2 groups per wave (kw_id and kw_id + 3). */
    Stage8 abuf[2][2];
    r4d_u32x4 bq[2][4];
    r4d_u32x4 qbuf[2];
    float asbuf[2][NT];
    aload(abase0, kw_id, abuf[0]);
    qbuf[0] = saload(sabase0, kw_id);
    bload(0u, kw_id, bq[0]);
    sbload(kw_id, asbuf[0]);
    aload(abase1, kw_id, abuf[1]);
    qbuf[1] = saload(sabase1, kw_id);

    auto step2 = [&](auto par_c, uint32_t g, uint32_t gn, auto has_next_c) {
        constexpr uint32_t P = decltype(par_c)::value;
        constexpr uint32_t PN = P ^ 1u;
        constexpr bool kHasNext = decltype(has_next_c)::value;
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t bj = (P * NT + j) & 1u;
            const uint32_t bjn = bj ^ 1u;
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, g, bq[bjn]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[bj], h, bf);
            f8v r0 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(abuf[0][ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<false>(out0[j], r0, qbuf[0], asbuf[P][j]);
            if constexpr (kHasNext) {
                if (j + 1u == NT) {
                    aload(abase0, gn, abuf[0]);
                    qbuf[0] = saload(sabase0, gn);
                    bload(0u, gn, bq[bjn]);
                    sbload(gn, asbuf[PN]);
                }
            }
            f8v r1 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r1 = mma_i8(frag_of(abuf[1][ks >> 2], ks & 3u), bf[ks], r1);
            kpar_fold_128<false>(out1[j], r1, qbuf[1], asbuf[P][j]);
            if constexpr (kHasNext) {
                if (j + 1u == NT) {
                    aload(abase1, gn, abuf[1]);
                    qbuf[1] = saload(sabase1, gn);
                }
            }
        }
    };

    step2(std::integral_constant<uint32_t, 0u>{}, kw_id, kw_id + KW, std::true_type{});
    step2(std::integral_constant<uint32_t, 1u>{}, kw_id + KW, kw_id + 2u * KW, std::false_type{});
}

template <uint32_t KW, uint32_t NT, bool SINGLE, class CH>
__global__ __launch_bounds__(KW * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ C,
    uint32_t rows, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld)
{
    static_assert(KW == 3u, "nemo_gemm_i8_kpar2_kernel specialized for KW == 3");
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float4 s_red[KW - 1u][2][2][kWave];

    const uint32_t bx   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t rt0  = bx * 2u;

    f8v out0[NT], out1[NT];
    nemo_kpar2_accum<KW, NT, SINGLE>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                     rt0, wave, lane, out0, out1);

    const uint32_t col    = frag_c(lane);
    const uint32_t r0base = rt0 * 16u + acc_row(lane, 0);

#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        if (wave != 0u) {
            s_red[wave - 1u][0][0][lane] =
                make_float4(out0[j][0], out0[j][1], out0[j][2], out0[j][3]);
            s_red[wave - 1u][0][1][lane] =
                make_float4(out0[j][4], out0[j][5], out0[j][6], out0[j][7]);
        }
        if (wave != 1u) {
            const uint32_t slot = (wave == 0u) ? 0u : 1u;
            s_red[slot][1][0][lane] =
                make_float4(out1[j][0], out1[j][1], out1[j][2], out1[j][3]);
            s_red[slot][1][1][lane] =
                make_float4(out1[j][4], out1[j][5], out1[j][6], out1[j][7]);
        }
        lds_barrier();

        if (wave < 2u) {
            const f8v mine = (wave == 0u) ? out0[j] : out1[j];
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = s_red[slot][wave][0][lane];
                    v1 = s_red[slot][wave][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = j * 16u + col;
            if (tok < M) {
                *(uint4*)(C + (size_t)tok * rows + r0base + wave * 16u) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
            }
        }
        if (j + 1u < NT) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Generic double-buffered paired 2-tile-per-wave K-parallel accumulation (KW in {3, 4},
 * ngrp = K / 128 >= 8). Uses compile-time ping-pong parity so bq and asbuf stay in VGPRs. */
template <uint32_t KW, uint32_t NT>
__device__ __forceinline__ void nemo_kpar2_gen_accum(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t*  __restrict__ Bp, const float*    __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt0, uint32_t kw_id, uint32_t lane,
    f8v (&out0)[NT], f8v (&out1)[NT])
{
    const uint32_t ngrp   = cols / kBlock;
    const uint32_t ksuper = cols / kSuperK;
    const uint32_t col    = frag_c(lane);
    const uint32_t h      = lane >> 4;
    const uint32_t aoff   = lane * kLaneBytes;
    const uint32_t saoff  = acc_row(lane, 0) * (uint32_t)sizeof(uint16_t);

    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j]  = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld;
    }

    const uint8_t*  const abase0  = Ap + (size_t)rt0 * ksuper * kTileBytes;
    const uint8_t*  const abase1  = abase0 + (size_t)ksuper * kTileBytes;
    const uint16_t* const sabase0 = Sa + (size_t)rt0 * ngrp * 16u;
    const uint16_t* const sabase1 = sabase0 + (size_t)ngrp * 16u;

    auto aload = [&](const uint8_t* abase, uint32_t u, Stage8 (&a)[2]) {
        const uint8_t* const base = abase + (size_t)(2u * u) * kTileBytes;
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint8_t* const src = base + (size_t)p * kTileBytes + aoff;
            a[p].v = __builtin_nontemporal_load((const r4d_u32x4*)src);
            a[p].w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));
        }
    };
    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const u32x4_a8 ld = *(const u32x4_a8*)(base + xoff[j] + p * 32u);
            b[p] = r4d_u32x4{ ld[0], ld[1], ld[2], ld[3] };
        }
    };
    auto saload = [&](const uint16_t* sabase, uint32_t g) -> r4d_u32x4 {
        const uint8_t* const sa_g = (const uint8_t*)(sabase + (size_t)g * 16u);
        return *(const r4d_u32x4*)(sa_g + saoff);
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j)
            as[j] = Sb[(size_t)xsoff[j] + g];
    };

#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        out0[j] = acc_zero();
        out1[j] = acc_zero();
    }

    Stage8 abuf[2][2];
    r4d_u32x4 bq[2][4];
    r4d_u32x4 qbuf[2];
    float asbuf[2][NT];
    aload(abase0, kw_id, abuf[0]);
    qbuf[0] = saload(sabase0, kw_id);
    bload(0u, kw_id, bq[0]);
    sbload(kw_id, asbuf[0]);
    aload(abase1, kw_id, abuf[1]);
    qbuf[1] = saload(sabase1, kw_id);

    auto step_g = [&](auto par_c, uint32_t g, uint32_t gn, bool has_next) {
        constexpr uint32_t P  = decltype(par_c)::value;
        constexpr uint32_t PN = P ^ 1u;
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t bj  = (P * NT + j) & 1u;
            const uint32_t bjn = bj ^ 1u;
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, g, bq[bjn]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[bj], h, bf);
            f8v r0 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(abuf[0][ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<false>(out0[j], r0, qbuf[0], asbuf[P][j]);
            if (has_next && j + 1u == NT) {
                aload(abase0, gn, abuf[0]);
                qbuf[0] = saload(sabase0, gn);
                bload(0u, gn, bq[bjn]);
                sbload(gn, asbuf[PN]);
            }
            f8v r1 = rb_bias_init();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r1 = mma_i8(frag_of(abuf[1][ks >> 2], ks & 3u), bf[ks], r1);
            kpar_fold_128<false>(out1[j], r1, qbuf[1], asbuf[P][j]);
            if (has_next && j + 1u == NT) {
                aload(abase1, gn, abuf[1]);
                qbuf[1] = saload(sabase1, gn);
            }
        }
    };

    uint32_t g = kw_id;
    while (g < ngrp) {
        const uint32_t g1 = g + KW;
        step_g(std::integral_constant<uint32_t, 0u>{}, g, g1, g1 < ngrp);
        if (g1 >= ngrp) break;
        const uint32_t g2 = g1 + KW;
        step_g(std::integral_constant<uint32_t, 1u>{}, g1, g2, g2 < ngrp);
        g = g2;
    }
}

/* Extended chain_room-compliant paired K-parallel kernel: processes NP sequential 32-row pairs
 * per block (grid <= 96 < 128, waves <= 320 < 384, LDS <= 6 KiB) with identical VGPR pressure. */
template <uint32_t KW, uint32_t NT, uint32_t NP, class CH>
__global__ __launch_bounds__(KW * kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void nemo_gemm_i8_kpar2_ext_kernel(
    const uint8_t*  __restrict__ Ap,
    const uint16_t* __restrict__ Sa,
    const int8_t*   __restrict__ Bp,
    const float*    __restrict__ Sb,
    uint16_t*       __restrict__ C,
    uint32_t rows, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld)
{
    static_assert(KW == 3u || KW == 4u, "nemo_gemm_i8_kpar2_ext_kernel supports KW in {3, 4}");
    static_assert(NP >= 1u && NP <= 4u, "nemo_gemm_i8_kpar2_ext_kernel supports NP in {1, 2, 3, 4}");
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float4 s_red[KW - 1u][2][2][kWave];

    const uint32_t bx   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t col  = frag_c(lane);
    const uint32_t arow = acc_row(lane, 0);

#pragma unroll 1
    for (uint32_t pi = 0u; pi < NP; ++pi) {
        const uint32_t rt0 = (bx * NP + pi) * 2u;
        f8v out0[NT], out1[NT];
        nemo_kpar2_gen_accum<KW, NT>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld,
                                     rt0, wave, lane, out0, out1);
        const uint32_t r0base = rt0 * 16u + arow;

#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if (wave != 0u) {
                s_red[wave - 1u][0][0][lane] =
                    make_float4(out0[j][0], out0[j][1], out0[j][2], out0[j][3]);
                s_red[wave - 1u][0][1][lane] =
                    make_float4(out0[j][4], out0[j][5], out0[j][6], out0[j][7]);
            }
            if (wave != 1u) {
                const uint32_t slot = (wave == 0u) ? 0u : (wave - 1u);
                s_red[slot][1][0][lane] =
                    make_float4(out1[j][0], out1[j][1], out1[j][2], out1[j][3]);
                s_red[slot][1][1][lane] =
                    make_float4(out1[j][4], out1[j][5], out1[j][6], out1[j][7]);
            }
            lds_barrier();

            if (wave < 2u) {
                const f8v mine = (wave == 0u) ? out0[j] : out1[j];
                float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (uint32_t w = 0u; w < KW; ++w) {
                    float4 v0, v1;
                    if (w == wave) {
                        v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                        v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                    } else {
                        const uint32_t slot = (w < wave) ? w : (w - 1u);
                        v0 = s_red[slot][wave][0][lane];
                        v1 = s_red[slot][wave][1][lane];
                    }
                    a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                    a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                }
                const uint32_t tok = j * 16u + col;
                if (tok < M) {
                    *(uint4*)(C + (size_t)tok * rows + r0base + wave * 16u) =
                        make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                                   bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
                }
            }
            if (j + 1u < NT || pi + 1u < NP) lds_barrier();
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_gemm_i8a8_kpar2(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const long long w_rb = r4d_geti_or(a, "w_rb", 0);
    if (r4d_geti_or(a, "pb1", 0) > 0 || r4d_geti_or(a, "pb2", 0) > 0 ||
        (w_rb != 0 && w_rb != 1))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* at = r4d_opt(a, 0);
    const RadTensor* as = r4d_opt(a, 1);
    const RadTensor* wt = r4d_opt(a, 2);
    const RadTensor* ws = r4d_opt(a, 3);
    const RadTensor* yt = r4d_opt(a, 4);
    if (!at || !as || !wt || !ws || !yt ||
        !at->data || !as->data || !wt->data || !ws->data || !yt->data)
        return R4D_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 ||
        wt->dtype != RAD_I8 || ws->dtype != RAD_BF16 || yt->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);

    const char* dt = r4d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long grp = r4d_geti_or(a, "group", 128);
    if (grp != 128) return R4D_NO(RAD_E_SHAPE);

    if (wt->rank != 2 || ws->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long N = r4d_geti_or(a, "N", (long long)wt->shape[0]);
    const long long K = r4d_geti_or(a, "K", (long long)wt->shape[1]);
    static const bool allow_ext = [] {
        const char* e = std::getenv("RADIANCE_NEMO_I8KPAR2_EXT");
        return !(e && e[0] == '0' && !e[1]);
    }();
    int np = 0, kw = 0, grid_n = 0;
    if (!r4d_nemo_i8_kpar2_pick(N, K, allow_ext ? 1 : 0, &np, &kw, &grid_n) ||
        (long long)wt->shape[0] != N || (long long)wt->shape[1] != K)
        return R4D_NO(RAD_E_SHAPE);
    const long long nkb = K / 128;
    if ((long long)ws->shape[0] != N || (long long)ws->shape[1] != nkb)
        return R4D_NO(RAD_E_SHAPE);

    long long ar = 0, asr = 0, yr = 0;
    const long long ap  = r4d_rows_pitch_ge(at, K, &ar);
    const long long asp = r4d_rows_pitch_ge(as, nkb, &asr);
    const long long yp  = r4d_rows_pitch_ge(yt, N, &yr);
    if (ap < K || asp < nkb || yp < N || ap > 0xffffffffLL || asp > 0xffffffffLL ||
        yp > 0xffffffffLL || ar < 1 || asr < 1 || yr < 1)
        return R4D_NO(RAD_E_STRIDE);

    const long long M = std::min<long long>(yr, r4d_geti_or(a, "M", yr));
    if (M < 1 || M > 32 || ar < M || asr < M) return R4D_NO(RAD_E_SHAPE);
    if (M > 8 && !(N == 3072 && (K == 384 || K == 768)))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(at->data, 8) || (ap & 7) || !r4d_aligned(wt->data, 16) ||
        !r4d_aligned(ws->data, 16) || !r4d_aligned(yt->data, 16) || (yp & 7))
        return R4D_NO(RAD_E_ALIGN);

    static const bool allow_chain = [] {
        const char* e = std::getenv("RADIANCE_NEMO_I8KPAR2_CHAIN");
        return !(e && e[0] == '0' && !e[1]);
    }();
    const bool ch = allow_chain && (r4d_geti_or(a, "chain", 0) != 0);
    const uint32_t nt = (M <= 16) ? 1u : 2u;
    const dim3 grid((uint32_t)grid_n);
    const dim3 blk((uint32_t)kw * kWave);
    const hipStream_t st = (hipStream_t)stream;

#define NEMO_I8K2_EMIT(NT_, SG_, CH_)                                                            \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_kernel<3u, NT_, SG_, CH_>), grid, blk, 0,                   \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data, (uint16_t*)yt->data,               \
             (uint32_t)yp, (uint32_t)K, (uint32_t)M, (uint32_t)ap, (uint32_t)asp)
#define NEMO_I8K2_EXT_EMIT(KW_, NT_, NP_, CH_)                                                   \
    R4D_EMIT(st, (nemo_gemm_i8_kpar2_ext_kernel<KW_, NT_, NP_, CH_>), grid, blk, 0,              \
             (const uint8_t*)wt->data, (const uint16_t*)ws->data,                                \
             (const int8_t*)at->data, (const float*)as->data, (uint16_t*)yt->data,               \
             (uint32_t)yp, (uint32_t)K, (uint32_t)M, (uint32_t)ap, (uint32_t)asp)
#define NEMO_I8K2_EXT_NT(KW_, NP_)                                                               \
    do {                                                                                         \
        if (nt == 1u) return ch ? NEMO_I8K2_EXT_EMIT(KW_, 1u, NP_, r4dchain)                     \
                                : NEMO_I8K2_EXT_EMIT(KW_, 1u, NP_, R4dUnchained);                \
        return ch ? NEMO_I8K2_EXT_EMIT(KW_, 2u, NP_, r4dchain)                                   \
                  : NEMO_I8K2_EXT_EMIT(KW_, 2u, NP_, R4dUnchained);                              \
    } while (0)

    if (N == 3072 && K == 384) {
        if (nt == 1u) return ch ? NEMO_I8K2_EMIT(1u, true,  r4dchain) : NEMO_I8K2_EMIT(1u, true,  R4dUnchained);
        return ch ? NEMO_I8K2_EMIT(2u, true,  r4dchain) : NEMO_I8K2_EMIT(2u, true,  R4dUnchained);
    }
    if (N == 3072 && K == 768) {
        if (nt == 1u) return ch ? NEMO_I8K2_EMIT(1u, false, r4dchain) : NEMO_I8K2_EMIT(1u, false, R4dUnchained);
        return ch ? NEMO_I8K2_EMIT(2u, false, r4dchain) : NEMO_I8K2_EMIT(2u, false, R4dUnchained);
    }
    if (kw == 4) {
        if (np == 1) NEMO_I8K2_EXT_NT(4u, 1u);
        if (np == 2) NEMO_I8K2_EXT_NT(4u, 2u);
    } else {
        if (np == 1) NEMO_I8K2_EXT_NT(3u, 1u);
        if (np == 2) NEMO_I8K2_EXT_NT(3u, 2u);
        if (np == 3) NEMO_I8K2_EXT_NT(3u, 3u);
        if (np == 4) NEMO_I8K2_EXT_NT(3u, 4u);
    }
    return R4D_NO(RAD_E_SHAPE);
#undef NEMO_I8K2_EXT_NT
#undef NEMO_I8K2_EXT_EMIT
#undef NEMO_I8K2_EMIT
}
