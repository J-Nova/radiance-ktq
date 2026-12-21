// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ggml_wmma.hip (v2.10.1), modified for KTQ.
/* r4d_ds41_ggml_pair.hip -- chained Q8_0 paired BF16-WMMA GEMM (`gemm_nt_ggml_pair`) on gfx12xx.
 * Fuses DeepSeek-V4.1's `q_a` (N=1536) and `kv_g` (N2=512) into a single chained launch per layer
 * across all 40 trunk layers and 3 DSpark stages (43 launches saved per step, bit-identical to two
 * separate stock q8w_kernel calls). */

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

typedef unsigned u4a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef unsigned u4v  __attribute__((ext_vector_type(4)));
typedef float    v4f  __attribute__((ext_vector_type(4)));
typedef float    v4fa4 __attribute__((ext_vector_type(4), aligned(4)));
constexpr int kPairWaves = 8;

__device__ __forceinline__ unsigned pair_swap16(unsigned v) {
    return (unsigned)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210, (int)0xfedcba98,
                                                  false, false);
}

__device__ __forceinline__ float pair_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sub = __uint_as_float(__float_as_uint((float)m * 0x1p-24f) | s);
    const uint32_t nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13))
                                   : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : __uint_as_float(nb);
}

__device__ __forceinline__ unsigned pair_bf_pair(unsigned u, int i) {
    const float f0 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i)) - 8388736.0f;
    const float f1 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i + 1)) - 8388736.0f;
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}

__device__ __forceinline__ v4f pair_dec8_q8(unsigned lo, unsigned hi) {
    lo ^= 0x80808080u;
    hi ^= 0x80808080u;
    u4v o;
    o.x = pair_bf_pair(lo, 0);
    o.y = pair_bf_pair(lo, 2);
    o.z = pair_bf_pair(hi, 0);
    o.w = pair_bf_pair(hi, 2);
    return __builtin_bit_cast(v4f, o);
}

template <int MR, class CH>
__global__ __launch_bounds__(kPairWaves * 32) void q8w_pair_kernel(
    const uint8_t* __restrict__ WA, const uint8_t* __restrict__ WB,
    const __hip_bfloat16* __restrict__ x_all, long x_ld,
    __hip_bfloat16* __restrict__ ya_all, long ya_ld,
    __hip_bfloat16* __restrict__ yb_all, long yb_ld,
    int M_total, int na_tiles, int n_tiles, int total_tiles, int K) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float sP[kPairWaves][16][16];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int c = lane & 15, h = lane >> 4;
    const int nq = K >> 7;
    const v8f zero = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const uint32_t u_total_tiles = (uint32_t)total_tiles;
    const uint32_t u_n_tiles     = (uint32_t)n_tiles;
    const uint32_t u_na_tiles    = (uint32_t)na_tiles;
    const uint32_t u_M_total     = (uint32_t)M_total;
    for (uint32_t t = blockIdx.x; t < u_total_tiles; t += gridDim.x) {
        const uint32_t by = t / u_n_tiles;
        const uint32_t bx = t - by * u_n_tiles;
        const bool is_b = bx >= u_na_tiles;
        const uint32_t tile = is_b ? (bx - u_na_tiles) : bx;
        const uint32_t n = tile * 16u + (uint32_t)c;
        const uint32_t m0 = by * 16u;
        const int Mp = (u_M_total - m0 < 16u) ? (int)(u_M_total - m0) : 16;
        const __hip_bfloat16* __restrict__ x = x_all + (size_t)m0 * (size_t)x_ld;
        const uint8_t* __restrict__ W = is_b ? WB : WA;
        __hip_bfloat16* __restrict__ y = is_b ? (yb_all + (size_t)m0 * (size_t)yb_ld)
                                              : (ya_all + (size_t)m0 * (size_t)ya_ld);
        const long y_ld = is_b ? yb_ld : ya_ld;
        const uint8_t* __restrict__ row = W + (size_t)n * (size_t)(K >> 5) * 34u + 68 * h;

        v8f acc;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

        u4a4 D0 = {}, D1 = {}, D2 = {}, D3 = {};
        unsigned D4 = 0u;
#define DS41_Q8P_LOAD(q)                                                                           \
    do {                                                                                           \
        const uint8_t* p_ = row + (size_t)(q) * 136u;                                              \
        D0 = *(const u4a4*)(p_);                                                                   \
        D1 = *(const u4a4*)(p_ + 16);                                                              \
        D2 = *(const u4a4*)(p_ + 32);                                                              \
        D3 = *(const u4a4*)(p_ + 48);                                                              \
        D4 = *(const unsigned*)(p_ + 64);                                                          \
    } while (0)

        if (wave < nq) DS41_Q8P_LOAD(wave);
        for (int q = wave; q < nq; q += kPairWaves) {
            const unsigned C[17] = { D0.x, D0.y, D0.z, D0.w, D1.x, D1.y, D1.z, D1.w,
                                     D2.x, D2.y, D2.z, D2.w, D3.x, D3.y, D3.z, D3.w, D4 };
            if (q + kPairWaves < nq) DS41_Q8P_LOAD(q + kPairWaves);
            unsigned qa[8], qb[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qa[i] = __builtin_amdgcn_alignbyte(C[i + 1], C[i], 2);
                qb[i] = C[9 + i];
            }
            const unsigned dA = C[0] & 0xffffu, dB = C[8] >> 16;
            unsigned ra[4], rb[4];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    ra[2 * s + e] = pair_swap16(h ? qa[4 * s + e] : qa[4 * s + 2 + e]);
                    rb[2 * s + e] = pair_swap16(h ? qb[4 * s + e] : qb[4 * s + 2 + e]);
                }
            }
            const unsigned rdA = pair_swap16(dA), rdB = pair_swap16(dB);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool mine = (j >> 1) == h;
                const bool isB = (j & 1) != 0;
                const float db = pair_h2f(mine ? (isB ? dB : dA) : (isB ? rdB : rdA));
                v8f dd;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    unsigned lo, hi;
                    if (mine) {
                        const unsigned a0 = isB ? qb[4 * s]     : qa[4 * s];
                        const unsigned a1 = isB ? qb[4 * s + 1] : qa[4 * s + 1];
                        const unsigned a2 = isB ? qb[4 * s + 2] : qa[4 * s + 2];
                        const unsigned a3 = isB ? qb[4 * s + 3] : qa[4 * s + 3];
                        lo = h ? a2 : a0;
                        hi = h ? a3 : a1;
                    } else {
                        lo = isB ? rb[2 * s]     : ra[2 * s];
                        hi = isB ? rb[2 * s + 1] : ra[2 * s + 1];
                    }
                    const v4f bf = pair_dec8_q8(lo, hi);
                    const int k0 = q * 128 + j * 32 + s * 16 + h * 8;
                    v4f a = { 0.0f, 0.0f, 0.0f, 0.0f };
                    if (c < Mp) {
                        const v4fa4 av = *(const v4fa4*)(x + (size_t)c * (size_t)x_ld + k0);
                        a = __builtin_bit_cast(v4f, av);
                    }
                    dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd : zero);
                }
#pragma unroll
                for (int jj = 0; jj < MR; ++jj) acc[jj] = __builtin_fmaf(dd[jj], db, acc[jj]);
            }
        }
#undef DS41_Q8P_LOAD

#pragma unroll
        for (int j = 0; j < 8; ++j) sP[wave][h * 8 + j][c] = acc[j];
        __syncthreads();
        for (int e = (int)threadIdx.x; e < 256; e += kPairWaves * 32) {
            const int r = e >> 4, cc = e & 15;
            if (r >= Mp) continue;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kPairWaves; ++w) sum += sP[w][r][cc];
            y[(size_t)r * (size_t)y_ld + (size_t)tile * 16u + (size_t)cc] = __float2bfloat16(sum);
        }
        if (gridDim.x < u_total_tiles - t) __syncthreads();
    }
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_ds41_gemm_nt_ggml_pair(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* twa = r4d_opt(a, 1);
    const RadTensor* twb = r4d_opt(a, 2);
    const RadTensor* tya = r4d_opt(a, 3);
    const RadTensor* tyb = r4d_opt(a, 4);
    if (!tx || !twa || !twb || !tya || !tyb ||
        !tx->data || !twa->data || !twb->data || !tya->data || !tyb->data)
        return R4D_NO(RAD_E_INVAL);

    const char* ty = r4d_gets(a, "type");
    if (!ty || std::strcmp(ty, "q8_0") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (tx->dtype != RAD_BF16 || tya->dtype != RAD_BF16 || tyb->dtype != RAD_BF16 ||
        twa->dtype != RAD_U8 || twb->dtype != RAD_U8)
        return R4D_NO(RAD_E_DTYPE);

    const long long N  = r4d_geti_or(a, "N", 0);
    const long long N2 = r4d_geti_or(a, "N2", 0);
    const long long K  = r4d_geti_or(a, "K", 0);
    if (N < 16 || N2 < 16 || (N % 16) != 0 || (N2 % 16) != 0 || K < 256 || (K % 128) != 0)
        return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mya = 0, Myb = 0;
    const long long x_ld  = r4d_rows_pitch(tx, K, &M);
    const long long ya_ld = r4d_rows_pitch(tya, N, &Mya);
    const long long yb_ld = r4d_rows_pitch(tyb, N2, &Myb);
    if (x_ld < 0 || ya_ld < 0 || yb_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 48 || Mya < M || Myb < M) return R4D_NO(RAD_E_SHAPE);

    const long long w_rb = (K / 32) * 34;
    /* Radiance passes GGML u8 weights with either logical shape [N, K] or packed byte shape
     * [N, w_rb] (matching stock libr4d/r4d_ds41_ggml.hip); rows are always packed at w_rb bytes. */
    if (twa->rank != 2 || twb->rank != 2 ||
        twa->shape[0] != N || (twa->shape[1] != w_rb && twa->shape[1] != K) ||
        twb->shape[0] != N2 || (twb->shape[1] != w_rb && twb->shape[1] != K) ||
        twa->stride[1] != 1 || twb->stride[1] != 1 ||
        twa->stride[0] != twa->shape[1] || twb->stride[0] != twb->shape[1])
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)twa->data & 3u) || ((uintptr_t)twb->data & 3u) ||
        ((uintptr_t)tx->data & 3u) || (x_ld & 1))
        return R4D_NO(RAD_E_STRIDE);

    const int na_tiles = (int)(N / 16);
    const int nb_tiles = (int)(N2 / 16);
    const int n_tiles  = na_tiles + nb_tiles;
    const int m_tiles  = (int)((M + 15) / 16);
    const int total_tiles = n_tiles * m_tiles;
    const dim3 block(kPairWaves * 32);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const bool ch_cap = chain && !r4d_ds41_chain_unbounded();
    /* Cap chained grid to 32 blocks x 8 waves = 256 waves (<= 384 chain_room() budget on 64-CU
     * gfx1201, leaving 128 waves headroom for adjacent chained kernels); lift on
     * RADIANCE_CHAIN_UNBOUNDED=1. */
    const unsigned grid_x = (ch_cap && total_tiles > 32) ? 32u : (unsigned)total_tiles;
    const dim3 grid(grid_x);

#define DS41_Q8P_GO(MR)                                                                            \
    return R4D_CH_EMIT(chain, stream, (q8w_pair_kernel<MR, CH>), grid, block, 0,                   \
                       (const uint8_t*)twa->data, (const uint8_t*)twb->data,                       \
                       (const __hip_bfloat16*)tx->data, (long)x_ld,                                \
                       (__hip_bfloat16*)tya->data, (long)ya_ld,                                    \
                       (__hip_bfloat16*)tyb->data, (long)yb_ld,                                    \
                       (int)M, na_tiles, n_tiles, total_tiles, (int)K)

    if (M == 1)  DS41_Q8P_GO(1);
    if (M <= 2)  DS41_Q8P_GO(2);
    if (M <= 4)  DS41_Q8P_GO(4);
    DS41_Q8P_GO(8);
#undef DS41_Q8P_GO
}
