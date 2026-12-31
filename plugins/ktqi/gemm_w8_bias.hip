// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (libr4d/r4d_vit_bf16.hip, r4d_gdn_wmma.h, r4d_bias_epi.h, r4d_common.h),
// modified for an int8 weight.
/* gemm_w8_bias.hip -- the device row of ktq_gemm_nt_w8_bias (gemm_w8_bias.h).
 *
 * libr4d's two tower GEMM kernels (r4d_vit_bf16.hip at radiance v2.9.0) and its tile choice:
 *   - below 32 blocks of 128 x 128, the 64 x 64 tile (both operands through LDS) with one change: the weight is read as
 *     int8 codes and a bf16 scale and decoded, bf16(f32(code) * f32(scale)), as it is staged to LDS;
 *   - from 32 blocks, two launches: the whole weight decoded the same way into the op's scratch (bf16 [N, K]), then
 *     libr4d's 128 x 128 tile (weight in registers, activation through LDS) over it. Decoding in that tile's
 *     registers instead was 1.6-3.7x the bf16 tile's time at the tower's shapes (every block of activation rows, and
 *     both waves that share a weight row, decode it again); the separate pass decodes each weight once.
 * Tile choice, K order (including the 128 x 128 tile's rotated first K tile and its in-tile K relabelling), the
 * zero-staged K tail, the f32 accumulation and the store's three roundings are libr4d's, so for the same (M, N, K)
 * the output is the bits libr4d's gemm_bf16_nt_bias_tiled stores for the decoded weight. */
#include <cstring>
#include <hip/hip_runtime.h>

#include "gemm_w8_bias.h"
#include "rad_plugin.h"

namespace {

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

// At least n waves a SIMD: 8 limits a kernel to 192 vector registers.
#define GW8_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), 16)))

// libr4d's f32 -> bf16 (round to nearest even, no NaN case) and back (r4d_common.h).
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    const unsigned u = __builtin_bit_cast(unsigned, f);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float bf2f(unsigned short h) { return __builtin_bit_cast(float, (unsigned)h << 16); }

__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// r4d_gdn_wmma.h's fragP: a K-contiguous fragment from a row pointer at this lane's row and half-K.
__device__ __forceinline__ v8bf fragP(const unsigned short* p) {
    const uint2* pw = (const uint2*)p;
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0];
    u.w[1] = pw[2];
    return u.f;
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// r4d_bias_epi.h: the activations and the store's three roundings.
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }
__device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}
template <int ACT>
__device__ __forceinline__ float act_f(float x) {
    if constexpr (ACT == 1) return gelu_erf(x);
    if constexpr (ACT == 2) return gelu_tanh(x);
    if constexpr (ACT == 3) return x < 0.0f ? __fmul_rn(0.2f, x) : x;
    if constexpr (ACT == 4) return x * tanhf(x > 20.0f ? x : log1pf(expf(x)));
    if constexpr (ACT == 5) return 1.0f / (1.0f + expf(-x));
    if constexpr (ACT == 6) return x < 0.0f ? __fmul_rn(0.01f, x) : x;
    return x;
}
template <int ACT, bool RES>
__device__ __forceinline__ unsigned short finish(float acc, float bv, unsigned short r) {
    unsigned short t = f32_to_bf16(acc + bv);
    if constexpr (ACT != 0) t = f32_to_bf16(act_f<ACT>(bf2f(t)));
    if constexpr (RES) t = f32_to_bf16(bf2f(r) + bf2f(t));
    return t;
}
template <bool F32>
__device__ __forceinline__ float ldb(const void* p, uint32_t i) {
    return F32 ? ((const float*)p)[i] : bf2f(((const unsigned short*)p)[i]);
}

// Eight codes (two dwords, byte j = code j) times one scale, as eight bf16 (four dwords, value 2i low).
__device__ __forceinline__ u32x4 dq8(unsigned lo, unsigned hi, float s) {
    u32x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned w = i < 2 ? lo : hi, sh = 16u * (unsigned)(i & 1);
        const float a = (float)(int)(signed char)(w >> sh) * s;
        const float b = (float)(int)(signed char)(w >> (sh + 8u)) * s;
        r[i] = (unsigned)f32_to_bf16(a) | ((unsigned)f32_to_bf16(b) << 16);
    }
    return r;
}

// ---------------------------------------------------------------------------- the 64 x 64 tile
#define VB_BK 64
#define VB_PITCH (VB_BK + 8)   // 144-byte LDS rows, as in gemm_bf16_nt_tiled (bank spread)

// r4d_vit_bf16.hip's vit_gemm_kernel: TM x TN WMMA tiles per wave, eight waves as 2 x 4, both operands staged through
// LDS. A weight chunk (8 values) is 8 codes and the scale of their group, decoded as it is stored to LDS.
template <int TM, int TN, int ACT, bool RES, bool BF32>
__global__ __launch_bounds__(256) void gw8_gemm_kernel(
    const unsigned short* __restrict__ A, unsigned lda, const signed char* __restrict__ W,
    const unsigned short* __restrict__ S, unsigned grp, unsigned ng, const void* __restrict__ bias,
    const unsigned short* R, unsigned ldr, unsigned short* C, unsigned ldc, int M, int K, int N, unsigned gx) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    constexpr int CPR = VB_BK / 8;
    constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
    static_assert(AL >= 1 && WL >= 1 && BM * CPR % 256 == 0 && BN * CPR % 256 == 0,
                  "a tile is whole chunks for every thread");
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * VB_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * VB_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int m0 = (int)(blockIdx.x / gx) * BM, n0 = (int)(blockIdx.x % gx) * BN;   // the grid is one line, gx blocks a row

    unsigned aoff[AL], woff[WL], soff[WL];
    int ae[AL], we[WL];
    unsigned short* adst[AL];
    unsigned short* wdst[WL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        aoff[i] = (unsigned)gr * lda + (unsigned)e;
        ae[i] = e;
        adst[i] = sA + r * VB_PITCH + e;
    }
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
        const int gr = n0 + r < N ? n0 + r : N - 1;
        woff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
        soff[i] = (unsigned)gr * ng;
        we[i] = e;
        wdst[i] = sW + r * VB_PITCH + e;
    }
    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * VB_PITCH + 4 * (lane >> 4);
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * VB_PITCH + 4 * (lane >> 4);

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);

    const u32x4 zero = (u32x4)(0u);
    u32x4 ra[AL];
    u32x2 rq[WL];
    float rs[WL];
    // A chunk past K is staged as zeros (K % 16 == 0: a chunk is wholly inside or past K).
    auto wload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const bool in = k0 + we[i] < K;
            rq[i] = in ? *(const u32x2*)(W + woff[i] + k0) : (u32x2)(0u);
            rs[i] = in ? bf2f(S[soff[i] + (unsigned)(k0 + we[i]) / grp]) : 0.f;
        }
    };
#pragma unroll
    for (int i = 0; i < AL; ++i) ra[i] = ae[i] < K ? *(const u32x4*)(A + aoff[i]) : zero;
    wload(0);

    const int nk = (K + VB_BK - 1) / VB_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) *(u32x4*)adst[i] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i)
            *(u32x4*)wdst[i] = kt * VB_BK + we[i] < K ? dq8(rq[i][0], rq[i][1], rs[i]) : zero;
        __syncthreads();
        if (kt + 1 < nk) {
            const int k1 = (kt + 1) * VB_BK;
#pragma unroll
            for (int i = 0; i < AL; ++i)
                ra[i] = k1 + ae[i] < K ? *(const u32x4*)(A + aoff[i] + k1) : zero;
            wload(k1);
        }
#pragma unroll
        for (int s = 0; s < VB_BK / 16; ++s) {
            v8bf af[TM], bfr[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * VB_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bfr[j] = fragP(fw + j * 16 * VB_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bfr[j], acc[i][j]);
        }
    }

    // Lane l holds column (l & 15) of a tile and rows 8 (l >> 4) + e. The residual is read by the thread that stores
    // the same element, so R may alias C.
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4);
            if (n >= N) continue;
            const float bv = ldb<BF32>(bias, (uint32_t)n);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + e;
                if (m >= M) continue;
                C[(size_t)m * ldc + n] = finish<ACT, RES>(acc[i][j][e], bv, RES ? R[(size_t)m * ldr + n] : (unsigned short)0);
            }
        }
}

// ---------------------------------------------------------------------------- the whole weight, decoded

// One thread a chunk of 8 values of one row: 8 codes, the scale of their group, 16 bytes of bf16 out. K % 16 == 0 and
// a group is a multiple of 32 columns (or the row), so a chunk never straddles a group.
__global__ __launch_bounds__(256) void gw8_decode_kernel(const signed char* __restrict__ W,
                                                         const unsigned short* __restrict__ S, unsigned grp, unsigned ng,
                                                         unsigned short* __restrict__ D, unsigned K, unsigned n_chunks) {
    const unsigned c = blockIdx.x * 256u + threadIdx.x;
    if (c >= n_chunks) return;
    const unsigned cpr = K / 8u, row = c / cpr, k = (c % cpr) * 8u;
    const u32x2 q = *(const u32x2*)(W + (size_t)row * K + k);
    *(u32x4*)(D + (size_t)row * K + k) = dq8(q[0], q[1], bf2f(S[(size_t)row * ng + k / grp]));
}

// ---------------------------------------------------------------------------- the 128 x 128 tile
//
// r4d_vit_bf16.hip's vit_gemm_wa_kernel, unchanged but for its row addressing (below), the place of the chunks
// in its LDS rows and the one-line grid: 128 weight rows x 128 activation rows a block, eight waves as kVWW
// (weight) x kVWA (activation), the weight the WMMA A operand read from global straight into registers, the activation
// staged through LDS; K relabelled inside a staged tile so that a lane's operand bytes are contiguous (lane half h,
// k step s, element e hold k = 32h + 8s + e of the tile); the first K tile rotated by the block's grid position.
constexpr uint32_t kVTW = 2, kVTA = 4, kVWW = 4, kVWA = 2;
constexpr uint32_t kVBN = kVWW * kVTW * 16, kVBM = kVWA * kVTA * 16;
constexpr uint32_t kVThreads = kVWW * kVWA * 32;
constexpr uint32_t kVFK = 64;
// libr4d's rows are 16 bytes longer, which spreads a wave's 16 rows over the LDS banks. Two tiles of 128-byte rows take
// 32 KiB, and a WGP has room for the 8 waves a SIMD that keep the tile at 192 registers. Here the 16-byte chunks of a
// row are rotated by half its number, which spreads the rows as well; row + 16 has the same rotation.
constexpr uint32_t kVPB = kVFK * 2;
__device__ __forceinline__ uint32_t chunk_at(uint32_t row, uint32_t ch) {
    return row * kVPB + ((ch + (row >> 1)) & 7u) * 16u;
}
constexpr uint32_t kVCPR = kVFK * 2 / 16;
constexpr uint32_t kVSPT = kVBM * kVCPR / kVThreads;
constexpr uint32_t kVWC = kVFK / 16;
constexpr uint32_t kVGroup = 8;
static_assert(kVBM * kVCPR % kVThreads == 0, "whole chunks a thread");

// The row addresses are 32-bit element offsets from the operand's base where libr4d keeps 64-bit pointers (the launch
// refuses M x lda or N x K past 2^32): the tile keeps to 192 vector registers without a spill, which the pointers would not
// allow. Same loads, same arithmetic: the output stays libr4d's bits (tests/gemm_w8_bias_gpu_test.hip).
template <int ACT, bool RES, bool BF32>
__global__ __launch_bounds__(kVThreads) GW8_WAVES(8) void gw8_gemm_wa_kernel(
    const unsigned short* __restrict__ A, unsigned lda, const unsigned short* __restrict__ W,
    unsigned ldw_, const void* __restrict__ bias, const unsigned short* R, unsigned ldr,
    unsigned short* C, unsigned ldc, int M, int K, int N, unsigned vec, unsigned gx,
    unsigned gy) {
    typedef u32x4 U4;
    __shared__ __attribute__((aligned(16))) unsigned char s_a[2][kVBM * kVPB];

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t ww = wave % kVWW, wa = wave / kVWW;

    // The grid is one line of gx x gy blocks (gridDim.x and gridDim.y in libr4d), in the same order.
    const uint32_t lin = blockIdx.x;
    uint32_t bm = lin % gx, bn = lin / gx;
    if (gx > kVGroup) {
        const uint32_t per = kVGroup * gy;
        const uint32_t first = (lin / per) * kVGroup, r = lin % per;
        const uint32_t gm = min(gx - first, kVGroup);
        bm = first + r % gm;
        bn = r / gm;
    }
    const uint32_t m0 = bm * kVBM, n0 = bn * kVBN;

    uint32_t asrc[kVSPT], adst[kVSPT], aoff[kVSPT];   // asrc: the row's first element in A
#pragma unroll
    for (uint32_t i = 0; i < kVSPT; ++i) {
        const uint32_t c = tid + kVThreads * i, r = c / kVCPR, ch = c % kVCPR;
        asrc[i] = min(m0 + r, (uint32_t)M - 1u) * lda;
        aoff[i] = ch * 8u;
        adst[i] = chunk_at(r, ch);
    }
    uint32_t wsrc[kVTW];   // the lane's first element of its weight row in W
#pragma unroll
    for (uint32_t i = 0; i < kVTW; ++i)
        wsrc[i] = min(n0 + (ww * kVTW + i) * 16u + (lane & 15u), (uint32_t)N - 1u) * ldw_ + (lane >> 4) * (kVFK / 2u);
    uint32_t fsrc[kVWC];   // the lane's chunk of K step s in its first activation row
#pragma unroll
    for (uint32_t s = 0; s < kVWC; ++s) fsrc[s] = chunk_at(wa * kVTA * 16u + (lane & 15u), (lane >> 4) * kVWC + s);

    v8f acc[kVTW][kVTA];
#pragma unroll
    for (uint32_t i = 0; i < kVTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kVTA; ++j) acc[i][j] = (v8f)(0.f);

    auto mma_tile = [&](const unsigned char* sa, const U4 (&cur)[kVTW][kVWC]) {
#pragma unroll
        for (uint32_t s = 0; s < kVWC; ++s) {
            v8bf bfr[kVTA];
#pragma unroll
            for (uint32_t j = 0; j < kVTA; ++j)
                bfr[j] = __builtin_bit_cast(v8bf, *(const U4*)(sa + fsrc[s] + j * 16u * kVPB));
#pragma unroll
            for (uint32_t i = 0; i < kVTW; ++i) {
                const v8bf af = __builtin_bit_cast(v8bf, cur[i][s]);
#pragma unroll
                for (uint32_t j = 0; j < kVTA; ++j) acc[i][j] = mma(af, bfr[j], acc[i][j]);
            }
        }
    };

    const uint32_t nfull = (uint32_t)K / kVFK;
    if (nfull > 0u) {
        const uint32_t t0 = (bm + bn) % nfull;
        auto kt = [&](uint32_t t) { const uint32_t u = t0 + t; return (u >= nfull ? u - nfull : u) * kVFK; };
        U4 pa[kVSPT], w0[kVTW][kVWC], w1[kVTW][kVWC];
        auto load = [&](uint32_t k0, U4 (&w)[kVTW][kVWC]) {
#pragma unroll
            for (uint32_t i = 0; i < kVSPT; ++i) pa[i] = *(const U4*)(A + asrc[i] + k0 + aoff[i]);
#pragma unroll
            for (uint32_t i = 0; i < kVTW; ++i)
#pragma unroll
                for (uint32_t c = 0; c < kVWC; ++c) w[i][c] = *(const U4*)(W + wsrc[i] + k0 + c * 8u);
        };
        auto tile = [&](uint32_t t, uint32_t buf, U4 (&cur)[kVTW][kVWC], U4 (&nxt)[kVTW][kVWC]) {
#pragma unroll
            for (uint32_t i = 0; i < kVSPT; ++i) *(U4*)(s_a[buf] + adst[i]) = pa[i];
            lds_barrier();
            load(kt(min(t + 1u, nfull - 1u)), nxt);
            mma_tile(s_a[buf], cur);
        };
        load(kt(0), w0);
        uint32_t t = 0;
        for (; t + 1u < nfull; t += 2u) {
            tile(t, 0, w0, w1);
            tile(t + 1u, 1, w1, w0);
        }
        if (t < nfull) tile(t, 0, w0, w1);
    }
    if ((uint32_t)K % kVFK) {
        unsigned char* const sa = s_a[nfull % 2u];
        const uint32_t k0 = nfull * kVFK;
        const U4 zero = (U4)(0u);
#pragma unroll
        for (uint32_t i = 0; i < kVSPT; ++i)
            *(U4*)(sa + adst[i]) = k0 + aoff[i] < (uint32_t)K ? *(const U4*)(A + asrc[i] + k0 + aoff[i]) : zero;
        U4 w[kVTW][kVWC];
#pragma unroll
        for (uint32_t i = 0; i < kVTW; ++i)
#pragma unroll
            for (uint32_t c = 0; c < kVWC; ++c)
                w[i][c] = k0 + (lane >> 4) * (kVFK / 2u) + c * 8u < (uint32_t)K
                              ? *(const U4*)(W + wsrc[i] + k0 + c * 8u) : zero;
        lds_barrier();
        mma_tile(sa, w);
    }

#pragma unroll
    for (uint32_t i = 0; i < kVTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kVTA; ++j) {
            const uint32_t m = m0 + (wa * kVTA + j) * 16u + (lane & 15u);
            const uint32_t n = n0 + (ww * kVTW + i) * 16u + (lane >> 4) * 8u;
            if (m >= (uint32_t)M) continue;
            const v8f v = acc[i][j];
            if (vec && n + 8u <= (uint32_t)N) {
                float bv[8];
                if constexpr (BF32) {
                    const float4 b0 = *(const float4*)((const float*)bias + n);
                    const float4 b1 = *(const float4*)((const float*)bias + n + 4);
                    bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
                    bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
                } else {
                    const uint4 b = *(const uint4*)((const unsigned short*)bias + n);
                    const uint32_t d[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
                    for (uint32_t e = 0; e < 8; ++e) bv[e] = bf2f((unsigned short)(d[e / 2] >> (16 * (e % 2))));
                }
                uint32_t rr[4] = { 0u, 0u, 0u, 0u };
                if constexpr (RES) {
                    const uint4 r4 = *(const uint4*)(R + (size_t)m * ldr + n);
                    rr[0] = r4.x; rr[1] = r4.y; rr[2] = r4.z; rr[3] = r4.w;
                }
                uint32_t o[4];
#pragma unroll
                for (uint32_t e = 0; e < 8; e += 2)
                    o[e / 2] = (uint32_t)finish<ACT, RES>(v[e], bv[e], (unsigned short)rr[e / 2]) |
                               ((uint32_t)finish<ACT, RES>(v[e + 1], bv[e + 1], (unsigned short)(rr[e / 2] >> 16)) << 16);
                *(uint4*)(C + (size_t)m * ldc + n) = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
#pragma unroll
                for (uint32_t e = 0; e < 8; ++e) {
                    if (n + e >= (uint32_t)N) continue;
                    const unsigned short r = RES ? R[(size_t)m * ldr + n + e] : (unsigned short)0;
                    C[(size_t)m * ldc + n + e] = finish<ACT, RES>(v[e], ldb<BF32>(bias, n + e), r);
                }
            }
        }
}

bool aligned(const void* p, uintptr_t a) { return ((uintptr_t)p % a) == 0; }

template <int ACT, bool RES, bool BF32>
int launch(const GemmW8BiasCall& c, hipStream_t st) {
    /* The 128 x 128 tile once its grid reaches 32 workgroups (libr4d's choice); below that the 64 x 64 tile. */
    if (gemm_w8_bias_big(c.M, c.N)) {
        /* the scratch hook sized the decoded weight for the band's largest M */
        if (!c.scratch || c.scratch_bytes < c.N * c.K * 2 || !aligned(c.scratch, 16)) return RAD_E_INVAL;
        unsigned short* wd = (unsigned short*)c.scratch;
        const unsigned n_chunks = (unsigned)(c.N * c.K / 8);
        gw8_decode_kernel<<<dim3((n_chunks + 255u) / 256u), dim3(256), 0, st>>>(
            (const signed char*)c.w, c.ws, (unsigned)c.group, (unsigned)c.n_groups, wd, (unsigned)c.K, n_chunks);
        const unsigned vec = (c.ldc % 8) == 0 && aligned(c.y, 16) && aligned(c.bias, 16) &&
                             (!RES || ((c.ldr % 8) == 0 && aligned(c.res, 16)));
        const unsigned gx = (unsigned)((c.M + kVBM - 1) / kVBM), gy = (unsigned)((c.N + kVBN - 1) / kVBN);
        gw8_gemm_wa_kernel<ACT, RES, BF32><<<dim3(gx * gy), dim3(kVThreads), 0, st>>>(
            c.a, (unsigned)c.lda, wd, (unsigned)c.K, c.bias, c.res, (unsigned)c.ldr, c.y, (unsigned)c.ldc, (int)c.M,
            (int)c.K, (int)c.N, vec, gx, gy);
    } else {
        const unsigned gx = (unsigned)((c.N + 63) / 64), gy = (unsigned)((c.M + 63) / 64);
        gw8_gemm_kernel<2, 1, ACT, RES, BF32><<<dim3(gx * gy), dim3(256), 0, st>>>(
            c.a, (unsigned)c.lda, (const signed char*)c.w, c.ws, (unsigned)c.group, (unsigned)c.n_groups, c.bias,
            c.res, (unsigned)c.ldr, c.y, (unsigned)c.ldc, (int)c.M, (int)c.K, (int)c.N, gx);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

template <bool RES, bool BF32>
int launch_act(const GemmW8BiasCall& c, hipStream_t st) {
    switch (c.act) {
    case 1: return launch<1, RES, BF32>(c, st);
    case 2: return launch<2, RES, BF32>(c, st);
    case 3: return launch<3, RES, BF32>(c, st);
    case 4: return launch<4, RES, BF32>(c, st);
    case 5: return launch<5, RES, BF32>(c, st);
    case 6: return launch<6, RES, BF32>(c, st);
    default: return launch<0, RES, BF32>(c, st);
    }
}

}  /* namespace */

extern "C" int gemm_w8_bias_device_launch(const RadArgs* a, RadStream stream) {
    GemmW8BiasCall c;
    memset(&c, 0, sizeof c);
    const int rc = gemm_w8_bias_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.M <= 0) return RAD_OK;
    /* 16-byte staged chunks: activation rows on 16-byte boundaries; the codes' rows (K bytes, K % 16) too. */
    if ((c.lda % 8) || !aligned(c.a, 16) || !aligned(c.w, 16)) return RAD_E_STRIDE;
    if (c.M * c.lda >= (1ll << 32) || c.N * c.K >= (1ll << 32) || c.M > 0x7fffffffLL) return RAD_E_SHAPE;
    hipStream_t st = (hipStream_t)stream;
    if (c.res && c.bias_f32) return launch_act<true, true>(c, st);
    if (c.res) return launch_act<true, false>(c, st);
    if (c.bias_f32) return launch_act<false, true>(c, st);
    return launch_act<false, false>(c, st);
}
