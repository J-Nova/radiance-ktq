// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// SPDX-FileCopyrightText: Copyright 2026 Sergey7210
// r4d_hc_f32.hip -- level-2 chained f32-residual HyperConn engine for libr4d_qwen4moe (gfx12xx):
//   - hc_enter_f32:      bf16 x [M, n] -> f32 h [M, hc*n] (any M, any n; vectorized uint4->float4)
//   - hc_write_f32:      h[s] += inj[s] * y in f32 (bf16 y, f32 inj & h; any M, any n)
//   - hc_read_f32:       grouped RMSNorm + low-rank gate + stream mean over f32 h (N, d, g, inj
//                        stay f32; x stored bf16 + optional 128-group i8/e4m3 & FWHT quant):
//       * Fast M == 1 (or fallback M <= 8 when n % 256 != 0):
//         2-launch chained hc_read_f32_a_kernel (linear f32 sN in LDS + global_load_tr_b128)
//         + pipelined hc_up_mix_f32_kernel (global_load_tr_b128 + optional quant/FWHT).
//       * Fast multi-row Form-G f32 decode/verify (M in 2..8, n % 256 == 0, lr <= 512):
//         2-launch chained hc_read_f32_g_down_kernel<RG> (reads down/injw once across all RG rows
//         with pre-wait weight preload, streaming 256-wide LDS chunks, commuted f32 RMSNorm)
//         + pipelined hc_up_mix_f32_kernel<RG> (pre-wait up preload + global_load_tr_b128).
//       * Deterministic prefill/general (M >= 9 or wide HN / arbitrary hc / lr):
//         3-launch chained vectorized hc_f32_rms_inj + 32x64 XOR-swizzled float4-LDS
//         hc_f32_down_tiled + 32x128 XOR-swizzled float4-LDS hc_f32_up_mix_tiled with a
//         fixed M-independent K-tile reduction order (zero chunk-size drift).
//   - hc_write_read_f32: TP1 fused hc_write_f32 -> hc_read_f32 (2-launch aw fusion at M == 1 or
//                        non-Form-G M <= 8 when non-aliasing, else hc_write_f32 + hc_read_f32).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_gdn_wmma.h"
#include "r4d_hc_common.h"
#include "r4d_plugin.h"
#include "r4d_q8.h"

namespace {

using namespace r4d_hc;

constexpr int      kWave             = 32;
constexpr int      kThreads          = 256;
constexpr int      kWaves            = kThreads / kWave;
constexpr int      kHcMax            = 8;
constexpr int      kDownTAMax        = 64;
constexpr int      kUpRows           = 64;
constexpr int      kUpTB             = 128;
constexpr int      kFp8Grp           = 128;
constexpr int      kDotU             = 4;
constexpr int      kWantWG           = 64;
constexpr unsigned kMaxMixCtr        = 4096;
constexpr int      kHcF32GTile       = 16;
constexpr int      kHcF32GChunk      = 256;
constexpr unsigned kHcF32GTilesMax   = 64;
constexpr long     kFastMaxRows      = 8;
constexpr long     kFastMaxLr        = 512;

/* Static LDS in hc_read_f32_a_body: s_part[8][8] + s_scale[8] = 288 B. */
constexpr long kHcF32ReadAStaticLds = (long)(kWaves * kHcMax + kHcMax) * (long)sizeof(float);
constexpr long kHcF32LdsMaxHN       = (65536 - kHcF32ReadAStaticLds) / (long)sizeof(float);

inline int64_t align256(int64_t bytes) {
    return (bytes + 255) & ~int64_t(255);
}

inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }

__device__ __forceinline__ void bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}

__device__ __forceinline__ void bf8_f_u4(r4d_u32x4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v[0]); f[1] = bf16w_hi(v[0]); f[2] = bf16w_lo(v[1]); f[3] = bf16w_hi(v[1]);
    f[4] = bf16w_lo(v[2]); f[5] = bf16w_hi(v[2]); f[6] = bf16w_lo(v[3]); f[7] = bf16w_hi(v[3]);
}

__device__ __forceinline__ float wave_sum(float v) { return r4d_wave_sum(v); }

template <bool I8>
__device__ __forceinline__ void hc_rot_group(float* v, int lane, unsigned char* qg, float* sg) {
    r4d_fwht_wave<kUpTB>(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) *sg = sc;
    const float inv = 1.0f / sc;
    *(unsigned*)(qg + lane * 4) = (unsigned)q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
}

/* ============================================================================ hc_enter_f32 */

__device__ __forceinline__ void hc_enter_f32_body(
    const uint16_t* __restrict__ x, float* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint64_t x_ld, uint64_t h_ld, uint32_t gx) {
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const uint32_t r   = lin / gx;
    if (r >= M) return;
    const uint16_t* __restrict__ xr = x + (uint64_t)r * x_ld;
    float*          __restrict__ hr = h + (uint64_t)r * h_ld;
    const bool vec8 = ((n & 7u) == 0u) &&
                      (((uintptr_t)xr & 15u) == 0u) && (((uintptr_t)hr & 15u) == 0u);
    if (vec8) {
        const uint32_t wpr = n >> 3;
        for (uint32_t q = bx * (uint32_t)kThreads + threadIdx.x; q < wpr;
             q += gx * (uint32_t)kThreads) {
            const uint4 pk = *(const uint4*)(xr + 8u * q);
            float vf[8];
            bf8_f(pk, vf);
            const float4 f0 = make_float4(vf[0], vf[1], vf[2], vf[3]);
            const float4 f1 = make_float4(vf[4], vf[5], vf[6], vf[7]);
            for (uint32_t c = 0; c < hc; ++c) {
                float* const dst = hr + (uint64_t)c * n + 8u * q;
                *(float4*)(dst)     = f0;
                *(float4*)(dst + 4) = f1;
            }
        }
        return;
    }
    for (uint32_t i = bx * (uint32_t)kThreads + threadIdx.x; i < n;
         i += gx * (uint32_t)kThreads) {
        const float v = bf16_to_f32(xr[i]);
        for (uint32_t c = 0; c < hc; ++c) {
            hr[(uint64_t)c * n + i] = v;
        }
    }
}

template <class CH>
__global__ __launch_bounds__(kThreads)
void hc_enter_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ h,
                         uint32_t M, uint32_t n, uint32_t hc, uint64_t x_ld, uint64_t h_ld,
                         uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_enter_f32_body(x, h, M, n, hc, x_ld, h_ld, gx);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ hc_write_f32 */

__device__ __forceinline__ void hc_write_f32_body(
    const uint16_t* __restrict__ y, const float* __restrict__ inj, float* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint64_t y_ld, uint64_t i_ld, uint64_t h_ld,
    uint32_t gx) {
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const uint32_t r   = lin / gx;
    if (r >= M) return;
    __shared__ float s_g[kHcMax];
    if (threadIdx.x < hc) s_g[threadIdx.x] = inj[(uint64_t)r * i_ld + threadIdx.x];
    lds_barrier();
    const uint16_t* __restrict__ yr = y + (uint64_t)r * y_ld;
    float*          __restrict__ hr = h + (uint64_t)r * h_ld;
    const bool vec8 = ((n & 7u) == 0u) &&
                      (((uintptr_t)yr & 15u) == 0u) && (((uintptr_t)hr & 15u) == 0u);
    if (vec8) {
        const uint32_t wpr = n >> 3;
        for (uint32_t q = bx * (uint32_t)kThreads + threadIdx.x; q < wpr;
             q += gx * (uint32_t)kThreads) {
            const uint4 pk = *(const uint4*)(yr + 8u * q);
            float yf[8];
            bf8_f(pk, yf);
            for (uint32_t c = 0; c < hc; ++c) {
                const float  gc = s_g[c];
                float* const hs = hr + (uint64_t)c * n + 8u * q;
                float4 h0 = *(const float4*)(hs);
                float4 h1 = *(const float4*)(hs + 4);
                h0.x = fmaf(gc, yf[0], h0.x); h0.y = fmaf(gc, yf[1], h0.y);
                h0.z = fmaf(gc, yf[2], h0.z); h0.w = fmaf(gc, yf[3], h0.w);
                h1.x = fmaf(gc, yf[4], h1.x); h1.y = fmaf(gc, yf[5], h1.y);
                h1.z = fmaf(gc, yf[6], h1.z); h1.w = fmaf(gc, yf[7], h1.w);
                *(float4*)(hs)     = h0;
                *(float4*)(hs + 4) = h1;
            }
        }
        return;
    }
    for (uint32_t i = bx * (uint32_t)kThreads + threadIdx.x; i < n;
         i += gx * (uint32_t)kThreads) {
        const float v = bf16_to_f32(yr[i]);
        for (uint32_t c = 0; c < hc; ++c) {
            hr[(uint64_t)c * n + i] = fmaf(s_g[c], v, hr[(uint64_t)c * n + i]);
        }
    }
}

template <class CH>
__global__ __launch_bounds__(kThreads)
void hc_write_f32_kernel(const uint16_t* __restrict__ y, const float* __restrict__ inj,
                         float* __restrict__ h, uint32_t M, uint32_t n, uint32_t hc,
                         uint64_t y_ld, uint64_t i_ld, uint64_t h_ld, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_write_f32_body(y, inj, h, M, n, hc, y_ld, i_ld, h_ld, gx);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ dot helpers */

/* Dot product of linear f32 vector `sv` in LDS with bf16 global weight row `wr`.
 * Uses hardware global_load_tr_b128 (8x8 bf16 transpose across 8-lane groups) so lane `l`
 * receives wr[j + l + t*32] for t=0..7, matching sv[j + l + t*32] with 0 LDS bank conflicts. */
template <int kU>
__device__ __forceinline__ float wave_dot_f32_tr(const float* __restrict__ sv,
                                                 const uint16_t* __restrict__ wr,
                                                 long HN, int lane) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    float acc = 0.0f;
    long  j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        if constexpr (kU == 4) {
            for (; j + kPer * 4 <= HN; j += kPer * 4) {
                const r4d_u32x4 v0 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + 0 * kPer + woff));
                const r4d_u32x4 v1 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + 1 * kPer + woff));
                const r4d_u32x4 v2 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + 2 * kPer + woff));
                const r4d_u32x4 v3 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + 3 * kPer + woff));
                float wf[8];
                bf8_f_u4(v0, wf);
#pragma unroll
                for (int t = 0; t < 8; ++t) acc = fmaf(sv[j + 0 * kPer + lane + (long)t * kWave], wf[t], acc);
                bf8_f_u4(v1, wf);
#pragma unroll
                for (int t = 0; t < 8; ++t) acc = fmaf(sv[j + 1 * kPer + lane + (long)t * kWave], wf[t], acc);
                bf8_f_u4(v2, wf);
#pragma unroll
                for (int t = 0; t < 8; ++t) acc = fmaf(sv[j + 2 * kPer + lane + (long)t * kWave], wf[t], acc);
                bf8_f_u4(v3, wf);
#pragma unroll
                for (int t = 0; t < 8; ++t) acc = fmaf(sv[j + 3 * kPer + lane + (long)t * kWave], wf[t], acc);
            }
        }
        for (; j + kPer <= HN; j += kPer) {
            const r4d_u32x4 v = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + woff));
            float wf[8];
            bf8_f_u4(v, wf);
#pragma unroll
            for (int t = 0; t < 8; ++t)
                acc = fmaf(sv[j + lane + (long)t * kWave], wf[t], acc);
        }
    }
    for (long i = j + lane; i < HN; i += kWave) acc = fmaf(sv[i], bf16_to_f32(wr[i]), acc);
    return acc;
}

template <int RG>
__device__ __forceinline__ void wave_dot_f32_rows_tail(const float* __restrict__ sv, long sv_ld,
                                                       const uint16_t* __restrict__ wr,
                                                       long j, long lr, int lane,
                                                       float (&acc)[RG]) {
    const uint32_t tail_unaligned =
        ((uint32_t)(uintptr_t)(wr + j) & 3u) | ((uint32_t)sv_ld & 1u) | ((uint32_t)j & 1u);
    if (tail_unaligned == 0u) {
        for (; j + kWave * 2 <= lr; j += kWave * 2) {
            const uint32_t pk = *(const uint32_t*)(wr + j + lane * 2);
            const float    w0 = bf16w_lo(pk);
            const float    w1 = bf16w_hi(pk);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float2 s2 = *(const float2*)(sv + (long)r * sv_ld + j + lane * 2);
                acc[r] = fmaf(s2.x, w0, acc[r]);
                acc[r] = fmaf(s2.y, w1, acc[r]);
            }
        }
    }
    for (long i = j + lane; i < lr; i += kWave) {
        const float wv = bf16_to_f32(wr[i]);
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[r] = fmaf(sv[(long)r * sv_ld + i], wv, acc[r]);
    }
}

template <int RG>
__device__ __forceinline__ void wave_dot_f32_rows_gen(const float* __restrict__ sv, long sv_ld,
                                                      const uint16_t* __restrict__ wr, long lr,
                                                      int lane, float (&acc)[RG]) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
    long j = 0;
    if (((uint32_t)(uintptr_t)wr & 15u) == 0u) {
        for (; j + kPer <= lr; j += kPer) {
            const r4d_u32x4 v = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + woff));
            float wf[8];
            bf8_f_u4(v, wf);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int   jj = lane + t * kWave;
                const float wv = wf[t];
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] = fmaf(sv[(long)r * sv_ld + j + jj], wv, acc[r]);
            }
        }
    }
    wave_dot_f32_rows_tail<RG>(sv, sv_ld, wr, j, lr, lane, acc);
}

/* ============================================================================ Path 1a: M == 1 (or fallback M <= 8) */

template <bool WR>
__device__ __forceinline__ void hc_read_f32_a_body(
    const float* __restrict__ h, const float* __restrict__ w,
    const uint16_t* __restrict__ down, const uint16_t* __restrict__ injw,
    float* __restrict__ dout, float* __restrict__ inj, float* __restrict__ scaleout,
    long rows, long n, int hc, long lr, long ta, long hrow, long irow,
    float eps, float wadd, unsigned bx, unsigned by, unsigned xpub,
    const uint16_t* yv = nullptr, const float* injp = nullptr,
    float* hstash = nullptr, long yrow = 0, long iprow = 0) {
    extern __shared__ __attribute__((aligned(16))) float sN[];
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    static_assert(sizeof(s_part) + sizeof(s_scale) == kHcF32ReadAStaticLds,
                  "sN sizing matches static LDS");

    const long r = by;
    if (r >= rows) return;
    const long HN  = (long)hc * n;
    const bool pub = (bx == xpub);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const float* hp = h + r * hrow;

    if constexpr (WR) {
        if (tid < hc) s_scale[tid] = injp[r * iprow + tid];
        lds_barrier();
        const uint16_t* yp = yv + r * yrow;
        float*          hs = hstash + r * HN;
        for (int c = 0; c < hc; ++c) {
            const long  cb = (long)c * n;
            const float gc = s_scale[c];
            float acc = 0.0f;
            for (long i = tid; i < n; i += kThreads) {
                const float hf = fmaf(gc, bf16_to_f32(yp[i]), hp[cb + i]);
                sN[cb + i] = hf;
                if (pub) hs[cb + i] = hf;
                acc = fmaf(hf, hf, acc);
            }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        lds_barrier();
        if (tid < hc) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        lds_barrier();
        for (int c = 0; c < hc; ++c) {
            const long  cb = (long)c * n;
            const float sc = s_scale[c];
            for (long i = tid; i < n; i += kThreads) {
                sN[cb + i] = sN[cb + i] * sc * (w[cb + i] + wadd);
            }
        }
        lds_barrier();
    } else {
        constexpr int kPre = 4;
        for (int c = 0; c < hc; ++c) {
            const long cb = (long)c * n;
            float acc = 0.0f;
            long  i = tid;
            for (; i + (long)(kPre - 1) * kThreads < n; i += (long)kPre * kThreads) {
                float hv[kPre];
#pragma unroll
                for (int p = 0; p < kPre; ++p) hv[p] = hp[cb + i + (long)p * kThreads];
#pragma unroll
                for (int p = 0; p < kPre; ++p) {
                    sN[cb + i + (long)p * kThreads] = hv[p];
                    acc = fmaf(hv[p], hv[p], acc);
                }
            }
            for (; i < n; i += kThreads) {
                const float v = hp[cb + i];
                sN[cb + i] = v;
                acc = fmaf(v, v, acc);
            }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        lds_barrier();
        if (tid < hc) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        lds_barrier();
        for (int c = 0; c < hc; ++c) {
            const long  cb = (long)c * n;
            const float sc = s_scale[c];
            long i = tid;
            for (; i + (long)(kPre - 1) * kThreads < n; i += (long)kPre * kThreads) {
                float wv[kPre];
#pragma unroll
                for (int p = 0; p < kPre; ++p) wv[p] = w[cb + i + (long)p * kThreads];
#pragma unroll
                for (int p = 0; p < kPre; ++p) {
                    const long e = cb + i + (long)p * kThreads;
                    sN[e] = sN[e] * sc * (wv[p] + wadd);
                }
            }
            for (; i < n; i += kThreads) {
                sN[cb + i] = sN[cb + i] * sc * (w[cb + i] + wadd);
            }
        }
        lds_barrier();
    }

    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)bx * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        const uint16_t* wr = down + k * HN;
        float acc = wave_dot_f32_tr<kDotU>(sN, wr, HN, lane);
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = siluf_(acc * inv_hc);
    }

    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const uint16_t* wr = injw + (long)c * HN;
            float acc = wave_dot_f32_tr<kDotU>(sN, wr, HN, lane);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = 2.0f * sigmoidf_(acc * inv_hc);
        }
    }
}

template <class CH>
__global__ __launch_bounds__(kThreads)
void hc_read_f32_a_kernel(const float* __restrict__ h, const float* __restrict__ w,
                          const uint16_t* __restrict__ down, const uint16_t* __restrict__ injw,
                          float* __restrict__ dout, float* __restrict__ inj,
                          float* __restrict__ scaleout,
                          long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                          float eps, float wadd, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    hc_read_f32_a_body<false>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr, ta, hrow,
                              irow, eps, wadd, lin % gx, lin / gx, gx - 1u);
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kThreads)
void hc_read_f32_aw_kernel(const float* __restrict__ h, const float* __restrict__ w,
                           const uint16_t* __restrict__ down, const uint16_t* __restrict__ injw,
                           float* __restrict__ dout, float* __restrict__ inj,
                           float* __restrict__ scaleout,
                           long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                           float eps, float wadd, const uint16_t* yv,
                           const float* __restrict__ injp, float* hstash,
                           long yrow, long iprow, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    hc_read_f32_a_body<true>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr, ta, hrow,
                             irow, eps, wadd, lin % gx, lin / gx, gx - 1u, yv, injp,
                             hstash, yrow, iprow);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ Path 1b: M in 2..8 Form-G f32 down */

/* Multi-row Form-G f32 down + RMSNorm + inject: each block owns one stream c in 0..hc-1 and one
 * 16-column tile t of down (or the hc-row inject tile t == ntd), reading down/injw ONCE across
 * all RG rows in 256-wide streaming LDS chunks with commuted f32 RMSNorm scale. */
template <int RG, bool CH>
__device__ __forceinline__ void hc_read_f32_g_down_body(
    const float* __restrict__ h, const float* __restrict__ w,
    const uint16_t* __restrict__ down, const uint16_t* __restrict__ injw,
    float* __restrict__ dout, float* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long n, int hc, long lr, long hrow, long irow, float eps, float wadd, int ntd) {
    __shared__ __attribute__((aligned(16))) float sN[RG][kHcF32GChunk];
    __shared__ float    s_ss[kWaves][RG];
    __shared__ float    s_scale[RG];
    __shared__ float    s_out[RG][kHcF32GTile];
    __shared__ unsigned s_last;

    const int  tid   = threadIdx.x;
    const int  lane  = tid & (kWave - 1);
    const int  wave  = tid / kWave;
    const int  t     = (int)blockIdx.x / hc;
    const int  c     = (int)blockIdx.x % hc;
    const bool itile = (t == ntd);
    const long HN    = (long)hc * n;
    const long cbase = (long)c * n;
    const long woff  = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);

    const long j0   = (long)t * kHcF32GTile + wave;
    const long j1   = j0 + kWaves;
    const bool has0 = itile ? (wave < hc) : (j0 < lr);
    const bool has1 = (!itile) && (j1 < lr);
    const uint16_t* const wr0 = has0
        ? ((itile ? (injw + (long)wave * HN) : (down + j0 * HN)) + cbase)
        : nullptr;
    const uint16_t* const wr1 = has1 ? (down + j1 * HN + cbase) : nullptr;

    /* Preload constant weight chunk 0 (down/injw + norm gain w) before chained wait. */
    r4d_u32x4 v0 = { 0u, 0u, 0u, 0u };
    r4d_u32x4 v1 = { 0u, 0u, 0u, 0u };
    if (wr0) v0 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr0 + woff));
    if (wr1) v1 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr1 + woff));
    float w_cur = w[cbase + tid] + wadd;
    if constexpr (CH) r4d_chain_wait();

    float ss[RG], acc0[RG], acc1[RG];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        ss[r]   = 0.0f;
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    for (long k0 = 0; k0 < n; k0 += kHcF32GChunk) {
        float hv[RG];
#pragma unroll
        for (int r = 0; r < RG; ++r) hv[r] = h[(long)r * hrow + cbase + k0 + tid];

        const long kn      = k0 + kHcF32GChunk;
        const bool has_nxt = (kn < n);
        r4d_u32x4 nv0 = { 0u, 0u, 0u, 0u };
        r4d_u32x4 nv1 = { 0u, 0u, 0u, 0u };
        float w_nxt = 0.0f;
        if (has_nxt) {
            if (wr0) nv0 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr0 + kn + woff));
            if (wr1) nv1 = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr1 + kn + woff));
            w_nxt = w[cbase + kn + tid] + wadd;
        }

#pragma unroll
        for (int r = 0; r < RG; ++r) {
            ss[r]      = fmaf(hv[r], hv[r], ss[r]);
            sN[r][tid] = hv[r] * w_cur;
        }
        lds_barrier();

        if (wr0 && wr1) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t w0q = v0[q], w1q = v1[q];
                const float f0a = bf16w_lo(w0q), f1a = bf16w_lo(w1q);
                const float f0b = bf16w_hi(w0q), f1b = bf16w_hi(w1q);
                const int   ia  = lane + (2 * q) * kWave;
                const int   ib  = lane + (2 * q + 1) * kWave;
#pragma unroll
                for (int r = 0; r < RG; ++r) {
                    const float nva = sN[r][ia];
                    acc0[r] = fmaf(nva, f0a, acc0[r]);
                    acc1[r] = fmaf(nva, f1a, acc1[r]);
                    const float nvb = sN[r][ib];
                    acc0[r] = fmaf(nvb, f0b, acc0[r]);
                    acc1[r] = fmaf(nvb, f1b, acc1[r]);
                }
            }
        } else if (wr0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t w0q = v0[q];
                const float f0a = bf16w_lo(w0q), f0b = bf16w_hi(w0q);
                const int   ia  = lane + (2 * q) * kWave;
                const int   ib  = lane + (2 * q + 1) * kWave;
#pragma unroll
                for (int r = 0; r < RG; ++r) {
                    acc0[r] = fmaf(sN[r][ia], f0a, acc0[r]);
                    acc0[r] = fmaf(sN[r][ib], f0b, acc0[r]);
                }
            }
        }
        if (has_nxt) lds_barrier();
        v0    = nv0;
        v1    = nv1;
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const float ws = wave_sum(ss[r]);
        if (lane == 0) s_ss[wave][r] = ws;
    }
    lds_barrier();
    if (tid < RG) {
        float tot = 0.0f;
#pragma unroll
        for (int kw = 0; kw < kWaves; ++kw) tot += s_ss[kw][tid];
        const float sc = __frsqrt_rn(tot / (float)n + eps);
        s_scale[tid] = sc;
        if (t == 0 && scaleout) scaleout[(long)tid * kHcMax + c] = sc;
    }
    lds_barrier();

#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const float sc = s_scale[r];
        const float a0 = has0 ? (wave_sum(acc0[r]) * sc) : 0.0f;
        const float a1 = has1 ? (wave_sum(acc1[r]) * sc) : 0.0f;
        if (lane == 0) {
            s_out[r][wave]          = a0;
            s_out[r][wave + kWaves] = a1;
        }
    }
    lds_barrier();

    const long   pstride = (long)RG * kHcF32GTile;
    float* const pt      = part + (long)t * (long)hc * pstride;
    if (tid < RG * kHcF32GTile) {
        const int r = tid / kHcF32GTile, col = tid % kHcF32GTile;
        pt[(long)c * pstride + tid] = s_out[r][col];
    }

    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = (__hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL,
                                         __HIP_MEMORY_SCOPE_AGENT) + 1u) == (unsigned)hc;
    __syncthreads();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (tid < RG * kHcF32GTile) {
        const int    r      = tid / kHcF32GTile;
        const int    col    = tid % kHcF32GTile;
        const float* pp     = pt + tid;
        float        acc    = 0.0f;
        for (int s = 0; s < hc; ++s) acc += pp[(long)s * pstride];
        const float inv_hc = 1.0f / (float)hc;
        if (!itile) {
            const long k = (long)t * kHcF32GTile + col;
            if (k < lr) dout[(long)r * lr + k] = siluf_(acc * inv_hc);
        } else if (col < hc && inj) {
            inj[(long)r * irow + col] = 2.0f * sigmoidf_(acc * inv_hc);
        }
    }
    __syncthreads();
    if (tid == 0) __hip_atomic_store(&tctr[t], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <int RG, class CH_>
__global__ __launch_bounds__(kThreads)
void hc_read_f32_g_down_kernel(const float* __restrict__ h, const float* __restrict__ w,
                               const uint16_t* __restrict__ down,
                               const uint16_t* __restrict__ injw,
                               float* __restrict__ dout, float* __restrict__ inj,
                               float* __restrict__ scaleout, float* __restrict__ part,
                               unsigned int* __restrict__ tctr,
                               long n, int hc, long lr, long hrow, long irow,
                               float eps, float wadd, int ntd) {
    if constexpr (CH_::on) R4D_CHAIN_PREWAIT_FLUSH();
    hc_read_f32_g_down_body<RG, CH_::on>(h, w, down, injw, dout, inj, scaleout, part, tctr,
                                         n, hc, lr, hrow, irow, eps, wadd, ntd);
    if constexpr (CH_::on) r4d_chain_done();
}

/* ============================================================================ Path 1 up + mix (M <= 8) */

template <int RG, bool I8, bool CH>
__device__ __forceinline__ void hc_up_mix_f32_body(
    const uint16_t* __restrict__ up, const float* __restrict__ dbuf,
    const float* __restrict__ h, const float* __restrict__ w,
    const float* __restrict__ scalein, uint16_t* __restrict__ x,
    unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs,
    unsigned int* __restrict__ ctr, long rows, long n, int hc, long lr, long hrow, long xrow,
    long qrow, long srow, long rqrow, long rsrow, float wadd, unsigned bx, unsigned by,
    float* __restrict__ hout, long horow) {
    extern __shared__ __attribute__((aligned(16))) float sd[];
    __shared__ float s_u[RG * kUpRows];

    const long r0 = (long)by * RG;
    if (r0 >= rows) {
        if constexpr (CH) r4d_chain_wait();
        return;
    }
    const int  tid      = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb      = kUpRows / hc;
    const long i0       = (long)bx * ipb;
    const long woff     = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    const bool up_tr_ok = ((lr & 7) == 0) && (((uintptr_t)up & 15u) == 0u) && (lr >= kWave * 8);

    /* Preload first up chunk and norm weights before chained wait. */
    r4d_u32x4 v_cur = { 0u, 0u, 0u, 0u };
    if (up_tr_ok) {
        const long j0 = (long)(wave / ipb) * n + i0 + wave % ipb;
        v_cur = __builtin_bit_cast(r4d_u32x4, load_tr_b128(up + j0 * lr + woff));
    }
    const bool one = RG * ipb <= kThreads;
    float Npre[kHcMax];
    if (one && tid < RG * ipb) {
        const int  ii = tid % ipb;
        const long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            Npre[c] = w[(long)c * n + i] + wadd;
        }
    }
    if constexpr (CH) r4d_chain_wait();

    if (one && tid < RG * ipb) {
        const int  rl = tid / ipb, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        const long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            const long  j  = (long)c * n + i;
            const float hf = h[r * hrow + j];
            if (hout && r0 + rl < rows) hout[r * horow + j] = hf;
            Npre[c] = hf * scalein[r * kHcMax + c] * Npre[c];
        }
    }

    if (((lr & 3) == 0) && (((uintptr_t)dbuf & 15u) == 0u)) {
        const long lr4 = lr >> 2;
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long k = tid; k < lr4; k += kThreads) {
                const float4 dv = live ? *(const float4*)(dbuf + (r0 + r) * lr + k * 4)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *(float4*)(sd + (long)r * lr + k * 4) = dv;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long k = tid; k < lr; k += kThreads) {
                sd[(long)r * lr + k] = live ? dbuf[(r0 + r) * lr + k] : 0.0f;
            }
        }
    }
    lds_barrier();

    if (up_tr_ok) {
        constexpr long kPer = kWave * 8;
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j_cur = (long)(t / ipb) * n + i0 + t % ipb;
            const uint16_t* const wr = up + j_cur * lr;
            r4d_u32x4 v_nxt = { 0u, 0u, 0u, 0u };
            if (t + kWaves < kUpRows) {
                const int  tn    = t + kWaves;
                const long j_nxt = (long)(tn / ipb) * n + i0 + tn % ipb;
                v_nxt = __builtin_bit_cast(r4d_u32x4, load_tr_b128(up + j_nxt * lr + woff));
            }
            float acc[RG];
#pragma unroll
            for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
            {
                float wf[8];
                bf8_f_u4(v_cur, wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int   jj = lane + e * kWave;
                    const float wv = wf[e];
#pragma unroll
                    for (int r = 0; r < RG; ++r) acc[r] = fmaf(sd[(long)r * lr + jj], wv, acc[r]);
                }
            }
            long j = kPer;
            for (; j + kPer <= lr; j += kPer) {
                const r4d_u32x4 v = __builtin_bit_cast(r4d_u32x4, load_tr_b128(wr + j + woff));
                float wf[8];
                bf8_f_u4(v, wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int   jj = lane + e * kWave;
                    const float wv = wf[e];
#pragma unroll
                    for (int r = 0; r < RG; ++r)
                        acc[r] = fmaf(sd[(long)r * lr + j + jj], wv, acc[r]);
                }
            }
            if (j < lr) wave_dot_f32_rows_tail<RG>(sd, lr, wr, j, lr, lane, acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kUpRows + t] = sigmoidf_(a);
            }
            v_cur = v_nxt;
        }
    } else {
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j = (long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_f32_rows_gen<RG>(sd, lr, up + j * lr, lr, lane, acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kUpRows + t] = sigmoidf_(a);
            }
        }
    }
    lds_barrier();

    const float inv_hc = 1.0f / (float)hc;
    if (one) {
        if (tid < RG * ipb) {
            const int  rl = tid / ipb, ii = tid - rl * ipb;
            const long r  = r0 + rl;
            if (r < rows) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    acc = fmaf(s_u[rl * kUpRows + c * ipb + ii], Npre[c], acc);
                }
                x[r * xrow + i0 + ii] = f32_to_bf16(acc * inv_hc);
            }
        }
    } else {
        for (int idx = tid; idx < RG * ipb; idx += kThreads) {
            const int  rl = idx / ipb, ii = idx - rl * ipb;
            const long r  = r0 + rl;
            if (r >= rows) continue;
            const long i = i0 + ii;
            float acc = 0.0f;
            for (int c = 0; c < hc; ++c) {
                const long  j  = (long)c * n + i;
                const float hf = h[r * hrow + j];
                if (hout) hout[r * horow + j] = hf;
                const float Nv = hf * scalein[r * kHcMax + c] * (w[j] + wadd);
                acc = fmaf(s_u[rl * kUpRows + c * ipb + ii], Nv, acc);
            }
            x[r * xrow + i] = f32_to_bf16(acc * inv_hc);
        }
    }
    if ((!q && !rq) || !ctr) return;

    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const uint16_t* const xr = x + r * xrow + base;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(xr[lane * 4 + j]);
    if (q) {
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) qs[r * srow + base / kUpTB] = sc;
        *(unsigned*)(q + r * qrow + base + lane * 4) =
            (unsigned)q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    }
    if (rq) hc_rot_group<I8>(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
}

template <int RG, bool I8, class CH_>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_f32_kernel(const uint16_t* __restrict__ up, const float* __restrict__ dbuf,
                          const float* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein, uint16_t* __restrict__ x,
                          unsigned char* __restrict__ q, float* __restrict__ qs,
                          unsigned char* __restrict__ rq, float* __restrict__ rqs,
                          unsigned int* __restrict__ ctr, long rows, long n, int hc, long lr,
                          long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
                          float wadd, float* __restrict__ hout, long horow, uint32_t gx) {
    if constexpr (CH_::on) R4D_CHAIN_PREWAIT_FLUSH();
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    hc_up_mix_f32_body<RG, I8, CH_::on>(up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr,
                                        rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow,
                                        wadd, lin % gx, lin / gx, hout, horow);
    if constexpr (CH_::on) r4d_chain_done();
}

/* ============================================================================ Path 2: deterministic prefill / general */

/* Stage 1: per-stream RMS scale + fused single-pass inject gains; 1 block per row,
 * fixed 256-thread strided reduction independent of M. */
__device__ __forceinline__ void hc_f32_rms_inj_body(
    const float* __restrict__ h, const float* __restrict__ w,
    const uint16_t* __restrict__ injw, float* __restrict__ inj, float* __restrict__ scaleout,
    long rows, long n, int hc, long hrow, long irow, float eps, float wadd) {
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_rs[kHcMax];
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const float* const hp = h + r * hrow;

    const bool vec8 = ((n & 7) == 0) &&
                      vec16_f32_ok(h, (uint64_t)hrow) &&
                      (((uintptr_t)w & 15u) == 0u) &&
                      (!injw || (((uintptr_t)injw & 15u) == 0u));

    if (vec8) {
        const long n8 = n >> 3;
        for (int c = 0; c < hc; ++c) {
            const float* const hpc = hp + (long)c * n;
            float ss = 0.0f;
            for (long q = tid; q < n8; q += kThreads) {
                const float4 h0 = *(const float4*)(hpc + 8 * q);
                const float4 h1 = *(const float4*)(hpc + 8 * q + 4);
                ss = fmaf(h0.x, h0.x, ss); ss = fmaf(h0.y, h0.y, ss);
                ss = fmaf(h0.z, h0.z, ss); ss = fmaf(h0.w, h0.w, ss);
                ss = fmaf(h1.x, h1.x, ss); ss = fmaf(h1.y, h1.y, ss);
                ss = fmaf(h1.z, h1.z, ss); ss = fmaf(h1.w, h1.w, ss);
            }
            ss = wave_sum(ss);
            if (lane == 0) s_part[wave][c] = ss;
        }
    } else {
        for (int c = 0; c < hc; ++c) {
            const long cb = (long)c * n;
            float ss = 0.0f;
            for (long i = tid; i < n; i += kThreads) {
                const float v = hp[cb + i];
                ss = fmaf(v, v, ss);
            }
            ss = wave_sum(ss);
            if (lane == 0) s_part[wave][c] = ss;
        }
    }
    lds_barrier();
    if (tid < hc) {
        float tot = 0.0f;
#pragma unroll
        for (int kw = 0; kw < kWaves; ++kw) tot += s_part[kw][tid];
        const float sc = __frsqrt_rn(tot / (float)n + eps);
        s_rs[tid] = sc;
        scaleout[r * kHcMax + tid] = sc;
    }
    if (!injw || !inj) return;
    lds_barrier();

    const long  HN     = (long)hc * n;
    const float inv_hc = 1.0f / (float)hc;
    float acc[kHcMax];
#pragma unroll
    for (int c = 0; c < kHcMax; ++c) acc[c] = 0.0f;

    if (vec8) {
        const long n8 = n >> 3;
        for (int s = 0; s < hc; ++s) {
            const long  sb = (long)s * n;
            const float rs = s_rs[s];
            for (long q = tid; q < n8; q += kThreads) {
                const long   j  = sb + 8 * q;
                const float4 h0 = *(const float4*)(hp + j);
                const float4 h1 = *(const float4*)(hp + j + 4);
                const float4 w0 = *(const float4*)(w + j);
                const float4 w1 = *(const float4*)(w + j + 4);
                const float nv[8] = {
                    h0.x * rs * (w0.x + wadd), h0.y * rs * (w0.y + wadd),
                    h0.z * rs * (w0.z + wadd), h0.w * rs * (w0.w + wadd),
                    h1.x * rs * (w1.x + wadd), h1.y * rs * (w1.y + wadd),
                    h1.z * rs * (w1.z + wadd), h1.w * rs * (w1.w + wadd),
                };
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    const uint4 pk = *(const uint4*)(injw + (long)c * HN + j);
                    float wf[8];
                    bf8_f(pk, wf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[c] = fmaf(nv[e], wf[e], acc[c]);
                }
            }
        }
    } else {
        for (int s = 0; s < hc; ++s) {
            const long  sb = (long)s * n;
            const float rs = s_rs[s];
            for (long i = tid; i < n; i += kThreads) {
                const long  j  = sb + i;
                const float nv = hp[j] * rs * (w[j] + wadd);
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    acc[c] = fmaf(nv, bf16_to_f32(injw[(long)c * HN + j]), acc[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < kHcMax; ++c) {
        if (c >= hc) break;
        const float ws = wave_sum(acc[c]);
        if (lane == 0) s_part[wave][c] = ws;
    }
    lds_barrier();
    if (tid < hc) {
        float tot = 0.0f;
#pragma unroll
        for (int kw = 0; kw < kWaves; ++kw) tot += s_part[kw][tid];
        inj[r * irow + tid] = 2.0f * sigmoidf_(tot * inv_hc);
    }
}

template <class CH>
__global__ __launch_bounds__(kThreads)
void hc_f32_rms_inj_kernel(const float* __restrict__ h, const float* __restrict__ w,
                           const uint16_t* __restrict__ injw, float* __restrict__ inj,
                           float* __restrict__ scaleout, long rows, long n, int hc,
                           long hrow, long irow, float eps, float wadd) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_f32_rms_inj_body(h, w, injw, inj, scaleout, rows, n, hc, hrow, irow, eps, wadd);
    if constexpr (CH::on) r4d_chain_done();
}

/* Stage 2: deterministic 32x64 tiled f32 down projection (128 threads = 4 waves, 4x4 thread
 * tile, XOR-swizzled bank-conflict-free float4 LDS, outer stream loop c = 0..hc-1 eliminating
 * inner k / n division, fixed K-step 32 independent of M). */
constexpr int kDnThreads = 128;
constexpr int kDnBM      = 32;
constexpr int kDnBN      = 64;
constexpr int kDnBK      = 32;

__device__ __forceinline__ void hc_f32_down_tiled_body(
    const float* __restrict__ h, const float* __restrict__ w,
    const float* __restrict__ scalein, const uint16_t* __restrict__ down,
    float* __restrict__ dout, long rows, long n, int hc, long lr, long hrow, float wadd,
    uint32_t gx) {
    __shared__ __attribute__((aligned(16))) float As[kDnBK][kDnBM];
    __shared__ __attribute__((aligned(16))) float Bs[kDnBK][kDnBN];

    const int  tid = threadIdx.x;
    const int  wave = tid >> 5;
    const int  lane = tid & 31;
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const uint32_t by  = lin / gx;
    const long r0   = (long)by * kDnBM;
    const long j0   = (long)bx * kDnBN;
    if (r0 >= rows || j0 >= lr) return;
    const long HN = (long)hc * n;

    /* 4 waves cover 32x64: 2 in M (16 rows each) x 2 in N (32 cols each).
     * Within each wave: lm = lane >> 3 (0..3 -> 4 rows), ln = lane & 7 (0..7 -> 4 cols). */
    const int wave_m   = wave >> 1;
    const int wave_n   = wave & 1;
    const int row_base = (wave_m * 4 + (lane >> 3)) * 4;
    const int col_base = (wave_n * 8 + (lane & 7)) * 4;

    float acc[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;

    /* Load coordinates for As (32x32 = 256 float4s -> 2 per thread) and Bs (64x32 = 256 uint4s -> 2). */
    const int aq   = tid & 7;
    const int ak4  = aq * 4;
    const int ar0  = tid >> 3;        /* 0..15; pass p=0,1 -> ar0, ar0+16 */
    const int as0  = ar0 ^ (aq << 2);
    const int as1  = (ar0 + 16) ^ (aq << 2);
    const long rA0 = r0 + ar0;
    const long rA1 = r0 + ar0 + 16;

    const int bq   = tid & 3;
    const int bk8  = bq * 8;
    const int bj0  = tid >> 2;        /* 0..31; pass p=0,1 -> bj0, bj0+32 */
    const int bs0  = bj0 ^ (bq << 3);
    const int bs1  = (bj0 + 32) ^ (bq << 3);
    const long jB0 = j0 + bj0;
    const long jB1 = j0 + bj0 + 32;

    const bool fast_vec = ((n & 31) == 0) &&
                          vec16_f32_ok(h, (uint64_t)hrow) &&
                          (((uintptr_t)w & 15u) == 0u) &&
                          (((uintptr_t)down & 15u) == 0u);

    for (int c = 0; c < hc; ++c) {
        const long  cbase = (long)c * n;
        const float sc0   = (rA0 < rows) ? scalein[rA0 * kHcMax + c] : 0.0f;
        const float sc1   = (rA1 < rows) ? scalein[rA1 * kHcMax + c] : 0.0f;

        if (fast_vec) {
            for (long k0 = 0; k0 < n; k0 += kDnBK) {
                const float4 wv  = *(const float4*)(w + cbase + k0 + ak4);
                const float4 hv0 = (rA0 < rows) ? *(const float4*)(h + rA0 * hrow + cbase + k0 + ak4)
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 hv1 = (rA1 < rows) ? *(const float4*)(h + rA1 * hrow + cbase + k0 + ak4)
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint4  dv0 = (jB0 < lr)   ? *(const uint4*)(down + jB0 * HN + cbase + k0 + bk8)
                                                : make_uint4(0u, 0u, 0u, 0u);
                const uint4  dv1 = (jB1 < lr)   ? *(const uint4*)(down + jB1 * HN + cbase + k0 + bk8)
                                                : make_uint4(0u, 0u, 0u, 0u);

                const float wx = wv.x + wadd, wy = wv.y + wadd, wz = wv.z + wadd, ww = wv.w + wadd;
                As[ak4 + 0][as0] = hv0.x * sc0 * wx; As[ak4 + 1][as0] = hv0.y * sc0 * wy;
                As[ak4 + 2][as0] = hv0.z * sc0 * wz; As[ak4 + 3][as0] = hv0.w * sc0 * ww;
                As[ak4 + 0][as1] = hv1.x * sc1 * wx; As[ak4 + 1][as1] = hv1.y * sc1 * wy;
                As[ak4 + 2][as1] = hv1.z * sc1 * wz; As[ak4 + 3][as1] = hv1.w * sc1 * ww;

                float bf0[8], bf1[8];
                bf8_f(dv0, bf0);
                bf8_f(dv1, bf1);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    Bs[bk8 + e][bs0] = bf0[e];
                    Bs[bk8 + e][bs1] = bf1[e];
                }
                lds_barrier();

#pragma unroll
                for (int kk = 0; kk < kDnBK; ++kk) {
                    const float4 av = *(const float4*)(&As[kk][row_base ^ ((kk >> 2) << 2)]);
                    const float4 bv = *(const float4*)(&Bs[kk][col_base ^ ((kk >> 3) << 3)]);
                    acc[0][0] = fmaf(av.x, bv.x, acc[0][0]); acc[0][1] = fmaf(av.x, bv.y, acc[0][1]);
                    acc[0][2] = fmaf(av.x, bv.z, acc[0][2]); acc[0][3] = fmaf(av.x, bv.w, acc[0][3]);
                    acc[1][0] = fmaf(av.y, bv.x, acc[1][0]); acc[1][1] = fmaf(av.y, bv.y, acc[1][1]);
                    acc[1][2] = fmaf(av.y, bv.z, acc[1][2]); acc[1][3] = fmaf(av.y, bv.w, acc[1][3]);
                    acc[2][0] = fmaf(av.z, bv.x, acc[2][0]); acc[2][1] = fmaf(av.z, bv.y, acc[2][1]);
                    acc[2][2] = fmaf(av.z, bv.z, acc[2][2]); acc[2][3] = fmaf(av.z, bv.w, acc[2][3]);
                    acc[3][0] = fmaf(av.w, bv.x, acc[3][0]); acc[3][1] = fmaf(av.w, bv.y, acc[3][1]);
                    acc[3][2] = fmaf(av.w, bv.z, acc[3][2]); acc[3][3] = fmaf(av.w, bv.w, acc[3][3]);
                }
                lds_barrier();
            }
        } else {
            for (long k0 = 0; k0 < n; k0 += kDnBK) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const long k  = k0 + ak4 + e;
                    const bool ko = k < n;
                    const float wv = ko ? (w[cbase + k] + wadd) : 0.0f;
                    As[ak4 + e][as0] = (rA0 < rows && ko) ? (h[rA0 * hrow + cbase + k] * sc0 * wv) : 0.0f;
                    As[ak4 + e][as1] = (rA1 < rows && ko) ? (h[rA1 * hrow + cbase + k] * sc1 * wv) : 0.0f;
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const long k  = k0 + bk8 + e;
                    const bool ko = k < n;
                    Bs[bk8 + e][bs0] = (jB0 < lr && ko) ? bf16_to_f32(down[jB0 * HN + cbase + k]) : 0.0f;
                    Bs[bk8 + e][bs1] = (jB1 < lr && ko) ? bf16_to_f32(down[jB1 * HN + cbase + k]) : 0.0f;
                }
                lds_barrier();

                const int kend = (n - k0 < kDnBK) ? (int)(n - k0) : kDnBK;
                for (int kk = 0; kk < kend; ++kk) {
                    const float4 av = *(const float4*)(&As[kk][row_base ^ ((kk >> 2) << 2)]);
                    const float4 bv = *(const float4*)(&Bs[kk][col_base ^ ((kk >> 3) << 3)]);
                    acc[0][0] = fmaf(av.x, bv.x, acc[0][0]); acc[0][1] = fmaf(av.x, bv.y, acc[0][1]);
                    acc[0][2] = fmaf(av.x, bv.z, acc[0][2]); acc[0][3] = fmaf(av.x, bv.w, acc[0][3]);
                    acc[1][0] = fmaf(av.y, bv.x, acc[1][0]); acc[1][1] = fmaf(av.y, bv.y, acc[1][1]);
                    acc[1][2] = fmaf(av.y, bv.z, acc[1][2]); acc[1][3] = fmaf(av.y, bv.w, acc[1][3]);
                    acc[2][0] = fmaf(av.z, bv.x, acc[2][0]); acc[2][1] = fmaf(av.z, bv.y, acc[2][1]);
                    acc[2][2] = fmaf(av.z, bv.z, acc[2][2]); acc[2][3] = fmaf(av.z, bv.w, acc[2][3]);
                    acc[3][0] = fmaf(av.w, bv.x, acc[3][0]); acc[3][1] = fmaf(av.w, bv.y, acc[3][1]);
                    acc[3][2] = fmaf(av.w, bv.z, acc[3][2]); acc[3][3] = fmaf(av.w, bv.w, acc[3][3]);
                }
                lds_barrier();
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    const bool  out_v4 = ((lr & 3) == 0) && (((uintptr_t)dout & 15u) == 0u) && (j0 + col_base + 4 <= lr);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const long r = r0 + row_base + a;
        if (r >= rows) continue;
        if (out_v4) {
            *(float4*)(dout + r * lr + j0 + col_base) = make_float4(
                siluf_(acc[a][0] * inv_hc), siluf_(acc[a][1] * inv_hc),
                siluf_(acc[a][2] * inv_hc), siluf_(acc[a][3] * inv_hc));
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const long j = j0 + col_base + b;
                if (j < lr) dout[r * lr + j] = siluf_(acc[a][b] * inv_hc);
            }
        }
    }
}

template <class CH>
__global__ __launch_bounds__(kDnThreads)
void hc_f32_down_tiled_kernel(const float* __restrict__ h, const float* __restrict__ w,
                              const float* __restrict__ scalein, const uint16_t* __restrict__ down,
                              float* __restrict__ dout, long rows, long n, int hc, long lr,
                              long hrow, float wadd, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_f32_down_tiled_body(h, w, scalein, down, dout, rows, n, hc, lr, hrow, wadd, gx);
    if constexpr (CH::on) r4d_chain_done();
}

/* Stage 3: deterministic 32-row x 128-col fused up + stream mix + optional 128-group quant/FWHT.
 * 256 threads = 8 waves (2 in M x 4 in N), 4x4 thread tile, XOR-swizzled bank-conflict-free
 * float4 LDS, fixed K-tile 32 over lr and fixed stream order c = 0..hc-1 (M-independent, zero
 * counters). */
constexpr int kUpUR = 32;
constexpr int kUpBK = 32;

template <bool I8>
__device__ __forceinline__ void hc_f32_up_mix_tiled_body(
    const uint16_t* __restrict__ up, const float* __restrict__ dbuf,
    const float* __restrict__ h, const float* __restrict__ w,
    const float* __restrict__ scalein, uint16_t* __restrict__ x,
    unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs,
    long rows, long n, int hc, long lr, long hrow, long xrow,
    long qrow, long srow, long rqrow, long rsrow, float wadd, uint32_t gx) {
    __shared__ __attribute__((aligned(16))) float Ds[kUpBK][kUpUR];
    __shared__ union {
        __attribute__((aligned(16))) float    Us[kUpBK][kUpTB];
        __attribute__((aligned(16))) uint16_t sx[kUpUR][kUpTB];
    } u;

    const int  tid  = threadIdx.x;
    const int  lane = tid & (kWave - 1);
    const int  wave = tid >> 5;
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const uint32_t by  = lin / gx;
    const long i0   = (long)bx * kUpTB;
    const long r0   = (long)by * kUpUR;
    if (r0 >= rows) return;

    /* 8 waves cover 32x128: 2 in M (16 rows each) x 4 in N (32 cols each). */
    const int wave_m   = wave >> 2;
    const int wave_n   = wave & 3;
    const int row_base = (wave_m * 4 + (lane >> 3)) * 4;
    const int col_base = (wave_n * 8 + (lane & 7)) * 4;

    float sum_x[4][4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr)
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) sum_x[rr][cc] = 0.0f;

    /* Load coordinates: Ds[32][32] = 256 float4s (1/thread); Us[32][128] = 512 uint4s (2/thread). */
    const int  dq     = tid & 7;
    const int  dk4    = dq * 4;
    const int  dr     = tid >> 3;        /* 0..31 */
    const int  swz_dr = dr ^ (dq << 2);
    const long rg_d   = r0 + dr;

    const int  uq     = tid & 3;
    const int  uk8    = uq * 8;
    const int  u_r0   = tid >> 2;        /* 0..63; pass p=0,1 -> ur0, ur0+64 */
    const int  swz_u0 = u_r0 ^ (uq << 3);
    const int  swz_u1 = (u_r0 + 64) ^ (uq << 3);
    const long ugi0   = i0 + u_r0;
    const long ugi1   = i0 + u_r0 + 64;

    const bool d_vec  = ((lr & 3) == 0) && (((uintptr_t)dbuf & 15u) == 0u);
    const bool u_vec  = ((lr & 7) == 0) && (((uintptr_t)up & 15u) == 0u);
    const bool k_mod32 = ((lr & 31) == 0) && d_vec && u_vec;
    const bool hx_vec = ((n & 3) == 0) && vec16_f32_ok(h, (uint64_t)hrow) &&
                        (((uintptr_t)w & 15u) == 0u) && (i0 + col_base + 4 <= n);

    for (int c = 0; c < hc; ++c) {
        const long cbase = (long)c * n;
        float g_acc[4][4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr)
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) g_acc[rr][cc] = 0.0f;

        if (k_mod32) {
            for (long k0 = 0; k0 < lr; k0 += kUpBK) {
                const float4 dv  = (rg_d < rows) ? *(const float4*)(dbuf + rg_d * lr + k0 + dk4)
                                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint4  pk0 = (ugi0 < n)    ? *(const uint4*)(up + (cbase + ugi0) * lr + k0 + uk8)
                                                 : make_uint4(0u, 0u, 0u, 0u);
                const uint4  pk1 = (ugi1 < n)    ? *(const uint4*)(up + (cbase + ugi1) * lr + k0 + uk8)
                                                 : make_uint4(0u, 0u, 0u, 0u);

                Ds[dk4 + 0][swz_dr] = dv.x; Ds[dk4 + 1][swz_dr] = dv.y;
                Ds[dk4 + 2][swz_dr] = dv.z; Ds[dk4 + 3][swz_dr] = dv.w;

                float uf0[8], uf1[8];
                bf8_f(pk0, uf0);
                bf8_f(pk1, uf1);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    u.Us[uk8 + e][swz_u0] = uf0[e];
                    u.Us[uk8 + e][swz_u1] = uf1[e];
                }
                lds_barrier();

#pragma unroll
                for (int kk = 0; kk < kUpBK; ++kk) {
                    const float4 dav = *(const float4*)(&Ds[kk][row_base ^ ((kk >> 2) << 2)]);
                    const float4 uav = *(const float4*)(&u.Us[kk][col_base ^ ((kk >> 3) << 3)]);
                    g_acc[0][0] = fmaf(dav.x, uav.x, g_acc[0][0]); g_acc[0][1] = fmaf(dav.x, uav.y, g_acc[0][1]);
                    g_acc[0][2] = fmaf(dav.x, uav.z, g_acc[0][2]); g_acc[0][3] = fmaf(dav.x, uav.w, g_acc[0][3]);
                    g_acc[1][0] = fmaf(dav.y, uav.x, g_acc[1][0]); g_acc[1][1] = fmaf(dav.y, uav.y, g_acc[1][1]);
                    g_acc[1][2] = fmaf(dav.y, uav.z, g_acc[1][2]); g_acc[1][3] = fmaf(dav.y, uav.w, g_acc[1][3]);
                    g_acc[2][0] = fmaf(dav.z, uav.x, g_acc[2][0]); g_acc[2][1] = fmaf(dav.z, uav.y, g_acc[2][1]);
                    g_acc[2][2] = fmaf(dav.z, uav.z, g_acc[2][2]); g_acc[2][3] = fmaf(dav.z, uav.w, g_acc[2][3]);
                    g_acc[3][0] = fmaf(dav.w, uav.x, g_acc[3][0]); g_acc[3][1] = fmaf(dav.w, uav.y, g_acc[3][1]);
                    g_acc[3][2] = fmaf(dav.w, uav.z, g_acc[3][2]); g_acc[3][3] = fmaf(dav.w, uav.w, g_acc[3][3]);
                }
                lds_barrier();
            }
        } else {
            for (long k0 = 0; k0 < lr; k0 += kUpBK) {
                if (d_vec && rg_d < rows && k0 + dk4 + 4 <= lr) {
                    const float4 dv = *(const float4*)(dbuf + rg_d * lr + k0 + dk4);
                    Ds[dk4 + 0][swz_dr] = dv.x; Ds[dk4 + 1][swz_dr] = dv.y;
                    Ds[dk4 + 2][swz_dr] = dv.z; Ds[dk4 + 3][swz_dr] = dv.w;
                } else {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const long kg = k0 + dk4 + e;
                        Ds[dk4 + e][swz_dr] = (rg_d < rows && kg < lr) ? dbuf[rg_d * lr + kg] : 0.0f;
                    }
                }
                const bool uk_full = u_vec && (k0 + uk8 + 8 <= lr);
                if (uk_full && ugi0 < n) {
                    float uf0[8];
                    bf8_f(*(const uint4*)(up + (cbase + ugi0) * lr + k0 + uk8), uf0);
#pragma unroll
                    for (int e = 0; e < 8; ++e) u.Us[uk8 + e][swz_u0] = uf0[e];
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const long kk = k0 + uk8 + e;
                        u.Us[uk8 + e][swz_u0] = (ugi0 < n && kk < lr)
                            ? bf16_to_f32(up[(cbase + ugi0) * lr + kk]) : 0.0f;
                    }
                }
                if (uk_full && ugi1 < n) {
                    float uf1[8];
                    bf8_f(*(const uint4*)(up + (cbase + ugi1) * lr + k0 + uk8), uf1);
#pragma unroll
                    for (int e = 0; e < 8; ++e) u.Us[uk8 + e][swz_u1] = uf1[e];
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const long kk = k0 + uk8 + e;
                        u.Us[uk8 + e][swz_u1] = (ugi1 < n && kk < lr)
                            ? bf16_to_f32(up[(cbase + ugi1) * lr + kk]) : 0.0f;
                    }
                }
                lds_barrier();

                const int kend = (lr - k0 < kUpBK) ? (int)(lr - k0) : kUpBK;
                for (int kk = 0; kk < kend; ++kk) {
                    const float4 dav = *(const float4*)(&Ds[kk][row_base ^ ((kk >> 2) << 2)]);
                    const float4 uav = *(const float4*)(&u.Us[kk][col_base ^ ((kk >> 3) << 3)]);
                    g_acc[0][0] = fmaf(dav.x, uav.x, g_acc[0][0]); g_acc[0][1] = fmaf(dav.x, uav.y, g_acc[0][1]);
                    g_acc[0][2] = fmaf(dav.x, uav.z, g_acc[0][2]); g_acc[0][3] = fmaf(dav.x, uav.w, g_acc[0][3]);
                    g_acc[1][0] = fmaf(dav.y, uav.x, g_acc[1][0]); g_acc[1][1] = fmaf(dav.y, uav.y, g_acc[1][1]);
                    g_acc[1][2] = fmaf(dav.y, uav.z, g_acc[1][2]); g_acc[1][3] = fmaf(dav.y, uav.w, g_acc[1][3]);
                    g_acc[2][0] = fmaf(dav.z, uav.x, g_acc[2][0]); g_acc[2][1] = fmaf(dav.z, uav.y, g_acc[2][1]);
                    g_acc[2][2] = fmaf(dav.z, uav.z, g_acc[2][2]); g_acc[2][3] = fmaf(dav.z, uav.w, g_acc[2][3]);
                    g_acc[3][0] = fmaf(dav.w, uav.x, g_acc[3][0]); g_acc[3][1] = fmaf(dav.w, uav.y, g_acc[3][1]);
                    g_acc[3][2] = fmaf(dav.w, uav.z, g_acc[3][2]); g_acc[3][3] = fmaf(dav.w, uav.w, g_acc[3][3]);
                }
                lds_barrier();
            }
        }

        if (hx_vec) {
            const float4 wv = *(const float4*)(w + cbase + i0 + col_base);
            const float  wx = wv.x + wadd, wy = wv.y + wadd, wz = wv.z + wadd, ww = wv.w + wadd;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const long r = r0 + row_base + rr;
                if (r >= rows) continue;
                const float  sc = scalein[r * kHcMax + c];
                const float4 hv = *(const float4*)(h + r * hrow + cbase + i0 + col_base);
                sum_x[rr][0] = fmaf(sigmoidf_(g_acc[rr][0]), hv.x * sc * wx, sum_x[rr][0]);
                sum_x[rr][1] = fmaf(sigmoidf_(g_acc[rr][1]), hv.y * sc * wy, sum_x[rr][1]);
                sum_x[rr][2] = fmaf(sigmoidf_(g_acc[rr][2]), hv.z * sc * wz, sum_x[rr][2]);
                sum_x[rr][3] = fmaf(sigmoidf_(g_acc[rr][3]), hv.w * sc * ww, sum_x[rr][3]);
            }
        } else {
            float wv[4];
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const long gi = i0 + col_base + cc;
                wv[cc] = (gi < n) ? (w[cbase + gi] + wadd) : 0.0f;
            }
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const long r = r0 + row_base + rr;
                if (r >= rows) continue;
                const float sc = scalein[r * kHcMax + c];
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    const long gi = i0 + col_base + cc;
                    if (gi < n) {
                        const float N = h[r * hrow + cbase + gi] * sc * wv[cc];
                        sum_x[rr][cc] = fmaf(sigmoidf_(g_acc[rr][cc]), N, sum_x[rr][cc]);
                    }
                }
            }
        }
    }

    const float inv_hc  = 1.0f / (float)hc;
    const bool  x_vec2  = (i0 + col_base + 4 <= n) &&
                          (((uintptr_t)x & 7u) == 0u) && ((xrow & 3) == 0);
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const long r = r0 + row_base + rr;
        if (r < rows && x_vec2) {
            const uint2 xpk = make_uint2(
                bf16x2_rne(sum_x[rr][0] * inv_hc, sum_x[rr][1] * inv_hc),
                bf16x2_rne(sum_x[rr][2] * inv_hc, sum_x[rr][3] * inv_hc));
            *(uint2*)(x + r * xrow + i0 + col_base) = xpk;
            if (q || rq) *(uint2*)(&u.sx[row_base + rr][col_base]) = xpk;
        } else {
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const long gi = i0 + col_base + cc;
                uint16_t xb = 0;
                if (r < rows && gi < n) {
                    xb = f32_to_bf16(sum_x[rr][cc] * inv_hc);
                    x[r * xrow + gi] = xb;
                }
                if (q || rq) u.sx[row_base + rr][col_base + cc] = xb;
            }
        }
    }
    if (!q && !rq) return;

    lds_barrier();
    constexpr int kRowsPerWave = kUpUR / kWaves;
#pragma unroll
    for (int p = 0; p < kRowsPerWave; ++p) {
        const int  lr_idx = wave + p * kWaves;
        const long r      = r0 + lr_idx;
        if (r >= rows) break;
        const uint2 xpk = *(const uint2*)(&u.sx[lr_idx][lane * 4]);
        float v[4] = {
            bf16w_lo(xpk.x), bf16w_hi(xpk.x),
            bf16w_lo(xpk.y), bf16w_hi(xpk.y),
        };
        if (q) {
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) qs[r * srow + bx] = sc;
            *(unsigned*)(q + r * qrow + i0 + lane * 4) =
                (unsigned)q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        }
        if (rq) hc_rot_group<I8>(v, lane, rq + r * rqrow + i0, rqs + r * rsrow + bx);
    }
}

template <bool I8, class CH>
__global__ __launch_bounds__(kThreads)
void hc_f32_up_mix_tiled_kernel(const uint16_t* __restrict__ up, const float* __restrict__ dbuf,
                                const float* __restrict__ h, const float* __restrict__ w,
                                const float* __restrict__ scalein, uint16_t* __restrict__ x,
                                unsigned char* __restrict__ q, float* __restrict__ qs,
                                unsigned char* __restrict__ rq, float* __restrict__ rqs,
                                long rows, long n, int hc, long lr, long hrow, long xrow,
                                long qrow, long srow, long rqrow, long rsrow, float wadd,
                                uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_f32_up_mix_tiled_body<I8>(up, dbuf, h, w, scalein, x, q, qs, rq, rqs, rows, n, hc, lr,
                                 hrow, xrow, qrow, srow, rqrow, rsrow, wadd, gx);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ host helpers */

unsigned int* hc_f32_mix_ctr(RadStream s) {
    static std::mutex m[16];
    constexpr int kSlots = 64;
    struct Slot {
        std::atomic<RadStream>     key{nullptr};
        std::atomic<unsigned int*> ctr{nullptr};
    };
    static Slot slot[16][kSlots];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_acquire);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    std::lock_guard<std::mutex> lk(m[dev]);
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_relaxed);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    int fi = -1;
    for (int i = 0; i < kSlots; ++i) {
        if (!slot[dev][i].ctr.load(std::memory_order_relaxed)) { fi = i; break; }
    }
    if (fi < 0) return nullptr;
    unsigned int* p = nullptr;
    const size_t  bytes = (size_t)(kMaxMixCtr + kHcF32GTilesMax) * sizeof(unsigned int);
    if (hipMalloc(&p, bytes) != hipSuccess || !p) return nullptr;
    if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].key.store(s, std::memory_order_relaxed);
    slot[dev][fi].ctr.store(p, std::memory_order_release);
    return p;
}

int hc_f32_up_rg(long long rows) {
    if (rows <= 1) return 1;
    return rows < 8 ? (int)rows : 8;
}

int64_t hc_read_f32_hcg_part_bytes(long long M, long long hc, long long lr) {
    const long long g_rows = std::min<long long>(M, kFastMaxRows);
    const long long ntd    = (lr + kHcF32GTile - 1) / kHcF32GTile;
    return align256((ntd + 1) * hc * g_rows * (long long)kHcF32GTile * 4);
}

int64_t hc_read_f32_scratch_total(long long M, long long n, long long hc, long long lr) {
    if (M <= 0 || n <= 0 || hc < 2 || lr <= 0) return 0;
    const long long hn          = hc * n;
    const long long hstash_rows = std::min<long long>(M, kFastMaxRows);
    const int64_t   stash_b     = align256(hstash_rows * hn * 4);
    const int64_t   part_b      = hc_read_f32_hcg_part_bytes(M, hc, lr);
    return align256(M * lr * 4) + align256(M * (long long)kHcMax * 4) + std::max(stash_b, part_b);
}

int hc_up_mix_f32_launch(const uint16_t* up, bool i8, const float* dbuf, const float* h,
                         const float* w, const float* scalein, uint16_t* x,
                         unsigned char* q, float* qs, unsigned char* rq, float* rqs,
                         unsigned int* ctr, long long rows, long long n, int hc, long long lr,
                         long long hrow, long long xrow, long long qrow, long long srow,
                         long long rqrow, long long rsrow, float wadd, RadStream s,
                         float* hout, long long horow, bool chain) {
    const int       rg    = hc_f32_up_rg(rows);
    const int       ipb   = kUpRows / hc;
    const long long gx    = n / ipb;
    const long long gy    = (rows + rg - 1) / rg;
    const long long tot   = gx * gy;
    if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3      g((unsigned)tot);
    const unsigned  lds_b = (unsigned)((long long)rg * lr * (long long)sizeof(float));
#define HC_UMF_E(RG_, I8_, CH_)                                                                   \
    R4D_EMIT(s, (hc_up_mix_f32_kernel<RG_, I8_, CH_>), g, dim3(kThreads), lds_b,                  \
             up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, (long)rows, (long)n, hc, (long)lr,  \
             (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd,      \
             hout, (long)horow, (uint32_t)gx)
#define HC_UMF_K(RG_, I8_)                                                                        \
    (chain ? HC_UMF_E(RG_, I8_, r4dchain) : HC_UMF_E(RG_, I8_, R4dUnchained))
#define HC_UMF_R(RG_) (i8 ? HC_UMF_K(RG_, true) : HC_UMF_K(RG_, false))
    switch (rg) {
        case 8:  return HC_UMF_R(8);
        case 7:  return HC_UMF_R(7);
        case 6:  return HC_UMF_R(6);
        case 5:  return HC_UMF_R(5);
        case 4:  return HC_UMF_R(4);
        case 3:  return HC_UMF_R(3);
        case 2:  return HC_UMF_R(2);
        default: return HC_UMF_R(1);
    }
#undef HC_UMF_R
#undef HC_UMF_K
#undef HC_UMF_E
}

}  // namespace

/* ============================================================================ shared exec helper */

namespace r4d_hc {

int hc_read_f32_exec(const RadArgs* a, int base_opd, const RadTensor* h,
                     const RadTensor* injp, RadStream s) {
    if (!a || !h) return R4D_NO(RAD_E_INVAL);
    const RadTensor* w    = r4d_opt(a, base_opd + 0);
    const RadTensor* down = r4d_opt(a, base_opd + 1);
    const RadTensor* up   = r4d_opt(a, base_opd + 2);
    const RadTensor* injw = r4d_opt(a, base_opd + 3);
    const RadTensor* x    = r4d_opt(a, base_opd + 4);
    const RadTensor* inj  = r4d_opt(a, base_opd + 5);
    const RadTensor* q    = r4d_opt(a, base_opd + 6);
    const RadTensor* qs   = r4d_opt(a, base_opd + 7);
    const RadTensor* rq   = r4d_opt(a, base_opd + 8);
    const RadTensor* rqs  = r4d_opt(a, base_opd + 9);
    if (!w || !down || !up || !x) return R4D_NO(RAD_E_INVAL);
    if ((injw != nullptr) != (inj != nullptr)) return R4D_NO(RAD_E_INVAL);
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if ((rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);

    const char* mix = r4d_gets(a, "mix");
    if (mix && mix[0] && std::strcmp(mix, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    if (!is_f32(h) || !is_f32(w) || !is_bf16(down) || !is_bf16(up) || !is_bf16(x))
        return R4D_NO(RAD_E_DTYPE);
    if (injw && (!is_bf16(injw) || !is_f32(inj))) return R4D_NO(RAD_E_DTYPE);

    bool i8 = false;
    if (q) {
        if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        if (!is_f32(qs)) return R4D_NO(RAD_E_DTYPE);
        i8 = (q->dtype == RAD_I8);
    }
    if (rq) {
        if (rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        if (q && rq->dtype != q->dtype) return R4D_NO(RAD_E_DTYPE);
        if (!is_f32(rqs)) return R4D_NO(RAD_E_DTYPE);
        if (!q) i8 = (rq->dtype == RAD_I8);
    }

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (n <= 0 || hc < 2 || hc > kHcMax || lr <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long HN = n * hc;

    long long rows = 0;
    const long long hrow = r4d_rows_pitch(h, HN, &rows);
    if (hrow < 0 || rows < 1) return R4D_NO(RAD_E_SHAPE);

    if (r4d_numel(w) < HN || r4d_numel(down) < lr * HN || r4d_numel(up) < HN * lr)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(down) || !r4d_contig(up)) return R4D_NO(RAD_E_STRIDE);
    if (injw && (!r4d_contig(injw) || r4d_numel(injw) < hc * HN)) return R4D_NO(RAD_E_STRIDE);

    long long xrows = 0, irows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    long long irow = hc;
    if (inj) {
        irow = r4d_rows_pitch(inj, hc, &irows);
        if (irow < 0 || irows < rows) return R4D_NO(RAD_E_STRIDE);
    }

    if (q || rq) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp || (n % kFp8Grp) != 0) return R4D_NO(RAD_E_SHAPE);
    }
    long long qrow = 0, srow = 0;
    if (q) {
        long long qrows = 0, srows = 0;
        qrow = r4d_rows_pitch(q, n, &qrows);
        srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
        if (qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        if ((((uintptr_t)q->data | (uintptr_t)qrow) & 3u) != 0u) return R4D_NO(RAD_E_ALIGN);
    }
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        long long qrows = 0, srows = 0;
        rqrow = r4d_rows_pitch(rq, n, &qrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &srows);
        if (rqrow < 0 || rsrow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_ALIGN);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(wadd)) return R4D_NO(RAD_E_SHAPE);

    const int64_t off_scale   = align256(rows * lr * 4);
    const int64_t off_hstash  = off_scale + align256(rows * (long long)kHcMax * 4);
    const int64_t hstash_rows = std::min<long long>(rows, kFastMaxRows);
    const int64_t stash_b     = align256(hstash_rows * HN * 4);
    const int64_t hcg_part_b  = hc_read_f32_hcg_part_bytes(rows, hc, lr);
    const int64_t need_bytes  = off_hstash + std::max(stash_b, hcg_part_b);
    if (!a->scratch || a->scratch_bytes < need_bytes) return R4D_NO(RAD_E_SCRATCH);

    unsigned char* const sc_base = (unsigned char*)a->scratch;
    float*         const dbuf    = (float*)sc_base;
    float*         const scale   = (float*)(sc_base + off_scale);
    float*         const hstash  = (float*)(sc_base + off_hstash);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0;

    const long long ipb    = ((kUpRows % hc) == 0) ? (kUpRows / hc) : 0;
    const int       rg     = hc_f32_up_rg(rows);
    const long long qslots = (n >= kUpTB) ? (((rows + rg - 1) / rg) * (n / kUpTB)) : 0;
    const bool any_q = (q != nullptr || rq != nullptr);
    unsigned int* const mctr = (rows <= kFastMaxRows && (any_q || rows >= 2))
                                   ? hc_f32_mix_ctr(s)
                                   : nullptr;

    const bool fast_up_ok = (rows <= kFastMaxRows) && (lr <= kFastMaxLr) &&
                            (ipb > 0) && ((n % ipb) == 0) &&
                            (!any_q || ((kUpTB % ipb) == 0 && mctr != nullptr &&
                                        qslots <= (long long)kMaxMixCtr));

    const long long hcg_nt = (lr + kHcF32GTile - 1) / kHcF32GTile;
    const bool use_g = fast_up_ok && (rows >= 2) && (mctr != nullptr) &&
                       ((n % kHcF32GChunk) == 0) &&
                       (((uintptr_t)down->data & 15u) == 0u) &&
                       (!injw || (((uintptr_t)injw->data & 15u) == 0u)) &&
                       (hcg_nt + (injw ? 1 : 0)) <= (long long)kHcF32GTilesMax;
    const bool fast_a = !use_g && fast_up_ok && (HN <= kHcF32LdsMaxHN);

    bool      aw    = false;
    long long iprow = 0;
    if (injp) {
        if (!is_f32(injp)) return R4D_NO(RAD_E_DTYPE);
        long long iprows = 0;
        iprow = r4d_rows_pitch(injp, hc, &iprows);
        if (iprow < 0 || iprows < rows) return R4D_NO(RAD_E_STRIDE);
        aw = fast_a && (!inj || inj->data != injp->data) && (x->data != h->data);
        if (!aw) {
            const bool vec8 = ((n & 7) == 0) && vec16_ok(x->data, (uint64_t)xrow) &&
                              vec16_f32_ok(h->data, (uint64_t)hrow);
            const long long wb  = ((vec8 ? (n >> 3) : n) + kThreads - 1) / kThreads;
            const long long tot = wb * rows;
            if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
            const dim3 gw((unsigned)tot);
            const int rcw = chain
                ? R4D_EMIT(s, hc_write_f32_kernel<r4dchain>, gw,
                           dim3(kThreads), 0, (const uint16_t*)x->data, (const float*)injp->data,
                           (float*)h->data, (uint32_t)rows, (uint32_t)n, (uint32_t)hc,
                           (uint64_t)xrow, (uint64_t)iprow, (uint64_t)hrow, (uint32_t)wb)
                : R4D_EMIT(s, hc_write_f32_kernel<R4dUnchained>, gw,
                           dim3(kThreads), 0, (const uint16_t*)x->data, (const float*)injp->data,
                           (float*)h->data, (uint32_t)rows, (uint32_t)n, (uint32_t)hc,
                           (uint64_t)xrow, (uint64_t)iprow, (uint64_t)hrow, (uint32_t)wb);
            if (rcw != RAD_OK) return rcw;
        }
    }

    if (use_g) {
        unsigned int* const tctr = mctr + kMaxMixCtr;
        const unsigned gx_down = (unsigned)((hcg_nt + (injw ? 1 : 0)) * hc);
        int rc1 = RAD_OK;
#define HC_F32_G(RG_, CH_)                                                                        \
    R4D_EMIT(s, (hc_read_f32_g_down_kernel<RG_, CH_>), dim3(gx_down), dim3(kThreads), 0,          \
             (const float*)h->data, (const float*)w->data, (const uint16_t*)down->data,           \
             injw ? (const uint16_t*)injw->data : nullptr, dbuf,                                  \
             inj ? (float*)inj->data : nullptr, scale, hstash, tctr,                              \
             (long)n, (int)hc, (long)lr, (long)hrow, (long)irow, eps, wadd, (int)hcg_nt)
#define HC_F32_GK(RG_) (chain ? HC_F32_G(RG_, r4dchain) : HC_F32_G(RG_, R4dUnchained))
        switch (rows) {
            case 8:  rc1 = HC_F32_GK(8); break;
            case 7:  rc1 = HC_F32_GK(7); break;
            case 6:  rc1 = HC_F32_GK(6); break;
            case 5:  rc1 = HC_F32_GK(5); break;
            case 4:  rc1 = HC_F32_GK(4); break;
            case 3:  rc1 = HC_F32_GK(3); break;
            default: rc1 = HC_F32_GK(2); break;
        }
#undef HC_F32_GK
#undef HC_F32_G
        if (rc1 != RAD_OK) return rc1;

        return hc_up_mix_f32_launch(
            (const uint16_t*)up->data, i8, dbuf,
            (const float*)h->data, (const float*)w->data, scale,
            (uint16_t*)x->data, q ? (unsigned char*)q->data : nullptr,
            q ? (float*)qs->data : nullptr, rq ? (unsigned char*)rq->data : nullptr,
            rq ? (float*)rqs->data : nullptr, any_q ? mctr : nullptr, rows, n, (int)hc, lr,
            hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s,
            nullptr, 0, chain);
    }

    if (fast_a) {
        long long ta = kDownTAMax;
        while (ta > 4 && ((lr + ta - 1) / ta) * rows < 2 * want_wg()) ta >>= 1;
        if (rows >= 4 && lr <= 256 && ta == 16) ta = 24;

        const long long gax   = (lr + ta - 1) / ta + 1LL;
        const long long gatot = gax * rows;
        if (gatot < 1LL || gatot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
        const dim3     ga((unsigned)gatot);
        const unsigned lds_a = (unsigned)(HN * (long long)sizeof(float));
        int rc1 = RAD_OK;
        if (aw) {
#define HC_F32_AW(CH_)                                                                            \
    R4D_EMIT(s, (hc_read_f32_aw_kernel<CH_>), ga, dim3(kThreads), lds_a,                          \
             (const float*)h->data, (const float*)w->data, (const uint16_t*)down->data,           \
             injw ? (const uint16_t*)injw->data : nullptr, dbuf,                                  \
             inj ? (float*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc, (long)lr,    \
             (long)ta, (long)hrow, (long)irow, eps, wadd, (const uint16_t*)x->data,               \
             (const float*)injp->data, hstash, (long)xrow, (long)iprow, (uint32_t)gax)
            rc1 = chain ? HC_F32_AW(r4dchain) : HC_F32_AW(R4dUnchained);
#undef HC_F32_AW
        } else {
#define HC_F32_A(CH_)                                                                             \
    R4D_EMIT(s, (hc_read_f32_a_kernel<CH_>), ga, dim3(kThreads), lds_a,                           \
             (const float*)h->data, (const float*)w->data, (const uint16_t*)down->data,           \
             injw ? (const uint16_t*)injw->data : nullptr, dbuf,                                  \
             inj ? (float*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc, (long)lr,    \
             (long)ta, (long)hrow, (long)irow, eps, wadd, (uint32_t)gax)
            rc1 = chain ? HC_F32_A(r4dchain) : HC_F32_A(R4dUnchained);
#undef HC_F32_A
        }
        if (rc1 != RAD_OK) return rc1;

        return hc_up_mix_f32_launch(
            (const uint16_t*)up->data, i8, dbuf,
            aw ? hstash : (const float*)h->data, (const float*)w->data, scale,
            (uint16_t*)x->data, q ? (unsigned char*)q->data : nullptr,
            q ? (float*)qs->data : nullptr, rq ? (unsigned char*)rq->data : nullptr,
            rq ? (float*)rqs->data : nullptr, any_q ? mctr : nullptr, rows, n, (int)hc, lr,
            aw ? HN : hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s,
            aw ? (float*)h->data : nullptr, hrow, chain);
    }

    /* Path 2: deterministic M-independent tiled prefill / general path. */
    int rc = chain
        ? R4D_EMIT(s, hc_f32_rms_inj_kernel<r4dchain>, dim3((unsigned)rows), dim3(kThreads), 0,
                   (const float*)h->data, (const float*)w->data,
                   injw ? (const uint16_t*)injw->data : nullptr,
                   inj ? (float*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,
                   (long)hrow, (long)irow, eps, wadd)
        : R4D_EMIT(s, hc_f32_rms_inj_kernel<R4dUnchained>, dim3((unsigned)rows), dim3(kThreads), 0,
                   (const float*)h->data, (const float*)w->data,
                   injw ? (const uint16_t*)injw->data : nullptr,
                   inj ? (float*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,
                   (long)hrow, (long)irow, eps, wadd);
    if (rc != RAD_OK) return rc;

    const long long gdx   = (lr + kDnBN - 1) / kDnBN;
    const long long gdy   = (rows + kDnBM - 1) / kDnBM;
    const long long gdtot = gdx * gdy;
    if (gdtot < 1LL || gdtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 gd((unsigned)gdtot);
    rc = chain
        ? R4D_EMIT(s, hc_f32_down_tiled_kernel<r4dchain>, gd, dim3(kDnThreads), 0,
                   (const float*)h->data, (const float*)w->data, scale,
                   (const uint16_t*)down->data, dbuf, (long)rows, (long)n, (int)hc, (long)lr,
                   (long)hrow, wadd, (uint32_t)gdx)
        : R4D_EMIT(s, hc_f32_down_tiled_kernel<R4dUnchained>, gd, dim3(kDnThreads), 0,
                   (const float*)h->data, (const float*)w->data, scale,
                   (const uint16_t*)down->data, dbuf, (long)rows, (long)n, (int)hc, (long)lr,
                   (long)hrow, wadd, (uint32_t)gdx);
    if (rc != RAD_OK) return rc;

    const long long gux   = (n + kUpTB - 1) / kUpTB;
    const long long guy   = (rows + kUpUR - 1) / kUpUR;
    const long long gutot = gux * guy;
    if (gutot < 1LL || gutot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 gu((unsigned)gutot);
#define HC_UPT_E(I8_, CH_)                                                                        \
    R4D_EMIT(s, (hc_f32_up_mix_tiled_kernel<I8_, CH_>), gu, dim3(kThreads), 0,                    \
             (const uint16_t*)up->data, dbuf, (const float*)h->data, (const float*)w->data,       \
             scale, (uint16_t*)x->data, q ? (unsigned char*)q->data : nullptr,                    \
             q ? (float*)qs->data : nullptr, rq ? (unsigned char*)rq->data : nullptr,             \
             rq ? (float*)rqs->data : nullptr, (long)rows, (long)n, (int)hc, (long)lr,            \
             (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd,      \
             (uint32_t)gux)
    return i8 ? (chain ? HC_UPT_E(true, r4dchain)  : HC_UPT_E(true, R4dUnchained))
              : (chain ? HC_UPT_E(false, r4dchain) : HC_UPT_E(false, R4dUnchained));
#undef HC_UPT_E
}

}  // namespace r4d_hc

/* ============================================================================ ABI entry points */

extern "C" int r4d_rad_hc_enter_f32(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* h = r4d_opt(a, 1);
    if (!x || !h) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_f32(h)) return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > kHcMax) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, mh = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long h_ld = r4d_rows_pitch(h, hc * n, &mh);
    if (x_ld < 0 || h_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || mh < M) return R4D_NO(RAD_E_SHAPE);

    const bool      ch   = r4d_geti_or(a, "chain", 0) != 0;
    const bool      vec8 = ((n & 7) == 0) && vec16_ok(x->data, (uint64_t)x_ld) &&
                           vec16_f32_ok(h->data, (uint64_t)h_ld);
    const long long wb   = ((vec8 ? (n >> 3) : n) + kThreads - 1) / kThreads;
    const long long tot  = wb * M;
    if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3      grid((unsigned)tot);
    return ch ? R4D_EMIT(s, hc_enter_f32_kernel<r4dchain>, grid, dim3(kThreads), 0,
                         (const uint16_t*)x->data, (float*)h->data, (uint32_t)M, (uint32_t)n,
                         (uint32_t)hc, (uint64_t)x_ld, (uint64_t)h_ld, (uint32_t)wb)
              : R4D_EMIT(s, hc_enter_f32_kernel<R4dUnchained>, grid, dim3(kThreads), 0,
                         (const uint16_t*)x->data, (float*)h->data, (uint32_t)M, (uint32_t)n,
                         (uint32_t)hc, (uint64_t)x_ld, (uint64_t)h_ld, (uint32_t)wb);
}

extern "C" int r4d_rad_hc_write_f32(const RadArgs* a, RadStream s) {
    const RadTensor* y   = r4d_opt(a, 0);
    const RadTensor* inj = r4d_opt(a, 1);
    const RadTensor* h   = r4d_opt(a, 2);
    if (!y || !inj || !h) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(y) || !is_f32(inj) || !is_f32(h)) return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > kHcMax) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, mi = 0, mh = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long i_ld = r4d_rows_pitch(inj, hc, &mi);
    const long long h_ld = r4d_rows_pitch(h, hc * n, &mh);
    if (y_ld < 0 || i_ld < 0 || h_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || mi < M || mh < M) return R4D_NO(RAD_E_SHAPE);

    const bool      ch   = r4d_geti_or(a, "chain", 0) != 0;
    const bool      vec8 = ((n & 7) == 0) && vec16_ok(y->data, (uint64_t)y_ld) &&
                           vec16_f32_ok(h->data, (uint64_t)h_ld);
    const long long wb   = ((vec8 ? (n >> 3) : n) + kThreads - 1) / kThreads;
    const long long tot  = wb * M;
    if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3      grid((unsigned)tot);
    return ch ? R4D_EMIT(s, hc_write_f32_kernel<r4dchain>, grid, dim3(kThreads), 0,
                         (const uint16_t*)y->data, (const float*)inj->data, (float*)h->data,
                         (uint32_t)M, (uint32_t)n, (uint32_t)hc, (uint64_t)y_ld, (uint64_t)i_ld,
                         (uint64_t)h_ld, (uint32_t)wb)
              : R4D_EMIT(s, hc_write_f32_kernel<R4dUnchained>, grid, dim3(kThreads), 0,
                         (const uint16_t*)y->data, (const float*)inj->data, (float*)h->data,
                         (uint32_t)M, (uint32_t)n, (uint32_t)hc, (uint64_t)y_ld, (uint64_t)i_ld,
                         (uint64_t)h_ld, (uint32_t)wb);
}

extern "C" int64_t r4d_rad_hc_read_f32_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = param_hi(a, "M", 0);
    if (M <= 0 && a->t && a->n_t > 0 && a->t[0].rank >= 1) M = a->t[0].shape[0];
    const long long n  = param_hi(a, "n", 0);
    const long long hc = param_hi(a, "hc", 0);
    const long long lr = param_hi(a, "lowrank", 0);
    return hc_read_f32_scratch_total(M, n, hc, lr);
}

extern "C" int r4d_rad_hc_read_f32(const RadArgs* a, RadStream s) {
    const RadTensor* h = r4d_opt(a, 0);
    if (!h) return R4D_NO(RAD_E_INVAL);
    return hc_read_f32_exec(a, 1, h, nullptr, s);
}

extern "C" int r4d_rad_hc_write_read_f32(const RadArgs* a, RadStream s) {
    const RadTensor* h    = r4d_opt(a, 0);
    const RadTensor* injp = r4d_opt(a, 11);
    if (!h || !injp) return R4D_NO(RAD_E_INVAL);
    return hc_read_f32_exec(a, 1, h, injp, s);
}
