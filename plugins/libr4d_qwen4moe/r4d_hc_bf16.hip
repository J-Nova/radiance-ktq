// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// r4d_hc_bf16.hip -- chained 100% lossless BF16 HyperConn decode/verify engine (M <= 64) for
// libr4d_qwen4moe.
//
// Strictly 100% lossless BF16 HyperConn (ZERO FP8/E4M3 HyperConn paths):
//   - hc_write:       1-launch chained hc_write_kernel (M <= 64).
//   - hc_read (M<=8): 2-launch chained hc_read_a_kernel (swizzled global_load_tr_b128 + LDS N)
//                     + hc_up_mix_kernel (fused up + mix + optional 128-group i8/fp8 quant).
//   - hc_read (9..64):2-launch chained WMMA 16x16x16 hc_norm_down_tiled_kernel (ticket-ordered
//                     norm + split-K down + inline finisher) + hc_up_mix_tiled_kernel.
//   - hc_write_read:  at M <= 8 with non-aliasing inj/inj_prev, 2-launch chained hc_read_aw_kernel
//                     + hc_up_mix_kernel (write fused into kernel A, h' written back in kernel B);
//                     at M in 9..64 or aliased inj, chained hc_write_kernel + 2-launch hc_read.
//
// Prefill (M > 64) is left on stock libr4d.so.
#include <hip/hip_runtime.h>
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

constexpr int  kWave         = 32;
constexpr int  kThreads      = 256;
constexpr int  kWaves        = kThreads / kWave;
constexpr int  kHcMax        = 8;
constexpr int  kDownTAMax    = 64;
constexpr int  kUpRows       = 64;
constexpr int  kUpTB         = 128;
constexpr int  kFp8Grp       = 128;
constexpr int  kDotU         = 4;
constexpr int  kWantWG       = 64;

constexpr int  kTNT          = 64;
constexpr int  kMidNT        = 32;
constexpr int  kTKT          = 64;
constexpr int  kTAP          = kTKT + 4;
constexpr int  kTKSPLIT_WANT = 128;
constexpr long kDecMinRows   = 9;
constexpr long kMidRows      = 48;

constexpr unsigned kMaxMixCtr = 4096;
constexpr int      kHcGTile    = 16;
constexpr unsigned kHcGTilesMax = 64;
constexpr int      kHcBCh      = 32;
constexpr unsigned kHcSyncCtr  = 4 + kHcGTilesMax; /* sync[0..2] + Form G tile counters */

constexpr long kHcReadAStaticLds = (long)(kWaves * kHcMax + kHcMax) * (long)sizeof(float)
                                   + (long)(kWaves * kWave * 8) * (long)sizeof(unsigned short);
static const long kHcLdsMaxHN = (65536 - kHcReadAStaticLds) / (long)sizeof(unsigned short);

inline int64_t align256(int64_t bytes) {
    return (bytes + 255) & ~int64_t(255);
}

static inline int want_wg() {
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
__device__ __forceinline__ float nbf(float v)       { return bf2f(f2bf(v)); }

__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}

__device__ __forceinline__ void bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}

typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

__device__ __forceinline__ float wave_sum(float v) { return r4d_wave_sum(v); }

__device__ __forceinline__ void hc_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float sv_at(const unsigned short* p, long i) { return bf2f(p[i]); }
__device__ __forceinline__ float sv_at(const float* p, long i)          { return p[i]; }

/* ============================================================================ hc_write */

#define HC_WRITE_PARAMS                                                                          \
    const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,                \
    unsigned short* __restrict__ h, long rows, long n, int hc, long yrow, long irow, long hrow,  \
    uint32_t gx

__device__ __forceinline__ void hc_write_body(HC_WRITE_PARAMS) {
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const long     r   = (long)(lin / gx);
    if (r >= rows) return;
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)bx * kThreads + threadIdx.x; i < n;
         i += (long)gx * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(HC_WRITE_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_write_body(y, inj, h, rows, n, hc, yrow, irow, hrow, gx);
    if constexpr (CH::on) r4d_chain_done();
}
#undef HC_WRITE_PARAMS

/* ============================================================================ dot helpers */

template <int kU, typename SV>
__device__ __forceinline__ float wave_dot_lds(const SV* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane, unsigned short* stage) {
    constexpr long kPer = kWave * 8;
    float acc = 0.0f;
    long  j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        if constexpr (kU > 1) {
            for (; j + kPer * kU <= HN; j += kPer * kU) {
                uint4 v[kU];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int jj = lane + t * kWave;
                        acc += sv_at(sv, j + (long)u * kPer + jj) * bf2f(stage[jj]);
                    }
                }
            }
        }
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = lane + t * kWave;
                acc += sv_at(sv, j + jj) * bf2f(stage[jj]);
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) acc += sv_at(sv, i) * bf2f(wr[i]);
    return acc;
}

template <int kU>
__device__ __forceinline__ float wave_dot_swz(const unsigned short* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kPer * kU <= HN; j += kPer * kU) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u)
            v[u] = __builtin_bit_cast(uint4, load_tr_b128(wr + j + (long)u * kPer + woff));
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const uint4 g = *(const uint4*)(sv + j + (long)u * kPer + lane * 8);
            const unsigned short* gp = (const unsigned short*)&g;
            const unsigned short* wp = (const unsigned short*)&v[u];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
        }
    }
    for (; j + kPer <= HN; j += kPer) {
        const uint4 g = *(const uint4*)(sv + j + lane * 8);
        const unsigned short* gp = (const unsigned short*)&g;
        const uint4 w = __builtin_bit_cast(uint4, load_tr_b128(wr + j + woff));
        const unsigned short* wp = (const unsigned short*)&w;
#pragma unroll
        for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
    }
    return acc;
}

template <int RG>
__device__ __forceinline__ void wave_dot_lds_rows(const float* __restrict__ sv, long sv_ld,
                                                  const unsigned short* __restrict__ wr, long HN,
                                                  int lane, unsigned short* stage,
                                                  float* __restrict__ acc) {
    constexpr long kPer = kWave * 8;
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
    long j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int   jj = lane + t * kWave;
                const float wv = bf2f(stage[jj]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + j + jj) * wv;
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) {
        const float wv = bf2f(wr[i]);
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + i) * wv;
    }
}

/* ============================================================================ quant helpers */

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

/* ============================================================================ M <= 8 kernel A */

template <bool WR = false>
__device__ __forceinline__ void hc_read_a_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ down, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout,
    long rows, long n, int hc, long lr, long ta, long hrow, long irow,
    float eps, float wadd, unsigned bx, unsigned by, unsigned xpub,
    const unsigned short* yv = nullptr, const unsigned short* injp = nullptr,
    unsigned short* hw = nullptr, long yrow = 0, long iprow = 0) {
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "sN sizing matches static LDS");

    constexpr long kPer = kWave * 8;

    const long r = by;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    const bool pub = (bx == xpub);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;

    const bool swz = (n % kPer == 0) && (((uintptr_t)hp & 15u) == 0u) &&
                     (((uintptr_t)down & 15u) == 0u) &&
                     (!injw || ((uintptr_t)injw & 15u) == 0u);

    if constexpr (WR) {
        if (tid < hc) s_scale[tid] = bf2f(injp[r * iprow + tid]);
        __syncthreads();
        const unsigned short* yp = yv + r * yrow;
        unsigned short* hs = hw + r * HN;
        constexpr int kPreW = 8;
        for (int c = 0; c < hc; ++c) {
            const long  cb = (long)c * n;
            const float gc = s_scale[c];
            float acc = 0.0f;
            long  i = tid;
            for (; i + (long)(kPreW - 1) * kThreads < n; i += (long)kPreW * kThreads) {
                uint32_t hv[kPreW], yw[kPreW];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) {
                    hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                    yw[p] = bfw(yp + i + (long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreW; ++p) {
                    const unsigned short hb = f2bf(bfw_f(hv[p]) + gc * bfw_f(yw[p]));
                    sN[cb + i + (long)p * kThreads] = hb;
                    if (pub) hs[cb + i + (long)p * kThreads] = hb;
                    const float v = bf2f(hb);
                    acc += v * v;
                }
            }
            for (; i < n; i += kThreads) {
                const unsigned short hb = f2bf(bf2f(hp[cb + i]) + gc * bf2f(yp[i]));
                sN[cb + i] = hb;
                if (pub) hs[cb + i] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < hc) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
        for (int c = 0; c < hc; ++c) {
            const long  cb = (long)c * n;
            const float sc = s_scale[c];
            if (swz) {
                for (long base = 0; base < n; base += (long)kThreads * 8) {
                    const long q = base + (long)tid * 8;
                    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                    if (q < n) {
                        const long ch = cb + (q & ~(kPer - 1));
                        float out[8];
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const long li = ch + lane + (long)t * kWave;
                            out[t] = bf2f(sN[li]) * sc * (w[li] + wadd);
                        }
                        packed = f2bf8(out);
                    }
                    hc_lds_barrier();
                    if (q < n) *(uint4*)(sN + cb + q) = packed;
                }
            } else {
                long i = tid;
                for (; i + (long)(kPreW - 1) * kThreads < n; i += (long)kPreW * kThreads) {
                    float wv[kPreW];
#pragma unroll
                    for (int p = 0; p < kPreW; ++p) wv[p] = w[cb + i + (long)p * kThreads];
#pragma unroll
                    for (int p = 0; p < kPreW; ++p) {
                        const long e = cb + i + (long)p * kThreads;
                        sN[e] = f2bf(bf2f(sN[e]) * sc * (wv[p] + wadd));
                    }
                }
                for (; i < n; i += kThreads)
                    sN[cb + i] = f2bf(bf2f(sN[cb + i]) * sc * (w[cb + i] + wadd));
            }
        }
        __syncthreads();
    } else {
        constexpr int kPreSs = 8;
        for (int c = 0; c < hc; ++c) {
            const long cb = (long)c * n;
            float acc = 0.0f;
            long  i = tid;
            for (; i + (long)(kPreSs - 1) * kThreads < n; i += (long)kPreSs * kThreads) {
                uint32_t hv[kPreSs];
#pragma unroll
                for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long)p * kThreads);
#pragma unroll
                for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
            }
            for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < hc) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
        for (int c = 0; c < hc; ++c) {
            const long  cb = (long)c * n;
            const float sc = s_scale[c];
            if (swz) {
                for (long base = 0; base < n; base += (long)kThreads * 8) {
                    const long q = base + (long)tid * 8;
                    if (q >= n) break;
                    const long ch = cb + (q & ~(kPer - 1));
                    float out[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const long li = ch + lane + (long)t * kWave;
                        out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                    }
                    *(uint4*)(sN + cb + q) = f2bf8(out);
                }
            } else {
                constexpr int kPreScale = 8;
                long i = tid;
                for (; i + (long)(kPreScale - 1) * kThreads < n; i += (long)kPreScale * kThreads) {
                    float    wv[kPreScale];
                    uint32_t hv[kPreScale];
#pragma unroll
                    for (int p = 0; p < kPreScale; ++p) {
                        wv[p] = w[cb + i + (long)p * kThreads];
                        hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                    }
#pragma unroll
                    for (int p = 0; p < kPreScale; ++p)
                        sN[cb + i + (long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
                }
                for (; i < n; i += kThreads)
                    sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
            }
        }
        __syncthreads();
    }

    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)bx * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        const unsigned short* wr = down + k * HN;
        float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                        : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_read_a_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const unsigned short* __restrict__ down,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    hc_read_a_body<false>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr, ta, hrow, irow,
                          eps, wadd, lin % gx, lin / gx, gx - 1u);
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_read_aw_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                       const unsigned short* __restrict__ down,
                       const unsigned short* __restrict__ injw,
                       unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                       float* __restrict__ scaleout,
                       long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                       float eps, float wadd, const unsigned short* yv,
                       const unsigned short* __restrict__ injp, unsigned short* hstash,
                       long yrow, long iprow, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    hc_read_a_body<true>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr, ta, hrow, irow,
                         eps, wadd, lin % gx, lin / gx, gx - 1u, yv, injp, hstash,
                         yrow, iprow);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ M <= 8 kernel B */

template <int RG, bool I8>
__device__ __forceinline__ void hc_up_mix_body(
    const unsigned short* __restrict__ up, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const float* __restrict__ scalein, unsigned short* __restrict__ x,
    unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs,
    unsigned int* __restrict__ ctr, long rows, long n, int hc, long lr, long hrow, long xrow,
    long qrow, long srow, long rqrow, long rsrow, float wadd, unsigned bx, unsigned by,
    unsigned short* __restrict__ hout, long horow) {
    extern __shared__ __attribute__((aligned(16))) float sd[];
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    __shared__ unsigned short s_u[RG * kUpRows];

    const long r0 = (long)by * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kUpRows / hc;
    const long i0  = (long)bx * ipb;

    constexpr int kDStage = 2;
    const bool dpre = lr <= (long)kDStage * kThreads;
    unsigned short dv[RG][kDStage];
    if (dpre) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                dv[r][s] = (live && k < lr) ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
            }
        }
    }

    const bool one = RG * ipb <= kThreads;
    float Npre[kHcMax];
    if (one && tid < RG * ipb) {
        const int  rl = tid / ipb, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        const long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            const long j = (long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            if (hout && r0 + rl < rows) hout[r * horow + j] = hb;
            Npre[c] = nbf(bf2f(hb) * scalein[r * kHcMax + c] * (w[j] + wadd));
        }
    }

    if (dpre) {
#pragma unroll
        for (int r = 0; r < RG; ++r)
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                if (k >= lr) continue;
                sd[(long)r * lr + k] = bf2f(dv[r][s]);
            }
    } else {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long k = tid; k < lr; k += kThreads) {
                const unsigned short v = live ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
                sd[(long)r * lr + k] = bf2f(v);
            }
        }
    }
    __syncthreads();

    for (int t = wave; t < kUpRows; t += kWaves) {
        const long j = (long)(t / ipb) * n + i0 + t % ipb;
        float acc[RG];
        wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float a = wave_sum(acc[r]);
            if (lane == 0) s_u[r * kUpRows + t] = f2bf(sigmoidf_(a));
        }
    }
    __syncthreads();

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
                    acc += bf2f(s_u[rl * kUpRows + c * ipb + ii]) * Npre[c];
                }
                x[r * xrow + i0 + ii] = f2bf(acc * inv_hc);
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
                const long j = (long)c * n + i;
                const unsigned short hb = h[r * hrow + j];
                if (hout) hout[r * horow + j] = hb;
                const float Nv = nbf(bf2f(hb) * scalein[r * kHcMax + c] * (w[j] + wadd));
                acc += bf2f(s_u[rl * kUpRows + c * ipb + ii]) * Nv;
            }
            x[r * xrow + i] = f2bf(acc * inv_hc);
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
    const unsigned short* const xr = x + r * xrow + base;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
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

template <int RG, bool I8, class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_kernel(const unsigned short* __restrict__ up,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein, unsigned short* __restrict__ x,
                      unsigned char* __restrict__ q, float* __restrict__ qs,
                      unsigned char* __restrict__ rq, float* __restrict__ rqs,
                      unsigned int* __restrict__ ctr, long rows, long n, int hc, long lr,
                      long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
                      float wadd, unsigned short* __restrict__ hout, long horow, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    hc_up_mix_body<RG, I8>(up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc, lr,
                           hrow, xrow, qrow, srow, rqrow, rsrow, wadd, lin % gx, lin / gx,
                           hout, horow);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ fallback up/mix */

template <int RG>
__device__ __forceinline__ void hc_up_body(const unsigned short* __restrict__ up,
                                           const unsigned short* __restrict__ dbuf,
                                           unsigned short* __restrict__ ubuf,
                                           long rows, long hn, long lr, uint32_t gx) {
    extern __shared__ __attribute__((aligned(16))) float sd[];
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const uint32_t by  = lin / gx;
    const long r0 = (long)by * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    for (long k = tid; k < (long)RG * lr; k += kThreads) {
        const long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();
    const long j0 = (long)bx * kUpRows;
    for (long t = wave; t < kUpRows; t += kWaves) {
        const long j = j0 + t;
        if (j >= hn) break;
        float acc[RG];
        wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float a = wave_sum(acc[r]);
            if (lane == 0 && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(a));
        }
    }
}

template <int RG, class CH>
__global__ __launch_bounds__(kThreads)
void hc_up_kernel(const unsigned short* __restrict__ up,
                  const unsigned short* __restrict__ dbuf,
                  unsigned short* __restrict__ ubuf, long rows, long hn, long lr, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_up_body<RG>(up, dbuf, ubuf, rows, hn, lr, gx);
    if constexpr (CH::on) r4d_chain_done();
}

template <bool I8>
__device__ __forceinline__ void hc_mix_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ ubuf, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q,
    float* __restrict__ qs, unsigned char* __restrict__ rq,
    float* __restrict__ rqs, long rows, long n, int hc, long hrow, long xrow,
    long qrow, long srow, long rqrow, long rsrow, float wadd, uint32_t gx) {
    __shared__ float s_x[kUpTB];
    __shared__ float s_amax[kWaves];
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gx;
    const long     r   = (long)(lin / gx);
    if (r >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long i0  = (long)bx * kUpTB;
    const long hn  = (long)hc * n;
    const float inv_hc = 1.0f / (float)hc;
    if (tid < kUpTB) {
        const long i = i0 + tid;
        float acc = 0.0f;
        if (i < n) {
            for (int c = 0; c < hc; ++c) {
                const long j = (long)c * n + i;
                const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
                acc += bf2f(ubuf[r * hn + j]) * Nv;
            }
            acc *= inv_hc;
            x[r * xrow + i] = f2bf(acc);
        }
        s_x[tid] = acc;
    }
    if (!q && !rq) return;
    __syncthreads();
    if (q) {
        float m = 0.0f;
        for (int t = tid; t < kUpTB; t += kThreads) m = fmaxf(m, fabsf(nbf(s_x[t])));
        m = r4d_wave_max(m);
        if (lane == 0) s_amax[wave] = m;
        __syncthreads();
        float amax = 0.0f;
        for (int k = 0; k < kWaves; ++k) amax = fmaxf(amax, s_amax[k]);
        const float sc  = amax > 0.0f ? amax * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (tid == 0) qs[r * srow + bx] = sc;
        if (tid < kUpTB / 4) {
            const long c0 = i0 + (long)tid * 4;
            float v[4];
            for (int j = 0; j < 4; ++j) v[j] = (c0 + j) < n ? nbf(s_x[tid * 4 + j]) : 0.0f;
            if (c0 < n) *(unsigned*)(q + r * qrow + c0) = (unsigned)q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        }
    }
    if (rq && wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = nbf(s_x[lane * 4 + j]);
        hc_rot_group<I8>(v, lane, rq + r * rqrow + i0, rqs + r * rsrow + bx);
    }
}

template <bool I8, class CH>
__global__ __launch_bounds__(kThreads)
void hc_mix_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                   const unsigned short* __restrict__ ubuf, const float* __restrict__ scalein,
                   unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                   float* __restrict__ qs, unsigned char* __restrict__ rq,
                   float* __restrict__ rqs, long rows, long n, int hc, long hrow, long xrow,
                   long qrow, long srow, long rqrow, long rsrow, float wadd, uint32_t gx) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_mix_body<I8>(h, w, ubuf, scalein, x, q, qs, rq, rqs, rows, n, hc, hrow, xrow, qrow, srow,
                    rqrow, rsrow, wadd, gx);
    if constexpr (CH::on) r4d_chain_done();
}

/* ============================================================================ M in 2..8 BF16 WMMA Form G */

__device__ __forceinline__ v8bf hcg_v8bf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    union { uint4 u; v8bf v; } r;
    r.u = make_uint4(a, b, c, d);
    return r.v;
}

template <int RG, long HCGN>
struct alignas(16) HcReadGDownSmem {
    static constexpr long kNPitch = HCGN + 8;
    static constexpr int  kRedPad = 20;
    alignas(16) unsigned short sN[RG * kNPitch];
    alignas(16) float          s_red[kWaves][16][kRedPad];
    float                      s_part[kWaves][RG];
    float                      s_scale[RG];
    unsigned                   s_last;
};

template <int RG, bool CH, long HCGN>
__device__ __forceinline__ void hc_read_g_down_bf16_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ down, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    constexpr int  hc      = 4;
    constexpr long HN      = hc * HCGN;
    constexpr int  kSlice  = (int)(HCGN / kWaves);
    constexpr int  kChunks = kSlice / 32;
    constexpr int  kPer    = (int)(HCGN / kThreads);
    constexpr long kNPitch = HCGN + 8;
    static_assert(sizeof(HcReadGDownSmem<RG, HCGN>) <= 65536,
                  "hc_read_g_down_bf16_body dynamic LDS exceeds 64 KiB");
    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm      = *reinterpret_cast<HcReadGDownSmem<RG, HCGN>*>(sm_raw);
    auto& sN      = sm.sN;
    auto& s_red   = sm.s_red;
    auto& s_part  = sm.s_part;
    auto& s_scale = sm.s_scale;
    auto& s_last  = sm.s_last;

    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const uint32_t bx = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const int t = (int)bx / hc, c = (int)bx % hc;
    const bool itile = (t == ntd);
    const int  rr = (int)(rows < RG ? rows : RG);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * HCGN + (long)wave * kSlice;
    const long kl = kslice + 16 * hh;

    long k_col = (long)t * kHcGTile + col;
    if (k_col >= lr) k_col = lr - 1;
    const unsigned short* const row = itile
        ? (injw + (long)(col < hc ? col : hc - 1) * HN)
        : (down + k_col * HN);

    /* Preload constant weight half 0 and norm weights before chain wait. */
    uint4 wc[kChunks];
#pragma unroll
    for (int j = 0; j < kChunks / 2; ++j) {
        wc[2 * j]     = *(const uint4*)(row + kl + 32 * j);
        wc[2 * j + 1] = *(const uint4*)(row + kl + 32 * j + 8);
    }
    float wv[kPer];
#pragma unroll
    for (int p = 0; p < kPer; ++p) wv[p] = w[(long)c * HCGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    uint32_t hv[RG][kPer];
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int p = 0; p < kPer; ++p)
            hv[r][p] = bfw(h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * HCGN + tid + (long)p * kThreads);
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kPer; ++p) { const float v = bfw_f(hv[r][p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    hc_lds_barrier();
    if (tid < RG) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)HCGN + eps);
        if (t == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
    }
    hc_lds_barrier();
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const float sc = s_scale[r];
#pragma unroll
        for (int p = 0; p < kPer; ++p)
            sN[(long)r * kNPitch + tid + (long)p * kThreads] = f2bf(bfw_f(hv[r][p]) * sc * (wv[p] + wadd));
    }
    hc_lds_barrier();

    const unsigned short* const nr = sN + (long)(col < rr ? col : rr - 1) * kNPitch + (kl - (long)c * HCGN);
    v8f D = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1) {
#pragma unroll
            for (int j = 0; j < kChunks / 2; ++j) {
                const long o = kl + 32 * (j + kChunks / 2);
                wc[2 * j]     = *(const uint4*)(row + o);
                wc[2 * j + 1] = *(const uint4*)(row + o + 8);
            }
        }
#pragma unroll
        for (int j = 0; j < kChunks / 2; ++j) {
            const int jj = j + half * (kChunks / 2);
            const uint4 a0 = *(const uint4*)(nr + 32 * jj);
            const uint4 a1 = *(const uint4*)(nr + 32 * jj + 8);
            D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                    hcg_v8bf(wc[2 * j].x, wc[2 * j].y, wc[2 * j].z, wc[2 * j].w), D);
            D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                    hcg_v8bf(wc[2 * j + 1].x, wc[2 * j + 1].y, wc[2 * j + 1].z, wc[2 * j + 1].w), D);
        }
    }

    {
        float* const red_dst = &s_red[wave][col][8 * hh];
        *(float4*)(red_dst + 0) = make_float4(D[0], D[1], D[2], D[3]);
        *(float4*)(red_dst + 4) = make_float4(D[4], D[5], D[6], D[7]);
    }
    hc_lds_barrier();
    const long pstride = (long)RG * kHcGTile;
    float* const pt = part + (long)t * hc * pstride;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + r * kHcGTile + n] = v;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    __syncthreads();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        const float* pp = pt + r * kHcGTile + n;
        float acc = pp[0];
        acc += pp[pstride];
        acc += pp[2 * pstride];
        acc += pp[3 * pstride];
        const float inv_hc = 1.0f / (float)hc;
        if (r < rr) {
            if (!itile) {
                const long k = (long)t * kHcGTile + n;
                if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
            } else if (n < hc && inj) {
                inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
            }
        }
    }
    __syncthreads();
    if (tid == 0) __hip_atomic_store(&tctr[t], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <int RG, class CH_, long HCGN>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(8)))
void hc_read_g_down_bf16_kernel(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ down, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    if constexpr (CH_::on) R4D_CHAIN_PREWAIT_FLUSH();
    hc_read_g_down_bf16_body<RG, CH_::on, HCGN>(
        h, w, down, injw, dout, inj, scaleout, part, tctr, lr, hrow, irow, eps, wadd, ntd, rows);
    if constexpr (CH_::on) r4d_chain_done();
}

/* ============================================================================ M in 9..16 BF16 WMMA Form S */

template <bool CH, long HCGN>
__device__ __forceinline__ void hc_read_s_down_bf16_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ down, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    constexpr int  hc      = 4;
    constexpr long HN      = hc * HCGN;
    constexpr int  kSlice  = (int)(HCGN / kWaves);
    constexpr int  kChunks = kSlice / 32;
    constexpr int  kPer    = (int)(HCGN / kThreads);
    constexpr int  RM      = 16;
    constexpr int  kRedPad = 20;

    __shared__ __attribute__((aligned(16))) float s_red[kWaves][16][kRedPad];
    __shared__ __attribute__((aligned(16))) float s_w[HCGN];
    __shared__ float s_ss[kWaves][RM];
    __shared__ float s_sc[RM];
    __shared__ unsigned s_last;

    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const uint32_t bx = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const int t = (int)bx / hc, c = (int)bx % hc;
    const bool itile = (t == ntd);
    const int  rr = (int)(rows < RM ? rows : RM);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * HCGN + (long)wave * kSlice;
    const long kl = kslice + 16 * hh;

    long k_col = (long)t * kHcGTile + col;
    if (k_col >= lr) k_col = lr - 1;
    const unsigned short* const bf_row = itile
        ? (injw + (long)(col < hc ? col : hc - 1) * HN)
        : (down + k_col * HN);

    /* Preload constant weight half 0 and stream norm weights before chain wait. */
    uint4 wc[kChunks];
#pragma unroll
    for (int j = 0; j < kChunks / 2; ++j) {
        wc[2 * j]     = *(const uint4*)(bf_row + kl + 32 * j);
        wc[2 * j + 1] = *(const uint4*)(bf_row + kl + 32 * j + 8);
    }
#pragma unroll
    for (int p = 0; p < kPer; ++p) {
        const long i = tid + (long)p * kThreads;
        s_w[i] = w[(long)c * HCGN + i] + wadd;
    }
    if constexpr (CH) r4d_chain_wait();
    hc_lds_barrier();

    /* Form A = bf16(h * (w + wadd)) directly from global h per WMMA fragment (0 B sN in LDS),
     * accumulating row sum-of-squares alongside so RMSNorm scale commutes past the dot. */
    const float* const wl = s_w + (kl - (long)c * HCGN);
    const unsigned short* const hrp = h + (long)(col < rr ? col : rr - 1) * hrow + kl;
    float ssm = 0.0f;
    v8f D = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int j = 0; j < kChunks; ++j) {
        if (j == kChunks / 2) {
#pragma unroll
            for (int jj = 0; jj < kChunks / 2; ++jj) {
                const long o = kl + 32 * (jj + kChunks / 2);
                wc[2 * jj]     = *(const uint4*)(bf_row + o);
                wc[2 * jj + 1] = *(const uint4*)(bf_row + o + 8);
            }
        }
        const int q = 2 * (j % (kChunks / 2));
        const v8bf bA = hcg_v8bf(wc[q].x, wc[q].y, wc[q].z, wc[q].w);
        const v8bf bB = hcg_v8bf(wc[q + 1].x, wc[q + 1].y, wc[q + 1].z, wc[q + 1].w);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const uint4 hv4 = *(const uint4*)(hrp + 32 * j + 8 * hf);
            const float4 wa = *(const float4*)(wl + 32 * j + 8 * hf);
            const float4 wb = *(const float4*)(wl + 32 * j + 8 * hf + 4);
            const float wf[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
            float v[8];
            bf8_f(hv4, v);
            float av[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                ssm = fmaf(v[e], v[e], ssm);
                av[e] = v[e] * wf[e];
            }
            const uint4 pa = f2bf8(av);
            D = mma(hcg_v8bf(pa.x, pa.y, pa.z, pa.w), hf ? bB : bA, D);
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    const float v_ss = ssm + swap16(ssm);
    if (hh == 0) s_ss[wave][col] = v_ss;
    {
        float* const red_dst = &s_red[wave][col][8 * hh];
        *(float4*)(red_dst + 0) = make_float4(D[0], D[1], D[2], D[3]);
        *(float4*)(red_dst + 4) = make_float4(D[4], D[5], D[6], D[7]);
    }
    hc_lds_barrier();

    if (tid < RM) {
        float q = 0.0f;
        for (int k = 0; k < kWaves; ++k) q += s_ss[k][tid];
        s_sc[tid] = __frsqrt_rn(q / (float)HCGN + eps);
        if (t == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_sc[tid];
    }
    hc_lds_barrier();

    const long pstride = (long)rr * kHcGTile;
    float* const pt = part + (long)t * hc * pstride;
    for (int i = tid; i < rr * kHcGTile; i += kThreads) {
        const int r = i / kHcGTile, n = i % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + i] = v * s_sc[r];
    }

    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    __syncthreads();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const float inv_hc = 1.0f / (float)hc;
    for (int i = tid; i < rr * kHcGTile; i += kThreads) {
        const int r = i / kHcGTile, n = i % kHcGTile;
        const float* pp = pt + i;
        float acc = pp[0];
        acc += pp[pstride];
        acc += pp[2 * pstride];
        acc += pp[3 * pstride];
        if (!itile) {
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        } else if (n < hc && inj) {
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
    __syncthreads();
    if (tid == 0) __hip_atomic_store(&tctr[t], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <class CH_, long HCGN>
__global__ __launch_bounds__(kThreads) void hc_read_s_down_bf16_kernel(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ down, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    if constexpr (CH_::on) R4D_CHAIN_PREWAIT_FLUSH();
    hc_read_s_down_bf16_body<CH_::on, HCGN>(
        h, w, down, injw, dout, inj, scaleout, part, tctr, lr, hrow, irow, eps, wadd, ntd, rows);
    if constexpr (CH_::on) r4d_chain_done();
}

template <int RG, bool CH, bool I8, int kLr>
__device__ __forceinline__ void hc_up_w_bf16_body(
    const unsigned short* __restrict__ up, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd) {
    constexpr int hc = 4;
    constexpr int kQ = kLr / 4, kStepsQ = kQ / 16, kHalfQ = kQ / 2;
    constexpr int kSdPitch = kLr + 8, kRow8 = kLr / 8, kSdPitch8 = kSdPitch / 8;
    __shared__ __attribute__((aligned(16))) unsigned short sd[RG * kSdPitch];
    __shared__ unsigned s_arrived;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = (long)blockIdx.x * kHcBCh;
    const long iw = i0 + 4 * wave;

    const unsigned short* const wr_bf = up + ((long)(col & 3) * n + iw + (col >> 2)) * kLr;
    uint4 wc_bf[2][kStepsQ];
#pragma unroll
    for (int qq = 0; qq < 2; ++qq)
#pragma unroll
        for (int st = 0; st < kStepsQ; ++st)
            wc_bf[qq][st] = *(const uint4*)(wr_bf + qq * kQ + kHalfQ * hh + 8 * st);

    float wv[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < hc; ++c) wv[a][c] = w[(long)c * n + iw + 2 * hh + a] + wadd;
    if constexpr (CH) r4d_chain_wait();

    constexpr int kD8 = RG * kLr / 8;
    uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        dq[i] = k < kD8 ? ((const uint4*)dbuf)[k] : make_uint4(0u, 0u, 0u, 0u);
    }
    const int rlim = (int)(rows < RG ? rows : RG);
    const int rr = col < rlim ? col : rlim - 1;
    float sc[4];
    uint32_t hv2[4];
#pragma unroll
    for (int c = 0; c < hc; ++c) {
        sc[c]  = scalein[(long)rr * kHcMax + c];
        hv2[c] = *(const uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh);
    }
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        if (k < kD8) ((uint4*)sd)[(k / kRow8) * kSdPitch8 + (k % kRow8)] = dq[i];
    }
    float Npre[2][4];
#pragma unroll
    for (int c = 0; c < hc; ++c)
#pragma unroll
        for (int a = 0; a < 2; ++a)
            Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[c] * wv[a][c]);
    hc_lds_barrier();

    const unsigned short* const dr = sd + (long)rr * kSdPitch + kHalfQ * hh;
    v8f D = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1) {
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2)
#pragma unroll
                for (int st = 0; st < kStepsQ; ++st)
                    wc_bf[q2][st] = *(const uint4*)(wr_bf + (2 + q2) * kQ + kHalfQ * hh + 8 * st);
        }
#pragma unroll
        for (int q2 = 0; q2 < 2; ++q2) {
            const int qq = 2 * half + q2;
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) {
                const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
                D = mma(hcg_v8bf(wc_bf[q2][st].x, wc_bf[q2][st].y, wc_bf[q2][st].z, wc_bf[q2][st].w),
                        hcg_v8bf(b.x, b.y, b.z, b.w), D);
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    if (col < rlim) {
        float acc[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            acc[a] = 0.0f;
#pragma unroll
            for (int c = 0; c < hc; ++c) acc[a] += nbf(sigmoidf_(D[4 * a + c])) * Npre[a][c];
            acc[a] *= inv_hc;
        }
        *(uint32_t*)(x + (long)col * xrow + iw + 2 * hh) = f2bf2(acc[0], acc[1]);
    }
    if ((!q && !rq) || !ctr) return;

    const int nb = kUpTB / kHcBCh;
    __threadfence();
    __syncthreads();
    const unsigned slot = (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const long base = (i0 / kUpTB) * kUpTB;
    for (int r = wave; r < RG && r < rows; r += kWaves) {
        const unsigned short* const xr = x + (long)r * xrow + base;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
        if (q) {
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
            const float inv = 1.0f / scq;
            if (lane == 0) qs[(long)r * srow + base / kUpTB] = scq;
            *(unsigned*)(q + (long)r * qrow + base + lane * 4) =
                (unsigned)q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        }
        if (rq) hc_rot_group<I8>(v, lane, rq + (long)r * rqrow + base, rqs + (long)r * rsrow + base / kUpTB);
    }
    __syncthreads();
    if (tid == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <int RG, bool I8, class CH_, int kLr>
__global__ __launch_bounds__(kThreads) void hc_up_w_bf16_kernel(
    const unsigned short* __restrict__ up, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd) {
    if constexpr (CH_::on) R4D_CHAIN_PREWAIT_FLUSH();
    hc_up_w_bf16_body<RG, CH_::on, I8, kLr>(
        up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hrow, xrow, qrow, srow, rqrow, rsrow, wadd);
    if constexpr (CH_::on) r4d_chain_done();
}

/* ============================================================================ M in 9..64 WMMA */

__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
        const unsigned long t0 = wall_clock64();
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > 50000000ull) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
            nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

__device__ __forceinline__ void hc_norm_scale_body(const unsigned short* __restrict__ h,
                                                   float* scaleout, long rows, long n, long hrow,
                                                   float eps, long r, long c) {
    __shared__ float s_part[kWaves];
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow + c * n;
    constexpr int kNormPre = 16;
    float acc = 0.0f;
    for (long i = tid; i < n; i += (long)kNormPre * kThreads) {
        unsigned short hv[kNormPre];
#pragma unroll
        for (int p = 0; p < kNormPre; ++p) {
            const long j = i + (long)p * kThreads;
            hv[p] = hp[j < n ? j : i];
        }
#pragma unroll
        for (int p = 0; p < kNormPre; ++p) {
            if (i + (long)p * kThreads >= n) continue;
            const float v = bf2f(hv[p]);
            acc += v * v;
        }
    }
    acc = wave_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k];
        scaleout[r * kHcMax + c] = __frsqrt_rn(ss / (float)n + eps);
    }
}

template <int RT, int NT>
__device__ __forceinline__ void hc_down_tiled_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ down, const float* scalein,
    const unsigned short* __restrict__ injw, unsigned short* __restrict__ dout,
    unsigned short* __restrict__ inj, float* __restrict__ part,
    long rows, long n, int hc, long lr, long ncol, long hrow, long irow, long kc, float wadd,
    unsigned int* __restrict__ ctr, unsigned bx, unsigned by, unsigned bz, unsigned gdx,
    unsigned gdz) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    const long r0 = (long)by * RT;
    const long c0 = (long)bx * NT;
    const long ka = (long)bz * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || c0 >= ncol || ka >= HN) return;

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto mma_step = [&]() {
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    };

    /* Software-pipeline the K loop on RT=32 (kAPer=1, kBPer=2 -> 0 VGPR spills). On RT=64
     * (kAPer=2) keep the plain loop so Pass double-buffering never spills VGPRs. */
    constexpr int  kAPer = RT * (kTKT / 8) / kThreads, kBPer = NT * (kTKT / 8) / kThreads;
    constexpr bool kPipe = (RT == 32) && kAPer == 1 && kBPer == 2 &&
                           kAPer * kThreads == RT * (kTKT / 8) &&
                           kBPer * kThreads == NT * (kTKT / 8);
    if constexpr (kPipe) {
        const int rrA0 = tid / (kTKT / 8), k8A0 = (tid % (kTKT / 8)) * 8;
        long rA0 = r0 + rrA0; if (rA0 >= rows) rA0 = rows - 1;
        const int idxB0 = tid, idxB1 = tid + kThreads;
        const int ttB0 = idxB0 / (kTKT / 8), k8B0 = (idxB0 % (kTKT / 8)) * 8;
        const int ttB1 = idxB1 / (kTKT / 8), k8B1 = (idxB1 % (kTKT / 8)) * 8;
        long col0 = c0 + ttB0; if (col0 >= ncol) col0 = ncol - 1;
        long col1 = c0 + ttB1; if (col1 >= ncol) col1 = ncol - 1;
        const unsigned short* const bp0 = (col0 < lr) ? (down + col0 * HN) : (injw + (col0 - lr) * HN);
        const unsigned short* const bp1 = (col1 < lr) ? (down + col1 * HN) : (injw + (col1 - lr) * HN);
        uint4 cur_a  = *(const uint4*)(h + rA0 * hrow + ka + k8A0);
        uint4 cur_b0 = *(const uint4*)(bp0 + ka + k8B0);
        uint4 cur_b1 = *(const uint4*)(bp1 + ka + k8B1);
        for (long k0 = ka; k0 < kb; k0 += kTKT) {
            const long kn = (k0 + kTKT < kb) ? (k0 + kTKT) : ka;
            const uint4 nxt_a  = *(const uint4*)(h + rA0 * hrow + kn + k8A0);
            const uint4 nxt_b0 = *(const uint4*)(bp0 + kn + k8B0);
            const uint4 nxt_b1 = *(const uint4*)(bp1 + kn + k8B1);
            const int c = (int)(k0 / n);
            hc_lds_barrier();
            {
                const float sc = scalein[rA0 * kHcMax + c];
                const float* wp = w + k0 + k8A0;
                const float mul0 = sc * (wp[0] + wadd), mul1 = sc * (wp[1] + wadd);
                const float mul2 = sc * (wp[2] + wadd), mul3 = sc * (wp[3] + wadd);
                const float mul4 = sc * (wp[4] + wadd), mul5 = sc * (wp[5] + wadd);
                const float mul6 = sc * (wp[6] + wadd), mul7 = sc * (wp[7] + wadd);
                *(uint4*)(sA + rrA0 * kTAP + k8A0) = make_uint4(
                    f2bf2(bf16w_lo(cur_a.x) * mul0, bf16w_hi(cur_a.x) * mul1),
                    f2bf2(bf16w_lo(cur_a.y) * mul2, bf16w_hi(cur_a.y) * mul3),
                    f2bf2(bf16w_lo(cur_a.z) * mul4, bf16w_hi(cur_a.z) * mul5),
                    f2bf2(bf16w_lo(cur_a.w) * mul6, bf16w_hi(cur_a.w) * mul7));
            }
            *(uint4*)(sB + ttB0 * kTAP + k8B0) = cur_b0;
            *(uint4*)(sB + ttB1 * kTAP + k8B1) = cur_b1;
            hc_lds_barrier();
            mma_step();
            cur_a = nxt_a; cur_b0 = nxt_b0; cur_b1 = nxt_b1;
        }
    } else {
        for (long k0 = ka; k0 < kb; k0 += kTKT) {
            const int c = (int)(k0 / n);
            hc_lds_barrier();
            for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
                const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
                long r = r0 + rr; if (r >= rows) r = rows - 1;
                const float sc = scalein[r * kHcMax + c];
                const float* wp = w + k0 + k8;
                float f8v[8];
                bf8_f(*(const uint4*)(h + r * hrow + k0 + k8), f8v);
#pragma unroll
                for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * sc * (wp[e] + wadd);
                *(uint4*)(sA + rr * kTAP + k8) = f2bf8(f8v);
            }
            for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
                const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
                long col = c0 + tt; if (col >= ncol) col = ncol - 1;
                const unsigned short* src = (col < lr) ? (down + col * HN) : (injw + (col - lr) * HN);
                *(uint4*)(sB + tt * kTAP + k8) = *(const uint4*)(src + k0 + k8);
            }
            hc_lds_barrier();
            mma_step();
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long col = c0 + nt * 16 + nn;
            if (col >= ncol) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[im][in][e];
                if (part)          part[((long)bz * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
        }
    }

    if (part && ctr) {
        __threadfence();
        __syncthreads();
        __shared__ unsigned int s_arrived;
        const unsigned ci = by * gdx + bx;
        if (tid == 0)
            s_arrived = __hip_atomic_fetch_add(&ctr[ci], 1u, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_arrived + 1u == gdz) {
            if (tid == 0)
                __hip_atomic_store(&ctr[ci], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            const long nr  = (r0 + RT < rows) ? RT : rows - r0;
            const long nc  = (c0 + NT < ncol) ? NT : ncol - c0;
            const long tot = rows * ncol;
            const int  ksplit = (int)gdz;
            constexpr int kFinE = 8;
            for (long base = tid; base < nr * nc; base += (long)kThreads * kFinE) {
                long  i[kFinE];
                float sum[kFinE];
#pragma unroll
                for (int e = 0; e < kFinE; ++e) {
                    const long idx = base + (long)e * kThreads;
                    const long ix = idx < nr * nc ? idx : base;
                    i[e] = (r0 + ix / nc) * ncol + c0 + ix % nc;
                    sum[e] = 0.0f;
                }
                int z = 0;
                for (; z + 4 <= ksplit; z += 4) {
                    float v[kFinE][4];
#pragma unroll
                    for (int e = 0; e < kFinE; ++e)
#pragma unroll
                        for (int t = 0; t < 4; ++t) v[e][t] = part[(long)(z + t) * tot + i[e]];
#pragma unroll
                    for (int e = 0; e < kFinE; ++e)
#pragma unroll
                        for (int t = 0; t < 4; ++t) sum[e] += v[e][t];
                }
                for (; z < ksplit; ++z) {
#pragma unroll
                    for (int e = 0; e < kFinE; ++e) sum[e] += part[(long)z * tot + i[e]];
                }
#pragma unroll
                for (int e = 0; e < kFinE; ++e) {
                    if (base + (long)e * kThreads >= nr * nc) continue;
                    const long r = i[e] / ncol, col = i[e] - r * ncol;
                    if (col < lr) dout[r * lr + col] = f2bf(siluf_(sum[e] * inv_hc));
                    else          inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(sum[e] * inv_hc));
                }
            }
        }
    }
}

template <int RT, int NT, class CH>
__global__ __launch_bounds__(kThreads)
void hc_norm_down_tiled_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                               const unsigned short* __restrict__ down, float* scale,
                               const unsigned short* __restrict__ injw,
                               unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                               float* __restrict__ part,
                               long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                               long kc, float wadd, unsigned int* __restrict__ ctr,
                               unsigned int* __restrict__ sync, float eps,
                               unsigned nn, unsigned gdx, unsigned gdy, unsigned gdz) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    if (tk < nn) {
        hc_norm_scale_body(h, scale, rows, n, hrow, eps, (long)(tk / (unsigned)hc),
                           (long)(tk % (unsigned)hc));
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        const unsigned b = tk - nn;
        hc_role_wait(sync, nn, gdx * gdy * gdz);
        hc_down_tiled_body<RT, NT>(h, w, down, scale, injw, dout, inj, part, rows, n, hc, lr, ncol,
                                   hrow, irow, kc, wadd, ctr, b % gdx, (b / gdx) % gdy,
                                   b / (gdx * gdy), gdx, gdz);
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <int RT, int NT>
__device__ __forceinline__ void hc_up_tiled_body(const unsigned short* __restrict__ up,
                                                 const unsigned short* __restrict__ dbuf,
                                                 unsigned short* __restrict__ ubuf,
                                                 long rows, long hn, long lr, uint32_t gux) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];
    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const long r0 = (long)(lin / gux) * RT;
    const long c0 = (long)(lin % gux) * NT;
    if (r0 >= rows || c0 >= hn) return;
    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        hc_lds_barrier();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long ka = k0 + k8;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (ka + 8 <= lr) va = *(const uint4*)(dbuf + r * lr + ka);
            *(uint4*)(sA + rr * kTAP + k8) = va;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long col = c0 + tt; if (col >= hn) col = hn - 1;
            const long k = k0 + k8;
            uint4 vb = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) vb = *(const uint4*)(up + col * lr + k);
            *(uint4*)(sB + tt * kTAP + k8) = vb;
        }
        hc_lds_barrier();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }
    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long col = c0 + nt * 16 + nn;
            if (col >= hn) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                ubuf[r * hn + col] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
}

template <int RT, int NT, class CH>
__global__ __launch_bounds__(kThreads)
void hc_up_tiled_kernel(const unsigned short* __restrict__ up,
                        const unsigned short* __restrict__ dbuf,
                        unsigned short* __restrict__ ubuf, long rows, long hn, long lr,
                        uint32_t gux) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    hc_up_tiled_body<RT, NT>(up, dbuf, ubuf, rows, hn, lr, gux);
    if constexpr (CH::on) r4d_chain_done();
}

#define HC_UMT_PARAMS                                                                            \
    const unsigned short* __restrict__ up, const unsigned short* __restrict__ dbuf,              \
    const unsigned short* __restrict__ h, const float* __restrict__ w,                           \
    const float* __restrict__ scalein, unsigned short* __restrict__ x,                           \
    unsigned char* __restrict__ q, float* __restrict__ qs, unsigned char* __restrict__ rq,       \
    float* __restrict__ rqs, unsigned int* __restrict__ ctr, long rows, long n, int hc, long lr, \
    long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow, float wadd, uint32_t gmx

template <int RT, int NT>
struct alignas(16) HcUpMixTiledSmem {
    alignas(16) unsigned short sA[RT * kTAP];
    alignas(16) unsigned short sB[NT * kTAP];
    alignas(16) unsigned short s_u[RT * NT];
    alignas(16) unsigned short s_N[RT * NT];
    alignas(8)  long           s_j[NT];
};

template <int RT, int NT, bool I8>
__device__ __forceinline__ void hc_up_mix_tiled_body(HC_UMT_PARAMS) {
    static_assert(sizeof(HcUpMixTiledSmem<RT, NT>) <= 65536,
                  "hc_up_mix_tiled_body dynamic LDS exceeds 64 KiB");
    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm  = *reinterpret_cast<HcUpMixTiledSmem<RT, NT>*>(sm_raw);
    auto& sA  = sm.sA;
    auto& sB  = sm.sB;
    auto& s_u = sm.s_u;
    auto& s_N = sm.s_N;
    auto& s_j = sm.s_j;

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = NT / hc;
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % gmx;
    const uint32_t by  = lin / gmx;
    const long r0  = (long)by * RT;
    const long i0  = (long)bx * ipb;
    if (r0 >= rows) return;

    if (tid < NT) s_j[tid] = (long)(tid % hc) * n + i0 + tid / hc;
    hc_lds_barrier();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        hc_lds_barrier();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long ka = k0 + k8;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (ka + 8 <= lr) va = *(const uint4*)(dbuf + r * lr + ka);
            *(uint4*)(sA + rr * kTAP + k8) = va;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = *(const uint4*)(up + s_j[tt] * lr + k);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        hc_lds_barrier();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }

    for (int idx = tid; idx < RT * NT; idx += kThreads) {
        const int  rl = idx / NT, rem = idx - rl * NT;
        const int  c  = rem / ipb, ii = rem - c * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long j = (long)c * n + i0 + ii;
        s_N[rl * NT + ii * hc + c] =
            f2bf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
    }

    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const int t = nt * 16 + nn;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                s_u[(r - r0) * NT + t] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
    hc_lds_barrier();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RT * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const unsigned short* const up_ = s_u + rl * NT + ii * hc;
        const unsigned short* const np_ = s_N + rl * NT + ii * hc;
        float a = 0.0f;
        for (int c = 0; c < hc; ++c) a += bf2f(up_[c]) * bf2f(np_[c]);
        x[r * xrow + i0 + ii] = f2bf(a * inv_hc);
    }
    if ((!q && !rq) || !ctr) return;

    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (gmx / nb) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    if (rq) {
        const long gb = (i0 / kUpTB) * kUpTB;
        constexpr int kRPW = (RT + kWaves - 1) / kWaves;
        float v[kRPW][4];
#pragma unroll
        for (int i = 0; i < kRPW; ++i) {
            const long r = r0 + wave + i * kWaves;
            const unsigned short* const xr = x + (r < rows ? r : rows - 1) * xrow + gb;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] = bf2f(xr[lane * 4 + j]);
        }
#pragma unroll
        for (int i = 0; i < kRPW; ++i) {
            const long r = r0 + wave + i * kWaves;
            if (wave + i * kWaves >= RT || r >= rows) break;
            hc_rot_group<I8>(v[i], lane, rq + r * rqrow + gb, rqs + r * rsrow + gb / kUpTB);
        }
    }
    if (!q) return;

    constexpr int kTPR  = RT == 48 ? kThreads / 64 : kThreads / RT;
    constexpr int kRuns = (kUpTB / 4) / kTPR;
    static_assert((kTPR & (kTPR - 1)) == 0 && kTPR * RT <= kThreads && kRuns * kTPR * 4 == kUpTB,
                  "a row's threads cover its scale group");
    const int  rl = tid / kTPR, lr_ = tid % kTPR;
    const long r  = r0 + rl;
    if (rl >= RT || r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    float xv[kRuns][4];
#pragma unroll
    for (int u = 0; u < kRuns; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) xv[u][j] = bf2f(xr[(lr_ + u * kTPR) * 4 + j]);
    float m = 0.0f;
#pragma unroll
    for (int u = 0; u < kRuns; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(xv[u][j]));
    m = r4d_xor_max<kTPR>(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lr_ == 0) qs[r * srow + base / kUpTB] = sc;
#pragma unroll
    for (int u = 0; u < kRuns; ++u) {
        const int c4 = (lr_ + u * kTPR) * 4;
        *(unsigned*)(q + r * qrow + base + c4) =
            (unsigned)q8_pack4<I8>(xv[u][0], xv[u][1], xv[u][2], xv[u][3], inv);
    }
}

template <int RT, int NT, bool I8, class CH>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(8)))
void hc_up_mix_tiled_kernel(HC_UMT_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    hc_up_mix_tiled_body<RT, NT, I8>(up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc,
                                     lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, gmx);
    if constexpr (CH::on) r4d_chain_done();
}
#undef HC_UMT_PARAMS

/* ============================================================================ host helpers */

unsigned int* hc_mix_ctr(RadStream s) {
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
    for (int i = 0; i < kSlots; ++i)
        if (slot[dev][i].ctr.load(std::memory_order_relaxed) == nullptr) { fi = i; break; }
    if (fi < 0) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess)
        return nullptr;
    if (hipMemset(p, 0, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].key.store(s, std::memory_order_relaxed);
    slot[dev][fi].ctr.store((unsigned int*)p, std::memory_order_release);
    return (unsigned int*)p;
}

static inline long hc_up_rg(long long rows, long long lr) {
    constexpr long kLdsCap = 58 * 1024;
    long rg = rows < 8 ? (rows > 1 ? (long)rows : 1) : 8;
    while (rg > 1 && (long long)rg * lr * (long long)sizeof(float) > kLdsCap) --rg;
    return rg;
}

static inline int hc_down_rt(long long rows) {
    if (rows <= 32) return 32;
    return (rows <= kMidRows) ? (int)kMidRows : 64;
}

static inline long hc_down_kchunk(long long lr, long long HN, long long nrt) {
    const long long nb     = ((lr + kTNT - 1) / kTNT) * (nrt > 0 ? nrt : 1);
    const long long chunks = (HN + kTKT - 1) / kTKT;
    long long want = (kTKSPLIT_WANT + nb - 1) / nb;
    if (want < 1) want = 1;
    if (want > chunks) want = chunks;
    return (long)(((chunks + want - 1) / want) * kTKT);
}

static inline long long hc_part_bytes(long long M, long long lr, long long HN) {
    const long long ncol = lr + (long long)kHcMax;
    const long long hi   = (M < (long long)kHcMaxRows) ? M : (long long)kHcMaxRows;
    long long worst = 0;
    for (long long r = 1; r <= hi; ++r) {
        const long long nrt = (r + hc_down_rt(r) - 1) / hc_down_rt(r);
        const long long kc  = hc_down_kchunk(lr, HN, nrt);
        const long long ks  = (HN + kc - 1) / kc;
        const long long b   = ks * r * ncol * 4;
        if (b > worst) worst = b;
    }
    const long long rg_hi = hi < 16 ? hi : 16;
    const long long hcg_b = ((lr + kHcGTile - 1) / kHcGTile + 1) * 4LL * rg_hi * kHcGTile * 4;
    if (hcg_b > worst) worst = hcg_b;
    return worst;
}

static inline int64_t hc_read_scratch_total(long long M, long long n, long long hc, long long lr) {
    if (M <= 0 || n <= 0 || hc <= 0 || lr <= 0) return 0;
    if (M > (long long)kHcMaxRows) M = (long long)kHcMaxRows;
    const long long HN = hc * n;
    return align256(M * lr * 2) + align256(M * (long long)kHcMax * 4) +
           align256(M * HN * 2) + align256(hc_part_bytes(M, lr, HN));
}

static inline int hc_up_mix_launch(const unsigned short* up, bool i8,
                                   const unsigned short* dbuf,
                                   const unsigned short* h, const float* w, const float* scale,
                                   unsigned short* x, unsigned char* q, float* qs,
                                   unsigned char* rq, float* rqs, unsigned int* ctr,
                                   long long rows, long long n, int hc, long long lr,
                                   long long hrow, long long xrow, long long qrow, long long srow,
                                   long long rqrow, long long rsrow, float wadd, RadStream stream,
                                   unsigned short* hout, long long horow, bool chain) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const long long gx  = n / (kUpRows / hc);
    const long long gy  = (rows + rg - 1) / rg;
    const long long tot = gx * gy;
    if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)tot);
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
#define HC_UPMIX_E(RG_, I8_, CH_)                                                                \
    emit_rc = R4D_EMIT(stream, (hc_up_mix_kernel<RG_, I8_, CH_>), grid, dim3(kThreads), lds,     \
                       up, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, (long)rows, (long)n, hc,   \
                       (long)lr, (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,    \
                       (long)rsrow, wadd, hout, (long)horow, (uint32_t)gx)
#define HC_UPMIX_K(RG_, I8_)                                                                     \
    do { if (chain) HC_UPMIX_E(RG_, I8_, r4dchain); else HC_UPMIX_E(RG_, I8_, R4dUnchained); } while (0)
#define HC_UPMIX_CASE(RG_)                                                                       \
    do { if (i8) HC_UPMIX_K(RG_, true); else HC_UPMIX_K(RG_, false); } while (0)
    switch (rg) {
        case 8:  HC_UPMIX_CASE(8); break;
        case 7:  HC_UPMIX_CASE(7); break;
        case 6:  HC_UPMIX_CASE(6); break;
        case 5:  HC_UPMIX_CASE(5); break;
        case 4:  HC_UPMIX_CASE(4); break;
        case 3:  HC_UPMIX_CASE(3); break;
        case 2:  HC_UPMIX_CASE(2); break;
        default: HC_UPMIX_CASE(1); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_K
#undef HC_UPMIX_E
    return emit_rc;
}

static inline int hc_up_fallback_launch(const unsigned short* up, const unsigned short* dbuf,
                                        unsigned short* ubuf, long long rows, long long HN,
                                        long long lr, RadStream stream, bool chain) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const long long gx  = (HN + kUpRows - 1) / kUpRows;
    const long long gy  = (rows + rg - 1) / rg;
    const long long tot = gx * gy;
    if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)tot);
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
#define HC_UP1_E(RG_, CH_)                                                                       \
    emit_rc = R4D_EMIT(stream, (hc_up_kernel<RG_, CH_>), grid, dim3(kThreads), lds,              \
                       up, dbuf, ubuf, (long)rows, (long)HN, (long)lr, (uint32_t)gx)
#define HC_UP1_CASE(RG_)                                                                         \
    do { if (chain) HC_UP1_E(RG_, r4dchain); else HC_UP1_E(RG_, R4dUnchained); } while (0)
    switch (rg) {
        case 8:  HC_UP1_CASE(8); break;
        case 7:  HC_UP1_CASE(7); break;
        case 6:  HC_UP1_CASE(6); break;
        case 5:  HC_UP1_CASE(5); break;
        case 4:  HC_UP1_CASE(4); break;
        case 3:  HC_UP1_CASE(3); break;
        case 2:  HC_UP1_CASE(2); break;
        default: HC_UP1_CASE(1); break;
    }
#undef HC_UP1_CASE
#undef HC_UP1_E
    return emit_rc;
}

static inline int hc_norm_down_tiled_launch(int rt, const unsigned short* h, const float* w,
                                            const unsigned short* down, float* scale,
                                            const unsigned short* injw, unsigned short* dbuf,
                                            unsigned short* inj, float* part, long rows, long n,
                                            int hc, long lr, long ncol, long hrow, long irow,
                                            long kc, float wadd, float eps, RadStream s,
                                            unsigned int* ctr, unsigned int* sync, bool chain,
                                            int nt) {
    const long HN = (long)hc * n;
    const unsigned gdx = (unsigned)((ncol + nt - 1) / nt);
    const unsigned gdy = (unsigned)((rows + rt - 1) / rt);
    const unsigned gdz = (unsigned)((HN + kc - 1) / kc);
    const unsigned nn  = (unsigned)hc * (unsigned)rows;
    const dim3 grid(nn + gdx * gdy * gdz);
#define HC_ND_EN(RT_, NT_, CH_)                                                                  \
    R4D_EMIT(s, (hc_norm_down_tiled_kernel<RT_, NT_, CH_>), grid, dim3(kThreads), 0,             \
             h, w, down, scale, injw, dbuf, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc,    \
             wadd, ctr, sync, eps, nn, gdx, gdy, gdz)
    if (rt == 32) return chain ? HC_ND_EN(32, kTNT, r4dchain) : HC_ND_EN(32, kTNT, R4dUnchained);
    if (rt == 48) {
        if (nt == kMidNT)
            return chain ? HC_ND_EN(48, kMidNT, r4dchain) : HC_ND_EN(48, kMidNT, R4dUnchained);
        return chain ? HC_ND_EN(48, kTNT, r4dchain) : HC_ND_EN(48, kTNT, R4dUnchained);
    }
    return chain ? HC_ND_EN(64, kTNT, r4dchain) : HC_ND_EN(64, kTNT, R4dUnchained);
#undef HC_ND_EN
}

static inline int hc_up_mix_tiled_launch(int rt, bool i8, const unsigned short* up,
                                         const unsigned short* dbuf, const unsigned short* h,
                                         const float* w, const float* scale, unsigned short* x,
                                         unsigned char* q, float* qs, unsigned char* rq,
                                         float* rqs, unsigned int* ctr, long rows, long n, int hc,
                                         long lr, long hrow, long xrow, long qrow, long srow,
                                         long rqrow, long rsrow, float wadd, RadStream s,
                                         bool chain, int nt) {
    const uint32_t gmx = (uint32_t)(n / (nt / hc));
    const uint32_t gmy = (uint32_t)((rows + rt - 1) / rt);
    if ((uint64_t)gmx * (uint64_t)gmy > 0x7FFFFFFFULL) return R4D_NO(RAD_E_SHAPE);
    const dim3 gm(gmx * gmy);
#define HC_UM_K(RT_, NT_, I8_, CH_)                                                              \
    R4D_EMIT(s, (hc_up_mix_tiled_kernel<RT_, NT_, I8_, CH_>), gm, dim3(kThreads),                \
             (uint32_t)sizeof(HcUpMixTiledSmem<RT_, NT_>),                                       \
             up, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow,   \
             srow, rqrow, rsrow, wadd, gmx)
#define HC_UM_C(RT_, NT_)                                                                        \
    (i8 ? (chain ? HC_UM_K(RT_, NT_, true, r4dchain)  : HC_UM_K(RT_, NT_, true, R4dUnchained))   \
        : (chain ? HC_UM_K(RT_, NT_, false, r4dchain) : HC_UM_K(RT_, NT_, false, R4dUnchained)))
    if (rt == 32) return HC_UM_C(32, kTNT);
    if (rt == 48) return (nt == kMidNT) ? HC_UM_C(48, kMidNT) : HC_UM_C(48, kTNT);
    return HC_UM_C(64, kTNT);
#undef HC_UM_C
#undef HC_UM_K
}

static inline int hc_up_tiled_fallback_launch(int rt, const unsigned short* up,
                                              const unsigned short* dbuf, unsigned short* ubuf,
                                              long rows, long hn, long lr, RadStream s,
                                              bool chain) {
    const uint32_t gux = (uint32_t)((hn + kTNT - 1) / kTNT);
    const uint32_t guy = (uint32_t)((rows + rt - 1) / rt);
    if ((uint64_t)gux * (uint64_t)guy > 0x7FFFFFFFULL) return R4D_NO(RAD_E_SHAPE);
    const dim3 gu(gux * guy);
#define HC_UT_E(RT_, CH_)                                                                        \
    R4D_EMIT(s, (hc_up_tiled_kernel<RT_, kTNT, CH_>), gu, dim3(kThreads), 0,                     \
             up, dbuf, ubuf, rows, hn, lr, gux)
    if (rt == 32) return chain ? HC_UT_E(32, r4dchain) : HC_UT_E(32, R4dUnchained);
    if (rt == 48) return chain ? HC_UT_E(48, r4dchain) : HC_UT_E(48, R4dUnchained);
    return chain ? HC_UT_E(64, r4dchain) : HC_UT_E(64, R4dUnchained);
#undef HC_UT_E
}

}  // namespace

/* ============================================================================ shared executor */

namespace r4d_hc {

int hc_read_bf16_exec(const RadArgs* a, int base_opd, const RadTensor* h,
                      const RadTensor* injp, RadStream s) {
    if (!a || !h) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(h)) return R4D_NO(RAD_E_DTYPE);

    const char* mix = r4d_gets(a, "mix");
    if (mix && std::strcmp(mix, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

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
    if (!is_f32(w) || !is_bf16(down) || !is_bf16(up) || !is_bf16(x)) return R4D_NO(RAD_E_DTYPE);
    if ((injw != nullptr) != (inj != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (injw && (!is_bf16(injw) || !is_bf16(inj))) return R4D_NO(RAD_E_DTYPE);
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (q && !is_f32(qs)) return R4D_NO(RAD_E_DTYPE);
    if ((rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (rq) {
        if (rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        if (q && rq->dtype != q->dtype) return R4D_NO(RAD_E_DTYPE);
        if (!is_f32(rqs)) return R4D_NO(RAD_E_DTYPE);
    }
    const bool i8 = (q && q->dtype == RAD_I8) || (rq && rq->dtype == RAD_I8);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (n <= 0 || (n % kUpTB) != 0 || hc < 2 || hc > kHcMax || lr <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long HN = n * hc;
    if (HN > kHcLdsMaxHN) return R4D_NO(RAD_E_SHAPE);

    long long rows = 0;
    const long long hrow = r4d_rows_pitch(h, HN, &rows);
    if (hrow < 0 || rows < 1 || rows > (long long)kHcMaxRows) return R4D_NO(RAD_E_SHAPE);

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

    long long qrow = 0, srow = 0;
    if (q) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        qrow = r4d_rows_pitch(q, n, &qrows);
        srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
        if (qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        if ((((uintptr_t)q->data | (uintptr_t)qrow) & 3u) != 0u) return R4D_NO(RAD_E_ALIGN);
    }
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        rqrow = r4d_rows_pitch(rq, n, &qrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &srows);
        if (rqrow < 0 || rsrow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_ALIGN);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(wadd)) return R4D_NO(RAD_E_SHAPE);

    long long Mband = param_hi(a, "M", rows);
    if (Mband <= 0) Mband = rows;
    if (Mband > (long long)kHcMaxRows) Mband = (long long)kHcMaxRows;
    if (rows > Mband) return R4D_NO(RAD_E_SHAPE);

    const int64_t off_scale = align256(Mband * lr * 2);
    const int64_t off_ubuf  = off_scale + align256(Mband * (long long)kHcMax * 4);
    const int64_t off_part  = off_ubuf + align256(Mband * HN * 2);
    if (!a->scratch || a->scratch_bytes < off_part) return R4D_NO(RAD_E_SCRATCH);

    unsigned char*  const sc_base = (unsigned char*)a->scratch;
    unsigned short* const dbuf    = (unsigned short*)sc_base;
    float*          const scale   = (float*)(sc_base + off_scale);
    unsigned short* const ubuf    = (unsigned short*)(sc_base + off_ubuf);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0;

    const bool can_tile = (n % kTKT) == 0 && (HN % 8) == 0 && (lr % 8) == 0 && (hrow % 8) == 0 &&
                          (((uintptr_t)h->data & 15u) == 0u) &&
                          (((uintptr_t)down->data & 15u) == 0u) &&
                          (((uintptr_t)up->data & 15u) == 0u);

    unsigned int* const mctr_all = hc_mix_ctr(s);
    const long hcg_nt = (long)((lr + kHcGTile - 1) / kHcGTile);
    const long hcg_rows_cap = rows > 8 ? 16 : rows;
    const int64_t hcg_need = off_part + (int64_t)(hcg_nt + 1) * hc * hcg_rows_cap * kHcGTile * 4;
    const bool hcg = mctr_all != nullptr &&
                     rows >= 2 && rows <= 16 &&
                     hc == 4 && (n == 2048 || n == 2560) && (lr == 256 || lr == 320) &&
                     (hrow % 8) == 0 && (xrow % 2) == 0 &&
                     (((uintptr_t)h->data & 15u) == 0u) &&
                     (((uintptr_t)w->data & 15u) == 0u) &&
                     (((uintptr_t)down->data & 15u) == 0u) &&
                     (((uintptr_t)up->data & 15u) == 0u) &&
                     (((uintptr_t)x->data & 3u) == 0u) &&
                     (!injw || (((uintptr_t)injw->data & 15u) == 0u)) &&
                     (hcg_nt + 1) <= (long)kHcGTilesMax &&
                     a->scratch_bytes >= hcg_need;
    const bool hcs = hcg && rows > 8;
    const bool tiled = can_tile && !hcg && rows >= kDecMinRows && mctr_all != nullptr;

    /* Optional fused hc_write (hc_write_read): fuse into kernel A (2 launches total) at M <= 8
     * when inj/inj_prev do not alias and hc_up_mix_kernel can write h' back; otherwise emit
     * chained hc_write_kernel first and run the fast 2-launch hc_read path. */
    bool aw = false;
    long long iprow = 0;
    if (injp) {
        if (!is_bf16(injp)) return R4D_NO(RAD_E_DTYPE);
        long long iprows = 0;
        iprow = r4d_rows_pitch(injp, hc, &iprows);
        if (iprow < 0 || iprows < rows) return R4D_NO(RAD_E_STRIDE);
        const long long ipb_ = (kUpRows % hc) == 0 ? kUpRows / hc : 0;
        const long long rg_  = hc_up_rg(rows, lr);
        aw = !tiled && !hcg && (!inj || inj->data != injp->data) && x->data != h->data &&
             ipb_ > 0 && (kUpTB % ipb_) == 0 && (n % ipb_) == 0 &&
             ((rows + rg_ - 1) / rg_) * (n / kUpTB) <= (long long)kMaxMixCtr &&
             (!(q || rq) || mctr_all != nullptr);
        if (!aw) {
            const long long wb  = (n + kThreads - 1) / kThreads;
            const long long tot = wb * rows;
            if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
            const dim3 gw((unsigned)tot);
            const int rcw = chain
                ? R4D_EMIT(s, hc_write_kernel<r4dchain>, gw, dim3(kThreads),
                           0, (const unsigned short*)x->data, (const unsigned short*)injp->data,
                           (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)xrow,
                           (long)iprow, (long)hrow, (uint32_t)wb)
                : R4D_EMIT(s, hc_write_kernel<R4dUnchained>, gw,
                           dim3(kThreads), 0, (const unsigned short*)x->data,
                           (const unsigned short*)injp->data, (unsigned short*)h->data, (long)rows,
                           (long)n, (int)hc, (long)xrow, (long)iprow, (long)hrow, (uint32_t)wb);
            if (rcw != RAD_OK) return rcw;
        }
    }

    int emit_rc = RAD_OK;
    bool fused = false;

    if (hcg) {
        float* const hcg_part = (float*)(sc_base + off_part);
        unsigned int* const hcg_ctr = mctr_all + kMaxMixCtr + 4;
        const unsigned gx_down = (unsigned)((hcg_nt + (injw ? 1 : 0)) * hc);
        if (hcs) {
#define HC_SBF_E(CH_, GN_)                                                                       \
            emit_rc = R4D_EMIT(s, (hc_read_s_down_bf16_kernel<CH_, GN_>),                         \
                               dim3(gx_down), dim3(kThreads), 0,                                  \
                               (const unsigned short*)h->data, (const float*)w->data,             \
                               (const unsigned short*)down->data,                                 \
                               injw ? (const unsigned short*)injw->data : nullptr,                \
                               dbuf, inj ? (unsigned short*)inj->data : nullptr,                  \
                               scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow,        \
                               eps, wadd, (int)hcg_nt, (long)rows)
#define HC_SBF_K(GN_)                                                                            \
            do { if (chain) HC_SBF_E(r4dchain, GN_); else HC_SBF_E(R4dUnchained, GN_); } while (0)
            if (n == 2048) { HC_SBF_K(2048); } else { HC_SBF_K(2560); }
#undef HC_SBF_K
#undef HC_SBF_E
        } else {
#define HC_GBF_E(RG_, CH_, GN_)                                                                  \
            emit_rc = R4D_EMIT(s, (hc_read_g_down_bf16_kernel<RG_, CH_, GN_>),                    \
                               dim3(gx_down), dim3(kThreads),                                     \
                               (uint32_t)sizeof(HcReadGDownSmem<RG_, GN_>),                       \
                               (const unsigned short*)h->data, (const float*)w->data,             \
                               (const unsigned short*)down->data,                                 \
                               injw ? (const unsigned short*)injw->data : nullptr,                \
                               dbuf, inj ? (unsigned short*)inj->data : nullptr,                  \
                               scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow,        \
                               eps, wadd, (int)hcg_nt, (long)rows)
#define HC_GBF_K(RG_, GN_)                                                                       \
            do { if (chain) HC_GBF_E(RG_, r4dchain, GN_); else HC_GBF_E(RG_, R4dUnchained, GN_); } while (0)
#define HC_GBF_SW(GN_)                                                                           \
            switch (rows) {                                                                       \
                case 8:  HC_GBF_K(8, GN_); break; case 7: HC_GBF_K(7, GN_); break;                \
                case 6:  HC_GBF_K(6, GN_); break; case 5: HC_GBF_K(5, GN_); break;                \
                case 4:  HC_GBF_K(4, GN_); break; case 3: HC_GBF_K(3, GN_); break;                \
                default: HC_GBF_K(2, GN_); break;                                                 \
            }
            if (n == 2048) { HC_GBF_SW(2048); } else { HC_GBF_SW(2560); }
#undef HC_GBF_SW
#undef HC_GBF_K
#undef HC_GBF_E
        }
        if (emit_rc != RAD_OK) return emit_rc;

        unsigned int* const qctr = (q || rq) ? mctr_all : nullptr;
#define HC_UPWBF_E(RG_, I8_, CH_, LR_)                                                           \
        emit_rc = R4D_EMIT(s, (hc_up_w_bf16_kernel<RG_, I8_, CH_, LR_>),                         \
                           dim3((unsigned)(n / kHcBCh)), dim3(kThreads), 0,                      \
                           (const unsigned short*)up->data, (const unsigned short*)dbuf,         \
                           (const unsigned short*)h->data, (const float*)w->data,                \
                           (const float*)scale, (unsigned short*)x->data,                        \
                           q ? (unsigned char*)q->data : nullptr,                                \
                           q ? (float*)qs->data : nullptr,                                       \
                           rq ? (unsigned char*)rq->data : nullptr,                              \
                           rq ? (float*)rqs->data : nullptr,                                     \
                           qctr, (long)rows, (long)n, (long)hrow, (long)xrow,                    \
                           (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd)
#define HC_UPWBF_K(RG_, I8_, LR_)                                                                \
        do { if (chain) HC_UPWBF_E(RG_, I8_, r4dchain, LR_); else HC_UPWBF_E(RG_, I8_, R4dUnchained, LR_); } while (0)
#define HC_UPWBF_R(RG_, LR_)                                                                     \
        do { if (i8) HC_UPWBF_K(RG_, true, LR_); else HC_UPWBF_K(RG_, false, LR_); } while (0)
#define HC_UPWBF_SW(LR_)                                                                         \
        switch (rows) {                                                                          \
            case 16: HC_UPWBF_R(16, LR_); break; case 15: HC_UPWBF_R(15, LR_); break;             \
            case 14: HC_UPWBF_R(14, LR_); break; case 13: HC_UPWBF_R(13, LR_); break;             \
            case 12: HC_UPWBF_R(12, LR_); break; case 11: HC_UPWBF_R(11, LR_); break;             \
            case 10: HC_UPWBF_R(10, LR_); break; case 9:  HC_UPWBF_R(9, LR_); break;              \
            case 8:  HC_UPWBF_R(8, LR_); break;  case 7:  HC_UPWBF_R(7, LR_); break;              \
            case 6:  HC_UPWBF_R(6, LR_); break;  case 5:  HC_UPWBF_R(5, LR_); break;              \
            case 4:  HC_UPWBF_R(4, LR_); break;  case 3:  HC_UPWBF_R(3, LR_); break;              \
            default: HC_UPWBF_R(2, LR_); break;                                                  \
        }
        if (lr == 256) { HC_UPWBF_SW(256); } else { HC_UPWBF_SW(320); }
#undef HC_UPWBF_SW
#undef HC_UPWBF_R
#undef HC_UPWBF_K
#undef HC_UPWBF_E
        if (emit_rc != RAD_OK) return emit_rc;
        fused = true;
    } else if (tiled) {
        const int  rt   = hc_down_rt(rows);
        const int  tnt  = (rt == 48) ? kMidNT : kTNT;
        const bool fold = (injw != nullptr && inj != nullptr);
        const long ncol = fold ? (long)(lr + hc) : (long)lr;
        const long nrt  = (long)((rows + rt - 1) / rt);
        const long kc   = hc_down_kchunk(lr, HN, nrt);
        const int  ks   = (int)((HN + kc - 1) / kc);
        if (ks > 1 && a->scratch_bytes < off_part + (int64_t)ks * rows * ncol * 4)
            return R4D_NO(RAD_E_SCRATCH);
        float* const part = (ks > 1) ? (float*)(sc_base + off_part) : nullptr;

        if (((ncol + tnt - 1) / tnt) * nrt > (long)kMaxMixCtr) return R4D_NO(RAD_E_SHAPE);

        emit_rc = hc_norm_down_tiled_launch(
            rt, (const unsigned short*)h->data, (const float*)w->data,
            (const unsigned short*)down->data, scale,
            fold ? (const unsigned short*)injw->data : nullptr,
            dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
            (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow, (long)irow, kc, wadd, eps,
            s, mctr_all, mctr_all + kMaxMixCtr, chain, tnt);
        if (emit_rc != RAD_OK) return emit_rc;

        const int  ipb   = (tnt % hc == 0) ? (int)(tnt / hc) : 0;
        const long ntile = (long)(n / kUpTB) * nrt;
        fused = (ipb > 0) && (kUpTB % ipb == 0) && (n % ipb == 0) &&
                (ntile <= (long)kMaxMixCtr);
        if (fused) {
            emit_rc = hc_up_mix_tiled_launch(
                rt, i8, (const unsigned short*)up->data, dbuf, (const unsigned short*)h->data,
                (const float*)w->data, scale, (unsigned short*)x->data,
                q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,
                rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,
                (q || rq) ? mctr_all : nullptr, (long)rows, (long)n, (int)hc, (long)lr, (long)hrow,
                (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd, s, chain, tnt);
        } else {
            emit_rc = hc_up_tiled_fallback_launch(rt, (const unsigned short*)up->data, dbuf, ubuf,
                                                  (long)rows, (long)HN, (long)lr, s, chain);
        }
        if (emit_rc != RAD_OK) return emit_rc;
    } else {
        long long ta = kDownTAMax;
        while (ta > 4 && ((lr + ta - 1) / ta) * rows < 2 * want_wg()) ta >>= 1;
        if (rows >= 4 && lr <= 256 && ta == 16) ta = 24;

        const long long gax = (lr + ta - 1) / ta + 1LL;
        const long long gatot = gax * rows;
        if (gatot < 1LL || gatot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
        const dim3 ga((unsigned)gatot);
        const unsigned lds_a = (unsigned)(HN * sizeof(unsigned short));
        if (aw) {
#define HC_AW_E(CH_)                                                                             \
    R4D_EMIT(s, (hc_read_aw_kernel<CH_>), ga, dim3(kThreads), lds_a,                             \
             (const unsigned short*)h->data, (const float*)w->data,                              \
             (const unsigned short*)down->data,                                                  \
             injw ? (const unsigned short*)injw->data : nullptr, dbuf,                           \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,    \
             (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd,                              \
             (const unsigned short*)x->data, (const unsigned short*)injp->data, ubuf,            \
             (long)xrow, (long)iprow, (uint32_t)gax)
            emit_rc = chain ? HC_AW_E(r4dchain) : HC_AW_E(R4dUnchained);
#undef HC_AW_E
        } else {
#define HC_A_E(CH_)                                                                              \
    R4D_EMIT(s, (hc_read_a_kernel<CH_>), ga, dim3(kThreads), lds_a,                              \
             (const unsigned short*)h->data, (const float*)w->data,                              \
             (const unsigned short*)down->data,                                                  \
             injw ? (const unsigned short*)injw->data : nullptr, dbuf,                           \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,    \
             (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd, (uint32_t)gax)
            emit_rc = chain ? HC_A_E(r4dchain) : HC_A_E(R4dUnchained);
#undef HC_A_E
        }
        if (emit_rc != RAD_OK) return emit_rc;

        const long long ipb   = (kUpRows % hc == 0) ? (kUpRows / hc) : 0;
        const long long slots = ((rows + hc_up_rg(rows, lr) - 1) / hc_up_rg(rows, lr)) * (n / kUpTB);
        fused = (ipb > 0) && (kUpTB % ipb == 0) && (n % ipb == 0) &&
                (slots <= (long long)kMaxMixCtr) && (!(q || rq) || mctr_all != nullptr);
        if (fused) {
            emit_rc = hc_up_mix_launch(
                (const unsigned short*)up->data, i8, dbuf,
                aw ? ubuf : (const unsigned short*)h->data, (const float*)w->data, scale,
                (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr,
                q ? (float*)qs->data : nullptr, rq ? (unsigned char*)rq->data : nullptr,
                rq ? (float*)rqs->data : nullptr, (q || rq) ? mctr_all : nullptr, rows, n, (int)hc, lr,
                aw ? HN : hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s,
                aw ? (unsigned short*)h->data : nullptr, hrow, chain);
        } else if (aw) {
            return R4D_NO(RAD_E_INVAL);
        } else {
            emit_rc = hc_up_fallback_launch((const unsigned short*)up->data, dbuf, ubuf, rows, HN,
                                            lr, s, chain);
        }
        if (emit_rc != RAD_OK) return emit_rc;
    }

    if (!fused) {
        const long long gmx   = n / kUpTB;
        const long long gmtot = gmx * rows;
        if (gmtot < 1LL || gmtot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
        const dim3 gm((unsigned)gmtot);
#define HC_MIX_E(I8_, CH_)                                                                       \
    R4D_EMIT(s, (hc_mix_kernel<I8_, CH_>), gm, dim3(kThreads), 0,                                \
             (const unsigned short*)h->data, (const float*)w->data, ubuf, scale,                 \
             (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr,                    \
             q ? (float*)qs->data : nullptr, rq ? (unsigned char*)rq->data : nullptr,            \
             rq ? (float*)rqs->data : nullptr, (long)rows, (long)n, (int)hc, (long)hrow,         \
             (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd, (uint32_t)gmx)
        emit_rc = i8 ? (chain ? HC_MIX_E(true, r4dchain)  : HC_MIX_E(true, R4dUnchained))
                     : (chain ? HC_MIX_E(false, r4dchain) : HC_MIX_E(false, R4dUnchained));
#undef HC_MIX_E
    }
    return emit_rc;
}

}  // namespace r4d_hc

/* ============================================================================ ABI entry points */

extern "C" int64_t r4d_rad_hc_read_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = param_hi(a, "M", 0);
    if (M <= 0 && a->t && a->n_t > 0 && a->t[0].rank >= 1) M = a->t[0].shape[0];
    const long long n  = param_hi(a, "n", 0);
    const long long hc = param_hi(a, "hc", 0);
    const long long lr = param_hi(a, "lowrank", 0);
    return hc_read_scratch_total(M, n, hc, lr);
}
