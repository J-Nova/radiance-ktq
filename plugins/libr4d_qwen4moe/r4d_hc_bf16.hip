// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
// r4d_hc_bf16.hip -- chained 100% lossless BF16 HyperConn kernels (hc_write, hc_read)
// and shared read-tail stages (hc_down, hc_up_mix, hc_quant) for libr4d_qwen4moe.
//
// Exact semantics (rad_op_schemas.h / rad_block_hc.h):
//   hc_write: h[m, s, i] = bf16(f32(inj[m, s]) * f32(y[m, i]) + f32(h[m, s, i]))
//   hc_read:
//     N[m, s, i] = bf16(f32(h[m, s, i]) * rsqrt(mean_i(f32(h[m, s, i])^2) + eps) * (w[s*n+i] + wadd))
//     mid[m, r]  = silu((mix_down[r] . N[m]) / hc)
//     inj[m, s]  = bf16(2 * sigmoid((inject_w[s] . N[m]) / hc))          [when inject=1]
//     g[m, s, i] = sigmoid(mix_up[s*n + i] . mid[m])
//     x[m, i]    = bf16(mean_s(g[m, s, i] * f32(N[m, s, i])))
//     q/scale, rq/rscale: optional 128-group plain and FWHT128-rotated fp8/i8 codes of narrowed x.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_hc_common.h"
#include "r4d_plugin.h"
#include "r4d_q8.h"

namespace {

using namespace r4d_hc;

constexpr uint32_t kMidTile = 512;

/* ---------------------------------------------------------------------- hc_write */

template <bool VEC>
__device__ __forceinline__ void hc_write_body(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
    uint16_t* __restrict__ h, uint32_t n, uint32_t hc,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld) {
    const uint64_t row = blockIdx.y;
    const uint16_t* __restrict__ yr = y + row * y_ld;
    const uint16_t* __restrict__ ir = inj + row * inj_ld;
    uint16_t* __restrict__ hr = h + row * h_ld;

    if constexpr (VEC) {
        const uint32_t i = (blockIdx.x * kHcThreads + threadIdx.x) * 8u;
        if (i >= n) return;
        float yf[8];
        unpack8(*(const uint4*)(yr + i), yf);
        for (uint32_t s = 0; s < hc; ++s) {
            const float p = bf16_to_f32(ir[s]);
            float hf[8];
            unpack8(*(const uint4*)(hr + (uint64_t)s * n + i), hf);
            uint16_t b[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                b[e] = f32_to_bf16(__fadd_rn(__fmul_rn(p, yf[e]), hf[e]));
            }
            *(uint4*)(hr + (uint64_t)s * n + i) = pack8(b);
        }
    } else {
        const uint32_t i = blockIdx.x * kHcThreads + threadIdx.x;
        if (i >= n) return;
        const float yf = bf16_to_f32(yr[i]);
        for (uint32_t s = 0; s < hc; ++s) {
            const float p = bf16_to_f32(ir[s]);
            uint16_t* hp = hr + (uint64_t)s * n + i;
            *hp = f32_to_bf16(__fadd_rn(__fmul_rn(p, yf), bf16_to_f32(*hp)));
        }
    }
}

template <bool VEC, class CH>
__global__ __launch_bounds__(kHcThreads) void hc_write_kernel(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
    uint16_t* __restrict__ h, uint32_t n, uint32_t hc,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_write_body<VEC>(y, inj, h, n, hc, y_ld, inj_ld, h_ld);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---------------------------------------------------------------------- Stage 1: grouped RMSNorm */

/* One block of 256 threads per (stream s = blockIdx.x, row m = blockIdx.y).
 * Reads h[m, s, :] once into LDS (n * 2 bytes), reduces sum-of-squares, writes N[m, s, :]. */
__device__ __forceinline__ void hc_norm_body(
    const uint16_t* __restrict__ h, const float* __restrict__ w_norm,
    uint16_t* __restrict__ n_out, uint32_t n, uint32_t hc,
    uint64_t h_ld, float eps, float wadd) {
    extern __shared__ uint4 s_dyn[];
    __shared__ float s_wave[kHcWaves];
    uint16_t* const s_h = reinterpret_cast<uint16_t*>(s_dyn);

    const uint32_t s   = blockIdx.x;
    const uint64_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t hn  = hc * n;

    const uint16_t* __restrict__ hr = h + row * h_ld + (uint64_t)s * n;
    const float*    __restrict__ wr = w_norm + (uint64_t)s * n;
    uint16_t*       __restrict__ nr = n_out + row * hn + (uint64_t)s * n;

    float ss = 0.0f;
    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        const uint4 hv = *(const uint4*)(hr + 8u * q);
        s_dyn[q] = hv;
        float f[8];
        unpack8(hv, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += f[e] * f[e];
    }
    ss = block_sum_256(ss, s_wave);
    const float inv = rsqrtf(ss / (float)n + eps);

    const bool w_aligned = (((uintptr_t)wr & 15u) == 0u);
    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        float f[8], gv[8];
        unpack8(*(const uint4*)(s_h + 8u * q), f);
        if (w_aligned) {
            const float4 g0 = *(const float4*)(wr + 8u * q);
            const float4 g1 = *(const float4*)(wr + 8u * q + 4u);
            gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
            gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) gv[e] = wr[8u * q + e];
        }
        uint16_t b[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) b[e] = f32_to_bf16(f[e] * inv * (gv[e] + wadd));
        *(uint4*)(nr + 8u * q) = pack8(b);
    }
}

template <class CH>
__global__ __launch_bounds__(kHcThreads) void hc_norm_kernel(
    const uint16_t* __restrict__ h, const float* __restrict__ w_norm,
    uint16_t* __restrict__ n_out, uint32_t n, uint32_t hc,
    uint64_t h_ld, float eps, float wadd) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_norm_body(h, w_norm, n_out, n, hc, h_ld, eps, wadd);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---------------------------------------------------------------------- Stage 2: mix_down + inject */

/* Each block of 256 threads computes up to 2 output rows of mix_down (or inject_w when
 * blockIdx.x >= n_down_blk) for MT consecutive token rows, reading weights once across MT. */
template <int MT, bool HAS_INJ, bool VEC>
__device__ __forceinline__ void hc_down_body(
    const uint16_t* __restrict__ n_in, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ mid,
    uint16_t* __restrict__ inj_out, uint32_t M, uint32_t hn, uint32_t hc,
    uint32_t lowrank, uint64_t wd_ld, uint64_t wi_ld, uint64_t inj_ld, uint32_t n_down_blk) {
    __shared__ float s_red[kHcWaves][MT * 2];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t m0   = blockIdx.y * (uint32_t)MT;
    if (m0 >= M) return;
    const uint32_t mcnt = (M - m0 < (uint32_t)MT) ? (M - m0) : (uint32_t)MT;

    const bool is_inj = HAS_INJ && (blockIdx.x >= n_down_blk);
    const uint32_t r0 = is_inj ? ((blockIdx.x - n_down_blk) * 2u) : (blockIdx.x * 2u);
    const uint32_t rlim = is_inj ? hc : lowrank;
    if (r0 >= rlim) return;
    const bool has_r1 = (r0 + 1u < rlim);

    const uint16_t* __restrict__ w0p = is_inj ? (w_inj + (uint64_t)r0 * wi_ld)
                                              : (w_down + (uint64_t)r0 * wd_ld);
    const uint16_t* __restrict__ w1p = has_r1 ? (is_inj ? (w_inj + (uint64_t)(r0 + 1u) * wi_ld)
                                                        : (w_down + (uint64_t)(r0 + 1u) * wd_ld))
                                              : w0p;

    float acc[MT][2];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        acc[mi][0] = 0.0f;
        acc[mi][1] = 0.0f;
    }

    if constexpr (VEC) {
        const uint32_t wpr = hn >> 3;
        for (uint32_t q = tid; q < wpr; q += kHcThreads) {
            float wf0[8], wf1[8];
            unpack8(*(const uint4*)(w0p + 8u * q), wf0);
            if (has_r1) unpack8(*(const uint4*)(w1p + 8u * q), wf1);
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if ((uint32_t)mi < mcnt) {
                    float nf[8];
                    unpack8(*(const uint4*)(n_in + (uint64_t)(m0 + mi) * hn + 8u * q), nf);
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s0 += wf0[e] * nf[e];
                        if (has_r1) s1 += wf1[e] * nf[e];
                    }
                    acc[mi][0] += s0;
                    if (has_r1) acc[mi][1] += s1;
                }
            }
        }
    } else {
        for (uint32_t k = tid; k < hn; k += kHcThreads) {
            const float w0v = bf16_to_f32(w0p[k]);
            const float w1v = has_r1 ? bf16_to_f32(w1p[k]) : 0.0f;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if ((uint32_t)mi < mcnt) {
                    const float nv = bf16_to_f32(n_in[(uint64_t)(m0 + mi) * hn + k]);
                    acc[mi][0] += w0v * nv;
                    if (has_r1) acc[mi][1] += w1v * nv;
                }
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const float v0 = r4d_wave_sum(acc[mi][0]);
        const float v1 = has_r1 ? r4d_wave_sum(acc[mi][1]) : 0.0f;
        if (lane == 0u) {
            s_red[wave][mi * 2]     = v0;
            s_red[wave][mi * 2 + 1] = v1;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const float inv_hc = 1.0f / (float)hc;
        for (uint32_t mi = 0; mi < mcnt; ++mi) {
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kHcWaves; ++w) {
                sum0 += s_red[w][mi * 2];
                if (has_r1) sum1 += s_red[w][mi * 2 + 1];
            }
            const float val0 = sum0 * inv_hc;
            const float val1 = sum1 * inv_hc;
            if (is_inj) {
                inj_out[(uint64_t)(m0 + mi) * inj_ld + r0] = f32_to_bf16(2.0f * sigmoid(val0));
                if (has_r1)
                    inj_out[(uint64_t)(m0 + mi) * inj_ld + r0 + 1u] =
                        f32_to_bf16(2.0f * sigmoid(val1));
            } else {
                mid[(uint64_t)(m0 + mi) * lowrank + r0] = silu(val0);
                if (has_r1) mid[(uint64_t)(m0 + mi) * lowrank + r0 + 1u] = silu(val1);
            }
        }
    }
}

template <int MT, bool HAS_INJ, bool VEC, class CH>
__global__ __launch_bounds__(kHcThreads) void hc_down_kernel(
    const uint16_t* __restrict__ n_in, const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inj, float* __restrict__ mid,
    uint16_t* __restrict__ inj_out, uint32_t M, uint32_t hn, uint32_t hc,
    uint32_t lowrank, uint64_t wd_ld, uint64_t wi_ld, uint64_t inj_ld, uint32_t n_down_blk) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_down_body<MT, HAS_INJ, VEC>(n_in, w_down, w_inj, mid, inj_out, M, hn, hc, lowrank,
                                   wd_ld, wi_ld, inj_ld, n_down_blk);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---------------------------------------------------------------------- Stage 3: mix_up + mean */

/* 256 threads = 32 sub-groups of 8 lanes; each block owns 32 output columns across MT rows.
 * Each 8-lane sub-group computes w_up[s*n + c] . mid[m] via coalesced 128-byte loads (8 x uint4)
 * and accumulates sigmoid(dot) * N[m, s*n + c] over s = 0..hc-1 in lane 0 of the sub-group. */
template <int MT, bool VEC>
__device__ __forceinline__ void hc_up_mix_body(
    const uint16_t* __restrict__ n_in, const uint16_t* __restrict__ w_up,
    const float* __restrict__ mid, uint16_t* __restrict__ x_out,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t lowrank,
    uint64_t wu_ld, uint64_t x_ld) {
    __shared__ float s_mid[MT][kMidTile];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 3;      /* 0..31: output column within block */
    const uint32_t lane8 = tid & 7u;      /* 0..7:  reduction lane within sub-group */
    const uint32_t m0    = blockIdx.y * (uint32_t)MT;
    if (m0 >= M) return;
    const uint32_t mcnt  = (M - m0 < (uint32_t)MT) ? (M - m0) : (uint32_t)MT;
    const uint32_t col   = blockIdx.x * 32u + sg;
    const uint32_t hn    = hc * n;
    const float inv_hc   = 1.0f / (float)hc;

    if (lowrank <= kMidTile) {
        /* Common path (lowrank 256, 320, <= 512): load mid tile once for all hc streams. */
        for (uint32_t mi = 0; mi < mcnt; ++mi) {
            const float* __restrict__ mr = mid + (uint64_t)(m0 + mi) * lowrank;
            for (uint32_t r = tid; r < lowrank; r += kHcThreads) s_mid[mi][r] = mr[r];
        }
        __syncthreads();

        if (col >= n) return;

        float acc_x[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) acc_x[mi] = 0.0f;

        for (uint32_t s = 0; s < hc; ++s) {
            const uint32_t row_w = s * n + col;
            const uint16_t* __restrict__ wr = w_up + (uint64_t)row_w * wu_ld;
            float dot[MT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) dot[mi] = 0.0f;

            if constexpr (VEC) {
                const uint32_t wpr = lowrank >> 3;
                for (uint32_t q = lane8; q < wpr; q += 8u) {
                    float wf[8];
                    unpack8(*(const uint4*)(wr + 8u * q), wf);
                    const uint32_t rbase = 8u * q;
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        if ((uint32_t)mi < mcnt) {
                            float ssum = 0.0f;
#pragma unroll
                            for (int e = 0; e < 8; ++e) ssum += wf[e] * s_mid[mi][rbase + e];
                            dot[mi] += ssum;
                        }
                    }
                }
            } else {
                for (uint32_t r = lane8; r < lowrank; r += 8u) {
                    const float wv = bf16_to_f32(wr[r]);
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        if ((uint32_t)mi < mcnt) dot[mi] += wv * s_mid[mi][r];
                    }
                }
            }

#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const float d = r4d_xor_sum<8>(dot[mi]);
                if (lane8 == 0u && (uint32_t)mi < mcnt) {
                    const float nv = bf16_to_f32(n_in[(uint64_t)(m0 + mi) * hn + row_w]);
                    acc_x[mi] += sigmoid(d) * nv;
                }
            }
        }

        if (lane8 == 0u) {
            for (uint32_t mi = 0; mi < mcnt; ++mi) {
                x_out[(uint64_t)(m0 + mi) * x_ld + col] = f32_to_bf16(acc_x[mi] * inv_hc);
            }
        }
        return;
    }

    /* General path (lowrank > kMidTile): tile mid in chunks of kMidTile. */
    float acc_x[MT];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) acc_x[mi] = 0.0f;

    for (uint32_t s = 0; s < hc; ++s) {
        const uint32_t row_w = s * n + col;
        const uint16_t* __restrict__ wr = (col < n) ? (w_up + (uint64_t)row_w * wu_ld) : nullptr;
        float dot[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) dot[mi] = 0.0f;

        for (uint32_t r0 = 0; r0 < lowrank; r0 += kMidTile) {
            const uint32_t rlen = (lowrank - r0 < kMidTile) ? (lowrank - r0) : kMidTile;
            for (uint32_t mi = 0; mi < mcnt; ++mi) {
                const float* __restrict__ mr = mid + (uint64_t)(m0 + mi) * lowrank + r0;
                for (uint32_t r = tid; r < rlen; r += kHcThreads) s_mid[mi][r] = mr[r];
            }
            __syncthreads();
            if (col < n) {
                for (uint32_t r = lane8; r < rlen; r += 8u) {
                    const float wv = bf16_to_f32(wr[r0 + r]);
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        if ((uint32_t)mi < mcnt) dot[mi] += wv * s_mid[mi][r];
                    }
                }
            }
            __syncthreads();
        }
        if (col < n) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const float d = r4d_xor_sum<8>(dot[mi]);
                if (lane8 == 0u && (uint32_t)mi < mcnt) {
                    const float nv = bf16_to_f32(n_in[(uint64_t)(m0 + mi) * hn + row_w]);
                    acc_x[mi] += sigmoid(d) * nv;
                }
            }
        }
    }

    if (col < n && lane8 == 0u) {
        for (uint32_t mi = 0; mi < mcnt; ++mi) {
            x_out[(uint64_t)(m0 + mi) * x_ld + col] = f32_to_bf16(acc_x[mi] * inv_hc);
        }
    }
}

template <int MT, bool VEC, class CH>
__global__ __launch_bounds__(kHcThreads) void hc_up_mix_kernel(
    const uint16_t* __restrict__ n_in, const uint16_t* __restrict__ w_up,
    const float* __restrict__ mid, uint16_t* __restrict__ x_out,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t lowrank,
    uint64_t wu_ld, uint64_t x_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_up_mix_body<MT, VEC>(n_in, w_up, mid, x_out, M, n, hc, lowrank, wu_ld, x_ld);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---------------------------------------------------------------------- Stage 4: optional quant */

/* Quantise narrowed BF16 x into plain (q/scale) and/or FWHT128-rotated (rq/rscale) 128-col groups.
 * Q_MODE / RQ_MODE: 0 = absent, 1 = FP8 E4M3, 2 = int8. */
template <int Q_MODE, int RQ_MODE>
__device__ __forceinline__ void hc_quant_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ scale,
    uint8_t* __restrict__ rq, float* __restrict__ rscale,
    uint32_t n, uint64_t x_ld, uint64_t q_ld, uint64_t s_ld, uint64_t rq_ld, uint64_t rs_ld) {
    const uint64_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t kb   = blockIdx.x * kHcWaves + wave;
    const uint32_t ngrp = n >> 7;
    if (kb >= ngrp) return;

    const uint32_t c0 = kb * 128u + lane * 4u;
    const uint16_t* __restrict__ xr = x + row * x_ld + c0;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(xr[j]);

    if constexpr (Q_MODE != 0) {
        constexpr bool I8 = (Q_MODE == 2);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0u) scale[row * s_ld + kb] = sc;
        *(uint32_t*)(q + row * q_ld + c0) = q8_pack4<I8>(v[0], v[1], v[2], v[3], 1.0f / sc);
    }

    if constexpr (RQ_MODE != 0) {
        constexpr bool I8 = (RQ_MODE == 2);
        r4d_fwht_wave<128>(v, (int)lane);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0u) rscale[row * rs_ld + kb] = sc;
        *(uint32_t*)(rq + row * rq_ld + c0) = q8_pack4<I8>(v[0], v[1], v[2], v[3], 1.0f / sc);
    }
}

template <int Q_MODE, int RQ_MODE, class CH>
__global__ __launch_bounds__(kHcThreads) void hc_quant_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ scale,
    uint8_t* __restrict__ rq, float* __restrict__ rscale,
    uint32_t n, uint64_t x_ld, uint64_t q_ld, uint64_t s_ld, uint64_t rq_ld, uint64_t rs_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_quant_body<Q_MODE, RQ_MODE>(x, q, scale, rq, rscale, n, x_ld, q_ld, s_ld, rq_ld, rs_ld);
    if constexpr (CH::on) r4d_chain_done();
}

int parse_q_dtype(const RadTensor* t) {
    if (!t) return 0;
    if (t->dtype == RAD_F8E4M3) return 1;
    if (t->dtype == RAD_I8)     return 2;
    return -1;
}

}  // namespace

/* ---------------------------------------------------------------------- shared tail helpers */

namespace r4d_hc {

int parse_read_tail(const RadArgs* a, int base_opd, long long M, long long n, long long hc,
                    ReadTailArgs* out) {
    *out = ReadTailArgs{};
    if (!a) return RAD_E_INVAL;
    if (M < 1 || M > (long long)kHcMaxRows) return RAD_E_SHAPE;
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;

    const long long lowrank = r4d_geti_or(a, "lowrank", 0);
    const long long inject  = r4d_geti_or(a, "inject", 1);
    const long long group   = r4d_geti_or(a, "group", 0);
    const long long rotate  = r4d_geti_or(a, "rotate", 0);
    const char* mix         = r4d_gets(a, "mix");
    const float eps         = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd        = (float)r4d_getf(a, "wadd", 0.0);

    if (mix && std::strcmp(mix, "bf16") != 0) return RAD_E_DTYPE;
    if (lowrank < 1 || lowrank > 4096) return RAD_E_SHAPE;
    if (inject != 0 && inject != 1) return RAD_E_INVAL;
    if (group != 0 && group != 128) return RAD_E_SHAPE;
    if (rotate != 0 && rotate != 1) return RAD_E_INVAL;
    if (rotate && group != 128) return RAD_E_SHAPE;
    if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(wadd)) return RAD_E_SHAPE;

    const RadTensor* w_norm = r4d_opt(a, base_opd + 0);
    const RadTensor* w_down = r4d_opt(a, base_opd + 1);
    const RadTensor* w_up   = r4d_opt(a, base_opd + 2);
    const RadTensor* w_inj  = r4d_opt(a, base_opd + 3);
    const RadTensor* x_out  = r4d_opt(a, base_opd + 4);
    const RadTensor* inj_o  = r4d_opt(a, base_opd + 5);
    const RadTensor* q_o    = r4d_opt(a, base_opd + 6);
    const RadTensor* s_o    = r4d_opt(a, base_opd + 7);
    const RadTensor* rq_o   = r4d_opt(a, base_opd + 8);
    const RadTensor* rs_o   = r4d_opt(a, base_opd + 9);

    if (!w_norm || !w_down || !w_up || !x_out) return RAD_E_INVAL;
    if (!is_f32(w_norm) || !is_bf16(w_down) || !is_bf16(w_up) || !is_bf16(x_out))
        return RAD_E_DTYPE;

    const long long hn = hc * n;
    if (r4d_numel(w_norm) != hn || !r4d_contig(w_norm)) return RAD_E_SHAPE;
    if (w_down->rank != 2 || w_down->shape[0] != lowrank || w_down->shape[1] != hn ||
        w_down->stride[1] != 1)
        return RAD_E_SHAPE;
    if (w_up->rank != 2 || w_up->shape[0] != hn || w_up->shape[1] != lowrank ||
        w_up->stride[1] != 1)
        return RAD_E_SHAPE;

    long long mx = 0;
    const long long x_ld = r4d_rows_pitch(x_out, n, &mx);
    if (x_ld < 0) return RAD_E_STRIDE;
    if (mx != M) return RAD_E_SHAPE;

    long long wi_ld = 0, inj_ld = 0;
    if (inject) {
        if (!w_inj || !inj_o) return RAD_E_INVAL;
        if (!is_bf16(w_inj) || !is_bf16(inj_o)) return RAD_E_DTYPE;
        if (w_inj->rank != 2 || w_inj->shape[0] != hc || w_inj->shape[1] != hn ||
            w_inj->stride[1] != 1)
            return RAD_E_SHAPE;
        long long mi = 0;
        inj_ld = r4d_rows_pitch(inj_o, hc, &mi);
        if (inj_ld < 0) return RAD_E_STRIDE;
        if (mi != M) return RAD_E_SHAPE;
        wi_ld = w_inj->stride[0];
    }

    int q_mode = 0, rq_mode = 0;
    long long q_ld = 0, s_ld = 0, rq_ld = 0, rs_ld = 0;
    if (group == 128) {
        if ((n % 128) != 0) return RAD_E_SHAPE;
        const long long ngrp = n / 128;
        if (q_o || s_o) {
            if (!q_o || !s_o) return RAD_E_INVAL;
            q_mode = parse_q_dtype(q_o);
            if (q_mode <= 0 || !is_f32(s_o)) return RAD_E_DTYPE;
            long long mq = 0, ms = 0;
            q_ld = r4d_rows_pitch(q_o, n, &mq);
            s_ld = r4d_rows_pitch(s_o, ngrp, &ms);
            if (q_ld < 0 || s_ld < 0) return RAD_E_STRIDE;
            if (mq != M || ms != M) return RAD_E_SHAPE;
            if ((q_ld % 4) != 0 || ((uintptr_t)q_o->data & 3u) != 0u) return RAD_E_ALIGN;
        }
        if (rotate || rq_o || rs_o) {
            if (!rq_o || !rs_o) return RAD_E_INVAL;
            rq_mode = parse_q_dtype(rq_o);
            if (rq_mode <= 0 || !is_f32(rs_o)) return RAD_E_DTYPE;
            long long mrq = 0, mrs = 0;
            rq_ld = r4d_rows_pitch(rq_o, n, &mrq);
            rs_ld = r4d_rows_pitch(rs_o, ngrp, &mrs);
            if (rq_ld < 0 || rs_ld < 0) return RAD_E_STRIDE;
            if (mrq != M || mrs != M) return RAD_E_SHAPE;
            if ((rq_ld % 4) != 0 || ((uintptr_t)rq_o->data & 3u) != 0u) return RAD_E_ALIGN;
        }
    }

    const int64_t need = scratch_bytes_for(M, n, hc, lowrank);
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_NOMEM;

    const int64_t n_bytes = align256(M * hn * (int64_t)sizeof(uint16_t));
    out->w_norm  = (const float*)w_norm->data;
    out->w_down  = (const uint16_t*)w_down->data;
    out->w_up    = (const uint16_t*)w_up->data;
    out->w_inj   = inject ? (const uint16_t*)w_inj->data : nullptr;
    out->x       = (uint16_t*)x_out->data;
    out->inj_out = inject ? (uint16_t*)inj_o->data : nullptr;
    out->q       = q_mode ? q_o->data : nullptr;
    out->scale   = q_mode ? (float*)s_o->data : nullptr;
    out->rq      = rq_mode ? rq_o->data : nullptr;
    out->rscale  = rq_mode ? (float*)rs_o->data : nullptr;
    out->n_buf   = (uint16_t*)a->scratch;
    out->mid_buf = (float*)((char*)a->scratch + n_bytes);
    out->wd_ld   = (uint64_t)w_down->stride[0];
    out->wu_ld   = (uint64_t)w_up->stride[0];
    out->wi_ld   = (uint64_t)wi_ld;
    out->x_ld    = (uint64_t)x_ld;
    out->inj_ld  = (uint64_t)inj_ld;
    out->q_ld    = (uint64_t)q_ld;
    out->s_ld    = (uint64_t)s_ld;
    out->rq_ld   = (uint64_t)rq_ld;
    out->rs_ld   = (uint64_t)rs_ld;
    out->M       = (uint32_t)M;
    out->n       = (uint32_t)n;
    out->hc      = (uint32_t)hc;
    out->lowrank = (uint32_t)lowrank;
    out->eps     = eps;
    out->wadd    = wadd;
    out->q_mode  = q_mode;
    out->rq_mode = rq_mode;
    out->chain   = r4d_geti_or(a, "chain", 0) != 0;
    return RAD_OK;
}

int launch_read_tail(const ReadTailArgs& t, RadStream s) {
    const uint32_t hn = t.hc * t.n;
    const bool has_inj = t.w_inj != nullptr && t.inj_out != nullptr;
    const bool down_vec = vec16_ok(t.n_buf, hn) && vec16_ok(t.w_down, t.wd_ld) &&
                          (!has_inj || vec16_ok(t.w_inj, t.wi_ld));
    const bool up_vec = ((t.lowrank & 7u) == 0u) && vec16_ok(t.w_up, t.wu_ld);

    const uint32_t n_down_blk = (t.lowrank + 1u) / 2u;
    const uint32_t n_inj_blk  = has_inj ? ((t.hc + 1u) / 2u) : 0u;
    const uint32_t mt         = (t.M <= 1u) ? 1u : (t.M <= 4u ? 4u : 8u);
    const dim3 g_down(n_down_blk + n_inj_blk, (t.M + mt - 1u) / mt);
    const dim3 g_up((t.n + 31u) / 32u, (t.M + mt - 1u) / mt);

    int rc = RAD_OK;

#define EMIT_DOWN(MT_, INJ_, VEC_, CH_)                                                           \
    R4D_EMIT(s, (hc_down_kernel<MT_, INJ_, VEC_, CH_>), g_down, dim3(kHcThreads), 0,              \
             t.n_buf, t.w_down, t.w_inj, t.mid_buf, t.inj_out, t.M, hn, t.hc, t.lowrank,          \
             t.wd_ld, t.wi_ld, t.inj_ld, n_down_blk)
#define DISPATCH_DOWN_MT(MT_)                                                                     \
    do {                                                                                          \
        if (t.chain) {                                                                            \
            if (has_inj)                                                                          \
                rc = down_vec ? EMIT_DOWN(MT_, true, true, r4dchain)                              \
                              : EMIT_DOWN(MT_, true, false, r4dchain);                            \
            else                                                                                  \
                rc = down_vec ? EMIT_DOWN(MT_, false, true, r4dchain)                             \
                              : EMIT_DOWN(MT_, false, false, r4dchain);                           \
        } else {                                                                                  \
            if (has_inj)                                                                          \
                rc = down_vec ? EMIT_DOWN(MT_, true, true, R4dUnchained)                          \
                              : EMIT_DOWN(MT_, true, false, R4dUnchained);                        \
            else                                                                                  \
                rc = down_vec ? EMIT_DOWN(MT_, false, true, R4dUnchained)                         \
                              : EMIT_DOWN(MT_, false, false, R4dUnchained);                       \
        }                                                                                         \
    } while (0)

    if (mt == 1u)      DISPATCH_DOWN_MT(1);
    else if (mt == 4u) DISPATCH_DOWN_MT(4);
    else               DISPATCH_DOWN_MT(8);
#undef DISPATCH_DOWN_MT
#undef EMIT_DOWN
    if (rc != RAD_OK) return rc;

#define EMIT_UP(MT_, VEC_, CH_)                                                                   \
    R4D_EMIT(s, (hc_up_mix_kernel<MT_, VEC_, CH_>), g_up, dim3(kHcThreads), 0,                    \
             t.n_buf, t.w_up, t.mid_buf, t.x, t.M, t.n, t.hc, t.lowrank, t.wu_ld, t.x_ld)
#define DISPATCH_UP_MT(MT_)                                                                       \
    do {                                                                                          \
        if (t.chain)                                                                              \
            rc = up_vec ? EMIT_UP(MT_, true, r4dchain) : EMIT_UP(MT_, false, r4dchain);           \
        else                                                                                      \
            rc = up_vec ? EMIT_UP(MT_, true, R4dUnchained) : EMIT_UP(MT_, false, R4dUnchained);   \
    } while (0)

    if (mt == 1u)      DISPATCH_UP_MT(1);
    else if (mt == 4u) DISPATCH_UP_MT(4);
    else               DISPATCH_UP_MT(8);
#undef DISPATCH_UP_MT
#undef EMIT_UP
    if (rc != RAD_OK) return rc;

    if (t.q_mode != 0 || t.rq_mode != 0) {
        const dim3 g_q(((t.n >> 7) + kHcWaves - 1u) / kHcWaves, t.M);
        const int key = t.q_mode * 3 + t.rq_mode;
#define EMIT_Q(QM_, RQM_)                                                                         \
    rc = t.chain                                                                                  \
             ? R4D_EMIT(s, (hc_quant_kernel<QM_, RQM_, r4dchain>), g_q, dim3(kHcThreads), 0,      \
                        t.x, (uint8_t*)t.q, t.scale, (uint8_t*)t.rq, t.rscale, t.n, t.x_ld,       \
                        t.q_ld, t.s_ld, t.rq_ld, t.rs_ld)                                         \
             : R4D_EMIT(s, (hc_quant_kernel<QM_, RQM_, R4dUnchained>), g_q, dim3(kHcThreads), 0,  \
                        t.x, (uint8_t*)t.q, t.scale, (uint8_t*)t.rq, t.rscale, t.n, t.x_ld,       \
                        t.q_ld, t.s_ld, t.rq_ld, t.rs_ld)
        switch (key) {
            case 1: EMIT_Q(0, 1); break;
            case 2: EMIT_Q(0, 2); break;
            case 3: EMIT_Q(1, 0); break;
            case 4: EMIT_Q(1, 1); break;
            case 5: EMIT_Q(1, 2); break;
            case 6: EMIT_Q(2, 0); break;
            case 7: EMIT_Q(2, 1); break;
            case 8: EMIT_Q(2, 2); break;
            default: return RAD_E_INVAL;
        }
#undef EMIT_Q
    }
    return rc;
}

}  // namespace r4d_hc

/* ---------------------------------------------------------------------- public plugin entry points */

extern "C" int64_t r4d_rad_hc_read_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = param_hi(a, "M", 0);
    if (M <= 0 && a->t && a->n_t > 0 && a->t[0].rank >= 1) M = a->t[0].shape[0];
    if (M > (long long)kHcMaxRows) M = (long long)kHcMaxRows;
    const long long n       = param_hi(a, "n", 0);
    const long long hc      = param_hi(a, "hc", 0);
    const long long lowrank = param_hi(a, "lowrank", 0);
    return scratch_bytes_for(M, n, hc, lowrank);
}

extern "C" int r4d_rad_hc_write(const RadArgs* a, RadStream s) {
    const RadTensor* y   = r4d_opt(a, 0);
    const RadTensor* inj = r4d_opt(a, 1);
    const RadTensor* h   = r4d_opt(a, 2);
    if (!y || !inj || !h) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(y) || !is_bf16(inj) || !is_bf16(h)) return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n < 1 || n > 16384 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, mi = 0, mh = 0;
    const long long y_ld   = r4d_rows_pitch(y, n, &M);
    const long long inj_ld = r4d_rows_pitch(inj, hc, &mi);
    const long long h_ld   = r4d_rows_pitch(h, hc * n, &mh);
    if (y_ld < 0 || inj_ld < 0 || h_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > (long long)kHcMaxRows || mi != M || mh != M) return R4D_NO(RAD_E_SHAPE);

    const bool vec = (n % 8 == 0) && vec16_ok(y->data, (uint64_t)y_ld) &&
                     vec16_ok(h->data, (uint64_t)h_ld);
    const bool ch  = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid(vec ? (uint32_t)((n / 8 + kHcThreads - 1) / kHcThreads)
                        : (uint32_t)((n + kHcThreads - 1) / kHcThreads),
                    (uint32_t)M);
#define EMIT_W(V_, C_)                                                                            \
    R4D_EMIT(s, (hc_write_kernel<V_, C_>), grid, dim3(kHcThreads), 0,                             \
             (const uint16_t*)y->data, (const uint16_t*)inj->data, (uint16_t*)h->data,            \
             (uint32_t)n, (uint32_t)hc, (uint64_t)y_ld, (uint64_t)inj_ld, (uint64_t)h_ld)
    return ch ? (vec ? EMIT_W(true, r4dchain) : EMIT_W(false, r4dchain))
              : (vec ? EMIT_W(true, R4dUnchained) : EMIT_W(false, R4dUnchained));
#undef EMIT_W
}

extern "C" int r4d_rad_hc_read(const RadArgs* a, RadStream s) {
    const RadTensor* h = r4d_opt(a, 0);
    if (!h) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(h)) return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long h_ld = r4d_rows_pitch(h, hc * n, &M);
    if (h_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > (long long)kHcMaxRows) return R4D_NO(RAD_E_SHAPE);
    if (!vec16_ok(h->data, (uint64_t)h_ld)) return R4D_NO(RAD_E_ALIGN);

    ReadTailArgs t;
    const int rc = parse_read_tail(a, 1, M, n, hc, &t);
    if (rc != RAD_OK) return R4D_NO(rc);

    const uint32_t lds = t.n * (uint32_t)sizeof(uint16_t);
    const dim3 g_norm(t.hc, t.M);
    const int rc1 = t.chain
        ? R4D_EMIT(s, (hc_norm_kernel<r4dchain>), g_norm, dim3(kHcThreads), lds,
                   (const uint16_t*)h->data, t.w_norm, t.n_buf, t.n, t.hc, (uint64_t)h_ld,
                   t.eps, t.wadd)
        : R4D_EMIT(s, (hc_norm_kernel<R4dUnchained>), g_norm, dim3(kHcThreads), lds,
                   (const uint16_t*)h->data, t.w_norm, t.n_buf, t.n, t.hc, (uint64_t)h_ld,
                   t.eps, t.wadd);
    if (rc1 != RAD_OK) return rc1;
    return launch_read_tail(t, s);
}
