// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
// r4d_dflash_conv_fused.hip -- chained lossless DFlash2 4-tap fused conv kernels on RDNA4 (gfx12xx).
//
// Three bit-exact fusions for DFlash2 query passes (taps=4, group_size=16):
//   1. dflash_conv_had_quant_i8g:
//      Fuses prepare dflash_conv (BF16 rounded output in registers) directly into had_quant_act_i8g
//      (128-wide FWHT + symmetric int8 per-group quantization for group 128 or 256).
//   2. dflash_conv_quant_fp8:
//      Fuses prepare dflash_conv (BF16 rounded output in registers) directly into quant_act_fp8
//      (per-128 E4M3 quantization with f32 scale = amax / 448, clamped to [-448, 448]).
//   3. dflash_conv_add_rmsnorm:
//      Fuses finish dflash_conv (BF16 rounded output in registers) directly into in-place residual
//      addition (x = bf16(x + h2)) and RMSNorm (y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult)),
//      matching add_rmsnorm's exact kR4dSumLanes (256) reduction partition and BF16 rounding.
//
// Every kernel exports level-2 kernel chaining (r4dchain_*) with r4d_chain_wait() / r4d_chain_done()
// and no early-return bypass of r4d_chain_done(), preserving plain unchained launches for chain == 0.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_plugin.h"
#include "r4d_common.h"
#include "r4d_launch.h"
#include "r4d_chain.h"

namespace {

constexpr uint32_t kWave   = 32;
constexpr uint32_t kQThr   = 256;
constexpr uint32_t kQWaves = kQThr / kWave;
constexpr uint32_t kHadGrp = 128;

template <int VPL, int MASK>
__device__ __forceinline__ void r4d_fwht_xstage(float* v, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float o = r4d_xor_lane<MASK>(v[j]);
        v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
    }
}

template <int HAD>
__device__ __forceinline__ void r4d_fwht_wave(float* v, int lane) {
    constexpr int VPL = HAD / 32;
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    r4d_fwht_xstage<VPL, 1>(v, lane);
    r4d_fwht_xstage<VPL, 2>(v, lane);
    r4d_fwht_xstage<VPL, 4>(v, lane);
    r4d_fwht_xstage<VPL, 8>(v, lane);
    r4d_fwht_xstage<VPL, 16>(v, lane);
}

/* Pack four scaled values into one dword of symmetric int8 codes (-127..127, RTNE),
 * matching libr4d's had_quant_act_i8g (r4d_q8.h: q8_pack4<true>). */
__device__ __forceinline__ uint32_t pack4_i8(float a, float b, float c, float d, float inv) {
    const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
    const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
    const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
    const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
    return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
           (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
}

/* Pack four scaled values into one dword of E4M3 codes (clamped to [-448, 448]),
 * matching stock libr4d's quant_act_fp8 / rmsnorm_quant_fp8 (r4d_q8.h: q8_pack4<false>). */
__device__ __forceinline__ uint32_t pack4_fp8(float a, float b, float c, float d, float inv) {
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(b * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(d * inv, -448.0f), 448.0f), pk, true);
    return (uint32_t)pk;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

/* ============================================================ dflash_conv_had_quant_i8g */

template <int TAPS, uint32_t SUB>
__device__ __forceinline__ void dflash_conv_had_quant_i8g_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint16_t* __restrict__ xrow = x + (size_t)t * x_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint8_t* __restrict__ qrow        = q + (size_t)t * q_ld;
    float* __restrict__ srow          = s + (size_t)t * s_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    for (uint32_t kb = wave; kb < nkb; kb += kQWaves) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            const uint32_t g  = c0 >> gshift;

            float x0[4], b0[4];
            load4_bf16(xrow + c0, x0);
            load4_bf16(base + c0, b0);
            const float d0 = bf16_to_f32(drow[g]);

            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * x0[j];

#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xs[4], bt[4];
                    load4_bf16(xrow - (size_t)tap * x_ld + c0, xs);
                    load4_bf16(base + (size_t)tap * H + c0, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                }
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) v[sub][j] = bf16_to_f32(f32_to_bf16_quiet(acc[j]));

            r4d_fwht_wave<(int)kHadGrp>(v[sub], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sub][j]));
        }

        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0) srow[kb] = sc;
        const float inv = 1.0f / sc;

#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            *(uint32_t*)(qrow + c0) =
                pack4_i8(v[sub][0], v[sub][1], v[sub][2], v[sub][3], inv);
        }
    }
}

#define R4D_DFCQ_PARAMS                                                                         \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,                         \
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,          \
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,                         \
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld

template <int TAPS, uint32_t SUB>
__global__ __launch_bounds__(kQThr) void dflash_conv_had_quant_i8g_kernel(R4D_DFCQ_PARAMS) {
    dflash_conv_had_quant_i8g_body<TAPS, SUB>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                              gshift, blockmask, x_ld, q_ld, s_ld);
}

template <int TAPS, uint32_t SUB>
__global__ __launch_bounds__(kQThr) void r4dchain_dflash_conv_had_quant_i8g(R4D_DFCQ_PARAMS) {
    r4d_chain_wait();
    dflash_conv_had_quant_i8g_body<TAPS, SUB>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                              gshift, blockmask, x_ld, q_ld, s_ld);
    r4d_chain_done();
}

/* ============================================================ dflash_conv_quant_fp8 */

template <int TAPS>
__device__ __forceinline__ void dflash_conv_quant_fp8_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint16_t* __restrict__ xrow = x + (size_t)t * x_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint8_t* __restrict__ qrow        = q + (size_t)t * q_ld;
    float* __restrict__ srow          = s + (size_t)t * s_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    for (uint32_t kb = wave; kb < nkb; kb += kQWaves) {
        const uint32_t c0 = kb * kHadGrp + lane * 4u;
        const uint32_t g  = c0 >> gshift;

        float x0[4], b0[4];
        load4_bf16(xrow + c0, x0);
        load4_bf16(base + c0, b0);
        const float d0 = bf16_to_f32(drow[g]);

        float acc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * x0[j];

#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                float xs[4], bt[4];
                load4_bf16(xrow - (size_t)tap * x_ld + c0, xs);
                load4_bf16(base + (size_t)tap * H + c0, bt);
                const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
            }
        }

        /* Round to BF16 before absmax and E4M3 quantization to match standalone
         * dflash_conv followed by quant_act_fp8 bit for bit. */
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(f32_to_bf16_quiet(acc[j]));

        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        if (lane == 0) srow[kb] = sc;
        const float inv = 1.0f / sc;
        *(uint32_t*)(qrow + c0) = pack4_fp8(v[0], v[1], v[2], v[3], inv);
    }
}

template <int TAPS>
__global__ __launch_bounds__(kQThr) void dflash_conv_quant_fp8_kernel(R4D_DFCQ_PARAMS) {
    dflash_conv_quant_fp8_body<TAPS>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                     gshift, blockmask, x_ld, q_ld, s_ld);
}

template <int TAPS>
__global__ __launch_bounds__(kQThr) void r4dchain_dflash_conv_quant_fp8(R4D_DFCQ_PARAMS) {
    r4d_chain_wait();
    dflash_conv_quant_fp8_body<TAPS>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                     gshift, blockmask, x_ld, q_ld, s_ld);
    r4d_chain_done();
}
#undef R4D_DFCQ_PARAMS

/* ============================================================ dflash_conv_add_rmsnorm */

template <int TAPS, bool WF32, uint32_t THR>
__device__ __forceinline__ void dflash_conv_add_rmsnorm_body(
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,
    uint32_t blockmask, float eps, float wadd, float mult,
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[THR / kWave];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint16_t* __restrict__ srow = src + (size_t)t * s_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint16_t* __restrict__ xr         = x + (size_t)t * x_ld;
    uint16_t* __restrict__ yr         = y + (size_t)t * y_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    auto conv_bf16 = [&](uint32_t i) -> uint16_t {
        const uint32_t g = i >> gshift;
        float acc = (bf16_to_f32(base[i]) + bf16_to_f32(drow[g])) * bf16_to_f32(srow[i]);
#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                const float bt = bf16_to_f32(base[(size_t)tap * H + i]);
                const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
                const float xs = bf16_to_f32((srow - (size_t)tap * s_ld)[i]);
                acc += (bt + dt) * xs;
            }
        }
        return f32_to_bf16_quiet(acc);
    };

    float ss = 0.0f;
    if constexpr (THR == kR4dSumLanes) {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            const uint16_t xn = f32_to_bf16_quiet(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
            xr[i] = xn;
            const float v = bf16_to_f32(xn);
            ss += v * v;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            xr[i] = f32_to_bf16_quiet(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
        }
        __syncthreads();
        ss = r4d_lanes_sumsq(xr, H, [](uint16_t h) { return bf16_to_f32(h); });
    }

    ss = block_sum<THR / kWave>(ss, lds);
    const float inv_rms = rsqrtf(ss / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += THR) {
        const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16_quiet(bf16_to_f32(xr[i]) * inv_rms * (g + wadd) * mult);
    }
}

#define R4D_DFCAN_PARAMS                                                                        \
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,                       \
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,                                \
    const void* __restrict__ w, uint16_t* __restrict__ y,                                       \
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,                      \
    uint32_t blockmask, float eps, float wadd, float mult,                                      \
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld

template <int TAPS, bool WF32, uint32_t THR>
__global__ __launch_bounds__(THR) void dflash_conv_add_rmsnorm_kernel(R4D_DFCAN_PARAMS) {
    dflash_conv_add_rmsnorm_body<TAPS, WF32, THR>(src, delta, base, x, w, y, T, H, dpitch, NG,
                                                  gshift, blockmask, eps, wadd, mult,
                                                  s_ld, x_ld, y_ld);
}

template <int TAPS, bool WF32, uint32_t THR>
__global__ __launch_bounds__(THR) void r4dchain_dflash_conv_add_rmsnorm(R4D_DFCAN_PARAMS) {
    r4d_chain_wait();
    dflash_conv_add_rmsnorm_body<TAPS, WF32, THR>(src, delta, base, x, w, y, T, H, dpitch, NG,
                                                  gshift, blockmask, eps, wadd, mult,
                                                  s_ld, x_ld, y_ld);
    r4d_chain_done();
}
#undef R4D_DFCAN_PARAMS

}  /* namespace */

/* ============================================================ ABI entry points */

enum { DFCQ_X = 0, DFCQ_DELTA, DFCQ_BASE, DFCQ_Q, DFCQ_SCALE };

extern "C" int r4d_rad_dflash_conv_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* x  = r4d_opt(a, DFCQ_X);
    const RadTensor* d  = r4d_opt(a, DFCQ_DELTA);
    const RadTensor* bs = r4d_opt(a, DFCQ_BASE);
    const RadTensor* q  = r4d_opt(a, DFCQ_Q);
    const RadTensor* sc = r4d_opt(a, DFCQ_SCALE);
    if (!x || !d || !bs || !q || !sc) return R4D_NO(RAD_E_INVAL);

    if (x->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    if (x->rank != 2 || d->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs)) return R4D_NO(RAD_E_STRIDE);

    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || q->shape[0] != T || q->shape[1] != H) return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    const long long qgrp = r4d_geti_or(a, "group", 128);
    if (taps != 4 || cgrp != 16 || NG <= 0 || NG > 0x7fffffffLL ||
        bsz <= 0 || bsz > 0x7fffffffLL || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if (qgrp != 128 && qgrp != 256) return R4D_NO(RAD_E_SHAPE);
    if ((H % qgrp) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    const long long nkb = H / qgrp;
    if (sc->shape[0] != T || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long xp = r4d_row_pitch(x), dp = r4d_row_pitch(d);
    const long long qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < H || dp < taps * NG || qp < H || sp < nkb) return R4D_NO(RAD_E_STRIDE);
    if ((xp & 3) != 0 || (qp & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 8) || !r4d_aligned(d->data, 2) || !r4d_aligned(bs->data, 8) ||
        !r4d_aligned(q->data, 4) || !r4d_aligned(sc->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const uint32_t rows      = r4d_cliff_rows((uint32_t)T, 1u, kQWaves);
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T);

    if (qgrp == 256) {
        if (chain) {
            R4D_KLAUNCH(R4D_KNAME(r4dchain_dflash_conv_had_quant_i8g<4, 2u>),
                        dim3(rows), dim3(kQThr), (hipStream_t)stream,
                        (const uint16_t*)x->data, (const uint16_t*)d->data,
                        (const uint16_t*)bs->data, (uint8_t*)q->data, (float*)sc->data,
                        (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,
                        gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp);
        } else {
            R4D_KLAUNCH(R4D_KNAME(dflash_conv_had_quant_i8g_kernel<4, 2u>),
                        dim3(rows), dim3(kQThr), (hipStream_t)stream,
                        (const uint16_t*)x->data, (const uint16_t*)d->data,
                        (const uint16_t*)bs->data, (uint8_t*)q->data, (float*)sc->data,
                        (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,
                        gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp);
        }
    } else {
        if (chain) {
            R4D_KLAUNCH(R4D_KNAME(r4dchain_dflash_conv_had_quant_i8g<4, 1u>),
                        dim3(rows), dim3(kQThr), (hipStream_t)stream,
                        (const uint16_t*)x->data, (const uint16_t*)d->data,
                        (const uint16_t*)bs->data, (uint8_t*)q->data, (float*)sc->data,
                        (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,
                        gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp);
        } else {
            R4D_KLAUNCH(R4D_KNAME(dflash_conv_had_quant_i8g_kernel<4, 1u>),
                        dim3(rows), dim3(kQThr), (hipStream_t)stream,
                        (const uint16_t*)x->data, (const uint16_t*)d->data,
                        (const uint16_t*)bs->data, (uint8_t*)q->data, (float*)sc->data,
                        (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,
                        gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_dflash_conv_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* x  = r4d_opt(a, DFCQ_X);
    const RadTensor* d  = r4d_opt(a, DFCQ_DELTA);
    const RadTensor* bs = r4d_opt(a, DFCQ_BASE);
    const RadTensor* q  = r4d_opt(a, DFCQ_Q);
    const RadTensor* sc = r4d_opt(a, DFCQ_SCALE);
    if (!x || !d || !bs || !q || !sc) return R4D_NO(RAD_E_INVAL);

    if (x->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    if (x->rank != 2 || d->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs)) return R4D_NO(RAD_E_STRIDE);

    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || q->shape[0] != T || q->shape[1] != H) return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    const long long qgrp = r4d_geti_or(a, "group", 128);
    if (taps != 4 || cgrp != 16 || NG <= 0 || NG > 0x7fffffffLL ||
        bsz <= 0 || bsz > 0x7fffffffLL || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if (qgrp != 128) return R4D_NO(RAD_E_SHAPE);
    if ((H % 128) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    const long long nkb = H / 128;
    if (sc->shape[0] != T || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long xp = r4d_row_pitch(x), dp = r4d_row_pitch(d);
    const long long qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < H || dp < taps * NG || qp < H || sp < nkb) return R4D_NO(RAD_E_STRIDE);
    if ((xp & 3) != 0 || (qp & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 8) || !r4d_aligned(d->data, 2) || !r4d_aligned(bs->data, 8) ||
        !r4d_aligned(q->data, 4) || !r4d_aligned(sc->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const uint32_t rows      = r4d_cliff_rows((uint32_t)T, 1u, kQWaves);
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T);

    if (chain) {
        R4D_KLAUNCH(R4D_KNAME(r4dchain_dflash_conv_quant_fp8<4>),
                    dim3(rows), dim3(kQThr), (hipStream_t)stream,
                    (const uint16_t*)x->data, (const uint16_t*)d->data,
                    (const uint16_t*)bs->data, (uint8_t*)q->data, (float*)sc->data,
                    (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,
                    gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp);
    } else {
        R4D_KLAUNCH(R4D_KNAME(dflash_conv_quant_fp8_kernel<4>),
                    dim3(rows), dim3(kQThr), (hipStream_t)stream,
                    (const uint16_t*)x->data, (const uint16_t*)d->data,
                    (const uint16_t*)bs->data, (uint8_t*)q->data, (float*)sc->data,
                    (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,
                    gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

enum { DFCAN_SRC = 0, DFCAN_DELTA, DFCAN_BASE, DFCAN_X, DFCAN_W, DFCAN_Y };

extern "C" int r4d_rad_dflash_conv_add_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* src = r4d_opt(a, DFCAN_SRC);
    const RadTensor* d   = r4d_opt(a, DFCAN_DELTA);
    const RadTensor* bs  = r4d_opt(a, DFCAN_BASE);
    const RadTensor* x   = r4d_opt(a, DFCAN_X);
    const RadTensor* w   = r4d_opt(a, DFCAN_W);
    const RadTensor* y   = r4d_opt(a, DFCAN_Y);
    if (!src || !d || !bs || !x || !w || !y) return R4D_NO(RAD_E_INVAL);

    if (src->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    if (src->rank != 2 || d->rank < 2 || x->rank != 2 || y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs) || !r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    /* src, x, and y must be disjoint because tap > 0 reads src[t - tap] across concurrent blocks. */
    if (src->data == y->data || src->data == x->data || x->data == y->data)
        return R4D_NO(RAD_E_INVAL);

    const long long T = src->shape[0];
    const long long H = src->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || x->shape[0] != T || x->shape[1] != H ||
        y->shape[0] != T || y->shape[1] != H || r4d_numel(w) < H)
        return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    if (taps != 4 || cgrp != 16 || NG <= 0 || NG > 0x7fffffffLL ||
        bsz <= 0 || bsz > 0x7fffffffLL || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if ((H % 32) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long sp = r4d_row_pitch(src), dp = r4d_row_pitch(d);
    const long long xp = r4d_row_pitch(x),   yp = r4d_row_pitch(y);
    if (sp < H || dp < taps * NG || xp < H || yp < H) return R4D_NO(RAD_E_STRIDE);

    const bool wf32 = w->dtype == RAD_F32;
    if (!r4d_aligned(src->data, 2) || !r4d_aligned(d->data, 2) || !r4d_aligned(bs->data, 2) ||
        !r4d_aligned(x->data, 2) || !r4d_aligned(y->data, 2) ||
        !r4d_aligned(w->data, wf32 ? 4u : 2u))
        return R4D_NO(RAD_E_ALIGN);

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return R4D_NO(RAD_E_INVAL);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const int thr            = r4d_act_threads((int)T, (int)H);
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T);

#define R4D_DFCAN_LAUNCH(WF_, THR_)                                                             \
    do {                                                                                        \
        const uint32_t _rows = r4d_cliff_rows((uint32_t)T, 1u, (uint32_t)(THR_) / kWave);       \
        if (chain) {                                                                            \
            R4D_KLAUNCH(R4D_KNAME(r4dchain_dflash_conv_add_rmsnorm<4, WF_, THR_>),              \
                        dim3(_rows), dim3(THR_), (hipStream_t)stream,                           \
                        (const uint16_t*)src->data, (const uint16_t*)d->data,                   \
                        (const uint16_t*)bs->data, (uint16_t*)x->data, w->data,                 \
                        (uint16_t*)y->data, (uint32_t)T, (uint32_t)H, (uint32_t)dp,             \
                        (uint32_t)NG, gshift, blockmask, eps, wadd, mult,                       \
                        (uint32_t)sp, (uint32_t)xp, (uint32_t)yp);                              \
        } else {                                                                                \
            R4D_KLAUNCH(R4D_KNAME(dflash_conv_add_rmsnorm_kernel<4, WF_, THR_>),                \
                        dim3(_rows), dim3(THR_), (hipStream_t)stream,                           \
                        (const uint16_t*)src->data, (const uint16_t*)d->data,                   \
                        (const uint16_t*)bs->data, (uint16_t*)x->data, w->data,                 \
                        (uint16_t*)y->data, (uint32_t)T, (uint32_t)H, (uint32_t)dp,             \
                        (uint32_t)NG, gshift, blockmask, eps, wadd, mult,                       \
                        (uint32_t)sp, (uint32_t)xp, (uint32_t)yp);                              \
        }                                                                                       \
    } while (0)

    if (wf32) {
        if (thr == 1024) R4D_DFCAN_LAUNCH(true, 1024u);
        else if (thr == 512) R4D_DFCAN_LAUNCH(true, 512u);
        else R4D_DFCAN_LAUNCH(true, 256u);
    } else {
        if (thr == 1024) R4D_DFCAN_LAUNCH(false, 1024u);
        else if (thr == 512) R4D_DFCAN_LAUNCH(false, 512u);
        else R4D_DFCAN_LAUNCH(false, 256u);
    }
#undef R4D_DFCAN_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
