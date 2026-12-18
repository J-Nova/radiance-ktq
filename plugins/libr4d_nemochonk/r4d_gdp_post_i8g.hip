// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_gdp_post_i8g.hip -- Fused 4-in-1 GDP post-update kernel for NemoChonk (gfx1201):
 *   1. act_mul (silu(z) * core)
 *   2. per-head RMSNorm (head_v = 64, unit weight, eps)
 *   3. mul_weight (per-channel f32 gain)
 *   4. 128-wide FWHT + symmetric int8 quantization (group = 128 or 256)
 *
 * Replaces 4 separate launches (128 -> 32 launches/step across 32 GDP layers) with 1 chained
 * wave32-register kernel (8 bytes LDS for group=256 scale exchange, 0 spills, bit-exact to
 * the unfused chain).
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float xor_lane_f(float v, int mask) {
    const int l = (int)(threadIdx.x & 31u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ mask) << 2, __float_as_int(v)));
}

/* Unnormalized 128-wide FWHT over 4 contiguous floats per lane in a wave32 (exact ascending
 * butterfly strides 1, 2, 4, 8, 16, 32, 64). */
__device__ __forceinline__ void fwht128_4(float (&v)[4], int lane) {
    {
        const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        v[0] = a0 + a1; v[1] = a0 - a1;
        v[2] = a2 + a3; v[3] = a2 - a3;
    }
    {
        const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        v[0] = a0 + a2; v[2] = a0 - a2;
        v[1] = a1 + a3; v[3] = a1 - a3;
    }
#pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
        const int mask = 1 << bit;
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = xor_lane_f(v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
}

template <int GROUP, class CH>
__global__ __launch_bounds__(GROUP == 256 ? 64 : 32)
void gdp_post_had_quant_i8g_kernel(
    const uint16_t* __restrict__ z,
    const uint16_t* __restrict__ core,
    const float*    __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ x_out,
    int M, int n_groups,
    long z_ld, long c_ld, long q_ld, long s_ld, long x_ld,
    float eps)
{
    if constexpr (CH::on) r4d_chain_wait();

    constexpr int kWaves = (GROUP == 256) ? 2 : 1;
    __shared__ float s_wmax[kWaves];

    const int row  = (int)blockIdx.x;
    const int gidx = (int)blockIdx.y;
    if (row < M && gidx < n_groups) {
        const int tid  = (int)threadIdx.x;
        const int wave = tid >> 5;
        const int lane = tid & 31;
        const int col0 = gidx * GROUP + wave * 128 + lane * 4;

        /* 1. act_mul: silu(z) * core, rounded to bf16 as standalone act_mul stores it. */
        const uint2 zu = *(const uint2*)(z    + (long)row * z_ld + col0);
        const uint2 cu = *(const uint2*)(core + (long)row * c_ld + col0);
        const uint16_t zb[4] = { (uint16_t)zu.x, (uint16_t)(zu.x >> 16),
                                 (uint16_t)zu.y, (uint16_t)(zu.y >> 16) };
        const uint16_t cb[4] = { (uint16_t)cu.x, (uint16_t)(cu.x >> 16),
                                 (uint16_t)cu.y, (uint16_t)(cu.y >> 16) };
        float af[4];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float prod = bf_f32(rne_bf16(silu_f32(bf_f32(zb[k])) * bf_f32(cb[k])));
            af[k] = prod;
            ss = fmaf(prod, prod, ss);
        }

        /* 2. Per-head RMSNorm over head_v = 64 (16 lanes x 4 elems/lane = 1 head). */
        ss += xor_lane_f(ss, 1);
        ss += xor_lane_f(ss, 2);
        ss += xor_lane_f(ss, 4);
        ss += xor_lane_f(ss, 8);
        const float rs = rsqrtf(ss * (1.0f / 64.0f) + eps);

        /* 3. Per-channel f32 gain, rounded to bf16 as rmsnorm + mul_weight store it. */
        const float4 gw4 = *(const float4*)(gain + col0);
        const float gw[4] = { gw4.x, gw4.y, gw4.z, gw4.w };
        float v[4];
        uint16_t ob[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float normed = bf_f32(rne_bf16(af[k] * rs));
            const uint16_t gb  = rne_bf16(normed * gw[k]);
            ob[k] = gb;
            v[k]  = bf_f32(gb);
        }
        if (x_out) {
            const uint2 ou = make_uint2(
                (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                (uint32_t)ob[2] | ((uint32_t)ob[3] << 16));
            *(uint2*)(x_out + (long)row * x_ld + col0) = ou;
        }

        /* 4. Unnormalized 128-wide FWHT in registers + symmetric int8 quantization. */
        fwht128_4(v, lane);

        float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        mx = fmaxf(mx, xor_lane_f(mx, 1));
        mx = fmaxf(mx, xor_lane_f(mx, 2));
        mx = fmaxf(mx, xor_lane_f(mx, 4));
        mx = fmaxf(mx, xor_lane_f(mx, 8));
        mx = fmaxf(mx, xor_lane_f(mx, 16));

        if constexpr (GROUP == 256) {
            if (lane == 0) s_wmax[wave] = mx;
            __syncthreads();
            mx = fmaxf(s_wmax[0], s_wmax[1]);
        }

        const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        const float inv = 1.0f / sc;
        const uint32_t pk = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
        *(uint32_t*)(q8 + (long)row * q_ld + col0) = pk;
        if (tid == 0) s8[(long)row * s_ld + gidx] = sc;
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_gdp_post_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tz = r4d_opt(a, 0);
    const RadTensor* tc = r4d_opt(a, 1);
    const RadTensor* tg = r4d_opt(a, 2);
    const RadTensor* tq = r4d_opt(a, 3);
    const RadTensor* ts = r4d_opt(a, 4);
    const RadTensor* tx = r4d_opt(a, 5);
    if (!tz || !tc || !tg || !tq || !ts || !tz->data || !tc->data || !tg->data ||
        !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tz->dtype != RAD_BF16 || tc->dtype != RAD_BF16 || tg->dtype != RAD_F32 ||
        tq->dtype != RAD_I8 || ts->dtype != RAD_F32 || (tx && tx->data && tx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t = (long)tz->shape[0];
    const long M   = std::min<long>(M_t, (long)r4d_geti_or(a, "M", M_t));
    const long n   = (long)r4d_geti_or(a, "n", (long)tz->shape[1]);
    const long hv  = (long)r4d_geti_or(a, "head_v", 64);
    const long grp = (long)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-6);

    if (M < 1 || M > 65535 || hv != 64 || (grp != 128 && grp != 256) || n < grp || (n % grp) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (tz->rank != 2 || tc->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        tz->stride[1] != 1 || tc->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if ((long)tz->shape[1] < n || (long)tc->shape[1] < n || (long)tq->shape[1] < n ||
        (long)ts->shape[1] < n / grp || r4d_numel(tg) < n)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tz->data & 7u) || (tz->stride[0] & 3) ||
        ((uintptr_t)tc->data & 7u) || (tc->stride[0] & 3) ||
        ((uintptr_t)tg->data & 15u) ||
        ((uintptr_t)tq->data & 3u) || (tq->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xptr = (tx && tx->data) ? (uint16_t*)tx->data : nullptr;
    long x_ld = 0;
    if (xptr) {
        if (tx->rank != 2 || tx->stride[1] != 1 || (long)tx->shape[1] < n ||
            ((uintptr_t)xptr & 7u) || (tx->stride[0] & 3))
            return R4D_NO(RAD_E_SHAPE);
        x_ld = (long)tx->stride[0];
    }

    const int n_groups = (int)(n / grp);
    const dim3 grid((unsigned)M, (unsigned)n_groups, 1u);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (grp == 256) {
        if (ch)
            return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<256, r4dchain>),
                            grid, dim3(64), 0,
                            (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                            (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                            (int)M, n_groups, (long)tz->stride[0], (long)tc->stride[0],
                            (long)tq->stride[0], (long)ts->stride[0], x_ld, eps);
        return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<256, R4dUnchained>),
                        grid, dim3(64), 0,
                        (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                        (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                        (int)M, n_groups, (long)tz->stride[0], (long)tc->stride[0],
                        (long)tq->stride[0], (long)ts->stride[0], x_ld, eps);
    }
    if (ch)
        return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<128, r4dchain>),
                        grid, dim3(32), 0,
                        (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                        (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                        (int)M, n_groups, (long)tz->stride[0], (long)tc->stride[0],
                        (long)tq->stride[0], (long)ts->stride[0], x_ld, eps);
    return R4D_EMIT(st, (gdp_post_had_quant_i8g_kernel<128, R4dUnchained>),
                    grid, dim3(32), 0,
                    (const uint16_t*)tz->data, (const uint16_t*)tc->data,
                    (const float*)tg->data, (int8_t*)tq->data, (float*)ts->data, xptr,
                    (int)M, n_groups, (long)tz->stride[0], (long)tc->stride[0],
                    (long)tq->stride[0], (long)ts->stride[0], x_ld, eps);
}
