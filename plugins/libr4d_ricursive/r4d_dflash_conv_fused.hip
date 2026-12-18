// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// r4d_dflash_conv_fused.hip -- chained lossless DFlash2 4-tap fused conv + FP8 quant on RDNA4 (gfx12xx).
//
// Bit-exact fusion for DFlash2 query passes (taps=4, group_size=16):
//   - dflash_conv_quant_fp8:
//     Fuses prepare dflash_conv (BF16 rounded output in registers) directly into quant_act_fp8
//     (per-128 E4M3 quantization with f32 scale = amax / 448, clamped to [-448, 448]).
//
// Stock Radiance v2.9.0 libr4d.so natively provides chained dflash_conv_had_quant_i8g and
// dflash_conv_add_rmsnorm for taps 2 or 4, so this plugin ships only the FP8 fusion.
//
// Exports level-2 kernel chaining (r4dchain_*) with r4d_chain_wait() / r4d_chain_done()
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

__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

#define R4D_DFCQ_PARAMS                                                                         \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,                         \
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,          \
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,                         \
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld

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

}  /* namespace */

/* ============================================================ ABI entry points */

enum { DFCQ_X = 0, DFCQ_DELTA, DFCQ_BASE, DFCQ_Q, DFCQ_SCALE };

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
