// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_sdsa_fused.hip -- Chained RDNA 4 SDSA Lightning Indexer accelerators (gfx12xx):
 *
 *   1. sdsa_dense_slots:
 *      Exact dense slot generator matching dsa_token_select (window=0) when all live causal keys
 *      fit inside topk (live_cols <= topk, i.e. context <= 2048). Eliminates q_input_norm,
 *      qin_quant, idx_wq_b, dsa_quant(iqq), gate cast, dsa_token_score, and dsa_token_select
 *      while kv_sdsa_index stays 100% populated for seamless long-context transitions (> 2048).
 *
 *   2. sdsa_idx_k_store_gate:
 *      Fuses k_norm (LayerNorm n=128) + dsa_quant (exact ceil_pow2 E4M3) + dsa_index_store
 *      (paged U8 KV scatter) + optional head-weight bf16->f32 cast into 1 wave32/row (zero LDS).
 *
 *   3. layernorm_had_quant_i8g:
 *      Single-pass register-cached LayerNorm(n=3072) + FWHT128 + symmetric int8 quant (g=128/256)
 *      for long-context SDSA q_input_norm (> 2048 tokens).
 */

#include <hip/hip_runtime.h>

#include <algorithm>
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

constexpr float kE4m3Max = 448.0f;

__device__ __forceinline__ float s_xor_lane_f(float v, int mask) {
    const int l = (int)(threadIdx.x & 31u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ mask) << 2, __float_as_int(v)));
}

__device__ __forceinline__ float s_wave_sum_f(float v) {
    v += s_xor_lane_f(v, 1);
    v += s_xor_lane_f(v, 2);
    v += s_xor_lane_f(v, 4);
    v += s_xor_lane_f(v, 8);
    v += s_xor_lane_f(v, 16);
    return v;
}

__device__ __forceinline__ float s_halfwave_max_f(float v) {
    v = fmaxf(v, s_xor_lane_f(v, 1));
    v = fmaxf(v, s_xor_lane_f(v, 2));
    v = fmaxf(v, s_xor_lane_f(v, 4));
    v = fmaxf(v, s_xor_lane_f(v, 8));
    return v;
}

__device__ __forceinline__ float s_wave_max_f(float v) {
    v = s_halfwave_max_f(v);
    v = fmaxf(v, s_xor_lane_f(v, 16));
    return v;
}

__device__ __forceinline__ uint16_t s_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ float s_ceil_pow2_bits(float x) {
    const uint32_t u = (__builtin_bit_cast(uint32_t, x) + 0x7FFFFFu) & 0x7F800000u;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float s_clamp448(float x) {
    return fminf(fmaxf(x, -kE4m3Max), kE4m3Max);
}

__device__ __forceinline__ uint32_t s_e4m3_pack4(float a, float b, float c, float d, float inv) {
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(s_clamp448(a * inv), s_clamp448(b * inv), 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(s_clamp448(c * inv), s_clamp448(d * inv), pk, true);
    return (uint32_t)pk;
}

template <bool WF32>
__device__ __forceinline__ float s_ldw(const void* p, uint32_t i) {
    if constexpr (WF32) return ((const float*)p)[i];
    return bf16_to_f32(((const uint16_t*)p)[i]);
}

/* Exact 128-wide FWHT over 16 sub-lanes x 8 elements/lane (bit 0 -> 6 order). */
__device__ __forceinline__ void s_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
#pragma unroll
    for (int bit = 0; bit < 4; ++bit) {
        const int mask = 1 << bit;
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = s_xor_lane_f(v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
}

/* ===================================================================== 1. sdsa_dense_slots */

constexpr int kDenseThr   = 256;
constexpr int kDenseWaves = kDenseThr / 32;
constexpr int kMaxDensePg = 256; /* supports topk up to 4096 at block_size=16 */

template <class CH>
__global__ __launch_bounds__(kDenseThr)
void sdsa_dense_slots_kernel(
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu,
    int32_t*       __restrict__ slots,
    int32_t*       __restrict__ length,
    int nb, int bs, int topk, int nseq,
    long bt_rs, long bt_cs, long pos_s, long cu_s, long o_ld, long len_s)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ int      sh_seq;
    __shared__ int      sh_any_neg;
    __shared__ int32_t  sh_pg[kMaxDensePg];
    __shared__ uint32_t sh_wcnt[kDenseWaves];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;

    if (t == 0) { sh_seq = -1; sh_any_neg = 0; }
    __syncthreads();
    for (int i = t; i < nseq; i += kDenseThr) {
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* const ou = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk; i += kDenseThr) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
    } else {
        const int max_tok = nb * bs;
        const int rem_end = min(min(p + 1, max_tok), topk);
        const int need_pg = (rem_end + bs - 1) / bs;
        const int32_t* const tb = bt + (size_t)seq * bt_rs;

        if (need_pg <= kMaxDensePg) {
            for (int pg_i = t; pg_i < need_pg; pg_i += kDenseThr) {
                const int32_t pg = tb[(long)pg_i * bt_cs];
                sh_pg[pg_i] = pg;
                if (pg < 0) sh_any_neg = 1;
            }
        } else {
            if (t == 0) sh_any_neg = 1;
        }
        __syncthreads();

        if (!sh_any_neg) {
            for (int i = t; i < topk; i += kDenseThr) {
                if (i < rem_end) {
                    const int pg_i = i / bs;
                    ou[i] = sh_pg[pg_i] * bs + (i - pg_i * bs);
                } else {
                    ou[i] = -1;
                }
            }
            if (t == 0) length[(long)m * len_s] = rem_end;
        } else {
            /* Rare fallback: compact out any invalid (-1) pages in ascending token order. */
            uint32_t out_n = 0;
            for (int b0 = 0; b0 < rem_end; b0 += kDenseThr) {
                const int b = b0 + t;
                int32_t sl = -1;
                if (b < rem_end) {
                    const int32_t pg = tb[(long)(b / bs) * bt_cs];
                    if (pg >= 0) sl = pg * bs + (b % bs);
                }
                const uint64_t mask = __ballot(sl >= 0);
                if (lane == 0) sh_wcnt[wave] = (uint32_t)__popcll(mask);
                __syncthreads();
                uint32_t off = 0, tot = 0;
#pragma unroll
                for (int w = 0; w < kDenseWaves; ++w) {
                    const uint32_t c = sh_wcnt[w];
                    if (w < wave) off += c;
                    tot += c;
                }
                const uint64_t below = (1ull << lane) - 1ull;
                if (sl >= 0) {
                    const uint32_t dst = out_n + off + (uint32_t)__popcll(mask & below);
                    if (dst < (uint32_t)topk) ou[dst] = sl;
                }
                out_n += tot;
                __syncthreads();
            }
            for (int i = (int)out_n + t; i < topk; i += kDenseThr) ou[i] = -1;
            if (t == 0) length[(long)m * len_s] = (int32_t)min((int)out_n, topk);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================= 2. sdsa_idx_k_store_gate */

/* 4 rows per 128-thread block (1 wave32 per row, 4 elems/lane = 128 key dims, zero LDS). */
template <bool WF32, class CH>
__global__ __launch_bounds__(128)
void sdsa_idx_k_store_gate_kernel(
    const uint16_t* __restrict__ kw,
    const void*     __restrict__ w,
    const void*     __restrict__ b,
    const int32_t*  __restrict__ sm,
    uint8_t*        __restrict__ cache,
    float*          __restrict__ gate,
    int M, int heads, int bs, long pages, float eps,
    long kw_ld, long smp, long cp, long ct, long gate_ld)
{
    if constexpr (CH::on) r4d_chain_wait();

    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m < M) {
        const uint16_t* const row = kw + (long)m * kw_ld;
        const uint32_t c0 = (uint32_t)(lane * 4);
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = bf16_to_f32(row[c0 + (uint32_t)k]);

        const float mean = s_wave_sum_f(v[0] + v[1] + v[2] + v[3]) * (1.0f / 128.0f);
        float d[4];
        float vv = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = v[k] - mean;
            vv = fmaf(d[k], d[k], vv);
        }
        const float inv_std = 1.0f / sqrtf(s_wave_sum_f(vv) * (1.0f / 128.0f) + eps);

        /* Exact bit-parity with layernorm(-> bf16) followed by dsa_quant(bf16 -> e4m3). */
        float qv[4];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = c0 + (uint32_t)k;
            float y = d[k] * inv_std * s_ldw<WF32>(w, c);
            if (b) y += s_ldw<WF32>(b, c);
            const float qb = bf16_to_f32(s_rne_bf16(y));
            qv[k] = qb;
            amax = fmaxf(amax, fabsf(qb));
        }

        amax = s_wave_max_f(amax);
        const float sc   = s_ceil_pow2_bits(__fdiv_rn(amax, kE4m3Max));
        const float qinv = (sc == 0.0f) ? 0.0f : __fdiv_rn(1.0f, sc);
        const uint32_t pk = s_e4m3_pack4(qv[0], qv[1], qv[2], qv[3], qinv);

        const int32_t slot = sm[(long)m * smp];
        if (slot >= 0 && (long)slot < pages * bs) {
            const long page = (long)(slot / bs);
            const long off  = (long)(slot % bs);
            uint8_t* const dst = cache + page * cp + off * ct;
            *(uint32_t*)(dst + lane * 4) = pk;
            if (lane == 0) *(float*)(dst + 128) = sc;
        }

        if (gate && lane < heads) {
            gate[(long)m * gate_ld + lane] = bf16_to_f32(row[128 + lane]);
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* =============================================================== 3. layernorm_had_quant_i8g */

constexpr uint32_t kLnHqThreads = 384; /* 12 wave32s x 8 elems/thread = 3072 */
constexpr int      kLnHqWaves   = 12;

template <bool WF32, int SUB, class CH>
__global__ __launch_bounds__(kLnHqThreads)
void layernorm_had_quant_i8g_n3072_kernel(
    const uint16_t* __restrict__ x,
    const void*     __restrict__ w,
    const void*     __restrict__ b,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ xo,
    float eps, long x_ld, long q_ld, long sc_ld, long xo_ld)
{
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float s_sum[kLnHqWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const uint32_t c0   = tid * 8u;

    const uint4 xv = *(const uint4*)(x + (long)row * x_ld + c0);
    const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
    float v[8];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float f0 = bf16_to_f32((uint16_t)xw[j]);
        const float f1 = bf16_to_f32((uint16_t)(xw[j] >> 16));
        v[2 * j]     = f0;
        v[2 * j + 1] = f1;
        s += f0 + f1;
    }
    s = s_wave_sum_f(s);
    if (lane == 0) s_sum[wave] = s;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int q = 0; q < kLnHqWaves; ++q) tot += s_sum[q];
    const float mean = tot * (1.0f / 3072.0f);

    float vv = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] -= mean;
        vv = fmaf(v[j], v[j], vv);
    }
    vv = s_wave_sum_f(vv);
    if (lane == 0) s_sum[wave] = vv;
    __syncthreads();
    float vtot = 0.0f;
#pragma unroll
    for (int q = 0; q < kLnHqWaves; ++q) vtot += s_sum[q];
    const float inv = 1.0f / sqrtf(vtot * (1.0f / 3072.0f) + eps);

    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t c = c0 + (uint32_t)j;
        float y = v[j] * inv * s_ldw<WF32>(w, c);
        if (b) y += s_ldw<WF32>(b, c);
        const uint16_t hb = s_rne_bf16(y);
        ob[j] = hb;
        v[j]  = bf16_to_f32(hb);
    }
    if (xo) {
        const uint4 ou = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        *(uint4*)(xo + (long)row * xo_ld + c0) = ou;
    }

    s_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    if constexpr (SUB == 2) mx = s_wave_max_f(mx);
    else                    mx = s_halfwave_max_f(mx);
    const float sc   = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float qinv = __fdiv_rn(1.0f, sc);
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(long)row * sc_ld + wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(long)row * sc_ld + wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], qinv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], qinv);
    *(uint2*)(q8 + (long)row * q_ld + c0) = make_uint2(pk0, pk1);

    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

/* ===================================================================== C entry points */

extern "C" int r4d_rad_nemo_sdsa_dense_slots(const RadArgs* a, RadStream s) {
    const RadTensor* tbt  = r4d_opt(a, 0);
    const RadTensor* tpos = r4d_opt(a, 1);
    const RadTensor* tcu  = r4d_opt(a, 2);
    const RadTensor* tsl  = r4d_opt(a, 3);
    const RadTensor* tlen = r4d_opt(a, 4);
    if (!tbt || !tpos || !tcu || !tsl || !tlen ||
        !tbt->data || !tpos->data || !tcu->data || !tsl->data || !tlen->data)
        return R4D_NO(RAD_E_INVAL);
    if (tbt->dtype != RAD_I32 || tpos->dtype != RAD_I32 || tcu->dtype != RAD_I32 ||
        tsl->dtype != RAD_I32 || tlen->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    const long topk = (long)r4d_geti_or(a, "topk", 2048);
    const long bs   = (long)r4d_geti_or(a, "block_size", 16);
    if (topk < 1 || bs < 1) return R4D_NO(RAD_E_SHAPE);
    if (tbt->rank != 2 || tsl->rank != 2 || tsl->stride[1] != 1 || (long)tsl->shape[1] < topk)
        return R4D_NO(RAD_E_SHAPE);
    if (tpos->rank < 1 || tcu->rank < 1 || tlen->rank < 1) return R4D_NO(RAD_E_SHAPE);

    const long M_sl = (long)tsl->shape[0];
    const long M    = std::min<long>(M_sl, (long)r4d_geti_or(a, "M", M_sl));
    const long nseq = (long)tbt->shape[0];
    const long nb   = (long)tbt->shape[1];
    if (M < 1 || nseq < 1 || nb < 1 || (long)tpos->shape[0] < M || (long)tlen->shape[0] < M ||
        (long)tcu->shape[0] < nseq + 1)
        return R4D_NO(RAD_E_SHAPE);

    const long pos_s = (tpos->rank >= 1 && tpos->stride[0] > 0) ? (long)tpos->stride[0] : 1L;
    const long cu_s  = (tcu->rank  >= 1 && tcu->stride[0]  > 0) ? (long)tcu->stride[0]  : 1L;
    const long len_s = (tlen->rank >= 1 && tlen->stride[0] > 0) ? (long)tlen->stride[0] : 1L;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    if (ch)
        return R4D_EMIT(st, (sdsa_dense_slots_kernel<r4dchain>), dim3((uint32_t)M), dim3(kDenseThr), 0,
                        (const int32_t*)tbt->data, (const int32_t*)tpos->data,
                        (const int32_t*)tcu->data, (int32_t*)tsl->data, (int32_t*)tlen->data,
                        (int)nb, (int)bs, (int)topk, (int)nseq,
                        (long)tbt->stride[0], (long)tbt->stride[1], pos_s, cu_s,
                        (long)tsl->stride[0], len_s);
    return R4D_EMIT(st, (sdsa_dense_slots_kernel<R4dUnchained>), dim3((uint32_t)M), dim3(kDenseThr), 0,
                    (const int32_t*)tbt->data, (const int32_t*)tpos->data,
                    (const int32_t*)tcu->data, (int32_t*)tsl->data, (int32_t*)tlen->data,
                    (int)nb, (int)bs, (int)topk, (int)nseq,
                    (long)tbt->stride[0], (long)tbt->stride[1], pos_s, cu_s,
                    (long)tsl->stride[0], len_s);
}

extern "C" int r4d_rad_nemo_sdsa_idx_k_store_gate(const RadArgs* a, RadStream s) {
    const RadTensor* tkw  = r4d_opt(a, 0);
    const RadTensor* tw   = r4d_opt(a, 1);
    const RadTensor* tb   = r4d_opt(a, 2);
    const RadTensor* tsm  = r4d_opt(a, 3);
    const RadTensor* tkv  = r4d_opt(a, 4);
    const RadTensor* tgat = r4d_opt(a, 5);
    if (!tkw || !tw || !tsm || !tkv || !tkw->data || !tw->data || !tsm->data || !tkv->data)
        return R4D_NO(RAD_E_INVAL);
    if (tkw->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tsm->dtype != RAD_I32 || tkv->dtype != RAD_U8)
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tb && tb->data) ? tb->data : nullptr;
    if (bptr && tb->dtype != tw->dtype) return R4D_NO(RAD_E_DTYPE);
    float* gptr = (tgat && tgat->data) ? (float*)tgat->data : nullptr;
    if (gptr && tgat->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const long n     = (long)r4d_geti_or(a, "n", 128);
    const long heads = (long)r4d_geti_or(a, "heads", 4);
    const long bs    = (long)r4d_geti_or(a, "block_size", 16);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    if (n != 128 || heads < 1 || heads > 32 || bs < 1 || !(eps > 0.0f))
        return R4D_NO(RAD_E_SHAPE);
    if (tkw->rank != 2 || tkw->stride[1] != 1 || (long)tkw->shape[1] < n + (gptr ? heads : 0))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(tw) < n || (bptr && r4d_numel(tb) < n)) return R4D_NO(RAD_E_SHAPE);

    const long M_kw = (long)tkw->shape[0];
    const long M    = std::min<long>(M_kw, (long)r4d_geti_or(a, "M", M_kw));
    if (M < 1 || tsm->rank < 1 || (long)tsm->shape[0] < M) return R4D_NO(RAD_E_SHAPE);
    const long smp = (tsm->stride[0] > 0) ? (long)tsm->stride[0] : 1L;

    long g_ld = heads;
    if (gptr) {
        if (tgat->rank != 2 || tgat->stride[1] != 1 || (long)tgat->shape[0] < M ||
            (long)tgat->shape[1] < heads)
            return R4D_NO(RAD_E_SHAPE);
        g_ld = (long)tgat->stride[0];
    }

    /* Index KV cache layout matches stock dsa_index_store: [pages, 1, bs, 132] or [pages, bs, 132]. */
    long pages = 0, cp = 0, ct = 0;
    if (tkv->rank == 4) {
        if (tkv->shape[1] != 1 || (long)tkv->shape[2] != bs || (long)tkv->shape[3] < 132 ||
            tkv->stride[3] != 1)
            return R4D_NO(RAD_E_SHAPE);
        pages = (long)tkv->shape[0];
        cp    = (long)tkv->stride[0];
        ct    = (long)tkv->stride[2];
    } else if (tkv->rank == 3) {
        if ((long)tkv->shape[1] != bs || (long)tkv->shape[2] < 132 || tkv->stride[2] != 1)
            return R4D_NO(RAD_E_SHAPE);
        pages = (long)tkv->shape[0];
        cp    = (long)tkv->stride[0];
        ct    = (long)tkv->stride[1];
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (pages < 1 || ((uintptr_t)tkv->data & 3u) || (cp & 3L) || (ct & 3L))
        return R4D_NO(RAD_E_ALIGN);

    const bool wf32 = (tw->dtype == RAD_F32);
    const bool ch   = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid((uint32_t)((M + 3) / 4));
    const hipStream_t st = (hipStream_t)s;

#define SDSA_K_EMIT(WF, CH_)                                                                     \
    R4D_EMIT(st, (sdsa_idx_k_store_gate_kernel<WF, CH_>), grid, dim3(128), 0,                    \
             (const uint16_t*)tkw->data, tw->data, bptr, (const int32_t*)tsm->data,              \
             (uint8_t*)tkv->data, gptr, (int)M, (int)heads, (int)bs, pages, eps,                 \
             (long)tkw->stride[0], smp, cp, ct, g_ld)

    if (wf32) return ch ? SDSA_K_EMIT(true,  r4dchain) : SDSA_K_EMIT(true,  R4dUnchained);
    return ch ? SDSA_K_EMIT(false, r4dchain) : SDSA_K_EMIT(false, R4dUnchained);
#undef SDSA_K_EMIT
}

extern "C" int r4d_rad_nemo_layernorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* tw  = r4d_opt(a, 1);
    const RadTensor* tb  = r4d_opt(a, 2);
    const RadTensor* tq  = r4d_opt(a, 3);
    const RadTensor* ts8 = r4d_opt(a, 4);
    const RadTensor* txo = r4d_opt(a, 5);
    if (!tx || !tw || !tq || !ts8 || !tx->data || !tw->data || !tq->data || !ts8->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tq->dtype != RAD_I8 || ts8->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    const void* bptr = (tb && tb->data) ? tb->data : nullptr;
    if (bptr && tb->dtype != tw->dtype) return R4D_NO(RAD_E_DTYPE);
    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    if (xoptr && txo->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const long n   = (long)r4d_geti_or(a, "n", 3072);
    const long grp = (long)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    if (n != 3072 || (grp != 128 && grp != 256)) return R4D_NO(RAD_E_SHAPE);
    if (tx->rank != 2 || tq->rank != 2 || ts8->rank != 2 ||
        tx->stride[1] != 1 || tq->stride[1] != 1 || ts8->stride[1] != 1 ||
        (long)tx->shape[1] < n || (long)tq->shape[1] < n || (long)ts8->shape[1] < n / grp ||
        r4d_numel(tw) < n || (bptr && r4d_numel(tb) < n))
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 15u) || (tx->stride[0] & 7) ||
        ((uintptr_t)tq->data & 7u)  || (tq->stride[0] & 7))
        return R4D_NO(RAD_E_ALIGN);

    const long M_x = (long)tx->shape[0];
    const long M   = std::min<long>(M_x, (long)r4d_geti_or(a, "M", M_x));
    if (M < 1 || M > 65535 || (long)tq->shape[0] < M || (long)ts8->shape[0] < M)
        return R4D_NO(RAD_E_SHAPE);

    long xo_ld = 0;
    if (xoptr) {
        if (txo->rank != 2 || txo->stride[1] != 1 || (long)txo->shape[0] < M ||
            (long)txo->shape[1] < n || ((uintptr_t)xoptr & 15u) || (txo->stride[0] & 7))
            return R4D_NO(RAD_E_ALIGN);
        xo_ld = (long)txo->stride[0];
    }

    const bool wf32 = (tw->dtype == RAD_F32);
    const bool ch   = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

#define LNHQ_EMIT(WF, SUB, CH_)                                                                  \
    R4D_EMIT(st, (layernorm_had_quant_i8g_n3072_kernel<WF, SUB, CH_>),                           \
             dim3((uint32_t)M), dim3(kLnHqThreads), 0,                                           \
             (const uint16_t*)tx->data, tw->data, bptr,                                          \
             (int8_t*)tq->data, (float*)ts8->data, xoptr,                                        \
             eps, (long)tx->stride[0], (long)tq->stride[0], (long)ts8->stride[0], xo_ld)

    if (wf32) {
        if (grp == 256) return ch ? LNHQ_EMIT(true,  2, r4dchain) : LNHQ_EMIT(true,  2, R4dUnchained);
        return ch ? LNHQ_EMIT(true,  1, r4dchain) : LNHQ_EMIT(true,  1, R4dUnchained);
    }
    if (grp == 256) return ch ? LNHQ_EMIT(false, 2, r4dchain) : LNHQ_EMIT(false, 2, R4dUnchained);
    return ch ? LNHQ_EMIT(false, 1, r4dchain) : LNHQ_EMIT(false, 1, R4dUnchained);
#undef LNHQ_EMIT
}
