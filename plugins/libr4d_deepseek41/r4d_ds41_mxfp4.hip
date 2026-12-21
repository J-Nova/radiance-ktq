// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_moe_mxfp4.hip and libgeneric/gen_glm.hip (v2.10.1), modified for KTQ.
/* r4d_ds41_mxfp4.hip -- Chained RDNA 4 persistent direct-dot MXFP4 MoE decode (`moe_gemm_q`,
 * dtype="mxfp4a8", M <= 48, group=128, a_group=128|32, parts=1|2) and chained clamped SwiGLU FP8
 * quantizer (`swiglu_clamped_quant_fp8`, group=128).
 *
 * Replaces stock's unchained WMMA moe_gemm_q(mxfp4a8) (which launches n_expert+1 blocks even when
 * only 8 experts are active) and libgeneric's unchained swiglu_clamped_quant_fp8 with 100%-chained
 * gfx12xx kernels for DeepSeek-V4.1 mixed MXFP4+KTQ MoE decode and verify steps. */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

typedef float    mx_v2f  __attribute__((ext_vector_type(2)));
typedef _Float16 mx_v2hf __attribute__((ext_vector_type(2)));

constexpr int      kMxMaxAct          = 512; /* max active experts (n_expert <= 512) */
constexpr int      kMxPersistent      = 256; /* unchained: 4 WGs/CU x 64 CUs on gfx1201 */
constexpr int      kMxPersistentChain = 64;  /* chained: 64 x 4 waves = 256 <= 384 chain_room() */
constexpr uint32_t kMxF16Lo      = 0x3E3C3800u;
constexpr uint32_t kMxF16Hi      = 0x46444240u;

struct Ds41MxMeta {
    long wstep[2], sstep[2];
    int  wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr;
    int  T, Arows, N, K, experts, topk, sorted_a, parts, ag32, no_zero_tail;
};

__device__ __forceinline__ int32_t mx_vload_i32(const int32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long step, int idx) {
    return step ? (const uint8_t*)base + (long)idx * step : ((const uint8_t* const*)base)[idx];
}

__device__ __forceinline__ float mx_e8m0_f32(uint8_t exp) {
    const uint32_t u = (exp == 255u) ? 0x7fc00000u : (exp ? ((uint32_t)exp << 23) : 0x00400000u);
    return __uint_as_float(u);
}

template <bool HI>
__device__ __forceinline__ uint32_t mx_fp8_pair_h2(uint32_t pk) {
    const mx_v2f fv = __builtin_amdgcn_cvt_pk_f32_fp8((int)pk, HI);
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(fv[0], fv[1]));
}

__device__ __forceinline__ void mx_unpack8_f16(
    uint32_t wv, uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67) {
    const uint32_t ev = wv & 0x0F0F0F0Fu;
    const uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;
    const uint32_t he = __builtin_amdgcn_perm(kMxF16Hi, kMxF16Lo, ev & 0x07070707u)
                      | ((ev & 0x08080808u) << 4);
    const uint32_t ho = __builtin_amdgcn_perm(kMxF16Hi, kMxF16Lo, od & 0x07070707u)
                      | ((od & 0x08080808u) << 4);
    h01 = __builtin_amdgcn_perm(ho, he, 0x040C000Cu);
    h23 = __builtin_amdgcn_perm(ho, he, 0x050C010Cu);
    h45 = __builtin_amdgcn_perm(ho, he, 0x060C020Cu);
    h67 = __builtin_amdgcn_perm(ho, he, 0x070C030Cu);
}

__device__ __forceinline__ float mx_fdot2(uint32_t wh2, uint32_t ah2, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_v2hf, wh2),
                                  __builtin_bit_cast(mx_v2hf, ah2), acc, false);
}

__device__ __forceinline__ float mx_dot8_e4m3_1(uint32_t wv, uint32_t a0, uint32_t a1, float acc) {
    uint32_t h01, h23, h45, h67;
    mx_unpack8_f16(wv, h01, h23, h45, h67);
    acc = mx_fdot2(h01, mx_fp8_pair_h2<false>(a0), acc);
    acc = mx_fdot2(h23, mx_fp8_pair_h2<true>(a0),  acc);
    acc = mx_fdot2(h45, mx_fp8_pair_h2<false>(a1), acc);
    acc = mx_fdot2(h67, mx_fp8_pair_h2<true>(a1),  acc);
    return acc;
}

__device__ __forceinline__ void mx_dot8_e4m3_2(
    uint32_t wv, uint32_t a0_0, uint32_t a1_0, uint32_t a0_1, uint32_t a1_1,
    float& acc0, float& acc1) {
    uint32_t h01, h23, h45, h67;
    mx_unpack8_f16(wv, h01, h23, h45, h67);
    acc0 = mx_fdot2(h01, mx_fp8_pair_h2<false>(a0_0), acc0);
    acc1 = mx_fdot2(h01, mx_fp8_pair_h2<false>(a0_1), acc1);
    acc0 = mx_fdot2(h23, mx_fp8_pair_h2<true>(a0_0),  acc0);
    acc1 = mx_fdot2(h23, mx_fp8_pair_h2<true>(a0_1),  acc1);
    acc0 = mx_fdot2(h45, mx_fp8_pair_h2<false>(a1_0), acc0);
    acc1 = mx_fdot2(h45, mx_fp8_pair_h2<false>(a1_1), acc1);
    acc0 = mx_fdot2(h67, mx_fp8_pair_h2<true>(a1_0),  acc0);
    acc1 = mx_fdot2(h67, mx_fp8_pair_h2<true>(a1_1),  acc1);
}

/* Global unaligned 16-byte load for stacked expert tables (avoids flat-load LDS waits). */
typedef r4d_u32x4 mx_g16 __attribute__((aligned(1)));
typedef unsigned  mx_u2a1 __attribute__((ext_vector_type(2), aligned(1)));
__device__ __forceinline__ r4d_u32x4 mx_ldg16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g16*)p;
}

/* Compact active experts [0, experts) where off[e+1] > off[e] into LDS (128 threads). */
__device__ __forceinline__ int mx_compact_experts(
    const int32_t* __restrict__ off, int experts, int T,
    int16_t* s_exp, int16_t* s_r0, int16_t* s_r1, uint32_t* s_wcnt) {
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    int n_act = 0;
    for (int e0 = 0; e0 < experts; e0 += 128) {
        const int e = e0 + tid;
        int r0 = 0, r1 = 0;
        bool active = false;
        if (e < experts) {
            r0 = mx_vload_i32(off + e);
            r1 = mx_vload_i32(off + e + 1);
            r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
            r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
            active = (r1 > r0);
        }
        const uint32_t mask = (uint32_t)__ballot(active);
        const uint32_t wcnt = (uint32_t)__popc(mask);
        const uint32_t prior = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_wcnt[wave] = wcnt;
        lds_barrier();
        int woff = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            if (w < wave) woff += (int)s_wcnt[w];
        const int tot = (int)(s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3]);
        if (active && n_act + woff + (int)prior < kMxMaxAct) {
            const int idx = n_act + woff + (int)prior;
            s_exp[idx] = (int16_t)e;
            s_r0[idx]  = (int16_t)r0;
            s_r1[idx]  = (int16_t)r1;
        }
        n_act += tot;
        if (n_act > kMxMaxAct) n_act = kMxMaxAct;
        lds_barrier();
    }
    return n_act;
}

template <bool AG32, bool SORTED_A, class CH>
__global__ __launch_bounds__(128) void ds41_moe_mxfp4_decode_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ as,
    const void* w0, const void* s0, const void* w1, const void* s1,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ y, Ds41MxMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ int16_t  s_exp[kMxMaxAct];
    __shared__ int16_t  s_r0[kMxMaxAct];
    __shared__ int16_t  s_r1[kMxMaxAct];
    __shared__ uint32_t s_wcnt[4];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int n_act = mx_compact_experts(off, m.experts, m.T, s_exp, s_r0, s_r1, s_wcnt);
    const uint32_t u_n_tiles    = (uint32_t)((m.N + 3) >> 2);
    const uint32_t u_total_jobs = (uint32_t)n_act * u_n_tiles;
    const uint32_t u_N          = (uint32_t)m.N;
    const uint32_t u_pw         = (uint32_t)(m.N / m.parts);

    for (uint32_t job = blockIdx.x; job < u_total_jobs; job += gridDim.x) {
        const uint32_t ai = job / u_n_tiles;
        const uint32_t col = (job - ai * u_n_tiles) * 4u + (uint32_t)wave;
        if (col >= u_N) continue;
        const int e   = (int)s_exp[ai];
        const int r0  = (int)s_r0[ai];
        const int r1  = (int)s_r1[ai];
        const int cls = e & 1;
        const uint32_t cw = (uint32_t)(m.n[cls] / m.parts);
        const uint32_t part = col / u_pw, within = col - part * u_pw;
        const bool wvalid = within < cw;
        const uint32_t wn = part * cw + within;
        const int kc = m.k[cls];
        const int n_grp = kc >> 5;
        const uint8_t* we = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
        const uint8_t* se = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);
        const uint8_t* wbase = we + (size_t)wn * (size_t)(uint32_t)m.wrow[cls];
        const uint8_t* sbase = se + (size_t)wn * (size_t)(uint32_t)m.srow[cls];

        int rs = r0;
        for (; rs + 1 < r1; rs += 2) {
            const int fl0 = mx_vload_i32(sorted + rs);
            const int fl1 = mx_vload_i32(sorted + rs + 1);
            const int ar0 = fl0 < 0 ? -1 : (SORTED_A ? rs : (fl0 / m.topk));
            const int ar1 = fl1 < 0 ? -1 : (SORTED_A ? (rs + 1) : (fl1 / m.topk));
            const bool v0 = wvalid && ar0 >= 0 && ar0 < m.Arows;
            const bool v1 = wvalid && ar1 >= 0 && ar1 < m.Arows;
            if (!v0 && !v1) {
                if (lane == 0) {
                    y[(long)rs * m.yr + col]       = 0u;
                    y[(long)(rs + 1) * m.yr + col] = 0u;
                }
                continue;
            }
            const uint8_t* arow0 = a + (long)(v0 ? ar0 : 0) * m.ar;
            const uint8_t* arow1 = a + (long)(v1 ? ar1 : 0) * m.ar;
            const float*   srow0 = as + (long)(v0 ? ar0 : 0) * m.asr;
            const float*   srow1 = as + (long)(v1 ? ar1 : 0) * m.asr;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int g = lane; g < n_grp; g += 32) {
                const r4d_u32x4 w4 = mx_ldg16(wbase + g * 16);
                const float ws = mx_e8m0_f32(sbase[g]);
                const float as0 = v0 ? srow0[AG32 ? g : (g >> 2)] : 0.0f;
                const float as1 = v1 ? srow1[AG32 ? g : (g >> 2)] : 0.0f;
                float g0 = 0.0f, g1 = 0.0f;
                {
                    const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 0);
                    const mx_u2a1 p1 = *(const mx_u2a1*)(arow1 + g * 32 + 0);
                    mx_dot8_e4m3_2(w4[0], p0[0], p0[1], p1[0], p1[1], g0, g1);
                }
                {
                    const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 8);
                    const mx_u2a1 p1 = *(const mx_u2a1*)(arow1 + g * 32 + 8);
                    mx_dot8_e4m3_2(w4[1], p0[0], p0[1], p1[0], p1[1], g0, g1);
                }
                {
                    const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 16);
                    const mx_u2a1 p1 = *(const mx_u2a1*)(arow1 + g * 32 + 16);
                    mx_dot8_e4m3_2(w4[2], p0[0], p0[1], p1[0], p1[1], g0, g1);
                }
                {
                    const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 24);
                    const mx_u2a1 p1 = *(const mx_u2a1*)(arow1 + g * 32 + 24);
                    mx_dot8_e4m3_2(w4[3], p0[0], p0[1], p1[0], p1[1], g0, g1);
                }
                acc0 = fmaf(g0, as0 * ws, acc0);
                acc1 = fmaf(g1, as1 * ws, acc1);
            }
            acc0 = r4d_wave_sum(acc0);
            acc1 = r4d_wave_sum(acc1);
            if (lane == 0) {
                y[(long)rs * m.yr + col]       = v0 ? f32_to_bf16(acc0) : 0u;
                y[(long)(rs + 1) * m.yr + col] = v1 ? f32_to_bf16(acc1) : 0u;
            }
        }
        if (rs < r1) {
            const int fl0 = mx_vload_i32(sorted + rs);
            const int ar0 = fl0 < 0 ? -1 : (SORTED_A ? rs : (fl0 / m.topk));
            const bool v0 = wvalid && ar0 >= 0 && ar0 < m.Arows;
            if (!v0) {
                if (lane == 0) y[(long)rs * m.yr + col] = 0u;
            } else {
                const uint8_t* arow0 = a + (long)ar0 * m.ar;
                const float*   srow0 = as + (long)ar0 * m.asr;
                float acc0 = 0.0f;
                for (int g = lane; g < n_grp; g += 32) {
                    const r4d_u32x4 w4 = mx_ldg16(wbase + g * 16);
                    const float ws = mx_e8m0_f32(sbase[g]);
                    const float as0 = srow0[AG32 ? g : (g >> 2)];
                    float g0 = 0.0f;
                    {
                        const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 0);
                        g0 = mx_dot8_e4m3_1(w4[0], p0[0], p0[1], g0);
                    }
                    {
                        const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 8);
                        g0 = mx_dot8_e4m3_1(w4[1], p0[0], p0[1], g0);
                    }
                    {
                        const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 16);
                        g0 = mx_dot8_e4m3_1(w4[2], p0[0], p0[1], g0);
                    }
                    {
                        const mx_u2a1 p0 = *(const mx_u2a1*)(arow0 + g * 32 + 24);
                        g0 = mx_dot8_e4m3_1(w4[3], p0[0], p0[1], g0);
                    }
                    acc0 = fmaf(g0, as0 * ws, acc0);
                }
                acc0 = r4d_wave_sum(acc0);
                if (lane == 0) y[(long)rs * m.yr + col] = f32_to_bf16(acc0);
            }
        }
    }

    /* Zero dropped / remote-EP rows outside [off[0], off[experts]) unless no_zero_tail is set. */
    if (!m.no_zero_tail) {
        const int lo0 = max(0, min(m.T, mx_vload_i32(off)));
        const int hi0 = max(lo0, min(m.T, mx_vload_i32(off + m.experts)));
        const int tail_n = lo0 + (m.T - hi0);
        if (tail_n > 0) {
            const uint64_t total_z = (uint64_t)(uint32_t)tail_n * (uint64_t)u_N;
            const uint64_t stride_z = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
            for (uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)(uint32_t)tid;
                 idx < total_z; idx += stride_z) {
                const uint32_t rz = (uint32_t)(idx / (uint64_t)u_N);
                const uint32_t cz = (uint32_t)(idx - (uint64_t)rz * (uint64_t)u_N);
                const uint32_t rr = rz < (uint32_t)lo0 ? rz : ((uint32_t)hi0 + (rz - (uint32_t)lo0));
                y[(size_t)rr * (size_t)m.yr + (size_t)cz] = 0u;
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

int parse_mx_table(const RadTensor* t, uint32_t dt_a, uint32_t dt_b, int bits,
                   long experts, long n, long k, long* step, int* row) {
    if (experts == 0) { *step = 0; *row = 0; return RAD_OK; }
    if (!t || !t->data || t->rank != 3 || (t->dtype != dt_a && t->dtype != dt_b) ||
        t->shape[0] < experts || t->shape[1] != n || t->shape[2] != k ||
        t->stride[2] != 1 || t->stride[1] < k || (t->stride[1] * bits) % 8 ||
        (t->stride[1] * bits) / 8 > INT_MAX)
        return RAD_E_SHAPE;
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return RAD_E_STRIDE;
    *step = (long)t->stride[0] * bits / 8;
    *row  = (int)((long)t->stride[1] * bits / 8);
    return RAD_OK;
}

__device__ __forceinline__ uint32_t ds41_fp8_pack4(float a, float b, float c, float d, float inv) {
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(a * inv, -448.0f), 448.0f),
        fminf(fmaxf(b * inv, -448.0f), 448.0f), 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(
        fminf(fmaxf(c * inv, -448.0f), 448.0f),
        fminf(fmaxf(d * inv, -448.0f), 448.0f), pk, true);
    return (uint32_t)pk;
}

template <class CH>
__global__ __launch_bounds__(256) void ds41_swiglu_clamped_quant_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    long gp, long yp, long qp, long sp, long rows, int n, int nkb, float limit) {
    if constexpr (CH::on) r4d_chain_wait();
    const int lane = (int)(threadIdx.x & 31u), wave = (int)(threadIdx.x >> 5);
    const int nw = (int)(blockDim.x >> 5);
    const uint64_t u_rows = rows > 0 ? (uint64_t)rows : 0ull;
    for (uint64_t r = (uint64_t)blockIdx.x; r < u_rows; r += (uint64_t)gridDim.x) {
        for (int kb = wave; kb < nkb; kb += nw) {
            const int c0 = kb * 128 + lane * 4;
            float v[4], m = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + j;
                v[j] = 0.0f;
                if (c < n) {
                    const float g = fminf(bf16_to_f32(gu[r * (uint64_t)gp + (uint64_t)(uint32_t)c]), limit);
                    const float u = fminf(
                        fmaxf(bf16_to_f32(gu[r * (uint64_t)gp + (uint64_t)(uint32_t)n + (uint64_t)(uint32_t)c]),
                              -limit),
                        limit);
                    const uint16_t h = f32_to_bf16((g / (1.0f + expf(-g))) * u);
                    if (y) y[r * (uint64_t)yp + (uint64_t)(uint32_t)c] = h;
                    v[j] = bf16_to_f32(h);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
            m = r4d_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
            if (lane == 0) s[r * (uint64_t)sp + (uint64_t)(uint32_t)kb] = sc;
            const float inv = 1.0f / sc;
            const uint32_t pk = ds41_fp8_pack4(v[0], v[1], v[2], v[3], inv);
            if (c0 < n) __builtin_memcpy(q + r * (uint64_t)qp + (uint64_t)(uint32_t)c0, &pk, 4);
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_ds41_moe_mxfp4_decode(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* taq  = r4d_opt(a, 0);
    const RadTensor* tas  = r4d_opt(a, 1);
    const RadTensor* w[2] = { r4d_opt(a, 2), r4d_opt(a, 6) };
    const RadTensor* sc[2]= { r4d_opt(a, 3), r4d_opt(a, 7) };
    const RadTensor* tsor = r4d_opt(a, 4);
    const RadTensor* toff = r4d_opt(a, 5);
    const RadTensor* ty   = r4d_opt(a, 8);
    if (!taq || !tas || !tsor || !toff || !ty ||
        !taq->data || !tas->data || !tsor->data || !toff->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);
    if (taq->dtype != RAD_F8E4M3 || tas->dtype != RAD_F32 ||
        tsor->dtype != RAD_I32 || toff->dtype != RAD_I32 || ty->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);

    const char* dt = r4d_gets(a, "dtype");
    const char* ao = r4d_gets(a, "a_order");
    if (!dt || std::strcmp(dt, "mxfp4a8") != 0 || !ao) return R4D_NO(RAD_E_UNSUPPORTED);
    const bool sorted_a = !std::strcmp(ao, "sorted");
    if (!sorted_a && std::strcmp(ao, "token") != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const long N     = (long)r4d_geti_or(a, "N", 0);
    const long K     = (long)r4d_geti_or(a, "K", 0);
    const long ne    = (long)r4d_geti_or(a, "n_expert", 0);
    const long tk    = (long)r4d_geti_or(a, "top_k", 0);
    const long grp   = (long)r4d_geti_or(a, "group", 128);
    const long agrp  = (long)r4d_geti_or(a, "a_group", 128);
    const long parts = (long)r4d_geti_or(a, "parts", 1);
    const long n_odd = (long)r4d_geti_or(a, "N_odd", N);
    const long k_odd = (long)r4d_geti_or(a, "K_odd", K);
    const long maxN = N > n_odd ? N : n_odd;
    const long maxK = K > k_odd ? K : k_odd;
    if (grp != 128 || (agrp != 128 && agrp != 32) || parts < 1 || parts > INT_MAX ||
        N < 1 || N > INT_MAX - 16 || (N % parts) != 0 || K < 128 || K > INT_MAX || (K % 128) != 0 ||
        n_odd < 1 || n_odd > INT_MAX - 16 || (n_odd % parts) != 0 ||
        k_odd < 128 || k_odd > INT_MAX || (k_odd % 128) != 0 ||
        ne < 1 || ne > 512 || tk < 1 || tk > 32)
        return R4D_NO(RAD_E_SHAPE);

    long long T_ll = 0, Arows_ll = 0, Asrows_ll = 0;
    const long long yr = r4d_rows_pitch_ge(ty, maxN, &T_ll);
    const long long ar = r4d_rows_pitch_ge(taq, maxK, &Arows_ll);
    const long long asr = r4d_rows_pitch_ge(tas, maxK / agrp, &Asrows_ll);
    if (yr < maxN || T_ll < 1 || T_ll > 32767 || (T_ll % tk) != 0) return R4D_NO(RAD_E_SHAPE);
    const long T = (long)T_ll;
    const long min_arows = sorted_a ? T : (T / tk);
    const long Arows = (long)Arows_ll;
    if (ar < maxK || Arows < min_arows || asr < maxK / agrp || Asrows_ll < Arows ||
        tsor->rank != 1 || tsor->stride[0] != 1 || (long)tsor->shape[0] < T ||
        toff->rank != 1 || toff->stride[0] != 1 || (long)toff->shape[0] < ne + 1)
        return R4D_NO(RAD_E_SHAPE);

    Ds41MxMeta m{};
    m.n[0] = (int)N;
    m.k[0] = (int)K;
    m.n[1] = (int)n_odd;
    m.k[1] = (int)k_odd;
    for (int q = 0; q < 2; ++q) {
        const long cnt_e = (ne + 1 - q) / 2;
        int rc = parse_mx_table(w[q], RAD_FP4E2M1, RAD_FP4E2M1, 4, cnt_e, m.n[q], m.k[q],
                                &m.wstep[q], &m.wrow[q]);
        if (rc != RAD_OK) return R4D_NO(rc);
        rc = parse_mx_table(sc[q], RAD_U8, RAD_E8M0, 8, cnt_e, m.n[q], m.k[q] / 32,
                            &m.sstep[q], &m.srow[q]);
        if (rc != RAD_OK) return R4D_NO(rc);
    }
    m.ar           = (long)ar;
    m.asr          = (long)asr;
    m.yr           = (long)yr;
    m.T            = (int)T;
    m.Arows        = (int)Arows;
    m.N            = (int)maxN;
    m.K            = (int)maxK;
    m.experts      = (int)ne;
    m.topk         = (int)tk;
    m.sorted_a     = sorted_a ? 1 : 0;
    m.parts        = (int)parts;
    m.ag32         = agrp == 32 ? 1 : 0;
    m.no_zero_tail = r4d_geti_or(a, "no_zero_tail", 0) != 0 ? 1 : 0;

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T / tk);
    const bool ch_cap = chain && !r4d_ds41_chain_unbounded();
    const void* w1p = (ne > 1 && w[1]) ? w[1]->data : nullptr;
    const void* s1p = (ne > 1 && sc[1]) ? sc[1]->data : nullptr;

    const unsigned grid_x = ch_cap ? (unsigned)kMxPersistentChain : (unsigned)kMxPersistent;

#define DS41_MX_GO(AG, SA)                                                                         \
    return R4D_CH_EMIT(chain, stream, (ds41_moe_mxfp4_decode_kernel<AG, SA, CH>),                  \
                       dim3(grid_x), dim3(128), 0,                                                 \
                       (const uint8_t*)taq->data, (const float*)tas->data,                         \
                       w[0]->data, sc[0]->data, w1p, s1p,                                          \
                       (const int32_t*)tsor->data, (const int32_t*)toff->data,                     \
                       (uint16_t*)ty->data, m)

    if (m.ag32) {
        if (sorted_a) DS41_MX_GO(true, true);
        DS41_MX_GO(true, false);
    }
    if (sorted_a) DS41_MX_GO(false, true);
    DS41_MX_GO(false, false);
#undef DS41_MX_GO
}

extern "C" int r4d_rad_ds41_swiglu_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* gu = r4d_opt(a, 0);
    const RadTensor* q  = r4d_opt(a, 1);
    const RadTensor* sc = r4d_opt(a, 2);
    const RadTensor* y  = a->n_t > 3 ? r4d_opt(a, 3) : nullptr;
    if (!gu || !q || !sc || !gu->data || !q->data || !sc->data) return R4D_NO(RAD_E_INVAL);

    const long n = (long)r4d_geti_or(a, "n", 0), nkb = (n + 127) / 128;
    const float limit = (float)r4d_getf(a, "limit", 0.0);
    if (gu->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_geti_or(a, "group", 128) != 128 || n < 4 || (n % 4) != 0 || n > INT_MAX / 2 ||
        !std::isfinite(limit) || limit <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);
    long long rows = 0, qr = 0, sr = 0, yr = 0;
    const long long gp = r4d_rows_pitch(gu, 2 * n, &rows);
    const long long qp = r4d_rows_pitch(q, n, &qr);
    const long long sp = r4d_rows_pitch(sc, nkb, &sr);
    const long long yp = y ? r4d_rows_pitch(y, n, &yr) : 0;
    if (gp < 2 * n || qp < n || sp < nkb || rows < 1 ||
        qr != rows || sr != rows || (y && (yp < n || yr != rows)))
        return R4D_NO(RAD_E_SHAPE);

    const unsigned thr = (unsigned)(nkb < 8 ? nkb : 8) * 32u;
    const unsigned waves = thr / 32u;
    /* Cap chained grid to <= 256 waves (<= 384 chain_room() budget) and <= 128 blocks; grid-stride
     * row loop covers arbitrary rows (including > 65535 prefill batches). Lift on
     * RADIANCE_CHAIN_UNBOUNDED=1. */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && rows <= 256LL;
    const bool ch_cap = chain && !r4d_ds41_chain_unbounded();
    const unsigned chain_cap = (256u / waves) < 128u ? (256u / waves) : 128u;
    const unsigned grid_x = ch_cap
        ? (unsigned)(rows < (long long)chain_cap ? rows : (long long)chain_cap)
        : (unsigned)(rows < 65535LL ? rows : 65535LL);
    return R4D_CH_EMIT(chain, stream, (ds41_swiglu_clamped_quant_kernel<CH>),
                       dim3(grid_x), dim3(thr), 0,
                       (const uint16_t*)gu->data, y ? (uint16_t*)y->data : (uint16_t*)nullptr,
                       (uint8_t*)q->data, (float*)sc->data, (long)gp,
                       y ? (long)yp : 0L, (long)qp, (long)sp,
                       (long)rows, (int)n, (int)nkb, limit);
}
