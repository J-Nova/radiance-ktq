// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// Derived from StillDeadcode/radiance kernels/libgeneric/gen_ple_gate_bf16.hip and
// gen_model_bf16.hip (v2.9.0).
// r4d_ple_f32.hip -- level-2 chained f32-residual PLE and stream utility kernels for gfx12xx:
//   - ple_gate_f32:    PLE dot-product gate with un-narrowed f32 stream q (bf16 k, v, gv, gvn)
//   - add_f32_bf16:    f32 stream += bf16 delta (y = a + bf16_to_f32(b), allows y == a)
//   - gather_rows_f32: gather rows from f32 src into f32 or bf16 dst (out_dtype="f32"|"bf16")
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

__device__ __forceinline__ float pg_narrow(float v) {
    return bf16_to_f32(f32_to_bf16(v));
}

/* expf (not __expf) to match libref std::exp within summation-order tolerance. */
__device__ __forceinline__ float pg_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float pg_reduce(float v, float* s_part) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    v = r4d_wave_sum(v);
    if (lane == 0) s_part[wave] = v;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) tot += s_part[w];
    __syncthreads();
    return tot;
}

/* ------------------------------------------------------------------ 1. ple_gate_f32 */

/* Templated on compile-time elements-per-thread PT in {1, 2, 4, 8, 16} so mine_k/mine_q stay in
 * VGPRs with zero private scratch. mine_k is reused for narrowed gv in passes 3-4. */
template <uint32_t PT>
__device__ __forceinline__ void ple_gate_f32_body(
    const uint16_t* __restrict__ k, const float* __restrict__ q,
    const uint16_t* __restrict__ v, const float* __restrict__ wk,
    const float* __restrict__ wq, const float* __restrict__ wc,
    uint16_t* __restrict__ gv, uint16_t* __restrict__ gvn,
    uint32_t n, uint32_t hc, uint64_t k_ld, uint64_t q_ld, uint64_t v_ld,
    uint64_t g_ld, uint64_t gn_ld, float eps, float wadd, float geps) {
    __shared__ float s_part[kWaves];
    float mine_k[PT];
    float mine_q[PT];

    const uint32_t row  = blockIdx.x / hc;
    const uint32_t c    = blockIdx.x % hc;
    const uint32_t t    = threadIdx.x;
    const uint32_t base = c * n;

    float sk = 0.0f, sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < PT; ++i) {
        const uint32_t d = i * kThreads + t;
        float kv = 0.0f, qv = 0.0f;
        if (d < n) {
            kv = bf16_to_f32(k[(uint64_t)row * k_ld + base + d]);
            qv = q[(uint64_t)row * q_ld + base + d];
        }
        mine_k[i] = kv;
        mine_q[i] = qv;
        sk = fmaf(kv, kv, sk);
        sq = fmaf(qv, qv, sq);
    }
    const float rk = rsqrtf(pg_reduce(sk, s_part) / (float)n + eps);
    const float rq = rsqrtf(pg_reduce(sq, s_part) / (float)n + eps);

    /* Dot between bf16-narrowed normed k and un-narrowed f32 normed q. */
    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < PT; ++i) {
        const uint32_t d = i * kThreads + t;
        if (d < n) {
            const float kk = pg_narrow(mine_k[i] * rk * (wk[base + d] + wadd));
            const float qq = mine_q[i] * rq * (wq[base + d] + wadd);
            dot = fmaf(kk, qq, dot);
        }
    }
    float s = pg_reduce(dot, s_part) * rsqrtf((float)n);

    const float mag = sqrtf(fabsf(s) < geps ? geps : fabsf(s));
    s = s > 0.0f ? mag : (s < 0.0f ? -mag : 0.0f);
    const float gate = pg_sigmoid(s);

    /* Gated value narrowed to bf16; reuse mine_k for its rms and final norm. */
    float sg = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < PT; ++i) {
        const uint32_t d = i * kThreads + t;
        float x = 0.0f;
        if (d < n) {
            x = pg_narrow(gate * bf16_to_f32(v[(uint64_t)row * v_ld + d]));
            gv[(uint64_t)row * g_ld + base + d] = f32_to_bf16(x);
        }
        mine_k[i] = x;
        sg = fmaf(x, x, sg);
    }
    const float rg = rsqrtf(pg_reduce(sg, s_part) / (float)n + eps);

#pragma unroll
    for (uint32_t i = 0; i < PT; ++i) {
        const uint32_t d = i * kThreads + t;
        if (d < n) {
            gvn[(uint64_t)row * gn_ld + base + d] =
                f32_to_bf16(pg_narrow(mine_k[i] * rg * (wc[base + d] + wadd)));
        }
    }
}

template <uint32_t PT, class CH>
__global__ __launch_bounds__(kThreads)
void ple_gate_f32_kernel(const uint16_t* __restrict__ k, const float* __restrict__ q,
                         const uint16_t* __restrict__ v, const float* __restrict__ wk,
                         const float* __restrict__ wq, const float* __restrict__ wc,
                         uint16_t* __restrict__ gv, uint16_t* __restrict__ gvn,
                         uint32_t n, uint32_t hc, uint64_t k_ld, uint64_t q_ld, uint64_t v_ld,
                         uint64_t g_ld, uint64_t gn_ld, float eps, float wadd, float geps) {
    if constexpr (CH::on) r4d_chain_wait();
    ple_gate_f32_body<PT>(k, q, v, wk, wq, wc, gv, gvn, n, hc, k_ld, q_ld, v_ld, g_ld, gn_ld,
                          eps, wadd, geps);
    if constexpr (CH::on) r4d_chain_done();
}

/* ------------------------------------------------------------------ 2. add_f32_bf16 */

__device__ __forceinline__ void add_f32_bf16_body(
    const float* __restrict__ a, const uint16_t* __restrict__ b, float* y,
    uint32_t n, uint64_t a_ld, uint64_t b_ld, uint64_t y_ld, uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        y[m * y_ld + i] = a[m * a_ld + i] + bf16_to_f32(b[m * b_ld + i]);
    }
}

template <class CH>
__global__ __launch_bounds__(kThreads)
void add_f32_bf16_kernel(const float* __restrict__ a, const uint16_t* __restrict__ b, float* y,
                         uint32_t n, uint64_t a_ld, uint64_t b_ld, uint64_t y_ld, uint64_t total) {
    if constexpr (CH::on) r4d_chain_wait();
    add_f32_bf16_body(a, b, y, n, a_ld, b_ld, y_ld, total);
    if constexpr (CH::on) r4d_chain_done();
}

/* ------------------------------------------------------------------ 3. gather_rows_f32 */

template <bool OUT_BF16>
__device__ __forceinline__ void gather_rows_f32_body(
    const float* __restrict__ x, const int32_t* __restrict__ idx, void* __restrict__ y,
    uint32_t n, int32_t src_rows, uint64_t x_ld, uint64_t y_ld) {
    const uint32_t m = blockIdx.x;
    const int32_t  r = idx[m];
    if constexpr (OUT_BF16) {
        uint16_t* __restrict__ dst = (uint16_t*)y + (uint64_t)m * y_ld;
        if (r < 0 || r >= src_rows) {
            for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = 0u;
        } else {
            const float* __restrict__ src = x + (uint64_t)r * x_ld;
            for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = f32_to_bf16(src[i]);
        }
    } else {
        float* __restrict__ dst = (float*)y + (uint64_t)m * y_ld;
        if (r < 0 || r >= src_rows) {
            for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = 0.0f;
        } else {
            const float* __restrict__ src = x + (uint64_t)r * x_ld;
            for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = src[i];
        }
    }
}

template <bool OUT_BF16, class CH>
__global__ __launch_bounds__(kThreads)
void gather_rows_f32_kernel(const float* __restrict__ x, const int32_t* __restrict__ idx,
                            void* __restrict__ y, uint32_t n, int32_t src_rows,
                            uint64_t x_ld, uint64_t y_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    gather_rows_f32_body<OUT_BF16>(x, idx, y, n, src_rows, x_ld, y_ld);
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

/* ============================================================================ ABI entry points */

extern "C" int r4d_rad_ple_gate_f32(const RadArgs* a, RadStream s) {
    const RadTensor* k   = r4d_opt(a, 0);
    const RadTensor* q   = r4d_opt(a, 1);
    const RadTensor* v   = r4d_opt(a, 2);
    const RadTensor* wk  = r4d_opt(a, 3);
    const RadTensor* wq  = r4d_opt(a, 4);
    const RadTensor* wc  = r4d_opt(a, 5);
    const RadTensor* gv  = r4d_opt(a, 6);
    const RadTensor* gvn = r4d_opt(a, 7);
    if (!k || !q || !v || !wk || !wq || !wc || !gv || !gvn) return R4D_NO(RAD_E_INVAL);
    if (k->dtype != RAD_BF16 || q->dtype != RAD_F32 || v->dtype != RAD_BF16 ||
        gv->dtype != RAD_BF16 || gvn->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (wk->dtype != RAD_F32 || wq->dtype != RAD_F32 || wc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n <= 0 || n > 4096 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);
    const long long hn = hc * n;

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float geps = (float)r4d_getf(a, "gate_eps", 1e-6);
    if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(wadd) ||
        !std::isfinite(geps) || geps < 0.0f)
        return R4D_NO(RAD_E_SHAPE);

    long long T = 0, tq = 0, tv = 0, tg = 0, tn = 0;
    const long long k_ld  = r4d_rows_pitch(k, hn, &T);
    const long long q_ld  = r4d_rows_pitch(q, hn, &tq);
    const long long v_ld  = r4d_rows_pitch(v, n, &tv);
    const long long g_ld  = r4d_rows_pitch(gv, hn, &tg);
    const long long gn_ld = r4d_rows_pitch(gvn, hn, &tn);
    if (k_ld < 0 || q_ld < 0 || v_ld < 0 || g_ld < 0 || gn_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (T < 1 || tq != T || tv != T || tg != T || tn != T) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(wk) < hn || r4d_numel(wq) < hn || r4d_numel(wc) < hn)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(wk) || !r4d_contig(wq) || !r4d_contig(wc)) return R4D_NO(RAD_E_STRIDE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid((uint32_t)(T * hc));
    const long long pt = (n + (long long)kThreads - 1) / (long long)kThreads;
#define EMIT_PG(PT_, CH_)                                                                         \
    R4D_EMIT(s, (ple_gate_f32_kernel<PT_, CH_>), grid, dim3(kThreads), 0,                         \
             (const uint16_t*)k->data, (const float*)q->data, (const uint16_t*)v->data,           \
             (const float*)wk->data, (const float*)wq->data, (const float*)wc->data,              \
             (uint16_t*)gv->data, (uint16_t*)gvn->data, (uint32_t)n, (uint32_t)hc,                \
             (uint64_t)k_ld, (uint64_t)q_ld, (uint64_t)v_ld, (uint64_t)g_ld, (uint64_t)gn_ld,     \
             eps, wadd, geps)
#define EMIT_PG_PT(PT_) (ch ? EMIT_PG(PT_, r4dchain) : EMIT_PG(PT_, R4dUnchained))
    if (pt <= 1) return EMIT_PG_PT(1);
    if (pt <= 2) return EMIT_PG_PT(2);
    if (pt <= 4) return EMIT_PG_PT(4);
    if (pt <= 8) return EMIT_PG_PT(8);
    return EMIT_PG_PT(16);
#undef EMIT_PG_PT
#undef EMIT_PG
}

extern "C" int r4d_rad_add_f32_bf16(const RadArgs* a, RadStream s) {
    const RadTensor* A = r4d_opt(a, 0);
    const RadTensor* B = r4d_opt(a, 1);
    const RadTensor* Y = r4d_opt(a, 2);
    if (!A || !B || !Y) return R4D_NO(RAD_E_INVAL);
    if (A->dtype != RAD_F32 || B->dtype != RAD_BF16 || Y->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, mb = 0, my = 0;
    const long long a_ld = r4d_rows_pitch(A, n, &M);
    const long long b_ld = r4d_rows_pitch(B, n, &mb);
    const long long y_ld = r4d_rows_pitch(Y, n, &my);
    if (a_ld < 0 || b_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || mb < M || my < M) return R4D_NO(RAD_E_SHAPE);

    const uint64_t total = (uint64_t)M * (uint64_t)n;
    const dim3     grid((uint32_t)std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u));
    const bool     ch = r4d_geti_or(a, "chain", 0) != 0;
    return ch ? R4D_EMIT(s, add_f32_bf16_kernel<r4dchain>, grid, dim3(kThreads), 0,
                         (const float*)A->data, (const uint16_t*)B->data, (float*)Y->data,
                         (uint32_t)n, (uint64_t)a_ld, (uint64_t)b_ld, (uint64_t)y_ld, total)
              : R4D_EMIT(s, add_f32_bf16_kernel<R4dUnchained>, grid, dim3(kThreads), 0,
                         (const float*)A->data, (const uint16_t*)B->data, (float*)Y->data,
                         (uint32_t)n, (uint64_t)a_ld, (uint64_t)b_ld, (uint64_t)y_ld, total);
}

extern "C" int r4d_rad_gather_rows_f32(const RadArgs* a, RadStream s) {
    const RadTensor* x   = r4d_opt(a, 0);
    const RadTensor* idx = r4d_opt(a, 1);
    const RadTensor* y   = r4d_opt(a, 2);
    if (!x || !idx || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_F32 || idx->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);

    const char* od = r4d_gets(a, "out_dtype");
    bool out_bf16 = false;
    if (od && od[0]) {
        if (std::strcmp(od, "bf16") == 0) out_bf16 = true;
        else if (std::strcmp(od, "f32") == 0) out_bf16 = false;
        else return R4D_NO(RAD_E_INVAL);
    } else {
        out_bf16 = (y->dtype == RAD_BF16);
    }
    const uint32_t want_dt = out_bf16 ? (uint32_t)RAD_BF16 : (uint32_t)RAD_F32;
    if (y->dtype != want_dt) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);

    long long src_rows = 0, M = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &src_rows);
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (src_rows < 1 || M < 1) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(idx) < M || !r4d_contig(idx)) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid((uint32_t)M);
#define EMIT_GR(BF_, CH_)                                                                         \
    R4D_EMIT(s, (gather_rows_f32_kernel<BF_, CH_>), grid, dim3(kThreads), 0,                      \
             (const float*)x->data, (const int32_t*)idx->data, y->data,                           \
             (uint32_t)n, (int32_t)src_rows, (uint64_t)x_ld, (uint64_t)y_ld)
    return out_bf16 ? (ch ? EMIT_GR(true, r4dchain)  : EMIT_GR(true, R4dUnchained))
                    : (ch ? EMIT_GR(false, r4dchain) : EMIT_GR(false, R4dUnchained));
#undef EMIT_GR
}
