// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_rmsnorm_quant_i8.hip -- chained RDNA 4 Wave32 sandwich RMSNorm and int8 quantiser:
 *   1. g4_sandwich_rmsnorm (op "g4_sandwich_rmsnorm", M >= 1, chained M <= 128):
 *      Single-read pure-BF16 sandwich RMSNorm into bf16 y with zero dead q8/s8 writes.
 *   2. g4_rmsnorm_quant_i8 (op "rmsnorm_quant_i8", M >= 1, chained M <= 64):
 *      Sandwich RMSNorm + per-row w4a8 fragment-order int8 activation quantiser.
 *
 * Bit-identical to stock libgeneric/gen_rmsnorm_quant_i8.hip across every block width:
 *   - every bf16 intermediate is rounded to bf16 before the next stage reads it;
 *   - both sums of squares fold in the exact 256-lane kR4dSumLanes partition;
 *   - scale = fmaxf(absmax, 1e-8f) / 127.0f;
 *   - codes written in w4a8 fragment order: (s << 4) + 8*((j&7)>>2) + 4*(j>>3) + (j&3).
 *
 * Eliminates all TP1 (120 trunk + 48 MTP) and j_last unchained libgeneric chain drains.
 * Must compile with -ffp-contract=off.
 */

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kRqWave = 32u;

struct G4RmsQuantArgs {
    const uint16_t* x;
    uint16_t*       res;
    const void*     w;
    const void*     wp;
    const void*     sc;
    signed char*    q;
    float*          S;
    uint16_t*       yo;
    uint32_t        M;
    uint32_t        n;
    uint32_t        x_ld;
    uint32_t        r_ld;
    uint32_t        y_ld;
    uint32_t        sc_f32;
    float           eps;
    float           wadd;
};
static_assert(std::is_trivially_copyable_v<G4RmsQuantArgs>, "G4RmsQuantArgs must be POD");
static_assert(sizeof(G4RmsQuantArgs) <= RAD_CHAIN_KARG_OFF,
              "G4RmsQuantArgs exceeds chain kernarg budget");

template <uint32_t NW>
__device__ __forceinline__ float rq_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kRqWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    if (lane == 0u) lds[wave] = v;
    lds_barrier();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ float rq_gain(const void* w, uint32_t i, bool wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

__device__ __forceinline__ float rq_scalar(const void* sc, uint32_t sc_f32) {
    return sc_f32 ? reinterpret_cast<const float*>(sc)[0]
                  : bf16_to_f32(reinterpret_cast<const uint16_t*>(sc)[0]);
}

__device__ __forceinline__ float rq_lanes_sumsq(const uint16_t* row, uint32_t n) {
    return r4d_lanes_sumsq(row, n, [](uint16_t h) { return bf16_to_f32(h); });
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR>
__device__ __forceinline__ void g4_rmsnorm_quant_i8_body(G4RmsQuantArgs A) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float l1[THR / kRqWave];
    __shared__ float l2[THR / kRqWave];
    __shared__ float lm[THR / kRqWave];

    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t nb  = (uint32_t)gridDim.x;
    const float    sv  = SCL ? rq_scalar(A.sc, A.sc_f32) : 1.0f;

    for (uint32_t row = (uint32_t)blockIdx.x; row < A.M; row += nb) {
        const uint16_t* __restrict__ xr = A.x + (size_t)row * A.x_ld;
        uint16_t*       __restrict__ rr = RES ? (A.res + (size_t)row * A.r_ld) : nullptr;
        uint16_t*       __restrict__ yr = A.yo ? (A.yo + (size_t)row * A.y_ld) : nullptr;
        signed char*    __restrict__ qr = A.q + (size_t)row * A.n;
        float*          __restrict__ Sr = A.S + row;

        float s1 = 0.0f;
        if constexpr (POST) {
            float ss1 = 0.0f;
            if constexpr (THR == kR4dSumLanes) {
                for (uint32_t i = tid; i < A.n; i += THR) {
                    const float f = bf16_to_f32(xr[i]);
                    ss1 += f * f;
                }
            } else {
                ss1 = rq_lanes_sumsq(xr, A.n);
            }
            s1 = rsqrtf(rq_block_sum<THR / kRqWave>(ss1, l1) / (float)A.n + A.eps);
        }

        float ss2 = 0.0f;
        for (uint32_t i = tid; i < A.n; i += THR) {
            uint16_t v = xr[i];
            if constexpr (RES) {
                if constexpr (POST)
                    v = f32_to_bf16(bf16_to_f32(v) * s1 * (rq_gain(A.wp, i, WF32) + A.wadd));
                v = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(v));
                if constexpr (SCL) v = f32_to_bf16(bf16_to_f32(v) * sv);
                rr[i] = v;
            }
            if constexpr (THR == kR4dSumLanes) {
                const float f = bf16_to_f32(v);
                ss2 += f * f;
            } else {
                ybuf[i] = v;
            }
        }
        if constexpr (THR != kR4dSumLanes) {
            lds_barrier();
            ss2 = rq_lanes_sumsq(ybuf, A.n);
        }
        ss2 = rq_block_sum<THR / kRqWave>(ss2, l2);
        const float s2 = rsqrtf(ss2 / (float)A.n + A.eps);

        const uint16_t* __restrict__ nr = RES ? rr : xr;
        float m = 0.0f;
        for (uint32_t i = tid; i < A.n; i += THR) {
            const uint16_t yv = f32_to_bf16(bf16_to_f32(nr[i]) * s2 * (rq_gain(A.w, i, WF32) + A.wadd));
            ybuf[i] = yv;
            if (yr) yr[i] = yv;
            m = fmaxf(m, fabsf(bf16_to_f32(yv)));
        }
        m = r4d_wave_max(m);
        if ((tid & 31u) == 0u) lm[tid >> 5] = m;
        lds_barrier();
        m = lm[0];
#pragma unroll
        for (uint32_t wi = 1u; wi < THR / kRqWave; ++wi) m = fmaxf(m, lm[wi]);
        const float scale = fmaxf(m, 1e-8f) / 127.0f;
        const float inv   = 1.0f / scale;
        if (tid == 0u) *Sr = scale;

        for (uint32_t i = tid; i < A.n; i += THR) {
            const uint32_t s   = i >> 4;
            const uint32_t j   = i & 15u;
            const uint32_t src = (s << 4) + 8u * ((j & 7u) >> 2) + 4u * (j >> 3) + (j & 3u);
            const int t = __float2int_rn(bf16_to_f32(ybuf[src]) * inv);
            qr[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
        }
        if (row + nb < A.M) lds_barrier();
    }
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR>
__device__ __forceinline__ void g4_sandwich_rmsnorm_body(G4RmsQuantArgs A) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float l1[THR / kRqWave];
    __shared__ float l2[THR / kRqWave];

    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t nb  = (uint32_t)gridDim.x;
    const float    sv  = SCL ? rq_scalar(A.sc, A.sc_f32) : 1.0f;

    for (uint32_t row = (uint32_t)blockIdx.x; row < A.M; row += nb) {
        const uint16_t* __restrict__ xr = A.x + (size_t)row * A.x_ld;
        uint16_t*       __restrict__ rr = RES ? (A.res + (size_t)row * A.r_ld) : nullptr;
        uint16_t*       __restrict__ yr = A.yo + (size_t)row * A.y_ld;

        float s1 = 0.0f;
        if constexpr (POST) {
            for (uint32_t i = tid; i < A.n; i += THR) ybuf[i] = xr[i];
            float ss1 = 0.0f;
            if constexpr (THR == kR4dSumLanes) {
                for (uint32_t i = tid; i < A.n; i += THR) {
                    const float f = bf16_to_f32(ybuf[i]);
                    ss1 += f * f;
                }
            } else {
                lds_barrier();
                ss1 = rq_lanes_sumsq(ybuf, A.n);
            }
            s1 = rsqrtf(rq_block_sum<THR / kRqWave>(ss1, l1) / (float)A.n + A.eps);
        }

        float ss2 = 0.0f;
        for (uint32_t i = tid; i < A.n; i += THR) {
            uint16_t v = POST ? ybuf[i] : xr[i];
            if constexpr (RES) {
                if constexpr (POST)
                    v = f32_to_bf16(bf16_to_f32(v) * s1 * (rq_gain(A.wp, i, WF32) + A.wadd));
                v = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(v));
                if constexpr (SCL) v = f32_to_bf16(bf16_to_f32(v) * sv);
                rr[i] = v;
            }
            ybuf[i] = v;
            if constexpr (THR == kR4dSumLanes) {
                const float f = bf16_to_f32(v);
                ss2 += f * f;
            }
        }
        if constexpr (THR != kR4dSumLanes) {
            lds_barrier();
            ss2 = rq_lanes_sumsq(ybuf, A.n);
        }
        ss2 = rq_block_sum<THR / kRqWave>(ss2, l2);
        const float s2 = rsqrtf(ss2 / (float)A.n + A.eps);

        for (uint32_t i = tid; i < A.n; i += THR) {
            yr[i] = f32_to_bf16(bf16_to_f32(ybuf[i]) * s2 * (rq_gain(A.w, i, WF32) + A.wadd));
        }
        if (row + nb < A.M) lds_barrier();
    }
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void g4_sandwich_rmsnorm_kernel(G4RmsQuantArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_sandwich_rmsnorm_body<WF32, RES, POST, SCL, THR>(A);
    if constexpr (CH::on) r4d_chain_done();
}

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void g4_rmsnorm_quant_i8_kernel(G4RmsQuantArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_rmsnorm_quant_i8_body<WF32, RES, POST, SCL, THR>(A);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_g4_sandwich_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x  = r4d_opt(a, 0);
    const RadTensor* rs = r4d_opt(a, 1);
    const RadTensor* w  = r4d_opt(a, 2);
    const RadTensor* y  = r4d_opt(a, 3);
    const RadTensor* wp = r4d_opt(a, 4);
    const RadTensor* sc = r4d_opt(a, 5);

    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (rs && rs->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (wp && wp->dtype != w->dtype) return R4D_NO(RAD_E_DTYPE);
    if (sc && sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(w, 0));
    if (n < 16 || (n & 15) != 0 || n > 30720) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) != n || !r4d_contig(w)) return R4D_NO(RAD_E_SHAPE);
    if (wp && (r4d_numel(wp) != n || !r4d_contig(wp))) return R4D_NO(RAD_E_SHAPE);
    if (sc && r4d_numel(sc) != 1) return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mr = 0, My = 0;
    const long long xp = r4d_rows_pitch(x, n, &Mx);
    if (xp < 0 || Mx < 1) return R4D_NO(RAD_E_STRIDE);
    const long long M_param = r4d_geti_or(a, "M", Mx);
    const long long M = (M_param > 0 && M_param < Mx) ? M_param : Mx;
    const long long rp = rs ? r4d_rows_pitch(rs, n, &Mr) : n;
    const long long yp = r4d_rows_pitch(y, n, &My);
    if (rp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    if ((rs && Mr < M) || My < M) return R4D_NO(RAD_E_SHAPE);

    const uint32_t lds = (uint32_t)((size_t)n * sizeof(uint16_t));
    if (lds > 60u * 1024u) return R4D_NO(RAD_E_SHAPE);

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (M <= (unbounded ? 128 : 64));
    const bool use512    = (M <= 32 && n >= 2048);
    const uint32_t thr   = use512 ? 512u : 256u;
    const uint32_t waves = thr / kRqWave;

    uint32_t blocks = (uint32_t)M;
    if (chain && !unbounded) {
        const uint32_t cap = use512 ? 16u : 32u;
        if (blocks > cap) blocks = cap;
    } else {
        blocks = r4d_cliff_rows(blocks, 1u, waves);
    }

    G4RmsQuantArgs ka;
    std::memset(&ka, 0, sizeof(ka));
    ka.x      = static_cast<const uint16_t*>(x->data);
    ka.res    = rs ? static_cast<uint16_t*>(rs->data) : nullptr;
    ka.w      = w->data;
    ka.wp     = wp ? wp->data : nullptr;
    ka.sc     = sc ? sc->data : nullptr;
    ka.yo     = static_cast<uint16_t*>(y->data);
    ka.M      = (uint32_t)M;
    ka.n      = (uint32_t)n;
    ka.x_ld   = (uint32_t)xp;
    ka.r_ld   = (uint32_t)rp;
    ka.y_ld   = (uint32_t)yp;
    ka.sc_f32 = sc ? (uint32_t)(sc->dtype == RAD_F32 ? 1u : 0u) : 0u;
    ka.eps    = (float)r4d_getf(a, "eps", 1e-6);
    ka.wadd   = (float)r4d_getf(a, "wadd", 0.0);

    int rc = RAD_OK;
#define G4_EMIT_SW(WF, RS, PO, SC, T)                                                         \
    rc = chain                                                                                \
        ? R4D_EMIT(stream, (g4_sandwich_rmsnorm_kernel<WF, RS, PO, SC, T, r4dchain>),         \
                   dim3(blocks), dim3(T), lds, ka)                                            \
        : R4D_EMIT(stream, (g4_sandwich_rmsnorm_kernel<WF, RS, PO, SC, T, R4dUnchained>),     \
                   dim3(blocks), dim3(T), lds, ka)
#define G4_DISP_SW_T(WF, RS, PO, SC)                                                          \
    do { if (thr == 512u) G4_EMIT_SW(WF, RS, PO, SC, 512u);                                   \
         else             G4_EMIT_SW(WF, RS, PO, SC, 256u); } while (0)
#define G4_DISP_SW_W(WF)                                                                      \
    do { if (!rs)             G4_DISP_SW_T(WF, false, false, false);                          \
         else if (!wp && !sc) G4_DISP_SW_T(WF, true,  false, false);                          \
         else if (wp && !sc)  G4_DISP_SW_T(WF, true,  true,  false);                          \
         else if (wp && sc)   G4_DISP_SW_T(WF, true,  true,  true);                           \
         else                 G4_DISP_SW_T(WF, true,  false, true); } while (0)
    if (w->dtype == RAD_F32) G4_DISP_SW_W(true);
    else                     G4_DISP_SW_W(false);
#undef G4_DISP_SW_W
#undef G4_DISP_SW_T
#undef G4_EMIT_SW
    return rc;
}

extern "C" int r4d_rad_g4_rmsnorm_quant_i8(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x  = r4d_opt(a, 0);
    const RadTensor* rs = r4d_opt(a, 1);
    const RadTensor* w  = r4d_opt(a, 2);
    const RadTensor* q  = r4d_opt(a, 3);
    const RadTensor* s  = r4d_opt(a, 4);
    const RadTensor* y  = r4d_opt(a, 5);
    const RadTensor* wp = r4d_opt(a, 6);
    const RadTensor* sc = r4d_opt(a, 7);

    if (!x || !w || !q || !s) return R4D_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (rs && rs->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (y && y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (wp && wp->dtype != w->dtype) return R4D_NO(RAD_E_DTYPE);
    if (sc && sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(w, 0));
    if (n < 16 || (n & 15) != 0 || n > 30720) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) != n || !r4d_contig(w)) return R4D_NO(RAD_E_SHAPE);
    if (wp && (r4d_numel(wp) != n || !r4d_contig(wp))) return R4D_NO(RAD_E_SHAPE);
    if (sc && r4d_numel(sc) != 1) return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mr = 0, My = 0;
    const long long xp = r4d_rows_pitch(x, n, &Mx);
    if (xp < 0 || Mx < 1) return R4D_NO(RAD_E_STRIDE);
    const long long M_param = r4d_geti_or(a, "M", Mx);
    const long long M = (M_param > 0 && M_param < Mx) ? M_param : Mx;
    const long long rp = rs ? r4d_rows_pitch(rs, n, &Mr) : n;
    const long long yp = y  ? r4d_rows_pitch(y, n, &My)  : n;
    if (rp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    if ((rs && Mr < M) || (y && My < M)) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(q) < M * n || !r4d_contig(q)) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(s) < M || !r4d_contig(s)) return R4D_NO(RAD_E_SHAPE);

    const uint32_t lds = (uint32_t)((size_t)n * sizeof(uint16_t));
    if (lds > 60u * 1024u) return R4D_NO(RAD_E_SHAPE);

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (M <= 64);
    const bool use512    = (M <= 32 && n >= 2048);
    const uint32_t thr   = use512 ? 512u : 256u;
    const uint32_t waves = thr / kRqWave;

    uint32_t blocks = (uint32_t)M;
    if (chain && !unbounded) {
        const uint32_t cap = use512 ? 16u : 32u;
        if (blocks > cap) blocks = cap;
    } else {
        blocks = r4d_cliff_rows(blocks, 1u, waves);
    }

    G4RmsQuantArgs ka;
    std::memset(&ka, 0, sizeof(ka));
    ka.x      = static_cast<const uint16_t*>(x->data);
    ka.res    = rs ? static_cast<uint16_t*>(rs->data) : nullptr;
    ka.w      = w->data;
    ka.wp     = wp ? wp->data : nullptr;
    ka.sc     = sc ? sc->data : nullptr;
    ka.q      = static_cast<signed char*>(q->data);
    ka.S      = static_cast<float*>(s->data);
    ka.yo     = y ? static_cast<uint16_t*>(y->data) : nullptr;
    ka.M      = (uint32_t)M;
    ka.n      = (uint32_t)n;
    ka.x_ld   = (uint32_t)xp;
    ka.r_ld   = (uint32_t)rp;
    ka.y_ld   = (uint32_t)yp;
    ka.sc_f32 = sc ? (uint32_t)(sc->dtype == RAD_F32 ? 1u : 0u) : 0u;
    ka.eps    = (float)r4d_getf(a, "eps", 1e-6);
    ka.wadd   = (float)r4d_getf(a, "wadd", 0.0);

    int rc = RAD_OK;
#define G4_EMIT_RQ(WF, RS, PO, SC, T)                                                         \
    rc = chain                                                                                \
        ? R4D_EMIT(stream, (g4_rmsnorm_quant_i8_kernel<WF, RS, PO, SC, T, r4dchain>),         \
                   dim3(blocks), dim3(T), lds, ka)                                            \
        : R4D_EMIT(stream, (g4_rmsnorm_quant_i8_kernel<WF, RS, PO, SC, T, R4dUnchained>),     \
                   dim3(blocks), dim3(T), lds, ka)
#define G4_DISP_RQ_T(WF, RS, PO, SC)                                                          \
    do { if (thr == 512u) G4_EMIT_RQ(WF, RS, PO, SC, 512u);                                   \
         else             G4_EMIT_RQ(WF, RS, PO, SC, 256u); } while (0)
#define G4_DISP_RQ_W(WF)                                                                      \
    do { if (!rs)             G4_DISP_RQ_T(WF, false, false, false);                          \
         else if (!wp && !sc) G4_DISP_RQ_T(WF, true,  false, false);                          \
         else if (wp && !sc)  G4_DISP_RQ_T(WF, true,  true,  false);                          \
         else if (wp && sc)   G4_DISP_RQ_T(WF, true,  true,  true);                           \
         else                 G4_DISP_RQ_T(WF, true,  false, true); } while (0)
    if (w->dtype == RAD_F32) G4_DISP_RQ_W(true);
    else                     G4_DISP_RQ_W(false);
#undef G4_DISP_RQ_W
#undef G4_DISP_RQ_T
#undef G4_EMIT_RQ
    return rc;
}
