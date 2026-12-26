// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_elem.hip -- chained RDNA 4 elementwise and Q-only norm+RoPE kernels for Gemma 4 Dense:
 *   1. g4_cast_bf16_bf16 (op "cast", bf16 -> bf16, M <= 64):
 *      Coalesced vectorized (uint4 / uint2 / scalar) 2D pitched or inner-strided copy replacing
 *      libgeneric's hipMemcpy2DAsync SDMA blit (eliminates MTP head and DFlash tap chain drains).
 *   2. g4_q_norm_rope (op "q_norm_rope", head_dim in {128, 256, 512}, bf16):
 *      1-D grid per-head Q RMSNorm + NeoX / proportional RoPE in place, matching stock
 *      v20_gemma4_fused / gen_qkv_norm_rope with exact 256-lane sumsq and zero blockIdx.y hazard.
 *
 * Must compile with -ffp-contract=off.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kCastThr = 256u;
constexpr uint32_t kWave    = 32u;

/* ================================================================== cast bf16 -> bf16 */

struct G4CastArgs {
    const uint16_t* x;
    uint16_t*       y;
    uint32_t        M;
    uint32_t        n;
    uint32_t        x_ld;
    uint32_t        y_ld;
};
static_assert(std::is_trivially_copyable_v<G4CastArgs>, "G4CastArgs must be POD");
static_assert(sizeof(G4CastArgs) <= RAD_CHAIN_KARG_OFF, "G4CastArgs exceeds chain kernarg budget");

template <int VEC>
__device__ __forceinline__ void g4_cast_bf16_body(G4CastArgs A) {
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t nb  = (uint32_t)gridDim.x;
    for (uint32_t row = (uint32_t)blockIdx.x; row < A.M; row += nb) {
        const uint16_t* __restrict__ xr = A.x + (size_t)row * A.x_ld;
        uint16_t*       __restrict__ yr = A.y + (size_t)row * A.y_ld;
        if constexpr (VEC == 8) {
            const uint32_t n8 = A.n >> 3;
            const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(xr);
            uint4*       __restrict__ y4 = reinterpret_cast<uint4*>(yr);
            for (uint32_t i = tid; i < n8; i += kCastThr) y4[i] = x4[i];
        } else if constexpr (VEC == 4) {
            const uint32_t n4 = A.n >> 2;
            const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(xr);
            uint2*       __restrict__ y2 = reinterpret_cast<uint2*>(yr);
            for (uint32_t i = tid; i < n4; i += kCastThr) y2[i] = x2[i];
        } else {
            for (uint32_t i = tid; i < A.n; i += kCastThr) yr[i] = xr[i];
        }
    }
}

template <int VEC, class CH>
__global__ __launch_bounds__(kCastThr) void g4_cast_bf16_kernel(G4CastArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_cast_bf16_body<VEC>(A);
    if constexpr (CH::on) r4d_chain_done();
}

long long g4_inner_pitch(const RadTensor* u, long long w, long long* rows) {
    if (!u || u->rank < 1 || u->rank > RAD_MAX_RANK) return -1;
    const long long nel = r4d_numel(u);
    if (nel <= 0 || (nel % w) != 0) return -1;
    *rows = nel / w;
    if (r4d_contig(u)) return w;
    if (u->rank < 2 || u->shape[u->rank - 1] != w || u->stride[u->rank - 1] != 1) return -1;
    const long long pitch = u->stride[u->rank - 2];
    if (pitch < w) return -1;
    long long acc = pitch;
    for (int i = (int)u->rank - 3; i >= 0; --i) {
        if (u->shape[i + 1] <= 0) return -1;
        acc *= u->shape[i + 1];
        if (u->stride[i] < 0) return -1;
        if (u->shape[i] != 1 && u->stride[i] != acc) return -1;
    }
    return pitch;
}

/* ================================================================== q_norm_rope */

struct G4QnrArgs {
    uint16_t*      q;
    const int32_t* pos;
    const void*    qw;
    uint32_t       M;
    uint32_t       n_head;
    uint32_t       q_ld;
    uint32_t       rot;
    uint32_t       nfreq;
    uint32_t       n_pos;
    int            den;
    float          eps;
    float          wadd;
    float          theta;
    float          rscale;
};
static_assert(std::is_trivially_copyable_v<G4QnrArgs>, "G4QnrArgs must be POD");
static_assert(sizeof(G4QnrArgs) <= RAD_CHAIN_KARG_OFF, "G4QnrArgs exceeds chain kernarg budget");

template <uint32_t NW>
__device__ __forceinline__ float qnr_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    if (lane == 0u) lds[wave] = v;
    lds_barrier();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ float qnr_gain(const void* w, uint32_t i, bool wf32) {
    return wf32 ? reinterpret_cast<const float*>(w)[i]
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[i]);
}

/* 1-D persistent grid over total = M * n_head (avoids gfx12 blockIdx.y CWSR issue).
 * THR = min(HD, 256): matches kR4dSumLanes=256 exactly at HD=256 and HD=512. */
template <uint32_t HD, bool WF32>
__device__ __forceinline__ void g4_q_norm_rope_body(G4QnrArgs A) {
    constexpr uint32_t THR = (HD < 256u) ? HD : 256u;
    constexpr uint32_t NW  = THR / kWave;
    __shared__ float    s_sum[NW];
    __shared__ uint16_t nb[HD];

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t nb_g  = (uint32_t)gridDim.x;
    const uint32_t total = A.M * A.n_head;
    const uint32_t half  = A.rot >> 1;
    const float    div   = (A.rscale != 0.0f) ? A.rscale : 1.0f;

    /* Precompute thread's own RoPE inverse frequency once across persistent iterations. */
    float inv = 0.0f;
    if (tid < half && tid < A.nfreq)
        inv = 1.0f / powf(A.theta, (float)(2u * tid) / (float)A.den);

    for (uint32_t idx = (uint32_t)blockIdx.x; idx < total; idx += nb_g) {
        const uint32_t m = idx / A.n_head;
        const uint32_t h = idx - m * A.n_head;
        uint16_t* __restrict__ x = A.q + (size_t)m * A.q_ld + (size_t)h * HD;

        float xv0 = bf16_to_f32(x[tid]);
        float ss  = xv0 * xv0;
        float xv1 = 0.0f;
        if constexpr (HD == 512u) {
            xv1 = bf16_to_f32(x[tid + 256u]);
            ss += xv1 * xv1;
        }
        ss = qnr_block_sum<NW>(ss, s_sum);
        const float s = rsqrtf(ss / (float)HD + A.eps);

        nb[tid] = f32_to_bf16(xv0 * s * (qnr_gain(A.qw, tid, WF32) + A.wadd));
        if constexpr (HD == 512u) {
            nb[tid + 256u] = f32_to_bf16(xv1 * s * (qnr_gain(A.qw, tid + 256u, WF32) + A.wadd));
        }
        lds_barrier();

        if (m < A.n_pos) {
            const float p0 = (float)A.pos[m] / div;
            if (tid < half) {
                float sn, cs;
                sincosf(p0 * inv, &sn, &cs);
                const float x0 = bf16_to_f32(nb[tid]);
                const float x1 = bf16_to_f32(nb[tid + half]);
                x[tid]        = f32_to_bf16(x0 * cs - x1 * sn);
                x[tid + half] = f32_to_bf16(x0 * sn + x1 * cs);
            }
            if (tid >= A.rot && tid < HD) x[tid] = nb[tid];
            if constexpr (HD == 512u) {
                if (tid + 256u >= A.rot) x[tid + 256u] = nb[tid + 256u];
            }
        } else {
            x[tid] = nb[tid];
            if constexpr (HD == 512u) x[tid + 256u] = nb[tid + 256u];
        }
        if (idx + nb_g < total) lds_barrier();
    }
}

template <uint32_t HD, bool WF32, class CH>
__global__ __launch_bounds__((HD < 256u) ? HD : 256u) void g4_q_norm_rope_kernel(G4QnrArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_q_norm_rope_body<HD, WF32>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== gelu_mul bf16 */

struct G4GeluMulArgs {
    const uint16_t* gu;
    uint16_t*       y;
    uint32_t        M;
    uint32_t        n;
    uint32_t        gu_ld;
    uint32_t        y_ld;
    uint32_t        tiles_per_row;
    uint32_t        total_tiles;
};
static_assert(std::is_trivially_copyable_v<G4GeluMulArgs>, "G4GeluMulArgs must be POD");
static_assert(sizeof(G4GeluMulArgs) <= RAD_CHAIN_KARG_OFF,
              "G4GeluMulArgs exceeds chain kernarg budget");

__device__ __forceinline__ float g4_gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

template <bool VEC2>
__device__ __forceinline__ void g4_gelu_mul_body(G4GeluMulArgs A) {
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t nb  = (uint32_t)gridDim.x;
    for (uint32_t t = (uint32_t)blockIdx.x; t < A.total_tiles; t += nb) {
        const uint32_t row  = t / A.tiles_per_row;
        const uint32_t tile = t - row * A.tiles_per_row;
        const uint16_t* __restrict__ gr = A.gu + (size_t)row * A.gu_ld;
        const uint16_t* __restrict__ ur = gr + A.n;
        uint16_t*       __restrict__ yr = A.y + (size_t)row * A.y_ld;
        if constexpr (VEC2) {
            const uint32_t idx2 = tile * kCastThr + tid;
            const uint32_t n2   = A.n >> 1;
            if (idx2 < n2) {
                const uint32_t gw = reinterpret_cast<const uint32_t*>(gr)[idx2];
                const uint32_t uw = reinterpret_cast<const uint32_t*>(ur)[idx2];
                const float g0 = bf16_to_f32((uint16_t)(gw & 0xffffu));
                const float g1 = bf16_to_f32((uint16_t)(gw >> 16));
                const float u0 = bf16_to_f32((uint16_t)(uw & 0xffffu));
                const float u1 = bf16_to_f32((uint16_t)(uw >> 16));
                const uint32_t y0 = (uint32_t)f32_to_bf16(g4_gelu_tanh(g0) * u0);
                const uint32_t y1 = (uint32_t)f32_to_bf16(g4_gelu_tanh(g1) * u1);
                reinterpret_cast<uint32_t*>(yr)[idx2] = y0 | (y1 << 16);
            }
        } else {
            const uint32_t idx = tile * kCastThr + tid;
            if (idx < A.n) {
                const float gv = bf16_to_f32(gr[idx]);
                const float uv = bf16_to_f32(ur[idx]);
                yr[idx] = f32_to_bf16(g4_gelu_tanh(gv) * uv);
            }
        }
    }
}

template <bool VEC2, class CH>
__global__ __launch_bounds__(kCastThr) void g4_gelu_mul_kernel(G4GeluMulArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_gelu_mul_body<VEC2>(A);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_g4_cast_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mx = 0;
    long long y_ld = r4d_rows_pitch(y, n, &M);
    long long x_ld = r4d_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) {
        const RadTensor* t = (y_ld < 0) ? y : x;
        const long long w = (t->rank >= 1 && t->rank <= RAD_MAX_RANK) ? t->shape[t->rank - 1] : 0;
        if (w <= 0 || (n % w) != 0) return R4D_NO(RAD_E_STRIDE);
        y_ld = g4_inner_pitch(y, w, &M);
        x_ld = g4_inner_pitch(x, w, &Mx);
        if (y_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
        n = w;
    }
    if (M <= 0 || Mx < M) return R4D_NO(RAD_E_SHAPE);
    if (x->data == y->data && x_ld == y_ld) return RAD_OK;

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0);
    const uint32_t cap   = (chain && !unbounded) ? 32u : 1024u;
    uint32_t blocks      = (M < (long long)cap) ? (uint32_t)M : cap;
    if (!chain || unbounded) blocks = r4d_cliff_rows(blocks, 1u, kCastThr / kWave);

    G4CastArgs ka;
    std::memset(&ka, 0, sizeof(ka));
    ka.x    = static_cast<const uint16_t*>(x->data);
    ka.y    = static_cast<uint16_t*>(y->data);
    ka.M    = (uint32_t)M;
    ka.n    = (uint32_t)n;
    ka.x_ld = (uint32_t)x_ld;
    ka.y_ld = (uint32_t)y_ld;

    const bool a16 = ((n & 7) == 0) && ((x_ld & 7) == 0) && ((y_ld & 7) == 0) &&
                     r4d_aligned(x->data, 16) && r4d_aligned(y->data, 16);
    const bool a8  = !a16 && ((n & 3) == 0) && ((x_ld & 3) == 0) && ((y_ld & 3) == 0) &&
                     r4d_aligned(x->data, 8) && r4d_aligned(y->data, 8);

    if (a16)
        return chain ? R4D_EMIT(stream, (g4_cast_bf16_kernel<8, r4dchain>), dim3(blocks), dim3(kCastThr), 0, ka)
                     : R4D_EMIT(stream, (g4_cast_bf16_kernel<8, R4dUnchained>), dim3(blocks), dim3(kCastThr), 0, ka);
    if (a8)
        return chain ? R4D_EMIT(stream, (g4_cast_bf16_kernel<4, r4dchain>), dim3(blocks), dim3(kCastThr), 0, ka)
                     : R4D_EMIT(stream, (g4_cast_bf16_kernel<4, R4dUnchained>), dim3(blocks), dim3(kCastThr), 0, ka);
    return chain ? R4D_EMIT(stream, (g4_cast_bf16_kernel<1, r4dchain>), dim3(blocks), dim3(kCastThr), 0, ka)
                 : R4D_EMIT(stream, (g4_cast_bf16_kernel<1, R4dUnchained>), dim3(blocks), dim3(kCastThr), 0, ka);
}

extern "C" int r4d_rad_g4_gelu_mul_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* gu = r4d_opt(a, 0);
    const RadTensor* y  = r4d_opt(a, 1);
    if (!gu || !y || !gu->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (gu->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0 || n > 65536) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mgu = 0;
    const long long y_ld  = r4d_rows_pitch(y, n, &M);
    const long long gu_ld = r4d_rows_pitch(gu, 2 * n, &Mgu);
    if (y_ld < 0 || gu_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mgu < M) return R4D_NO(RAD_E_SHAPE);

    const bool vec2 = ((n & 1) == 0) && ((gu_ld & 1) == 0) && ((y_ld & 1) == 0) &&
                      r4d_aligned(gu->data, 4) && r4d_aligned(y->data, 4);
    const uint32_t elems_per_tile = vec2 ? (2u * kCastThr) : kCastThr;
    const uint32_t tiles_per_row  = (uint32_t)((n + elems_per_tile - 1) / elems_per_tile);
    const uint64_t total_tiles64  = (uint64_t)M * (uint64_t)tiles_per_row;
    if (total_tiles64 > 0xffffffffull) return R4D_NO(RAD_E_SHAPE);
    const uint32_t total_tiles = (uint32_t)total_tiles64;

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (M <= 64);
    const uint32_t cap   = (chain && !unbounded) ? 32u : 2048u;
    uint32_t blocks      = (total_tiles < cap) ? total_tiles : cap;
    if (!chain || unbounded) blocks = r4d_cliff_rows(blocks, 1u, kCastThr / kWave);

    G4GeluMulArgs ka{};
    ka.gu            = static_cast<const uint16_t*>(gu->data);
    ka.y             = static_cast<uint16_t*>(y->data);
    ka.M             = (uint32_t)M;
    ka.n             = (uint32_t)n;
    ka.gu_ld         = (uint32_t)gu_ld;
    ka.y_ld          = (uint32_t)y_ld;
    ka.tiles_per_row = tiles_per_row;
    ka.total_tiles   = total_tiles;

    if (vec2)
        return chain ? R4D_EMIT(stream, (g4_gelu_mul_kernel<true, r4dchain>),
                                dim3(blocks), dim3(kCastThr), 0, ka)
                     : R4D_EMIT(stream, (g4_gelu_mul_kernel<true, R4dUnchained>),
                                dim3(blocks), dim3(kCastThr), 0, ka);
    return chain ? R4D_EMIT(stream, (g4_gelu_mul_kernel<false, r4dchain>),
                            dim3(blocks), dim3(kCastThr), 0, ka)
                 : R4D_EMIT(stream, (g4_gelu_mul_kernel<false, R4dUnchained>),
                            dim3(blocks), dim3(kCastThr), 0, ka);
}

extern "C" int r4d_rad_g4_q_norm_rope(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q  = r4d_opt(a, 0);
    const RadTensor* ps = r4d_opt(a, 1);
    const RadTensor* qw = r4d_opt(a, 2);
    if (!q || !ps || !qw) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (ps->dtype != RAD_I32 || ps->rank != 1 || !r4d_contig(ps)) return R4D_NO(RAD_E_SHAPE);
    if (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    if (hd != 128 && hd != 256 && hd != 512) return R4D_NO(RAD_E_SHAPE);
    if (nq <= 0 || rot < 0 || rot > hd || (rot & 1) != 0) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(qw) != hd || !r4d_contig(qw)) return R4D_NO(RAD_E_SHAPE);

    const char* mode = r4d_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0;
    const long long q_ld = r4d_rows_pitch(q, nq * hd, &M);
    if (q_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const long long Mp = r4d_numel(ps);
    if (Mp <= 0 || M < Mp) return R4D_NO(RAD_E_SHAPE);

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (M <= 64);
    const uint32_t thr   = (hd < 256) ? (uint32_t)hd : 256u;
    const uint32_t waves = thr / kWave;
    const uint64_t total = (uint64_t)M * (uint64_t)nq;
    const uint32_t cap   = (chain && !unbounded) ? (256u / waves) : 2048u;
    uint32_t blocks      = (total < (uint64_t)cap) ? (uint32_t)total : cap;
    if (!chain || unbounded) blocks = r4d_cliff_rows(blocks, 1u, waves);

    G4QnrArgs ka;
    std::memset(&ka, 0, sizeof(ka));
    ka.q      = static_cast<uint16_t*>(q->data);
    ka.pos    = static_cast<const int32_t*>(ps->data);
    ka.qw     = qw->data;
    ka.M      = (uint32_t)M;
    ka.n_head = (uint32_t)nq;
    ka.q_ld   = (uint32_t)q_ld;
    ka.rot    = (uint32_t)rot_l;
    ka.nfreq  = (uint32_t)nfreq;
    ka.n_pos  = (uint32_t)Mp;
    ka.den    = (int)den;
    ka.eps    = (float)r4d_getf(a, "eps", 1e-6);
    ka.wadd   = (float)r4d_getf(a, "wadd", 0.0);
    ka.theta  = (float)r4d_getf(a, "theta", 10000.0);
    ka.rscale = (float)r4d_getf(a, "scale", 1.0);

    int rc = RAD_OK;
#define G4_EMIT_QNR(HDV, WF)                                                                  \
    rc = chain                                                                                \
        ? R4D_EMIT(stream, (g4_q_norm_rope_kernel<HDV, WF, r4dchain>),                        \
                   dim3(blocks), dim3(thr), 0, ka)                                            \
        : R4D_EMIT(stream, (g4_q_norm_rope_kernel<HDV, WF, R4dUnchained>),                    \
                   dim3(blocks), dim3(thr), 0, ka)
#define G4_DISP_QNR(HDV)                                                                      \
    do { if (qw->dtype == RAD_F32) G4_EMIT_QNR(HDV, true);                                    \
         else                      G4_EMIT_QNR(HDV, false); } while (0)
    if (hd == 128)      G4_DISP_QNR(128u);
    else if (hd == 256) G4_DISP_QNR(256u);
    else                G4_DISP_QNR(512u);
#undef G4_DISP_QNR
#undef G4_EMIT_QNR
    return rc;
}
