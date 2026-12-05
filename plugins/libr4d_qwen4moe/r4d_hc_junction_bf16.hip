// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
// r4d_hc_junction_bf16.hip -- TP1 fused 100% lossless BF16 HyperConn junctions:
//   - hc_write_read        (hc_write -> BF16 round+store h -> next hc_read)
//   - gather_hc_write      (moe_gather -> hc_write)
//   - gather_hc_write_read (moe_gather -> hc_write -> BF16 round+store h -> next hc_read)
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_hc_common.h"
#include "r4d_plugin.h"

namespace {

using namespace r4d_hc;

/* ---------------------------------------------------------------------- hc_write_norm */

/* One block of 256 threads per (stream s = blockIdx.x, row m = blockIdx.y).
 * Reads y[m, :] and h[m, s, :], computes BF16-rounded h_new, stores h_new back to h,
 * holds h_new in LDS, and emits grouped-RMSNorm N[m, s, :] without re-reading h from HBM. */
__device__ __forceinline__ void hc_write_norm_body(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj_in,
    uint16_t* __restrict__ h, const float* __restrict__ w_norm,
    uint16_t* __restrict__ n_out, uint32_t n, uint32_t hc,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld, float eps, float wadd) {
    extern __shared__ uint4 s_dyn[];
    __shared__ float s_wave[kHcWaves];
    uint16_t* const s_h = reinterpret_cast<uint16_t*>(s_dyn);

    const uint32_t s   = blockIdx.x;
    const uint64_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t hn  = hc * n;

    const uint16_t* __restrict__ yr = y + row * y_ld;
    uint16_t*       __restrict__ hr = h + row * h_ld + (uint64_t)s * n;
    const float*    __restrict__ wr = w_norm + (uint64_t)s * n;
    uint16_t*       __restrict__ nr = n_out + row * hn + (uint64_t)s * n;
    const float p = bf16_to_f32(inj_in[row * inj_ld + s]);

    float ss = 0.0f;
    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        float yf[8], hf[8];
        unpack8(*(const uint4*)(yr + 8u * q), yf);
        unpack8(*(const uint4*)(hr + 8u * q), hf);
        uint16_t b[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            b[e] = f32_to_bf16(__fadd_rn(__fmul_rn(p, yf[e]), hf[e]));
            const float f = bf16_to_f32(b[e]);
            ss += f * f;
        }
        const uint4 pk = pack8(b);
        *(uint4*)(hr + 8u * q) = pk;
        s_dyn[q] = pk;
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
__global__ __launch_bounds__(kHcThreads) void hc_write_norm_kernel(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj_in,
    uint16_t* __restrict__ h, const float* __restrict__ w_norm,
    uint16_t* __restrict__ n_out, uint32_t n, uint32_t hc,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld, float eps, float wadd) {
    if constexpr (CH::on) r4d_chain_wait();
    hc_write_norm_body(y, inj_in, h, w_norm, n_out, n, hc, y_ld, inj_ld, h_ld, eps, wadd);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---------------------------------------------------------------------- MoE gather helper */

template <bool F32W>
__device__ __forceinline__ float load_ew(const void* ew, uint64_t idx) {
    if constexpr (F32W) return ((const float*)ew)[idx];
    else return bf16_to_f32(((const uint16_t*)ew)[idx]);
}

template <bool F32W>
__device__ __forceinline__ float gather_mac(float wj, float x, float acc) {
    if constexpr (F32W) return fmaf(wj, x, acc);
    else return acc + wj * x;
}

template <bool F32W>
__device__ __forceinline__ void build_slot_table(
    const void* __restrict__ ew, const int32_t* __restrict__ sorted,
    uint32_t row, uint32_t M, uint32_t top_k, uint64_t ew_ld,
    int32_t* s_i, float* s_w) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t j = tid; j < top_k; j += kHcThreads) s_i[j] = -1;
    __syncthreads();
    const int32_t lo = (int32_t)(row * top_k);
    const int32_t hi = lo + (int32_t)top_k;
    const uint32_t total = M * top_k;
    for (uint32_t idx = tid; idx < total; idx += kHcThreads) {
        const int32_t f = sorted[idx];
        if (f >= lo && f < hi) s_i[f - lo] = (int32_t)idx;
    }
    for (uint32_t j = tid; j < top_k; j += kHcThreads) {
        s_w[j] = load_ew<F32W>(ew, (uint64_t)row * ew_ld + j);
    }
    __syncthreads();
}

/* Gather 8 consecutive columns at c = 8 * q in ascending slot order, plus optional shared arm.
 * Matches r4d_moe_gather.h bit-for-bit. */
template <bool F32W>
__device__ __forceinline__ uint4 gather_group8(
    const uint16_t* __restrict__ ye, uint64_t ye_ld,
    const int32_t* s_i, const float* s_w, uint32_t top_k,
    const uint16_t* __restrict__ sh_row, float gate, uint32_t q) {
    const uint32_t c = 8u * q;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t j = 0; j < top_k; ++j) {
        const int32_t idx = s_i[j];
        if (idx < 0) continue;
        const float wj = s_w[j];
        float ev[8];
        unpack8(*(const uint4*)(ye + (uint64_t)idx * ye_ld + c), ev);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = gather_mac<F32W>(wj, ev[e], acc[e]);
    }
    uint16_t o[8];
    if (sh_row) {
        float sv[8];
        unpack8(*(const uint4*)(sh_row + c), sv);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t g = f32_to_bf16(acc[e]);
            const uint16_t p = f32_to_bf16(sv[e] * gate);
            o[e] = f32_to_bf16(bf16_to_f32(p) + bf16_to_f32(g));
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = f32_to_bf16(acc[e]);
    }
    return pack8(o);
}

/* ---------------------------------------------------------------------- gather_hc_write */

/* One block of 256 threads per row: gathers experts (+ shared arm) into y and updates h[s]
 * directly from registers without re-reading y from HBM. */
template <bool F32W>
__device__ __forceinline__ void gather_hc_write_body(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const uint16_t* __restrict__ sh,
    const uint16_t* __restrict__ sg, uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint64_t ye_ld, uint64_t ew_ld, uint64_t sh_ld, uint64_t sg_ld,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld, int sig) {
    __shared__ int32_t s_i[kHcGatherMaxK];
    __shared__ float   s_w[kHcGatherMaxK];
    __shared__ float   s_inj[8];

    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;

    if (tid < hc) s_inj[tid] = bf16_to_f32(inj[(uint64_t)row * inj_ld + tid]);
    build_slot_table<F32W>(ew, sorted, row, M, top_k, ew_ld, s_i, s_w);

    float gate = 0.0f;
    const uint16_t* __restrict__ sh_row = nullptr;
    if (sh && sg) {
        sh_row = sh + (uint64_t)row * sh_ld;
        const float v0 = bf16_to_f32(sg[(uint64_t)row * sg_ld]);
        gate = sig ? sigmoid(v0) : v0;
    }

    uint16_t* __restrict__ yr = y_out ? (y_out + (uint64_t)row * y_ld) : nullptr;
    uint16_t* __restrict__ hr = h + (uint64_t)row * h_ld;

    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        const uint4 ypk = gather_group8<F32W>(ye, ye_ld, s_i, s_w, top_k, sh_row, gate, q);
        if (yr) *(uint4*)(yr + 8u * q) = ypk;
        float yf[8];
        unpack8(ypk, yf);
        for (uint32_t s = 0; s < hc; ++s) {
            const float p = s_inj[s];
            float hf[8];
            unpack8(*(const uint4*)(hr + (uint64_t)s * n + 8u * q), hf);
            uint16_t b[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                b[e] = f32_to_bf16(__fadd_rn(__fmul_rn(p, yf[e]), hf[e]));
            }
            *(uint4*)(hr + (uint64_t)s * n + 8u * q) = pack8(b);
        }
    }
}

template <bool F32W, class CH>
__global__ __launch_bounds__(kHcThreads) void gather_hc_write_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const uint16_t* __restrict__ sh,
    const uint16_t* __restrict__ sg, uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint64_t ye_ld, uint64_t ew_ld, uint64_t sh_ld, uint64_t sg_ld,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld, int sig) {
    if constexpr (CH::on) r4d_chain_wait();
    gather_hc_write_body<F32W>(ye, ew, sorted, sh, sg, y_out, inj, h, M, n, hc, top_k,
                               ye_ld, ew_ld, sh_ld, sg_ld, y_ld, inj_ld, h_ld, sig);
    if constexpr (CH::on) r4d_chain_done();
}

/* ---------------------------------------------------------------------- gather_hc_write_norm */

/* One block of 256 threads per row: gathers experts (+ shared arm) into LDS s_y, updates each
 * stream s of h in place (storing BF16-rounded h_new to h and LDS s_h), and emits grouped
 * RMSNorm N[row, s, :] into scratch. Dynamic LDS = 2 * n * sizeof(uint16_t). */
template <bool F32W>
__device__ __forceinline__ void gather_hc_write_norm_body(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const uint16_t* __restrict__ sh,
    const uint16_t* __restrict__ sg, uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    const float* __restrict__ w_norm, uint16_t* __restrict__ n_out,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint64_t ye_ld, uint64_t ew_ld, uint64_t sh_ld, uint64_t sg_ld,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld, int sig, float eps, float wadd) {
    extern __shared__ uint4 s_dyn[];
    __shared__ int32_t s_i[kHcGatherMaxK];
    __shared__ float   s_w[kHcGatherMaxK];
    __shared__ float   s_inj[8];
    __shared__ float   s_wave[kHcWaves];

    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t hn  = hc * n;

    uint4* const s_y = s_dyn;
    uint4* const s_h = s_dyn + wpr;

    if (tid < hc) s_inj[tid] = bf16_to_f32(inj[(uint64_t)row * inj_ld + tid]);
    build_slot_table<F32W>(ew, sorted, row, M, top_k, ew_ld, s_i, s_w);

    float gate = 0.0f;
    const uint16_t* __restrict__ sh_row = nullptr;
    if (sh && sg) {
        sh_row = sh + (uint64_t)row * sh_ld;
        const float v0 = bf16_to_f32(sg[(uint64_t)row * sg_ld]);
        gate = sig ? sigmoid(v0) : v0;
    }

    uint16_t* __restrict__ yr = y_out ? (y_out + (uint64_t)row * y_ld) : nullptr;
    for (uint32_t q = tid; q < wpr; q += kHcThreads) {
        const uint4 ypk = gather_group8<F32W>(ye, ye_ld, s_i, s_w, top_k, sh_row, gate, q);
        s_y[q] = ypk;
        if (yr) *(uint4*)(yr + 8u * q) = ypk;
    }
    __syncthreads();

    uint16_t* __restrict__ hr = h + (uint64_t)row * h_ld;
    uint16_t* __restrict__ nr = n_out + (uint64_t)row * hn;

    for (uint32_t s = 0; s < hc; ++s) {
        const float p = s_inj[s];
        uint16_t*    __restrict__ hrs = hr + (uint64_t)s * n;
        const float* __restrict__ wr  = w_norm + (uint64_t)s * n;
        uint16_t*    __restrict__ nrs = nr + (uint64_t)s * n;

        float ss = 0.0f;
        for (uint32_t q = tid; q < wpr; q += kHcThreads) {
            float yf[8], hf[8];
            unpack8(s_y[q], yf);
            unpack8(*(const uint4*)(hrs + 8u * q), hf);
            uint16_t b[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                b[e] = f32_to_bf16(__fadd_rn(__fmul_rn(p, yf[e]), hf[e]));
                const float f = bf16_to_f32(b[e]);
                ss += f * f;
            }
            const uint4 pk = pack8(b);
            *(uint4*)(hrs + 8u * q) = pk;
            s_h[q] = pk;
        }
        ss = block_sum_256(ss, s_wave);
        const float inv = rsqrtf(ss / (float)n + eps);

        const bool w_aligned = (((uintptr_t)wr & 15u) == 0u);
        for (uint32_t q = tid; q < wpr; q += kHcThreads) {
            float f[8], gv[8];
            unpack8(s_h[q], f);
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
            *(uint4*)(nrs + 8u * q) = pack8(b);
        }
        __syncthreads();
    }
}

template <bool F32W, class CH>
__global__ __launch_bounds__(kHcThreads) void gather_hc_write_norm_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const uint16_t* __restrict__ sh,
    const uint16_t* __restrict__ sg, uint16_t* __restrict__ y_out,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    const float* __restrict__ w_norm, uint16_t* __restrict__ n_out,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint64_t ye_ld, uint64_t ew_ld, uint64_t sh_ld, uint64_t sg_ld,
    uint64_t y_ld, uint64_t inj_ld, uint64_t h_ld, int sig, float eps, float wadd) {
    if constexpr (CH::on) r4d_chain_wait();
    gather_hc_write_norm_body<F32W>(ye, ew, sorted, sh, sg, y_out, inj, h, w_norm, n_out,
                                    M, n, hc, top_k, ye_ld, ew_ld, sh_ld, sg_ld, y_ld, inj_ld,
                                    h_ld, sig, eps, wadd);
    if constexpr (CH::on) r4d_chain_done();
}

struct GatherParsed {
    const uint16_t* ye     = nullptr;
    const void*     ew     = nullptr;
    const int32_t*  sorted = nullptr;
    const uint16_t* sh     = nullptr;
    const uint16_t* sg     = nullptr;
    uint16_t*       y      = nullptr;
    const uint16_t* inj    = nullptr;
    uint16_t*       h      = nullptr;
    long long       M = 0, n = 0, hc = 0, top_k = 0;
    long long       ye_ld = 0, ew_ld = 0, sh_ld = 0, sg_ld = 0, y_ld = 0, inj_ld = 0, h_ld = 0;
    bool            f32_w = false;
    int             sig   = 0;
};

int parse_gather_head(const RadArgs* a, bool y_optional, GatherParsed* o) {
    *o = GatherParsed{};
    const RadTensor* ye     = r4d_opt(a, 0);
    const RadTensor* ew     = r4d_opt(a, 1);
    const RadTensor* sorted = r4d_opt(a, 2);
    const RadTensor* sh     = r4d_opt(a, 3);
    const RadTensor* sg     = r4d_opt(a, 4);
    const RadTensor* y      = r4d_opt(a, 5);
    const RadTensor* inj    = r4d_opt(a, 6);
    const RadTensor* h      = r4d_opt(a, 7);

    if (!ye || !ew || !sorted || !inj || !h) return RAD_E_INVAL;
    if (!y_optional && !y) return RAD_E_INVAL;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;

    if (!is_bf16(ye) || !is_bf16(inj) || !is_bf16(h)) return RAD_E_DTYPE;
    if (y && !is_bf16(y)) return RAD_E_DTYPE;
    if (sorted->dtype != RAD_I32) return RAD_E_DTYPE;
    if (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) return RAD_E_DTYPE;
    if (sh && (!is_bf16(sh) || !is_bf16(sg))) return RAD_E_DTYPE;

    const long long n     = r4d_geti_or(a, "n", 0);
    const long long hc    = r4d_geti_or(a, "hc", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8 ||
        top_k < 1 || top_k > (long long)kHcGatherMaxK)
        return RAD_E_SHAPE;

    const char* act = r4d_gets(a, "act");
    int sig = 0;
    if (act && act[0]) {
        if (std::strcmp(act, "sigmoid") == 0) sig = 1;
        else if (std::strcmp(act, "none") == 0) sig = 0;
        else return RAD_E_INVAL;
    }

    long long M = 0, my = 0, mi = 0, mh = 0, mye = 0;
    const long long ew_ld  = r4d_rows_pitch(ew, top_k, &M);
    const long long ye_ld  = r4d_rows_pitch(ye, n, &mye);
    const long long inj_ld = r4d_rows_pitch(inj, hc, &mi);
    const long long h_ld   = r4d_rows_pitch(h, hc * n, &mh);
    if (ew_ld < 0 || ye_ld < 0 || inj_ld < 0 || h_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || M > (long long)kHcMaxRows || mi != M || mh != M || mye < M * top_k)
        return RAD_E_SHAPE;
    if (r4d_numel(sorted) < M * top_k || !r4d_contig(sorted)) return RAD_E_SHAPE;

    long long y_ld = 0;
    if (y) {
        y_ld = r4d_rows_pitch(y, n, &my);
        if (y_ld < 0) return RAD_E_STRIDE;
        if (my != M) return RAD_E_SHAPE;
        if (!vec16_ok(y->data, (uint64_t)y_ld)) return RAD_E_ALIGN;
    }

    long long sh_ld = 0, sg_ld = 0;
    if (sh) {
        long long msh = 0;
        sh_ld = r4d_rows_pitch(sh, n, &msh);
        if (sh_ld < 0) return RAD_E_STRIDE;
        if (msh != M) return RAD_E_SHAPE;
        if (!vec16_ok(sh->data, (uint64_t)sh_ld)) return RAD_E_ALIGN;
        if (sg->rank == 1 && sg->shape[0] == M) {
            sg_ld = sg->stride[0];
        } else if (sg->rank == 2 && sg->shape[0] == M && sg->shape[1] == 1) {
            sg_ld = sg->stride[0];
        } else {
            return RAD_E_SHAPE;
        }
        if (sg_ld < 1) return RAD_E_STRIDE;
    }

    if (!vec16_ok(ye->data, (uint64_t)ye_ld) || !vec16_ok(h->data, (uint64_t)h_ld))
        return RAD_E_ALIGN;

    o->ye     = (const uint16_t*)ye->data;
    o->ew     = ew->data;
    o->sorted = (const int32_t*)sorted->data;
    o->sh     = sh ? (const uint16_t*)sh->data : nullptr;
    o->sg     = sg ? (const uint16_t*)sg->data : nullptr;
    o->y      = y ? (uint16_t*)y->data : nullptr;
    o->inj    = (const uint16_t*)inj->data;
    o->h      = (uint16_t*)h->data;
    o->M      = M;
    o->n      = n;
    o->hc     = hc;
    o->top_k  = top_k;
    o->ye_ld  = ye_ld;
    o->ew_ld  = ew_ld;
    o->sh_ld  = sh_ld;
    o->sg_ld  = sg_ld;
    o->y_ld   = y_ld;
    o->inj_ld = inj_ld;
    o->h_ld   = h_ld;
    o->f32_w  = (ew->dtype == RAD_F32);
    o->sig    = sig;
    return RAD_OK;
}

}  // namespace

/* ---------------------------------------------------------------------- public entry points */

/* hc_write_read (stock v2.6.0 kRadSo_295, 12 operands):
 *   [0] h (INOUT), [1] w, [2] mix_down, [3] mix_up, [4] inject_w?,
 *   [5] x (INOUT: previous block output y on entry, next block input x on exit),
 *   [6] inj?, [7] q?, [8] scale?, [9] rq?, [10] rscale?, [11] inj_prev (IN). */
extern "C" int r4d_rad_hc_write_read(const RadArgs* a, RadStream s) {
    const RadTensor* h        = r4d_opt(a, 0);
    const RadTensor* x_io     = r4d_opt(a, 5);
    const RadTensor* inj_prev = r4d_opt(a, 11);
    if (!h || !x_io || !inj_prev) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(h) || !is_bf16(x_io) || !is_bf16(inj_prev)) return R4D_NO(RAD_E_DTYPE);

    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (n < 8 || n > 16384 || (n % 8) != 0 || hc < 2 || hc > 8) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, mx = 0, mi = 0;
    const long long h_ld   = r4d_rows_pitch(h, hc * n, &M);
    const long long x_ld   = r4d_rows_pitch(x_io, n, &mx);
    const long long inj_ld = r4d_rows_pitch(inj_prev, hc, &mi);
    if (h_ld < 0 || x_ld < 0 || inj_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || M > (long long)kHcMaxRows || mx != M || mi != M) return R4D_NO(RAD_E_SHAPE);
    if (!vec16_ok(x_io->data, (uint64_t)x_ld) || !vec16_ok(h->data, (uint64_t)h_ld))
        return R4D_NO(RAD_E_ALIGN);

    ReadTailArgs t;
    const int rc = parse_read_tail(a, 1, M, n, hc, &t);
    if (rc != RAD_OK) return R4D_NO(rc);

    const uint32_t lds = t.n * (uint32_t)sizeof(uint16_t);
    const dim3 g_wn(t.hc, t.M);
    const int rc1 = t.chain
        ? R4D_EMIT(s, (hc_write_norm_kernel<r4dchain>), g_wn, dim3(kHcThreads), lds,
                   (const uint16_t*)x_io->data, (const uint16_t*)inj_prev->data,
                   (uint16_t*)h->data, t.w_norm, t.n_buf, t.n, t.hc, (uint64_t)x_ld,
                   (uint64_t)inj_ld, (uint64_t)h_ld, t.eps, t.wadd)
        : R4D_EMIT(s, (hc_write_norm_kernel<R4dUnchained>), g_wn, dim3(kHcThreads), lds,
                   (const uint16_t*)x_io->data, (const uint16_t*)inj_prev->data,
                   (uint16_t*)h->data, t.w_norm, t.n_buf, t.n, t.hc, (uint64_t)x_ld,
                   (uint64_t)inj_ld, (uint64_t)h_ld, t.eps, t.wadd);
    if (rc1 != RAD_OK) return rc1;
    return launch_read_tail(t, s);
}

extern "C" int r4d_rad_gather_hc_write(const RadArgs* a, RadStream s) {
    GatherParsed g;
    const int rc = parse_gather_head(a, /*y_optional=*/false, &g);
    if (rc != RAD_OK) return R4D_NO(rc);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const dim3 grid((uint32_t)g.M);
#define EMIT_GW(F_, C_)                                                                           \
    R4D_EMIT(s, (gather_hc_write_kernel<F_, C_>), grid, dim3(kHcThreads), 0,                      \
             g.ye, g.ew, g.sorted, g.sh, g.sg, g.y, g.inj, g.h,                                   \
             (uint32_t)g.M, (uint32_t)g.n, (uint32_t)g.hc, (uint32_t)g.top_k,                     \
             (uint64_t)g.ye_ld, (uint64_t)g.ew_ld, (uint64_t)g.sh_ld, (uint64_t)g.sg_ld,          \
             (uint64_t)g.y_ld, (uint64_t)g.inj_ld, (uint64_t)g.h_ld, g.sig)
    return ch ? (g.f32_w ? EMIT_GW(true, r4dchain) : EMIT_GW(false, r4dchain))
              : (g.f32_w ? EMIT_GW(true, R4dUnchained) : EMIT_GW(false, R4dUnchained));
#undef EMIT_GW
}

extern "C" int r4d_rad_gather_hc_write_read(const RadArgs* a, RadStream s) {
    GatherParsed g;
    const int rc = parse_gather_head(a, /*y_optional=*/true, &g);
    if (rc != RAD_OK) return R4D_NO(rc);

    ReadTailArgs t;
    const int rc_t = parse_read_tail(a, 8, g.M, g.n, g.hc, &t);
    if (rc_t != RAD_OK) return R4D_NO(rc_t);

    /* When y aliases x, skip writing intermediate y in Stage 1 because Stage 3 overwrites x. */
    uint16_t* y_write = (g.y == t.x) ? nullptr : g.y;

    const uint32_t lds = 2u * t.n * (uint32_t)sizeof(uint16_t);
    const dim3 grid(t.M);
#define EMIT_GWN(F_, C_)                                                                          \
    R4D_EMIT(s, (gather_hc_write_norm_kernel<F_, C_>), grid, dim3(kHcThreads), lds,               \
             g.ye, g.ew, g.sorted, g.sh, g.sg, y_write, g.inj, g.h, t.w_norm, t.n_buf,            \
             t.M, t.n, t.hc, (uint32_t)g.top_k,                                                   \
             (uint64_t)g.ye_ld, (uint64_t)g.ew_ld, (uint64_t)g.sh_ld, (uint64_t)g.sg_ld,          \
             (uint64_t)g.y_ld, (uint64_t)g.inj_ld, (uint64_t)g.h_ld, g.sig, t.eps, t.wadd)
    const int rc1 = t.chain
        ? (g.f32_w ? EMIT_GWN(true, r4dchain) : EMIT_GWN(false, r4dchain))
        : (g.f32_w ? EMIT_GWN(true, R4dUnchained) : EMIT_GWN(false, R4dUnchained));
#undef EMIT_GWN
    if (rc1 != RAD_OK) return rc1;
    return launch_read_tail(t, s);
}
