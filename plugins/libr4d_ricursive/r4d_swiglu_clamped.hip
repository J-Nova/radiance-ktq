// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
// Derived from StillDeadcode/radiance kernels/libr4d and arch/common (v2.9.0), modified for KTQ.
// r4d_swiglu_clamped.hip -- chained asymmetrically clamped SwiGLU kernel for Ricursive models.
//
// Computes (matching stock libr4d/r4d_glm.hip swiglu_clamped_kernel, -ffp-contract=off):
//   g = fminf(float(gate_up[r, i]), limit)
//   u = fminf(fmaxf(float(gate_up[r, n + i]), -limit), limit)
//   y[r, i] = bf16((g / (1.0f + expf(-g))) * u)
// in FP32 with RTNE rounding. Note: fminf/fmaxf follow IEEE minNum/maxNum semantics (a NaN
// input clamps to limit/-limit), matching stock libr4d/r4d_glm.hip:566-568 verbatim.
// Provides chained (M <= 64) and vectorized 16-byte (vec8) paths so Ricursive MLP layers
// avoid AQL chain breaks on stock Radiance.
#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_plugin.h"
#include "r4d_common.h"
#include "r4d_launch.h"
#include "r4d_chain.h"

namespace {

constexpr uint32_t kSwigluThreads = 256;

__device__ __forceinline__ float swiglu_clamped_elem(float g_in, float u_in, float limit) {
    const float g = fminf(g_in, limit);
    const float u = fminf(fmaxf(u_in, -limit), limit);
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ void swiglu_clamped_body(
    const uint16_t* gu, uint16_t* y, long long gp, long long yp,
    uint32_t M, uint32_t n, uint32_t grid_m, float limit)
{
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t by  = lin / grid_m;
    const uint32_t bx  = lin - by * grid_m;
    const uint32_t i   = by * kSwigluThreads + threadIdx.x;
    if (i >= n) return;
    for (uint32_t r = bx; r < M; r += grid_m) {
        const uint16_t* gu_row = gu + (size_t)r * (size_t)gp;
        uint16_t*       y_row  = y + (size_t)r * (size_t)yp;
        const float out = swiglu_clamped_elem(bf16_to_f32(gu_row[i]), bf16_to_f32(gu_row[n + i]), limit);
        y_row[i] = f32_to_bf16_quiet(out);
    }
}

__device__ __forceinline__ void swiglu_clamped_vec8_body(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, long long gp, long long yp,
    uint32_t M, uint32_t n8, uint32_t grid_m, float limit)
{
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t by  = lin / grid_m;
    const uint32_t bx  = lin - by * grid_m;
    const uint32_t i   = by * kSwigluThreads + threadIdx.x;
    if (i >= n8) return;
    for (uint32_t r = bx; r < M; r += grid_m) {
        const r4d_u32x4* __restrict__ g_row = (const r4d_u32x4*)(gu + (size_t)r * (size_t)gp);
        const r4d_u32x4* __restrict__ u_row = g_row + n8;
        r4d_u32x4*       __restrict__ y_row = (r4d_u32x4*)(y + (size_t)r * (size_t)yp);

        const r4d_u32x4 vg = g_row[i];
        const r4d_u32x4 vu = u_row[i];
        r4d_u32x4 vy;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o0 = swiglu_clamped_elem(bf16w_lo(vg[k]), bf16w_lo(vu[k]), limit);
            const float o1 = swiglu_clamped_elem(bf16w_hi(vg[k]), bf16w_hi(vu[k]), limit);
            vy[k] = bf16x2_rne_nan(o0, o1);
        }
        y_row[i] = vy;
    }
}

__global__ __launch_bounds__(kSwigluThreads) void swiglu_clamped_kernel(
    const uint16_t* gu, uint16_t* y, long long gp, long long yp,
    uint32_t M, uint32_t n, uint32_t grid_m, float limit)
{
    swiglu_clamped_body(gu, y, gp, yp, M, n, grid_m, limit);
}

__global__ __launch_bounds__(kSwigluThreads) void r4dchain_swiglu_clamped(
    const uint16_t* gu, uint16_t* y, long long gp, long long yp,
    uint32_t M, uint32_t n, uint32_t grid_m, float limit)
{
    r4d_chain_wait_vec();
    swiglu_clamped_body(gu, y, gp, yp, M, n, grid_m, limit);
    r4d_chain_done();
}

__global__ __launch_bounds__(kSwigluThreads) void swiglu_clamped_vec8_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, long long gp, long long yp,
    uint32_t M, uint32_t n8, uint32_t grid_m, float limit)
{
    swiglu_clamped_vec8_body(gu, y, gp, yp, M, n8, grid_m, limit);
}

__global__ __launch_bounds__(kSwigluThreads) void r4dchain_swiglu_clamped_vec8(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, long long gp, long long yp,
    uint32_t M, uint32_t n8, uint32_t grid_m, float limit)
{
    r4d_chain_wait_vec();
    swiglu_clamped_vec8_body(gu, y, gp, yp, M, n8, grid_m, limit);
    r4d_chain_done();
}

}  /* namespace */

enum { SC_GATE_UP = 0, SC_Y };

extern "C" int r4d_rad_swiglu_clamped(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* gu = r4d_opt(a, SC_GATE_UP);
    const RadTensor* y  = r4d_opt(a, SC_Y);
    if (!gu || !y) return R4D_NO(RAD_E_INVAL);

    if (gu->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const long long n = r4d_geti_or(a, "n", 0);
    const float limit = (float)rad_args_getf_or(a, "limit", 0.0);
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(limit) || limit <= 0.0f)
        return R4D_NO(RAD_E_SHAPE);
    if (gu->rank != 2 || y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = y->shape[0];
    if (M < 1 || M > INT_MAX || gu->shape[0] != M || gu->shape[1] != 2 * n || y->shape[1] != n)
        return R4D_NO(RAD_E_SHAPE);
    if (gu->stride[1] != 1 || y->stride[1] != 1) return R4D_NO(RAD_E_STRIDE);
    const long long gp = gu->stride[0];
    const long long yp = y->stride[0];
    if (gp < 2 * n || yp < n) return R4D_NO(RAD_E_STRIDE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const uintptr_t gu_lo = reinterpret_cast<uintptr_t>(gu->data);
    const uintptr_t y_lo  = reinterpret_cast<uintptr_t>(y->data);
    size_t gu_elems = 0, y_elems = 0, gu_bytes = 0, y_bytes = 0;
    const bool span_ok =
        !__builtin_mul_overflow((size_t)(M - 1), (size_t)gp, &gu_elems) &&
        !__builtin_add_overflow(gu_elems, (size_t)(2 * n), &gu_elems) &&
        !__builtin_mul_overflow(gu_elems, sizeof(uint16_t), &gu_bytes) &&
        !__builtin_mul_overflow((size_t)(M - 1), (size_t)yp, &y_elems) &&
        !__builtin_add_overflow(y_elems, (size_t)n, &y_elems) &&
        !__builtin_mul_overflow(y_elems, sizeof(uint16_t), &y_bytes);
    const bool disjoint = span_ok &&
                          (gu_lo <= UINTPTR_MAX - gu_bytes) &&
                          (y_lo  <= UINTPTR_MAX - y_bytes) &&
                          (y_lo + y_bytes <= gu_lo || gu_lo + gu_bytes <= y_lo);
    const bool vec8 = (n % 8 == 0) && disjoint &&
                      r4d_aligned(gu->data, 16) && r4d_aligned(y->data, 16) &&
                      (gp % 8 == 0) && (yp % 8 == 0);
    const uint32_t base_m = M < 65535LL ? (uint32_t)M : 65535u;
    if (vec8) {
        const uint32_t n8 = (uint32_t)(n / 8);
        const uint32_t nb = (n8 + kSwigluThreads - 1u) / kSwigluThreads;
        if (nb > 65535u) return R4D_NO(RAD_E_SHAPE);
        uint32_t grid_m = r4d_cliff_rows(base_m, nb, kSwigluThreads / 32u);
        if (grid_m > 65535u) grid_m = 65535u;
        const uint64_t gtot = (uint64_t)grid_m * (uint64_t)nb;
        if (gtot == 0 || gtot > 0x7fffffffULL) return R4D_NO(RAD_E_SHAPE);
        if (chain) {
            R4D_KLAUNCH(r4dchain_swiglu_clamped_vec8,
                        dim3((uint32_t)gtot), dim3(kSwigluThreads), (hipStream_t)s,
                        (const uint16_t*)gu->data, (uint16_t*)y->data, gp, yp,
                        (uint32_t)M, n8, grid_m, limit);
        } else {
            R4D_KLAUNCH(swiglu_clamped_vec8_kernel,
                        dim3((uint32_t)gtot), dim3(kSwigluThreads), (hipStream_t)s,
                        (const uint16_t*)gu->data, (uint16_t*)y->data, gp, yp,
                        (uint32_t)M, n8, grid_m, limit);
        }
    } else {
        const uint32_t nb = ((uint32_t)n + kSwigluThreads - 1u) / kSwigluThreads;
        if (nb > 65535u) return R4D_NO(RAD_E_SHAPE);
        uint32_t grid_m = r4d_cliff_rows(base_m, nb, kSwigluThreads / 32u);
        if (grid_m > 65535u) grid_m = 65535u;
        const uint64_t gtot = (uint64_t)grid_m * (uint64_t)nb;
        if (gtot == 0 || gtot > 0x7fffffffULL) return R4D_NO(RAD_E_SHAPE);
        if (chain) {
            R4D_KLAUNCH(r4dchain_swiglu_clamped,
                        dim3((uint32_t)gtot), dim3(kSwigluThreads), (hipStream_t)s,
                        (const uint16_t*)gu->data, (uint16_t*)y->data, gp, yp,
                        (uint32_t)M, (uint32_t)n, grid_m, limit);
        } else {
            R4D_KLAUNCH(swiglu_clamped_kernel,
                        dim3((uint32_t)gtot), dim3(kSwigluThreads), (hipStream_t)s,
                        (const uint16_t*)gu->data, (uint16_t*)y->data, gp, yp,
                        (uint32_t)M, (uint32_t)n, grid_m, limit);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
