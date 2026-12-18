// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// r4d_moe_gather_i8g.hip -- Hy4-flash fused MoE gather + rotated int8 quantiser
// (moe_gather_inv_i8g, K-19). Uses the decode 16-slot kernel in r4d_moe_gather.h and
// the wave-per-token prefill kernel below.
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include "r4d_moe_gather.h"

#include <hip/hip_bf16.h>
#include <cstdint>

namespace {

constexpr uint32_t kWave = 32;
using r4d_moegather::kGatherSlots;
using r4d_moegather::kGatherSelfT;
using r4d_moegather::kGatherCols;
using r4d_moegather::gather_kernel16_q8;
using r4d_moegather::r4dchain_moe_gather16_q8;

#define R4D_MOE_CHK() do { hipError_t e_ = hipGetLastError(); \
                           if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

constexpr uint32_t kGatherWideSlots = 16;
constexpr uint32_t kGatherWideCols  = 8;
static_assert(kGatherWideSlots <= kWave, "slot j is read off lane j");

template <uint32_t NW, bool F32W>
__device__ __forceinline__ void gather_wide_i8g_body(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    uint8_t* __restrict__ q8, float* __restrict__ s8,
    uint32_t q_ld, uint32_t s_ld, uint32_t g8) {
    const uint32_t lane = threadIdx.x % kWave;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(threadIdx.x / kWave));
    const uint32_t t = blockIdx.x * NW + wave;
    const uint32_t c = (blockIdx.y * kWave + lane) * kGatherWideCols;
    if (t >= M) return;

    const uint32_t jl = lane < top_k ? lane : 0u;
    const int32_t  il = inv[(size_t)t * top_k + jl];
    const int32_t  wl = F32W ? __builtin_bit_cast(int32_t, ((const float*)ew)[(size_t)t * ew_ld + jl])
                             : (int32_t)((const uint16_t*)ew)[(size_t)t * ew_ld + jl];
    int32_t si[kGatherWideSlots];
    float   sw[kGatherWideSlots];
#pragma unroll
    for (uint32_t j = 0; j < kGatherWideSlots; ++j) {
        si[j] = __builtin_amdgcn_readlane(il, (int)j);
        const int32_t r = __builtin_amdgcn_readlane(wl, (int)j);
        sw[j] = F32W ? __builtin_bit_cast(float, r) : bf16_to_f32((uint16_t)r);
    }
    if (c >= n) return;

    bool  lv[kGatherWideSlots];
    uint4 yv[kGatherWideSlots];
#pragma unroll
    for (uint32_t j = 0; j < kGatherWideSlots; ++j) {
        lv[j] = j < top_k && si[j] >= 0;
        yv[j] = make_uint4(0, 0, 0, 0);
        if (lv[j]) yv[j] = *(const uint4*)(ye + (size_t)si[j] * ye_ld + c);
    }

    float acc[kGatherWideCols];
#pragma unroll
    for (uint32_t q = 0; q < kGatherWideCols; ++q) acc[q] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kGatherWideSlots; ++j) {
        if (lv[j]) {
            const float    wj   = sw[j];
            const uint32_t d[4] = { yv[j].x, yv[j].y, yv[j].z, yv[j].w };
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
                acc[2 * q]     = r4d_moegather::gather_mac<F32W>(
                    wj, bf16_to_f32((uint16_t)(d[q] & 0xFFFFu)), acc[2 * q]);
                acc[2 * q + 1] = r4d_moegather::gather_mac<F32W>(
                    wj, bf16_to_f32((uint16_t)(d[q] >> 16)), acc[2 * q + 1]);
            }
        }
    }

    uint32_t o[4];
#pragma unroll
    for (uint32_t q = 0; q < 4; ++q) {
        const uint16_t lo = f32_to_bf16(acc[2 * q]);
        const uint16_t hi = f32_to_bf16(acc[2 * q + 1]);
        o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    *(uint4*)(y + (size_t)t * y_ld + c) = make_uint4(o[0], o[1], o[2], o[3]);
    r4d_moegather::gather_quant(o, lane, c, g8, q8 + (size_t)t * q_ld + c, s8 + (size_t)t * s_ld);
}

template <uint32_t NW, bool F32W>
__global__ __launch_bounds__(NW * kWave) void gather_wide_i8g_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    uint8_t* __restrict__ q8, float* __restrict__ s8,
    uint32_t q_ld, uint32_t s_ld, uint32_t g8) {
    gather_wide_i8g_body<NW, F32W>(ye, ew, inv, y, M, n, top_k, ye_ld, ew_ld, y_ld,
                                   q8, s8, q_ld, s_ld, g8);
}

template <uint32_t NW, bool F32W>
__global__ __launch_bounds__(NW * kWave) void r4dchain_moe_gather_wide_i8g(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    uint32_t M, uint32_t n, uint32_t top_k, uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld,
    uint8_t* __restrict__ q8, float* __restrict__ s8,
    uint32_t q_ld, uint32_t s_ld, uint32_t g8) {
    r4d_chain_wait();
    gather_wide_i8g_body<NW, F32W>(ye, ew, inv, y, M, n, top_k, ye_ld, ew_ld, y_ld,
                                   q8, s8, q_ld, s_ld, g8);
    r4d_chain_done();
}

static inline int r4d_moe_gather_form(const RadArgs* a) {
    const long long f = r4d_geti_or(a, "form", 0);
    return f < 0 || f > 3 ? -1 : (int)f;
}

}  // namespace

extern "C" int r4d_rad_moe_gather_inv_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* ye     = r4d_opt(a, 0);
    const RadTensor* ew     = r4d_opt(a, 1);
    const RadTensor* sorted = r4d_opt(a, 2);
    const RadTensor* q8     = r4d_opt(a, 3);
    const RadTensor* s8     = r4d_opt(a, 4);
    const RadTensor* Y      = r4d_opt(a, 5);
    if (!ye || !ew || !sorted || !q8 || !s8 || !Y) return R4D_NO(RAD_E_INVAL);
    if (!ye->data || !ew->data || !sorted->data || !q8->data || !s8->data || !Y->data)
        return R4D_NO(RAD_E_INVAL);
    const long long n = r4d_geti_or(a, "n", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (n <= 0 || top_k <= 0) return R4D_NO(RAD_E_SHAPE);
    if (ye->dtype != RAD_BF16 || (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) ||
        Y->dtype != RAD_BF16 || q8->dtype != RAD_I8 || s8->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (sorted->dtype != RAD_I32 || !r4d_contig(sorted)) return R4D_NO(RAD_E_STRIDE);

    const long long g8 = r4d_geti_or(a, "group", 0);
    if (g8 != 128 && g8 != 256) return R4D_NO(RAD_E_UNSUPPORTED);
    if (n % 256 != 0 || n % g8 != 0 || top_k != 16) return R4D_NO(RAD_E_UNSUPPORTED);

    long long M = 0, Te = 0, Mw = 0, Mq = 0, Ms = 0;
    const long long y_ld  = r4d_rows_pitch(Y, n, &M);
    const long long ye_ld = r4d_rows_pitch(ye, n, &Te);
    const long long ew_ld = r4d_rows_pitch(ew, top_k, &Mw);
    const long long q_ld  = r4d_rows_pitch(q8, n, &Mq);
    const long long s_ld  = r4d_rows_pitch(s8, n / g8, &Ms);
    if (y_ld < 0 || M <= 0 || ye_ld < 0 || ew_ld < 0 || Mw < M || q_ld < 0 || s_ld < 0)
        return R4D_NO(RAD_E_STRIDE);
    const long long T = M * top_k;
    if (Te < T || r4d_numel(sorted) < T || Mq < M || Ms < M ||
        r4d_numel(q8) < M * n || r4d_numel(s8) < M * (n / g8))
        return R4D_NO(RAD_E_SHAPE);
    if (q_ld % 8 != 0 || ((uintptr_t)q8->data % 4) != 0 || ((uintptr_t)s8->data % 4) != 0)
        return R4D_NO(RAD_E_STRIDE);

    auto al16 = [](const void* p, long long ld) {
        return ((uintptr_t)p % 16) == 0 && ld % (long long)kGatherWideCols == 0;
    };
    const bool small   = T <= (long long)kGatherSelfT && top_k <= (long long)kGatherSlots;
    const bool wide_ok = !small && top_k <= (long long)kGatherWideSlots &&
                         n % (long long)kGatherWideCols == 0 && al16(ye->data, ye_ld) &&
                         al16(Y->data, y_ld);
    const bool sixteen = top_k == 16 && n % (long long)kGatherCols == 0 &&
                         al16(ye->data, ye_ld) && al16(Y->data, y_ld);
    const int gpin = r4d_moe_gather_form(a);
    if (gpin < 0 || gpin > 3) return R4D_NO(RAD_E_INVAL);
    if (gpin == 1) return R4D_NO(RAD_E_UNSUPPORTED);
    if (gpin == 2 && !wide_ok) return R4D_NO(RAD_E_UNSUPPORTED);
    if (gpin == 3 && !sixteen) return R4D_NO(RAD_E_UNSUPPORTED);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int32_t* inv = (const int32_t*)sorted->data;

    if ((gpin == 0 && wide_ok) || gpin == 2) {
        constexpr uint32_t NW = 8;
        const unsigned gw = (unsigned)((n + kWave * kGatherWideCols - 1) / (kWave * kGatherWideCols));
        const dim3 grid(r4d_cliff_rows((uint32_t)((M + NW - 1) / NW), gw, NW), gw), blk(NW * kWave);
#define R4D_MGW(...)                                                                             \
    R4D_EMIT(s, (__VA_ARGS__), grid, blk, 0,                                                     \
             (const uint16_t*)ye->data, (const void*)ew->data, inv,                              \
             (uint16_t*)Y->data, (uint32_t)M, (uint32_t)n, (uint32_t)top_k,                      \
             (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld,                                   \
             (uint8_t*)q8->data, (float*)s8->data,                                               \
             (uint32_t)q_ld, (uint32_t)s_ld, (uint32_t)g8)
        if (ew->dtype == RAD_F32) {
            return chain ? R4D_MGW(r4dchain_moe_gather_wide_i8g<NW, true>)
                         : R4D_MGW(gather_wide_i8g_kernel<NW, true>);
        }
        return chain ? R4D_MGW(r4dchain_moe_gather_wide_i8g<NW, false>)
                     : R4D_MGW(gather_wide_i8g_kernel<NW, false>);
#undef R4D_MGW
    }

    if (!sixteen) return R4D_NO(RAD_E_UNSUPPORTED);
    const unsigned gy = (unsigned)((n + 256 * kGatherCols - 1) / (256 * kGatherCols));
    const dim3 grid(r4d_cliff_rows((uint32_t)M, gy, 8), gy), blk(256);
#define R4D_MGQ(...)                                                                             \
    R4D_EMIT(s, (__VA_ARGS__), grid, blk, 0,                                                     \
             (const uint16_t*)ye->data, (const void*)ew->data, inv,                              \
             (uint16_t*)Y->data, (uint32_t)M, (uint32_t)n, (uint32_t)top_k,                      \
             (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld,                                   \
             (const int32_t*)nullptr, (uint32_t)T,                                               \
             (const uint16_t*)nullptr, (const uint16_t*)nullptr, 0u, 0u, 0,                      \
             (uint8_t*)q8->data, (float*)s8->data, (uint32_t)q_ld,                               \
             (uint32_t)s_ld, (uint32_t)g8)
    if (ew->dtype == RAD_F32) {
        return chain ? R4D_MGQ(r4dchain_moe_gather16_q8<256, true>)
                     : R4D_MGQ(gather_kernel16_q8<256, true>);
    }
    return chain ? R4D_MGQ(r4dchain_moe_gather16_q8<256>)
                 : R4D_MGQ(gather_kernel16_q8<256>);
#undef R4D_MGQ
}
