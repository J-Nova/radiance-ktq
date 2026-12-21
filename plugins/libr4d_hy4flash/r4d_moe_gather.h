// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// r4d_moe_gather.h -- decode 16-slot kernel and rotated i8g quant epilogue for moe_gather_inv_i8g.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#include "r4d_common.h"
#include "r4d_fwht.h"
#include "r4d_chain.h"

namespace r4d_moegather {
namespace {

constexpr uint32_t kGatherSlots = 64;
constexpr uint32_t kGatherSelfT = 512;
constexpr uint32_t kGatherCols  = 8;

template <bool F32>
__device__ float gather_weight(const void* ew, size_t i) {
    if constexpr (F32) return ((const float*)ew)[i];
    else return bf16_to_f32(((const uint16_t*)ew)[i]);
}

template <bool F32>
__device__ __forceinline__ float gather_mac(float wj, float x, float acc) {
    if constexpr (F32) return fmaf(wj, x, acc);
    else return acc + wj * x;
}

// Quantizing epilogue for moe_gather_inv_i8g: 128-wide FWHT over 16 lanes (8 cols/lane),
// per-g8 (128 or 256) absmax scale amax / 127, and round-to-nearest int8 codes.
__device__ __forceinline__ void gather_quant(const uint32_t o[4], uint32_t lane, uint32_t c,
                                             uint32_t g8, uint8_t* __restrict__ q,
                                             float* __restrict__ s) {
    float v[kGatherCols];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        v[2 * i]     = bf16_to_f32((uint16_t)(o[i] & 0xFFFFu));
        v[2 * i + 1] = bf16_to_f32((uint16_t)(o[i] >> 16));
    }
    r4d_fwht_part<8, 16>(v, (int)lane);
    float m = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kGatherCols; ++j) m = fmaxf(m, fabsf(v[j]));
    const bool wide = g8 > 128;
    m = wide ? r4d_wave_max(m) : r4d_xor_max<16>(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    if ((lane & (wide ? 31u : 15u)) == 0) s[c / g8] = sc;
    const float inv = 1.0f / sc;
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        uint32_t b = 0;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const int code = (int)rintf(fminf(fmaxf(v[4 * i + j] * inv, -127.0f), 127.0f));
            b |= ((uint32_t)code & 0xFFu) << (8 * j);
        }
        *(uint32_t*)(q + 4 * i) = b;
    }
}

#define R4D_MGQ_PARAMS                                                                           \
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,                                \
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y, uint32_t M, uint32_t n,           \
    uint32_t ye_ld, uint32_t ew_ld, uint32_t y_ld, uint8_t* __restrict__ q8,                     \
    float* __restrict__ s8, uint32_t q_ld, uint32_t s_ld, uint32_t g8
#define R4D_MGQ_ARGS                                                                             \
    ye, ew, inv, y, M, n, ye_ld, ew_ld, y_ld, q8, s8, q_ld, s_ld, g8

template <uint32_t NTHR, bool F32>
__device__ __forceinline__ void gather_body16_q8(R4D_MGQ_PARAMS, int32_t* s_i, float* s_w) {
    constexpr uint32_t kTopK = 16;
    const uint32_t t = blockIdx.x;
    if (t >= M) return;

    for (uint32_t j = threadIdx.x; j < kTopK; j += NTHR) {
        s_i[j] = inv[t * kTopK + j];
        s_w[j] = gather_weight<F32>(ew, (size_t)t * ew_ld + j);
    }
    __syncthreads();

    const uint32_t ng = n / kGatherCols;
    for (uint32_t g = blockIdx.y * NTHR + threadIdx.x; g < ng; g += NTHR * gridDim.y) {
        const uint32_t c = g * kGatherCols;
        bool  lv[kTopK];
        float wj[kTopK];
        uint4 yv[kTopK];
#pragma unroll
        for (uint32_t j = 0; j < kTopK; ++j) {
            const int32_t i = s_i[j];
            lv[j] = i >= 0;
            wj[j] = s_w[j];
            yv[j] = make_uint4(0, 0, 0, 0);
            if (lv[j]) yv[j] = *(const uint4*)(ye + (size_t)i * ye_ld + c);
        }
        float acc[kGatherCols];
#pragma unroll
        for (uint32_t q = 0; q < kGatherCols; ++q) acc[q] = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < kTopK; ++j) {
            if (!lv[j]) continue;
            const uint32_t d[4] = { yv[j].x, yv[j].y, yv[j].z, yv[j].w };
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
                acc[2 * q]     = gather_mac<F32>(wj[j], bf16_to_f32((uint16_t)(d[q] & 0xFFFFu)),
                                                 acc[2 * q]);
                acc[2 * q + 1] = gather_mac<F32>(wj[j], bf16_to_f32((uint16_t)(d[q] >> 16)),
                                                 acc[2 * q + 1]);
            }
        }
        uint32_t o[4];
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
            const uint16_t lo = f32_to_bf16(acc[2 * q]), hi = f32_to_bf16(acc[2 * q + 1]);
            o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        *(uint4*)(y + (size_t)t * y_ld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        gather_quant(o, threadIdx.x & 31u, c, g8, q8 + (size_t)t * q_ld + c,
                     s8 + (size_t)t * s_ld);
    }
}

template <uint32_t NTHR, bool F32 = false>
__global__ __launch_bounds__(NTHR) void gather_kernel16_q8(R4D_MGQ_PARAMS) {
    __shared__ int32_t s_i[16];
    __shared__ float   s_w[16];
    gather_body16_q8<NTHR, F32>(R4D_MGQ_ARGS, s_i, s_w);
}

template <uint32_t NTHR, bool F32 = false>
__global__ __launch_bounds__(NTHR) void r4dchain_moe_gather16_q8(R4D_MGQ_PARAMS) {
    __shared__ int32_t s_i[16];
    __shared__ float   s_w[16];
    r4d_chain_wait();
    gather_body16_q8<NTHR, F32>(R4D_MGQ_ARGS, s_i, s_w);
    r4d_chain_done();
}

#undef R4D_MGQ_ARGS
#undef R4D_MGQ_PARAMS

}  // namespace
}  // namespace r4d_moegather
