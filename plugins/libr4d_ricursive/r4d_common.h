// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernels/libr4d and arch/common (v2.9.0), modified for KTQ.
// Shared RDNA 4 device helpers for libr4d_ricursive.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

/* 16-byte vector staging register promoted to VGPRs. */
typedef unsigned int r4d_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

/* f32 -> bf16 RTNE keeping NaNs quieted. */
__device__ __forceinline__ uint16_t f32_to_bf16_quiet(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* f32 -> bf16 RTNE keeping NaNs quieted, in the high 16 bits of a 32-bit word. */
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u), q = u | 0x400000u;
    return f != f ? q : r;
}

__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}

__device__ __forceinline__ float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

/* Wave32 lane XOR using DPP16 ROW_XMASK for N < 16 and v_permlanex16 for N = 16 (avoids LDS
 * ds_bpermute round trips). Callers must have all 32 lanes active. */
template <int N>
__device__ __forceinline__ uint32_t r4d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "a lane xor within the wave");
    if constexpr (N < 16)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x160 | N, 0xf, 0xf, true);
    else
        return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u,
                                                      false, false);
}

template <int N>
__device__ __forceinline__ float r4d_xor_lane(float v) {
    return __uint_as_float(r4d_xor_lane_u32<N>(__float_as_uint(v)));
}

__device__ __forceinline__ float swap16(float x) { return r4d_xor_lane<16>(x); }

template <int CTRL>
__device__ __forceinline__ float r4d_dpp_xor_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

__device__ __forceinline__ float r4d_wave_sum(float v) {
    v += swap16(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x161>(v);
    return v;
}

template <int W>
__device__ __forceinline__ float r4d_xor_max(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v = __builtin_fmaxf(v, r4d_xor_lane<16>(v));
    if constexpr (W >= 16) v = __builtin_fmaxf(v, r4d_xor_lane<8>(v));
    if constexpr (W >= 8)  v = __builtin_fmaxf(v, r4d_xor_lane<4>(v));
    if constexpr (W >= 4)  v = __builtin_fmaxf(v, r4d_xor_lane<2>(v));
    if constexpr (W >= 2)  v = __builtin_fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ float r4d_wave_max(float v) { return r4d_xor_max<32>(v); }

/* Workgroup barrier scoped to LDS only, avoiding gfx12 global_inv L0/L1 invalidates. */
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* Workgroup width selection for row-wise activation/norm kernels (matches libr4d). */
__host__ __device__ __forceinline__ int r4d_act_threads(int M, int K) {
    if (M <= 32) return 1024;
    const int lim = K >= 8192 ? (1 << 24) : (K >= 4096 ? 120 : 72);
    return M <= lim ? 512 : 256;
}

/* Canonical 256-lane sum-of-squares partition matching stock libr4d rmsnorm / add_rmsnorm. */
constexpr uint32_t kR4dSumLanes = 256;

template <typename T, typename F>
__device__ __forceinline__ float r4d_lanes_sumsq(const T* row, uint32_t n, F f) {
    float ss = 0.0f;
    if (threadIdx.x >= kR4dSumLanes) return ss;
    uint32_t i = threadIdx.x;
    for (; i + 7 * kR4dSumLanes < n; i += 8 * kR4dSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = f(row[i + k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    for (; i < n; i += kR4dSumLanes) { const float v = f(row[i]); ss += v * v; }
    return ss;
}

/* Pad row grids out of the R9700 (64 CUs x 2 SIMDs x 16 = 2048 waves) full-card residency cliff. */
constexpr uint32_t kR4dCliffWaves  = 2048;
constexpr uint32_t kR4dCliffWindow = 32;
__host__ __device__ __forceinline__ uint32_t r4d_cliff_rows(uint32_t rows, uint32_t per_row,
                                                            uint32_t waves) {
    if ((uint64_t)per_row * waves % kR4dCliffWaves == 0) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kR4dCliffWaves;
        if (w != 0 && w <= kR4dCliffWaves - kR4dCliffWindow) return r;
    }
    return rows;
}
