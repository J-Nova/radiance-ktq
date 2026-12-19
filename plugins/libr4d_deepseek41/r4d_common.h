// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_common.h (v2.10.1), modified for KTQ.
// Shared device helpers for libr4d_deepseek41 on RDNA 4 (gfx12xx).
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

typedef short        v8s __attribute__((ext_vector_type(8)));
typedef float        v8f __attribute__((ext_vector_type(8)));
typedef float        v4f __attribute__((ext_vector_type(4)));
typedef float        v2f __attribute__((ext_vector_type(2)));
typedef unsigned int r4d_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

__device__ __forceinline__ uint32_t bf16_hi_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    return u + 0x7fffu + ((u >> 16) & 1u);
}

__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    const uint32_t q = u | 0x400000u;
    return f != f ? q : r;
}

__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

__device__ __forceinline__ uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}

__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}

__device__ __forceinline__ float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// RNE with quieted NaNs (rad_f32_to_bf16).
__device__ __forceinline__ uint16_t ds_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float ds_round_bf16(float f) {
    return __uint_as_float((uint32_t)ds_bf16_rne(f) << 16);
}

template <int N>
__device__ __forceinline__ uint32_t r4d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "lane xor within wave32");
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

template <int N>
__device__ __forceinline__ unsigned long long r4d_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = r4d_xor_lane_u32<N>((uint32_t)v);
    const uint32_t hi = r4d_xor_lane_u32<N>((uint32_t)(v >> 32));
    return ((unsigned long long)hi << 32) | lo;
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
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "power-of-two group within wave32");
    if constexpr (W >= 32) v = fmaxf(v, r4d_xor_lane<16>(v));
    if constexpr (W >= 16) v = fmaxf(v, r4d_xor_lane<8>(v));
    if constexpr (W >= 8)  v = fmaxf(v, r4d_xor_lane<4>(v));
    if constexpr (W >= 4)  v = fmaxf(v, r4d_xor_lane<2>(v));
    if constexpr (W >= 2)  v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ float r4d_wave_max(float v) { return r4d_xor_max<32>(v); }

__device__ __forceinline__ uint32_t r4d_wave_prefix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, true);
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, true);
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, true);
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, true);
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)x, 15);
    return lane >= 16 ? x + lo : x;
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__host__ __device__ __forceinline__ int r4d_act_threads(int M, int K) {
    if (M <= 32) return 1024;
    const int lim = K >= 8192 ? (1 << 24) : (K >= 4096 ? 120 : 72);
    return M <= lim ? 512 : 256;
}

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

/* Chained launches only at decode/verify heights (matching stock libr4d/r4d_chain.h and
 * kernelcommon/rad_ar_entry.h) so spinning r4d_chain_wait blocks cannot starve a wide prefill
 * predecessor of WGP slots on gfx12xx. */
constexpr long long kR4dChainMaxRows    = 32;
constexpr long long kR4dArChainMaxElems = 64LL * 8192LL;
inline bool r4d_chain_rows_ok(long long rows) { return rows <= kR4dChainMaxRows; }
