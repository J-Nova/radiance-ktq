// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_common.h -- shared RDNA 4 (gfx1201) device helpers for libr4d_gemma4. */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

/* f32 <-> bf16 helpers matching stock libr4d / libgeneric bit-for-bit. */
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ float bf16w_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16w_hi(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

/* f32 -> bf16 RTNE keeping NaNs quieted, in the high 16 bits of a 32-bit word. */
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    const uint32_t q = u | 0x400000u;
    return f != f ? q : r;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}

__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}

/* Exchange lane ^ N without the LDS crossbar (row_xmask DPP16 for N < 16, v_permlanex16 for 16).
 * Requires all 32 lanes active (EXEC == 0xFFFFFFFF). */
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

/* Wave32 butterfly reductions matching stock libr4d wave reduction order (16, 8, 4, 2, 1). */
__device__ __forceinline__ float r4d_wave_sum(float v) {
    v += r4d_xor_lane<16>(v);
    v += r4d_xor_lane<8>(v);
    v += r4d_xor_lane<4>(v);
    v += r4d_xor_lane<2>(v);
    v += r4d_xor_lane<1>(v);
    return v;
}

__device__ __forceinline__ float r4d_wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

/* Workgroup barrier scoped to LDS only, avoiding gfx12 global_inv L0/L1 invalidates. */
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* Bit-identical to ktqi rotate128_math(xr, sr, x_f16=false, lane):
 * takes 4 packed BF16 values (uint2 xr) and 4 packed FP16 suh values (uint2 sr) for lane 0..31,
 * computes f16(had128(f16(bf16_to_f32(x) * suh)) * 1/sqrt(128)) across wave32.
 * Requires all 32 lanes active (EXEC == 0xFFFFFFFF). */
__device__ __forceinline__ uint2 r4d_rotate128_bf16_x4(uint2 xr, uint2 sr, int lane) {
    float v[4];
    const uint32_t xs[2] = { xr.x, xr.y };
    const uint32_t ss[2] = { sr.x, sr.y };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint16_t xb = (uint16_t)(xs[q >> 1] >> (16 * (q & 1)));
        const uint16_t sb = (uint16_t)(ss[q >> 1] >> (16 * (q & 1)));
        const float xv = bf16_to_f32(xb);
        v[q] = (float)(_Float16)(xv * (float)__builtin_bit_cast(_Float16, sb));
    }
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
        const float e0 = v[0], e1 = v[1];
        v[0] = e0 + v[2]; v[1] = e1 + v[3]; v[2] = e0 - v[2]; v[3] = e1 - v[3];
    }
#define R4D_G4_FWHT_STAGE(BIT_)                                                                    \
    do {                                                                                           \
        const float sgn = (lane & (BIT_)) ? -1.0f : 1.0f;                                          \
        _Pragma("unroll")                                                                          \
        for (int q = 0; q < 4; ++q) v[q] = fmaf(v[q], sgn, r4d_xor_lane<BIT_>(v[q]));              \
    } while (0)
    R4D_G4_FWHT_STAGE(1);
    R4D_G4_FWHT_STAGE(2);
    R4D_G4_FWHT_STAGE(4);
    R4D_G4_FWHT_STAGE(8);
    R4D_G4_FWHT_STAGE(16);
#undef R4D_G4_FWHT_STAGE
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    _Float16 oh[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) oh[q] = (_Float16)(v[q] * kInvSqrt128);
    uint2 out;
    static_assert(sizeof(oh) == sizeof(out), "4x fp16 == uint2");
    __builtin_memcpy(&out, oh, sizeof(out));
    return out;
}

/* Fixed 256-lane sum-of-squares partition matching stock libr4d / libgeneric bit-for-bit across
 * every workgroup width (256, 512, 1024). */
constexpr uint32_t kR4dSumLanes = 256u;

template <typename T, typename F>
__device__ __forceinline__ float r4d_lanes_sumsq(const T* row, uint32_t n, F f) {
    float ss = 0.0f;
    if (threadIdx.x >= kR4dSumLanes) return ss;
    uint32_t i = threadIdx.x;
    for (; i + 7u * kR4dSumLanes < n; i += 8u * kR4dSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = f(row[i + (uint32_t)k * kR4dSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    for (; i < n; i += kR4dSumLanes) {
        const float v = f(row[i]);
        ss += v * v;
    }
    return ss;
}

/* Step past the RDNA 4 (gfx1201, 64 CUs = 2048 wave slots) full-card cliff window
 * (waves mod 2048 == 0 or > 2016). Matches stock v2.12.0 libr4d/r4d_common.h verbatim. */
constexpr uint32_t kR4dCliffWaves  = 2048u;
constexpr uint32_t kR4dCliffWindow = 32u;

__host__ __device__ __forceinline__ uint32_t r4d_cliff_rows(uint32_t rows, uint32_t per_row,
                                                            uint32_t waves) {
    if ((uint64_t)per_row * waves % kR4dCliffWaves == 0ull) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kR4dCliffWaves;
        if (w != 0ull && w <= kR4dCliffWaves - kR4dCliffWindow) return r;
    }
    return rows;
}
