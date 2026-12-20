// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_common.h -- shared RDNA 4 (gfx1201) device helpers for libr4d_bailing. */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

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

template <int N>
__device__ __forceinline__ unsigned long long r4d_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = r4d_xor_lane_u32<N>((uint32_t)v);
    const uint32_t hi = r4d_xor_lane_u32<N>((uint32_t)(v >> 32));
    return ((unsigned long long)hi << 32) | lo;
}

/* Inclusive wave32 prefix sum in VALU DPP registers (row_shr 1, 2, 4, 8 + readlane(15)).
 * Requires all 32 lanes active (EXEC == 0xFFFFFFFF). */
__device__ __forceinline__ uint32_t r4d_wave_prefix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, true);   /* row_shr:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, true);   /* row_shr:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, true);   /* row_shr:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, true);   /* row_shr:8 */
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)x, 15);
    return lane >= 16 ? x + lo : x;
}

/* Workgroup barrier scoped to LDS only, avoiding gfx12 global_inv L0/L1 invalidates. */
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
