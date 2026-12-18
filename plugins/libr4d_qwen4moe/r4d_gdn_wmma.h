// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// r4d_gdn_wmma.h -- gfx1201 wave32 BF16 WMMA 16x16x16 fragment helpers and BF16 pack helpers.
//
// Fragment layout on gfx1201 (wave32):
//   16-bit A/B : idx = lane % 16, k = 8*(e >> 2) + 4*(lane >> 4) + (e & 3)
//   f32   C/D  : n   = lane % 16, m = 8*(lane >> 4) + e
#pragma once
#include <hip/hip_runtime.h>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));

// Software f32 -> bf16 (round-half-away, matching stock libr4d HyperConn arithmetic).
__device__ __forceinline__ unsigned short f2bf(float f) {
    return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}

// Pack two floats into one dword of bf16 in 3 instructions (2 adds + v_perm_b32).
__device__ __forceinline__ unsigned f2bf2(float a, float b) {
    unsigned ua = __builtin_bit_cast(unsigned, a) + 0x8000u;
    unsigned ub = __builtin_bit_cast(unsigned, b) + 0x8000u;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

__device__ __forceinline__ uint2 f2bf4(float a, float b, float c, float d) {
    return make_uint2(f2bf2(a, b), f2bf2(c, d));
}

__device__ __forceinline__ float bf2f(unsigned short h) {
    return __builtin_bit_cast(float, (unsigned)h << 16);
}

// K-contiguous fragment from a row pointer already advanced to this lane's row and half-K.
__device__ __forceinline__ v8bf fragP(const unsigned short* p) {
    const uint2* pw = (const uint2*)p;
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0];
    u.w[1] = pw[2];
    return u.f;
}

// Row pointer for LDS fragment: `pitch` in elements.
__device__ __forceinline__ const unsigned short* rowP(const unsigned short* src,
                                                      int pitch, int base, int lane) {
    return src + (base + (lane & 15)) * pitch + 4 * (lane >> 4);
}

// K-contiguous fragment: src[idx][k], row pitch `pitch` (in elements).
__device__ __forceinline__ v8bf frag(const unsigned short* src, int pitch,
                                     int base, int kbase, int lane) {
    return fragP(rowP(src, pitch, base, lane) + kbase);
}

__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// C[mt*16 .. ][nt*16 .. ] += A[M][KA] @ B[N][KA]^T over KSTEP 16-wide steps.
template <int KSTEP>
__device__ __forceinline__ v8f gemm(const unsigned short* A, int Ap, int mt,
                                    const unsigned short* B, int Bp, int nt,
                                    int lane, v8f acc) {
#pragma unroll
    for (int s = 0; s < KSTEP; ++s)
        acc = mma(frag(A, Ap, mt * 16, s * 16, lane), frag(B, Bp, nt * 16, s * 16, lane), acc);
    return acc;
}
