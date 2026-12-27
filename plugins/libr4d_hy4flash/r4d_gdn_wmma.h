// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernels/libr4d/r4d_gdn_wmma.h (v2.13.0).
// R4D: gfx1201 wave32 bf16 WMMA fragment helpers.
#pragma once
#include <hip/hip_runtime.h>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned short f2bf(float f) {
  return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}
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

__device__ __forceinline__ v8bf fragP(const unsigned short* p) {
  const uint2* pw = (const uint2*)p;
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0]; u.w[1] = pw[2];
  return u.f;
}
__device__ __forceinline__ const unsigned short* rowP(const unsigned short* src,
                                                      int pitch, int base, int lane) {
  return src + (base + (lane & 15)) * pitch + 4 * (lane >> 4);
}
__device__ __forceinline__ unsigned rowGo(unsigned rowstride, int row0, int lim,
                                          int lane) {
  int r = row0 + (lane & 15); r = r < lim ? r : lim;
  return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}
__device__ __forceinline__ v8bf fragGo(const unsigned short* base, unsigned off) {
  const uint2* pw = (const uint2*)(base + off);
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0]; u.w[1] = pw[2];
  return u.f;
}
__device__ __forceinline__ v8bf fragO(const char* sb, unsigned off) {
  const uint2* pw = (const uint2*)(sb + off);
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0]; u.w[1] = pw[2];
  return u.f;
}
#define LDSOPAQUE(x) asm("" : "+v"(x))

__device__ __forceinline__ v8bf frag(const unsigned short* src, int pitch,
                                     int base, int kbase, int lane) {
  return fragP(rowP(src, pitch, base, lane) + kbase);
}

__device__ __forceinline__ v8bf fragT(const unsigned short* src, int pitch,
                                      int base, int kbase, int lane) {
  int idx = base + (lane & 15);
  int k0 = kbase + 4 * (lane >> 4);
  union { unsigned short h[8]; v8bf f; } u;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    u.h[e]     = src[(size_t)(k0 + e) * pitch + idx];
    u.h[4 + e] = src[(size_t)(k0 + 8 + e) * pitch + idx];
  }
  return u.f;
}

__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template <int KSTEP>
__device__ __forceinline__ v8f gemm(const unsigned short* A, int Ap, int mt,
                                    const unsigned short* B, int Bp, int nt,
                                    int lane, v8f acc) {
#pragma unroll
  for (int s = 0; s < KSTEP; ++s)
    acc = mma(frag(A, Ap, mt * 16, s * 16, lane), frag(B, Bp, nt * 16, s * 16, lane), acc);
  return acc;
}
