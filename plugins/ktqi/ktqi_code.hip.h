/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
// ktqi_code.hip.h -- KTQ-V2 DRAFT: the hashes of a V2 unit (KTQI_V2), their constants, window and byte mask read from the launch's KtqiCodeArg. As scalar
// registers they cost what V1's literals cost, so one kernel a hash kind and rate serves every constant, window and ring (ktqi_code_dev.h).
//   MADW  h = (state a + b) & mask, the state the low `window` bits: one v_bfe, one v_mad_u32_u24, one v_and. The state always lies in the 32 stream bits
//         that end with its run (ktqi_code_unserved), so a longer window takes no other word and no other shift.
//   PKB   h = (u a.lo + S) | (u a.hi + S) << 16: one v_pk_mad_u16; S from the older bytes of two adjacent states: one v_perm for both. A state's older
//         bits are left above it: the product takes the low 16. PKBM the same with the byte mask (exact in int8).
//   MADL, PKBL  a 24-bit window whose oldest state starts above those 32 bits (K 2.75 .. 3, K 4: ktqi_code_wide): that state from both words, no v_bfe
//         (the multiply takes 24 bits). One v_lshr a run more, no load.
//   PKB22  pkb with its second byte at bit 14 (s=8,14, a 22-bit window): S a state from its own two places, one v_lshr and one v_perm a state where PKB
//         takes half a v_perm.
//   N8    t = the window's 4-bit pieces times their weights (one v_dot8), h = t a + b (one v_mad_u32_u24); N8M with the byte mask (exact in int8). The pieces are read where they lie: a
//         state at a multiple of four bits takes shifted weights (a scalar) and no shift of its own; states at the same offset mod 4 share one.
#pragma once
#include "ktqi_code_dev.h"

typedef unsigned short ktqi_us2 __attribute__((ext_vector_type(2)));

template <class T>
static __device__ __forceinline__ T ktqi_karg_read() {
  T q;
  __builtin_memcpy(&q, (const void*)__builtin_amdgcn_kernarg_segment_ptr(), sizeof(T));
  return q;
}

static constexpr bool ktqi_code_long(int CB) { return CB == KTQI_DEV_CB_MADL || CB == KTQI_DEV_CB_PKBL; }
static constexpr bool ktqi_code_mad(int CB) { return CB == KTQI_DEV_CB_MADW || CB == KTQI_DEV_CB_MADL; }

template <int CB>
static __device__ __forceinline__ unsigned ktqi_pkb_hash(const KtqiCodeArg& c, unsigned u, ktqi_us2 s) {
  const unsigned short ul = (unsigned short)u;
  const unsigned h = __builtin_bit_cast(unsigned, (ktqi_us2){ul, ul} * __builtin_bit_cast(ktqi_us2, c.a) + s);
  return CB == KTQI_DEV_CB_PKBM ? h & c.mask : h;
}

template <int CB>
static __device__ __forceinline__ unsigned ktqi_n8_hash(const KtqiCodeArg& c, unsigned w, unsigned weights) {
  const unsigned h = ((unsigned)__builtin_amdgcn_sudot8(false, (int)w, false, (int)weights, 0, false) & 0xFFFFFFu) * (c.a & 0xFFFFFFu) + c.b;
  return CB == KTQI_DEV_CB_N8M ? h & c.mask : h;
}

// A run's four states, oldest first, from lo = the 32 stream bits that end with it: state i ends off_i bits before the end. Their hashes. hi: the bits above lo (MADL, PKBL).
// FIXED: the offsets are the compiler's constants (whole rates).
template <int CB, bool FIXED = false>
static __device__ __forceinline__ void ktqi_code_hash4(const KtqiCodeArg& c, unsigned lo, unsigned hi, unsigned off0, unsigned off1, unsigned off2, unsigned (&h)[4]) {
  if constexpr (CB == KTQI_DEV_CB_N8 || CB == KTQI_DEV_CB_N8M) {
    const unsigned off[4] = {off0, off1, off2, 0u};
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = FIXED ? ktqi_n8_hash<CB>(c, lo >> (off[i] & 3u), c.sel << (off[i] & ~3u)) : ktqi_n8_hash<CB>(c, lo >> off[i], c.sel);
  } else if constexpr (CB == KTQI_DEV_CB_MADL) {
    const unsigned st[4] = {__builtin_amdgcn_alignbit(hi, lo, off0), lo >> off1, lo >> off2, lo};
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = ((st[i] & 0xFFFFFFu) * (c.a & 0xFFFFFFu) + c.b) & c.mask;
  } else if constexpr (CB == KTQI_DEV_CB_MADW) {
    const unsigned st[4] = {__builtin_amdgcn_ubfe(lo, off0, c.window), __builtin_amdgcn_ubfe(lo, off1, c.window), __builtin_amdgcn_ubfe(lo, off2, c.window),
                            __builtin_amdgcn_ubfe(lo, 0u, c.window)};
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = ((st[i] & 0xFFFFFFu) * (c.a & 0xFFFFFFu) + c.b) & c.mask;
  } else {
    const unsigned u0 = CB == KTQI_DEV_CB_PKBL ? __builtin_amdgcn_alignbit(hi, lo, off0) : lo >> off0, u1 = lo >> off1, u2 = lo >> off2, u3 = lo;
    if constexpr (CB == KTQI_DEV_CB_PKB22) {
      const unsigned u[4] = {u0, u1, u2, u3};
#pragma unroll
      for (int i = 0; i < 4; i++) h[i] = ktqi_pkb_hash<CB>(c, u[i], __builtin_bit_cast(ktqi_us2, __builtin_amdgcn_perm(u[i] >> 6, u[i], 0x05010501u)));
      return;
    }
    const ktqi_us2 s01 = __builtin_bit_cast(ktqi_us2, __builtin_amdgcn_perm(u1, u0, c.sel)), s23 = __builtin_bit_cast(ktqi_us2, __builtin_amdgcn_perm(u3, u2, c.sel));
    h[0] = ktqi_pkb_hash<CB>(c, u0, s01.xx);
    h[1] = ktqi_pkb_hash<CB>(c, u1, s01.yy);
    h[2] = ktqi_pkb_hash<CB>(c, u2, s23.xx);
    h[3] = ktqi_pkb_hash<CB>(c, u3, s23.yy);
  }
}

// Two hashes' values S4 - bias as exact fp16 integers: the forms scale their sums by code.step once (DQ), T2's decode here.
static __device__ __forceinline__ unsigned ktqi_code_fin16q(const KtqiCodeArg& c, unsigned h0, unsigned h1) {
  const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));   // fp16(1024 + S4), S4 <= 1020
  return __builtin_bit_cast(unsigned, __builtin_bit_cast(v2h, a) - __builtin_bit_cast(v2h, c.one_bias));
}
template <bool Q>
static __device__ __forceinline__ unsigned ktqi_code_fin16x(const KtqiCodeArg& c, unsigned h0, unsigned h1) {
  const unsigned q = ktqi_code_fin16q(c, h0, h1);
  if constexpr (Q) return q;
  const _Float16 s = (_Float16)c.step;
  return __builtin_bit_cast(unsigned, __builtin_bit_cast(v2h, q) * (v2h){s, s});
}

// Elements 0 .. 3's int8 indices from their hashes, a byte each. MADW: S4 - 126. PKB: S4 / 4 less its bias, rounded; the sums are 10-bit fields at bits 0 and
// 16 with the index in bits 2 .. 9 and 18 .. 25: elements 1 and 3 are rotated in between 0 and 2, then the word goes down by 2 (512 in the start is the sign flip).
template <int CB>
static __device__ __forceinline__ unsigned ktqi_code_pack8(const KtqiCodeArg& c, unsigned h0, unsigned h1, unsigned h2, unsigned h3) {
  if constexpr (ktqi_code_mad(CB)) return ktqi_pack8(sad_hi(h1, sad_lo(h0, 0x00020002u)), sad_hi(h3, sad_lo(h2, 0x00020002u)));
  const unsigned e02 = sad_hi(h2, sad_lo(h0, c.q8)), e13 = sad_hi(h3, sad_lo(h1, c.q8)), r13 = __builtin_amdgcn_alignbyte(e13, e13, 3);
  const unsigned x = (e02 & 0x03FC03FCu) | (r13 & 0xFC03FC03u);
  return __builtin_amdgcn_alignbit(x, x, 2);
}

// The GEMV rows' bias is V1's, 126 a unit of x (one producer serves both): this code's from it. |126 sum| < 2^20, |bias sum| < 2^22, so mod 2^24 is enough.
template <int CB>
static __device__ __forceinline__ int ktqi_code_bias(const KtqiCodeArg& c, int bs126) {
  if constexpr (ktqi_code_mad(CB)) return bs126;
  return (int)__builtin_amdgcn_sbfe((int)(((unsigned)bs126 & 0xFFFFFFu) * (c.bias24 & 0xFFFFFFu)), 0u, 24u);
}

// From here on the unit's kernels and launches take the V2 blocks.
#define KtqiGemm KtqiGemmV2
#define KtqiA8Args KtqiA8ArgsV2
