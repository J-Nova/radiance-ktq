// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// r4d_hc_common.h -- shared BF16 HyperConn constants, helpers, and read-tail dispatch interface.
//
// Strictly 100% lossless BF16 HyperConn: residual streams h, mixing weights (mix_down, mix_up,
// inject_w), and block inputs/outputs remain BF16 with f32 norm/accum and BF16 rounding of
// updated h[s] before feeding the next read.
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "r4d_args.h"
#include "r4d_common.h"

namespace r4d_hc {

constexpr uint32_t kHcMaxRows    = 64;
constexpr uint32_t kHcGatherMaxK = 64;
constexpr uint32_t kHcThreads    = 256;
constexpr uint32_t kHcWaves      = kHcThreads / 32;

/* Read upper bound of integer or range parameter (handles RAD_P_RANGE in RadScratchFn). */
inline long long param_hi(const RadArgs* a, const char* k, long long dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_INT)   return a->p[i].ival;
        if (a->p[i].kind == RAD_P_RANGE) return a->p[i].ihi;
    }
    return dflt;
}

inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_f32(const RadTensor* t)  { return t && t->dtype == RAD_F32; }
__host__ __device__ inline bool vec16_ok(const void* p, uint64_t pitch_bf16) {
    return (((uintptr_t)p & 15u) == 0u) && ((pitch_bf16 & 7u) == 0u);
}
__host__ __device__ inline bool vec16_f32_ok(const void* p, uint64_t pitch_f32) {
    return (((uintptr_t)p & 15u) == 0u) && ((pitch_f32 & 3u) == 0u);
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ void unpack8(const uint4 v, float (&f)[8]) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        f[2 * k]     = __uint_as_float(w[k] << 16);
        f[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 pack8(const uint16_t (&b)[8]) {
    return make_uint4((uint32_t)b[0] | ((uint32_t)b[1] << 16),
                      (uint32_t)b[2] | ((uint32_t)b[3] << 16),
                      (uint32_t)b[4] | ((uint32_t)b[5] << 16),
                      (uint32_t)b[6] | ((uint32_t)b[7] << 16));
}

/* Execute 100% lossless BF16 HyperConn read (M <= 64, chained or unchained) on tensor `h` with
 * read-tail operands starting at `base_opd` (w at base_opd + 0, mix_down at +1, mix_up at +2,
 * inject_w? at +3, x at +4, inj? at +5, q? at +6, scale? at +7, rq? at +8, rscale? at +9).
 * When `injp` is non-null, `x` holds the previous block's output `y` on entry and hc_write is
 * fused (2-launch aw path at M <= 8 when non-aliasing, else hc_write + fast 2-launch hc_read). */
int hc_read_bf16_exec(const RadArgs* a, int base_opd, const RadTensor* h,
                      const RadTensor* injp, RadStream s);

/* Shared 2-rank exact-wire AR instance state initialized by r4d_rad_q4_ar[_host]_init in
 * r4d_ar_hc_junction.hip and reused by both BF16 and F32 AR HyperConn junctions. */
constexpr int kQ4ArMaxBlocks = 64; /* covers M <= 64 */

struct Q4ArInst {
    int       rank = 0, world = 2, host = 0;
    long long group = 0;
    long      my_scratch = 0, my_flags = 0, my_seq = 0, my_stage = 0;
    long      peer_scratch = 0, peer_flags = 0;
    long      slot_bytes = 0, slot16 = 0, max_numel = 0;
    int       max_blocks = kQ4ArMaxBlocks;
};

/* Execute f32-residual HyperConn read (any M, chained or unchained) on f32 tensor `h` with
 * read-tail operands starting at `base_opd` (w at +0, mix_down at +1, mix_up at +2,
 * inject_w? at +3, bf16 x at +4, f32 inj? at +5, q? at +6, scale? at +7, rq? at +8, rscale? at +9).
 * When `injp` (f32) is non-null, `x` holds the previous block's bf16 output `y` on entry and
 * hc_write_f32 is fused (2-launch aw path at M <= 8 when non-aliasing, else hc_write_f32 + read). */
int hc_read_f32_exec(const RadArgs* a, int base_opd, const RadTensor* h,
                     const RadTensor* injp, RadStream s);

}  // namespace r4d_hc
