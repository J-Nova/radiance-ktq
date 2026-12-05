// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
// r4d_hc_common.h -- shared BF16 HyperConn device math and tail launcher interface.
//
// Strictly 100% lossless BF16 HyperConn: residual streams h, mixing weights (mix_down, mix_up,
// inject_w), and block inputs/outputs remain BF16 with f32 norm/accum and BF16 rounding of
// updated h[s] before feeding the next read.
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "r4d_args.h"
#include "r4d_common.h"

namespace r4d_hc {

constexpr uint32_t kHcMaxRows    = 32;
constexpr uint32_t kHcGatherMaxK = 64;
constexpr uint32_t kHcThreads    = 256;
constexpr uint32_t kHcWaves      = kHcThreads / 32;

inline int64_t align256(int64_t bytes) {
    return (bytes + 255) & ~int64_t(255);
}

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

inline int64_t scratch_bytes_for(int64_t M, int64_t n, int64_t hc, int64_t lowrank) {
    if (M <= 0 || n <= 0 || hc <= 0 || lowrank <= 0) return 0;
    const int64_t n_bytes   = align256(M * hc * n * (int64_t)sizeof(uint16_t));
    const int64_t mid_bytes = align256(M * lowrank * (int64_t)sizeof(float));
    return n_bytes + mid_bytes;
}

inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_f32(const RadTensor* t)  { return t && t->dtype == RAD_F32; }
inline bool vec16_ok(const void* p, uint64_t pitch_bf16) {
    return (((uintptr_t)p & 15u) == 0u) && ((pitch_bf16 & 7u) == 0u);
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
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

__device__ __forceinline__ float block_sum_256(float v, float* s_wave) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    if (lane == 0u) s_wave[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kHcWaves; ++w) s += s_wave[w];
    return s;
}

/* Parsed & validated read-tail arguments shared by hc_read and all write-read junctions. */
struct ReadTailArgs {
    const float*    w_norm   = nullptr;
    const uint16_t* w_down   = nullptr;
    const uint16_t* w_up     = nullptr;
    const uint16_t* w_inj    = nullptr;
    uint16_t*       x        = nullptr;
    uint16_t*       inj_out  = nullptr;
    void*           q        = nullptr;
    float*          scale    = nullptr;
    void*           rq       = nullptr;
    float*          rscale   = nullptr;
    uint16_t*       n_buf    = nullptr; /* scratch [M, hc * n] bf16 */
    float*          mid_buf  = nullptr; /* scratch [M, lowrank] f32 */
    uint64_t        wd_ld    = 0;
    uint64_t        wu_ld    = 0;
    uint64_t        wi_ld    = 0;
    uint64_t        x_ld     = 0;
    uint64_t        inj_ld   = 0;
    uint64_t        q_ld     = 0;
    uint64_t        s_ld     = 0;
    uint64_t        rq_ld    = 0;
    uint64_t        rs_ld    = 0;
    uint32_t        M        = 0;
    uint32_t        n        = 0;
    uint32_t        hc       = 0;
    uint32_t        lowrank  = 0;
    float           eps      = 1e-6f;
    float           wadd     = 0.0f;
    int             q_mode   = 0; /* 0: none, 1: fp8_e4m3, 2: i8 */
    int             rq_mode  = 0; /* 0: none, 1: fp8_e4m3, 2: i8 */
    bool            chain    = false;
};

/* Parse read-half operands starting at base_opd (w_norm at base_opd + 0). */
int parse_read_tail(const RadArgs* a, int base_opd, long long M, long long n, long long hc,
                    ReadTailArgs* out);

/* Emit Stage 2 (hc_down + optional inject), Stage 3 (hc_up_mix), and optional Stage 4 (quant). */
int launch_read_tail(const ReadTailArgs& t, RadStream s);

}  // namespace r4d_hc
