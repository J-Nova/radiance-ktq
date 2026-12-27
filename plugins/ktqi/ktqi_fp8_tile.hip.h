/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
// ktqi_fp8_tile.hip.h -- RDNA 4 (gfx1201) native FP8 (E4M3) 16x16x16 WMMA prefill tile for KTQ.
// Shares the 128x128 8-wave (4x2) / 64x128 4-wave (4x1) block geometry, double-buffered LDS activation
// staging, raster grouping, and 128-point output Hadamard epilogue of ktqi_8a8.hip.h, using
// v_wmma_f32_16x16x16_fp8_fp8 and folding per-(token, 128-K) activation scale * per-(row, 128-K) weight
// scale once per 128-K block.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace ktqi_fp8_tile {

typedef int   i2v __attribute__((ext_vector_type(2)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef int   i8v __attribute__((ext_vector_type(8)));
typedef float f4v __attribute__((ext_vector_type(4)));

constexpr uint32_t kWave = 32, kBlock = 128, kK = 16;
enum { kSuperK = 64, kTileBytes = 1024, kLaneBytes = 32 };

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ f8v mma_fp8(i2v a, i2v b, f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ f8v mma_i8(i2v a, i2v b, f8v c) {
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                       true, a, true, b, __builtin_bit_cast(i8v, c), false));
}

__device__ __forceinline__ uint32_t frag_c(uint32_t lane) { return lane & 15u; }
__device__ __forceinline__ uint32_t frag_k0(uint32_t lane) { return (lane >> 4) * 8u; }
__device__ __forceinline__ uint32_t acc_row(uint32_t lane, uint32_t j) { return (lane >> 4) * 8u + j; }

__device__ __forceinline__ f8v acc_zero() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

constexpr float kI8BiasF = 12582912.0f; /* 1.5 * 2^23 (0x4B400000): exact int32 -> f32 bias for |sum| < 2^22 */
__device__ __forceinline__ f8v acc_i8_bias() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = kI8BiasF;
    return z;
}

template <uint32_t FK>
__device__ __forceinline__ constexpr uint32_t lds_pitch() { return FK + 8u; }

template <uint32_t FK>
__device__ __forceinline__ i2v frag(const uint8_t* __restrict__ lds, uint32_t row0, uint32_t k0, uint32_t lane) {
    const uint32_t row = row0 + frag_c(lane);
    const uint32_t k = k0 + frag_k0(lane);
    const uint2 v = *(const uint2*)(lds + (size_t)row * lds_pitch<FK>() + k);
    i2v f;
    f[0] = (int)v.x;
    f[1] = (int)v.y;
    return f;
}

struct Stage8 { uint4 v, w; };

__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint2 g[4] = { make_uint2(s.v.x, s.v.y), make_uint2(s.v.z, s.v.w),
                         make_uint2(s.w.x, s.w.y), make_uint2(s.w.z, s.w.w) };
    i2v f;
    f[0] = (int)g[t].x;
    f[1] = (int)g[t].y;
    return f;
}

typedef uint32_t u4v __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(1))) u4v* gu4v;

__device__ __forceinline__ Stage8 stage8_load(const uint8_t* __restrict__ src, bool live) {
    Stage8 r;
    r.v = make_uint4(0, 0, 0, 0);
    r.w = make_uint4(0, 0, 0, 0);
#ifdef __HIP_DEVICE_COMPILE__
    if (live) {
        const gu4v p = (gu4v)src;
        const u4v a = p[0];
        const u4v b = p[1];
        r.v = make_uint4(a[0], a[1], a[2], a[3]);
        r.w = make_uint4(b[0], b[1], b[2], b[3]);
    }
#else
    (void)src;
    (void)live;
#endif
    return r;
}

template <uint32_t FK>
__device__ __forceinline__ void stage8_store(uint8_t* __restrict__ lds, uint32_t row, uint32_t k0, Stage8 r) {
    const uint4 v = r.v, w = r.w;
    const uint2 gr[4] = { make_uint2(v.x, v.y), make_uint2(v.z, v.w), make_uint2(w.x, w.y), make_uint2(w.z, w.w) };
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t k = k0 + i * 8;
        *(uint2*)(lds + (size_t)row * lds_pitch<FK>() + k) = gr[i];
    }
}

__device__ __forceinline__ uint32_t bf16_hi_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return u | 0x00400000u;
    return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ uint32_t bf16x2_rne(float lo, float hi) {
    return __builtin_amdgcn_perm(bf16_hi_rne(hi), bf16_hi_rne(lo), 0x07060302u);
}

__device__ __forceinline__ float x16(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v),
                                                                  0x76543210, (int)0xFEDCBA98, false, false));
}

constexpr uint32_t kPTW = 2, kPTA = 4, kPWW = 4, kPWA = 2;
constexpr uint32_t kPBN = kPWW * kPTW * 16, kPBM = kPWA * kPTA * 16;
constexpr uint32_t kPWaves = kPWW * kPWA;
constexpr uint32_t kPFK = 64;
static_assert(kPBN == kBlock, "a block's weight rows are one 128-point output Hadamard block");
constexpr uint32_t kGroupM = 8;

constexpr uint32_t kCliffWaves = 2048u;
constexpr uint32_t kCliffWindow = 32u;
static __host__ __device__ __forceinline__ uint32_t cliff_rows(uint32_t rows, uint32_t per_row, uint32_t waves) {
    if (rows == 0u || (uint64_t)per_row * waves % kCliffWaves == 0u) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kCliffWaves;
        if (w != 0u && w <= kCliffWaves - kCliffWindow) return r;
    }
    return rows;
}

struct Tile {
    const uint8_t* A;    // fp8_e4m3 | i8 [mats][M][K] (or producer-packed AQ rows)
    const float* Sa;     // f32 [mats][M][K / 128] (or producer-packed AQ scales)
    const uint8_t* W;    // chunk fp8_e4m3 | i8 plane [nc/16][K/64][1024]
    const float* Ws;     // chunk f32 weight scales [K / 128][nc]
    const uint16_t* svh; // f16 [N]
    void* y;             // [M][y_pitch]
    uint64_t a_ld, a_ms, sa_ld, sa_ms;
    uint32_t M, K, N;
    uint32_t c0, nc;
    uint32_t gn;
    uint32_t mats;
    uint32_t y_pitch;
    uint32_t y_dt;       // 0 bf16, 1 f32, 2 f16
    float C;             // 1 / sqrt(128)
};

__device__ __forceinline__ void ktq_load_sv(const uint16_t* svh, uint32_t n, float (&sv)[8]) {
    const uint4 s = *(const uint4*)(svh + n);
    const uint32_t w[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        sv[2 * q] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] & 0xFFFFu));
        sv[2 * q + 1] = (float)__builtin_bit_cast(_Float16, (uint16_t)(w[q] >> 16));
    }
}

__device__ __forceinline__ void ktq_store_sv(const Tile& p, uint32_t m, uint32_t n,
                                             const float (&sv)[8], const float (&r)[8]) {
    float o[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) o[t] = (r[t] * p.C) * sv[t];
    if (p.y_dt == 1) {
        float* const d = (float*)p.y + (size_t)m * p.y_pitch + n;
        *(f4v*)d = (f4v){ o[0], o[1], o[2], o[3] };
        *(f4v*)(d + 4) = (f4v){ o[4], o[5], o[6], o[7] };
    } else if (p.y_dt == 2) {
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
            w[q] = (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)o[2 * q]) |
                   (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)o[2 * q + 1]) << 16;
        *(uint4*)((uint16_t*)p.y + (size_t)m * p.y_pitch + n) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
        *(uint4*)((uint16_t*)p.y + (size_t)m * p.y_pitch + n) =
            make_uint4(bf16x2_rne(o[0], o[1]), bf16x2_rne(o[2], o[3]), bf16x2_rne(o[4], o[5]), bf16x2_rne(o[6], o[7]));
    }
}

__device__ __forceinline__ void raster(uint32_t bx, uint32_t by, uint32_t& bm, uint32_t& bn, uint32_t gn) {
    bm = bx;
    bn = by;
    if (gridDim.x > kGroupM) {
        const uint32_t per = kGroupM * gn;
        const uint32_t lin = by * gridDim.x + bx;
        const uint32_t first = (lin / per) * kGroupM, r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kGroupM);
        bm = first + r % gm;
        bn = r / gm;
    }
    bm = __builtin_amdgcn_readfirstlane(bm);
    bn = __builtin_amdgcn_readfirstlane(bn);
}

template <uint32_t PWA = kPWA, bool I8 = false>
__device__ __forceinline__ void ktq_fp8_body_at(const Tile& p, uint32_t bm, uint32_t bn) {
    constexpr uint32_t kPBM_ = PWA * kPTA * 16u;
    constexpr uint32_t kPWaves_ = kPWW * PWA;
    constexpr uint32_t P = lds_pitch<kPFK>();
    static_assert(kPBM_ * 2u == kPWaves_ * kWave, "two threads stage an activation row");
    __shared__ __attribute__((aligned(16))) uint8_t s_a[2][kPBM_ * P];
    __shared__ float s_as[2][kPBM_];
    __shared__ __attribute__((aligned(16))) float s_ws[2][kPBN];
    static_assert(kPWaves_ * kPTW * kWave * 8u * 4u <= sizeof(s_a), "the epilogue's exchange in the staging LDS");

    const uint32_t tid = threadIdx.x, lane = tid % kWave;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t ww = wave % kPWW, wa = wave / kPWW;
    const uint32_t M = p.M, K = p.K, nc = p.nc;
    const uint32_t m0 = bm * kPBM_, n0 = bn * kPBN, nabs = p.c0 + n0;
    if (m0 >= M) return;
    const uint32_t ksuper = K / kSuperK, nkb = K / kBlock;
    const uint32_t mat = (p.mats == 2u && nabs >= p.N / 2u) ? 1u : 0u;
    const uint8_t* const A = p.A + (size_t)mat * p.a_ms;
    const float* const Sa = p.Sa + (size_t)mat * p.sa_ms;

    const uint32_t sr = tid / 2u, sc = (tid % 2u) * 32u;
    const uint32_t a_ld32 = (uint32_t)p.a_ld, sa_ld32 = (uint32_t)p.sa_ld;
    const uint8_t* const a_blk = A + (size_t)m0 * p.a_ld;
    const uint8_t* const asrc = a_blk + (min(m0 + sr, M - 1u) - m0) * a_ld32 + sc;
    const float* const s_blk = Sa + (size_t)m0 * p.sa_ld;
    const float* const ssrc = s_blk + (min(m0 + (tid < kPBM_ ? tid : 0u), M - 1u) - m0) * sa_ld32;
    const float* const wssrc = p.Ws + n0 + (tid < kPBN ? tid : 0u);
    const uint32_t wt0 = n0 / 16u + ww * kPTW;
    const uint8_t* const wsrc = p.W + (size_t)wt0 * ksuper * kTileBytes + lane * kLaneBytes;
    const uint32_t arow = wa * kPTA * 16u;

    f8v raw[kPTW][kPTA], out[kPTW][kPTA];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) {
            out[i][j] = acc_zero();
            raw[i][j] = acc_zero();
        }

    Stage8 pa = stage8_load(asrc, true);
    Stage8 w0[kPTW], w1[kPTW];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i) w0[i] = stage8_load(wsrc + (size_t)i * ksuper * kTileBytes, true);
    float scn = 0.0f;
    if (tid < kPBM_) {
        s_as[0][tid] = ssrc[0];
        scn = ssrc[min(1u, nkb - 1u)];
    }
    float wsn = 0.0f;
    if (tid < kPBN) {
        s_ws[0][tid] = wssrc[0];
        wsn = wssrc[(size_t)min(1u, nkb - 1u) * nc];
    }

    auto tile = [&](uint32_t kb, uint32_t half, Stage8 (&cur)[kPTW], Stage8 (&nxt)[kPTW]) {
        stage8_store<kPFK>(s_a[half], sr, sc, pa);
        if (half == 1u) {
            if (tid < kPBM_) s_as[(kb + 1u) % 2u][tid] = scn;
            if (tid < kPBN) s_ws[(kb + 1u) % 2u][tid] = wsn;
        }
        lds_barrier();
        const uint32_t c1 = min(kb * kBlock + (half + 1u) * kPFK, K - kPFK);
        pa = stage8_load(asrc + c1, true);
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i)
            nxt[i] = stage8_load(wsrc + ((size_t)i * ksuper + c1 / kSuperK) * kTileBytes, true);
        if (half == 1u) {
            const uint32_t kb2 = min(kb + 2u, nkb - 1u);
            if (tid < kPBM_) scn = ssrc[kb2];
            if (tid < kPBN) wsn = wssrc[(size_t)kb2 * nc];
        }
#pragma unroll
        for (uint32_t ks = 0; ks < kPFK / kK; ++ks) {
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = frag<kPFK>(s_a[half], arow + j * 16u, ks * kK, lane);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j) {
                    if constexpr (I8) {
                        const f8v acc_in = (half == 0u && ks == 0u) ? acc_i8_bias() : raw[i][j];
                        raw[i][j] = mma_i8(af, bf[j], acc_in);
                    } else {
                        const f8v acc_in = (half == 0u && ks == 0u) ? acc_zero() : raw[i][j];
                        raw[i][j] = mma_fp8(af, bf[j], acc_in);
                    }
                }
            }
        }
    };

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        tile(kb, 0u, w0, w1);
        tile(kb, 1u, w1, w0);
        const float* const ws_kb = &s_ws[kb % 2u][ww * kPTW * 16u + (lane >> 4) * 8u];
        const float* const as_kb = &s_as[kb % 2u][arow + frag_c(lane)];
        float as_v[kPTA];
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) as_v[j] = as_kb[j * 16u];
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            const f4v ws0 = *(const f4v*)(ws_kb + i * 16u);
            const f4v ws1 = *(const f4v*)(ws_kb + i * 16u + 4u);
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) {
                const float as = as_v[j];
                const float s0[4] = { as * ws0[0], as * ws0[1], as * ws0[2], as * ws0[3] };
                const float s1[4] = { as * ws1[0], as * ws1[1], as * ws1[2], as * ws1[3] };
#pragma unroll
                for (uint32_t t = 0; t < 4; ++t) {
                    const float r0 = I8 ? (raw[i][j][t] - kI8BiasF) : raw[i][j][t];
                    const float r1 = I8 ? (raw[i][j][4u + t] - kI8BiasF) : raw[i][j][4u + t];
                    out[i][j][t] = __builtin_fmaf(r0, s0[t], out[i][j][t]);
                    out[i][j][4u + t] = __builtin_fmaf(r1, s1[t], out[i][j][4u + t]);
                }
            }
        }
    }

    uint32_t e_lane = lane;
    asm("" : "+v"(e_lane));
    float sv_epi[kPTW][8];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
        ktq_load_sv(p.svh, nabs + (ww * kPTW + i) * 16u + acc_row(e_lane, 0), sv_epi[i]);
    const float sgn_h = (e_lane & 16u) ? -1.0f : 1.0f;
    float* const xs = (float*)&s_a[0][0];
    lds_barrier();
#pragma unroll
    for (uint32_t j = 0; j < kPTA; ++j) {
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            f8v& v = out[i][j];
#pragma unroll
            for (uint32_t s = 1; s < 8; s <<= 1)
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t)
                    if (!(t & s)) {
                        const float a = v[t], b = v[t + s];
                        v[t] = a + b;
                        v[t + s] = a - b;
                    }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(v[t], sgn_h, x16(v[t]));
        }
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            const float a = out[0][j][t], b = out[1][j][t];
            out[0][j][t] = a + b;
            out[1][j][t] = a - b;
        }
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            float* const d = xs + (((wa * kPWW + ww) * kPTW + i) * kWave + e_lane) * 8u;
            *(f4v*)d = (f4v){ out[i][j][0], out[i][j][1], out[i][j][2], out[i][j][3] };
            *(f4v*)(d + 4) = (f4v){ out[i][j][4], out[i][j][5], out[i][j][6], out[i][j][7] };
        }
        lds_barrier();
        const uint32_t m = m0 + arow + j * 16u + frag_c(e_lane);
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            const float* const s0 = xs + (((wa * kPWW + 0u) * kPTW + i) * kWave + e_lane) * 8u;
            const f4v a0 = *(const f4v*)s0, b0 = *(const f4v*)(s0 + 4);
            float r[8] = { a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], b0[2], b0[3] };
#pragma unroll
            for (uint32_t w2 = 1; w2 < kPWW; ++w2) {
                const float sg = (__builtin_popcount(ww & w2) & 1) ? -1.0f : 1.0f;
                const float* const s = xs + (((wa * kPWW + w2) * kPTW + i) * kWave + e_lane) * 8u;
                const f4v a = *(const f4v*)s, b = *(const f4v*)(s + 4);
#pragma unroll
                for (uint32_t t = 0; t < 4; ++t) {
                    r[t] = __builtin_fmaf(sg, a[t], r[t]);
                    r[4 + t] = __builtin_fmaf(sg, b[t], r[4 + t]);
                }
            }
            if (m < M) ktq_store_sv(p, m, nabs + (ww * kPTW + i) * 16u + acc_row(e_lane, 0), sv_epi[i], r);
        }
        if (j + 1u < kPTA) lds_barrier();
    }
}

template <uint32_t PWA = kPWA, bool I8 = false>
__device__ __forceinline__ void ktq_fp8_body(const Tile& p) {
    uint32_t bx = blockIdx.x, by = blockIdx.y;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx), "+s"(by));
#endif
    if (by >= p.gn) return;
    uint32_t bm, bn;
    raster(bx, by, bm, bn, p.gn);
    ktq_fp8_body_at<PWA, I8>(p, bm, bn);
}

}  // namespace ktqi_fp8_tile
