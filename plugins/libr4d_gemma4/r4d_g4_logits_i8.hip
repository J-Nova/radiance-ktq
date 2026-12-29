// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_logits_i8.hip -- chained RDNA 4 int8 lm_head logits_gemm (r4d.i8lm.r128) for Gemma 4:
 *   - M = 1..2: chained scalar matvec (g4_lm_mvm_kernel with r4dchain)
 *   - M = 3..64: chained BF16 WMMA tile with 16-byte XOR-swizzled LDS (g4_lm_wmma_kernel with r4dchain)
 *   - M > 64: unchained MH=2 WMMA passes of up to 128 rows
 *
 * Fixes two stock libr4d gaps on Gemma 4 large vocabularies (V=262144, 131072, 65536):
 *   1. Chains BOTH M=1..2 MVM and M=3..64 WMMA without a stale raw_b <= 128 chain break
 *      (honoring RADIANCE_CHAIN_UNBOUNDED=1 by default, and persistent-capping to <= 32 blocks
 *      when RADIANCE_CHAIN_UNBOUNDED=0 so chaining still holds).
 *   2. Applies the RDNA 4 2048-wave cliff guard (r4d_cliff_rows) on BOTH chained and unchained
 *      grids (avoiding exact 2048-wave cliffs at V=262144/131072/65536).
 *
 * Must compile with -ffp-contract=off.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_lm_row.h"
#include "r4d_plugin.h"

namespace {

#define G4_LM_MIN_WAVES(n) __attribute__((amdgpu_waves_per_eu((n))))

constexpr uint32_t kLmWave    = 32u;
constexpr uint32_t kLmWaves   = 8u;
constexpr uint32_t kLmThreads = kLmWaves * kLmWave;
constexpr uint32_t kLmBlock   = 128u;

typedef short        lm_s8v __attribute__((ext_vector_type(8)));
typedef float        lm_f8v __attribute__((ext_vector_type(8)));
typedef float        lm_v2f __attribute__((ext_vector_type(2)));
typedef unsigned int lm_u4v __attribute__((ext_vector_type(4)));
typedef int          lm_i2v __attribute__((ext_vector_type(2)));

struct G4LogitsArgs {
    const uint8_t*  W;
    const uint16_t* A;
    float*          C;
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        w_ld;
    uint32_t        a_ld;
    uint32_t        c_ld;
    uint32_t        m_real;
};
static_assert(std::is_trivially_copyable_v<G4LogitsArgs>, "G4LogitsArgs must be POD");
static_assert(sizeof(G4LogitsArgs) <= RAD_CHAIN_KARG_OFF,
              "G4LogitsArgs exceeds chain kernarg budget");

__device__ __forceinline__ float lm_bscale(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

template <bool HI>
__device__ __forceinline__ lm_v2f lm_code_pk(uint32_t p) {
    lm_v2f r;
    r.x = (float)(int8_t)(p >> (HI ? 16 : 0));
    r.y = (float)(int8_t)(p >> (HI ? 24 : 8));
    return r;
}

__device__ __forceinline__ uint32_t lm_bf16_pair(lm_v2f p) {
    return __builtin_amdgcn_perm(__float_as_uint(p.y), __float_as_uint(p.x), 0x07060302u);
}

__device__ __forceinline__ lm_s8v lm_codes8_to_bf16(uint32_t lo, uint32_t hi) {
    const lm_v2f a01 = lm_code_pk<false>(lo), a23 = lm_code_pk<true>(lo);
    const lm_v2f b01 = lm_code_pk<false>(hi), b23 = lm_code_pk<true>(hi);
    lm_u4v r;
    r.x = lm_bf16_pair(a01);
    r.y = lm_bf16_pair(a23);
    r.z = lm_bf16_pair(b01);
    r.w = lm_bf16_pair(b23);
    return __builtin_bit_cast(lm_s8v, r);
}

/* ================================================================== M = 1..2 scalar matvec */

template <uint32_t MT>
__device__ __forceinline__ void g4_lm_mvm_body(G4LogitsArgs P) {
    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kLmWave - 1u);
    const uint32_t wave = tid >> 5;
    const uint32_t step = (uint32_t)gridDim.x * kLmWaves;
    const uint32_t kstride = kLmWave * 16u;
    const uint32_t full = (P.cols / kstride) * kstride;

    for (uint32_t row = (uint32_t)blockIdx.x * kLmWaves + wave; row < P.rows; row += step) {
        const uint8_t*  wrow = P.W + (size_t)row * P.w_ld;
        const uint16_t* srow = reinterpret_cast<const uint16_t*>(wrow + P.cols);
        float acc[MT];
#pragma unroll
        for (uint32_t m = 0u; m < MT; ++m) acc[m] = 0.0f;

        lm_u4v   wn;
        uint32_t sn = 0u;
        lm_u4v   xn[MT][2];
        auto load = [&](uint32_t c) __attribute__((always_inline)) {
            wn = *reinterpret_cast<const lm_u4v*>(wrow + c);
            sn = srow[c / kLmBlock];
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) {
                const uint32_t mr = (m < P.m_real) ? m : (P.m_real - 1u);
                const lm_u4v* xm = reinterpret_cast<const lm_u4v*>(P.A + (size_t)mr * P.a_ld + c);
                xn[m][0] = xm[0];
                xn[m][1] = xm[1];
            }
        };

        if (lane * 16u < full) load(lane * 16u);
        for (uint32_t c = lane * 16u; c < full; c += kstride) {
            const lm_u4v   wc  = wn;
            const uint32_t scr = sn;
            lm_u4v xc[MT][2];
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) { xc[m][0] = xn[m][0]; xc[m][1] = xn[m][1]; }
            load(c + kstride < full ? c + kstride : c);

            float wf[16];
            const uint32_t pw[4] = { wc.x, wc.y, wc.z, wc.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const lm_v2f e01 = lm_code_pk<false>(pw[k]);
                const lm_v2f e23 = lm_code_pk<true>(pw[k]);
                wf[4 * k + 0] = e01.x;
                wf[4 * k + 1] = e01.y;
                wf[4 * k + 2] = e23.x;
                wf[4 * k + 3] = e23.y;
            }
            const float sc = lm_bscale((uint16_t)scr);

#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) {
                const uint32_t xd[8] = {
                    xc[m][0].x, xc[m][0].y, xc[m][0].z, xc[m][0].w,
                    xc[m][1].x, xc[m][1].y, xc[m][1].z, xc[m][1].w,
                };
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float x0 = bf16w_lo(xd[k]);
                    const float x1 = bf16w_hi(xd[k]);
                    a0 = fmaf(wf[2 * k],     x0, a0);
                    a1 = fmaf(wf[2 * k + 1], x1, a1);
                }
                acc[m] = fmaf(a0 + a1, sc, acc[m]);
            }
        }
        for (uint32_t c = full + lane; c < P.cols; c += kLmWave) {
            const float wv = (float)(int8_t)wrow[c];
            const float sc = lm_bscale(srow[c / kLmBlock]);
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) {
                const uint32_t mr = (m < P.m_real) ? m : (P.m_real - 1u);
                const float xv = bf16_to_f32(P.A[(size_t)mr * P.a_ld + c]);
                acc[m] = fmaf(wv * xv, sc, acc[m]);
            }
        }
#pragma unroll
        for (uint32_t m = 0u; m < MT; ++m) acc[m] = r4d_wave_sum(acc[m]);
        if (lane == 0u) {
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) {
                if (m < P.m_real) P.C[(size_t)m * P.c_ld + row] = acc[m];
            }
        }
    }
}

template <uint32_t MT, class CH>
__global__ __launch_bounds__(kLmThreads) void g4_lm_mvm_kernel(G4LogitsArgs P) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_lm_mvm_body<MT>(P);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== M >= 3 BF16 WMMA tile */

constexpr uint32_t g4_lm_fkb_rule(uint32_t mt) { return mt <= 2u ? 2u : 1u; }
constexpr uint32_t g4_lm_min_waves(uint32_t mt, uint32_t fkb) {
    return (fkb == 1u && mt == 1u) ? 10u : (fkb == 1u && mt == 2u) ? 9u : 8u;
}
constexpr uint32_t g4_lm_lds_bytes(uint32_t fkb, uint32_t mh) {
    return (kLmWaves * 16u / mh) * (fkb * kLmBlock);
}

template <uint32_t MT, uint32_t FKB, uint32_t MH = 1u>
__device__ __forceinline__ void g4_lm_wmma_body(G4LogitsArgs P) {
    constexpr uint32_t kFK     = FKB * kLmBlock;
    constexpr uint32_t kRows   = kLmWaves * 16u / MH;
    constexpr uint32_t kWUnits = kRows * (kFK / 16u);
    constexpr uint32_t kWIters = kWUnits / kLmThreads;
    constexpr bool     kPre    = MT <= 3u;
    constexpr bool     kPreW   = (MT == 1u && FKB == 2u && MH == 1u);

    extern __shared__ __align__(16) unsigned char sm_raw[];
    uint8_t* const s_w = sm_raw;

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kLmWave - 1u);
    const uint32_t wv   = tid >> 5;
    const uint32_t wn   = wv % (kLmWaves / MH);
    const uint32_t mo   = (wv / (kLmWaves / MH)) * 16u * MT;
    const uint32_t c    = lane & 15u;
    const uint32_t h    = lane >> 4;

    for (uint32_t base = (uint32_t)blockIdx.x * kRows; base < P.rows;
         base += (uint32_t)gridDim.x * kRows) {
        const uint32_t n   = base + wn * 16u + c;
        const uint32_t nc  = (n < P.rows) ? n : (P.rows - 1u);
        const uint16_t* scl = reinterpret_cast<const uint16_t*>(P.W + (size_t)nc * P.w_ld + P.cols);

        lm_f8v acc[MT];
#pragma unroll
        for (uint32_t t = 0u; t < MT; ++t) acc[t] = (lm_f8v)(0.0f);

        [[maybe_unused]] lm_u4v wp0, wp1, wp2, wp3, wp4, wp5, wp6, wp7;
        const uint32_t r_base0   = tid / (kFK / 16u);
        const uint32_t off_base0 = (tid % (kFK / 16u)) * 16u;
        auto load_wpre = [&](uint32_t kt_arg) __attribute__((always_inline)) {
            auto ld = [&](uint32_t i) __attribute__((always_inline)) -> lm_u4v {
                const uint32_t r = r_base0 + i * (kLmThreads / (kFK / 16u));
                const uint32_t g = base + r;
                const uint8_t* src = P.W + (size_t)((g < P.rows) ? g : (P.rows - 1u)) * P.w_ld;
                return *reinterpret_cast<const lm_u4v*>(src + kt_arg + off_base0);
            };
            wp0 = ld(0u); wp1 = ld(1u); wp2 = ld(2u); wp3 = ld(3u);
            wp4 = ld(4u); wp5 = ld(5u); wp6 = ld(6u); wp7 = ld(7u);
        };
        if constexpr (kPreW) load_wpre(0u);

        for (uint32_t kt = 0u; kt < P.cols; kt += kFK) {
            uint16_t sraw[FKB];
#pragma unroll
            for (uint32_t sb = 0u; sb < FKB; ++sb) sraw[sb] = scl[kt / kLmBlock + sb];

            [[maybe_unused]] lm_s8v an[kPre ? MT : 1];
            auto aload = [&](uint32_t kf) __attribute__((always_inline)) {
#pragma unroll
                for (uint32_t t = 0u; t < MT; ++t) {
                    const uint32_t m  = mo + t * 16u + c;
                    const uint32_t mr = (m < P.m_real) ? m : (P.m_real - 1u);
                    an[t] = *reinterpret_cast<const lm_s8v*>(P.A + (size_t)mr * P.a_ld + kt + kf + h * 8u);
                }
            };
            if constexpr (kPre) aload(0u);

            if (kt > 0u) lds_barrier();
            if constexpr (kPreW) {
                auto st = [&](uint32_t i, lm_u4v v) __attribute__((always_inline)) {
                    const uint32_t r  = r_base0 + i * (kLmThreads / (kFK / 16u));
                    const uint32_t sw = (r & 7u) << 4;
                    *reinterpret_cast<lm_u4v*>(s_w + (size_t)r * kFK + (off_base0 ^ sw)) = v;
                };
                st(0u, wp0); st(1u, wp1); st(2u, wp2); st(3u, wp3);
                st(4u, wp4); st(5u, wp5); st(6u, wp6); st(7u, wp7);
            } else {
                constexpr uint32_t kUnrollW = (MT >= 4u || (MT >= 2u && FKB >= 2u)) ? 2u : 4u;
#pragma unroll kUnrollW
                for (uint32_t i = 0u; i < kWIters; ++i) {
                    const uint32_t u   = tid + i * kLmThreads;
                    const uint32_t r   = u / (kFK / 16u);
                    const uint32_t off = (u % (kFK / 16u)) * 16u;
                    const uint32_t g   = base + r;
                    const uint8_t* src = P.W + (size_t)((g < P.rows) ? g : (P.rows - 1u)) * P.w_ld;
                    const uint32_t sw  = (r & 7u) << 4;
                    *reinterpret_cast<lm_u4v*>(s_w + (size_t)r * kFK + (off ^ sw)) =
                        *reinterpret_cast<const lm_u4v*>(src + kt + off);
                }
            }
            lds_barrier();

            if constexpr (kPreW) {
                const uint32_t lr  = wn * 16u + c;
                const uint32_t lsw = (lr & 7u) << 4;
                const uint32_t m0  = mo + c;
                const uint32_t mr0 = (m0 < P.m_real) ? m0 : (P.m_real - 1u);
                const uint16_t* const arow0 = P.A + (size_t)mr0 * P.a_ld + kt + h * 8u;
                {
                    lm_f8v part = (lm_f8v)(0.0f);
#pragma unroll 4
                    for (uint32_t ks = 0u; ks < kLmBlock; ks += 16u) {
                        const lm_s8v ac = an[0];
                        an[0] = *reinterpret_cast<const lm_s8v*>(arow0 + ks + 16u);
                        const lm_i2v raw = *reinterpret_cast<const lm_i2v*>(
                            s_w + (size_t)lr * kFK + (ks ^ lsw) + h * 8u);
                        const lm_s8v bf = lm_codes8_to_bf16((uint32_t)raw[0], (uint32_t)raw[1]);
                        lm_s8v af = ac;
                        if (m0 >= P.m_real) af = (lm_s8v)(short)0;
                        part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, part);
                    }
                    const float sc = lm_bscale(sraw[0]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[0][j] = fmaf(part[j], sc, acc[0][j]);
                }
                lm_s8v a1[8];
                a1[0] = an[0];
#pragma unroll
                for (uint32_t s = 1u; s < 8u; ++s)
                    a1[s] = *reinterpret_cast<const lm_s8v*>(arow0 + kLmBlock + s * 16u);
                if (kt + kFK < P.cols) load_wpre(kt + kFK);
                {
                    lm_f8v part = (lm_f8v)(0.0f);
#pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const uint32_t kf  = kLmBlock + s * 16u;
                        const lm_i2v   raw = *reinterpret_cast<const lm_i2v*>(
                            s_w + (size_t)lr * kFK + (kf ^ lsw) + h * 8u);
                        const lm_s8v bf = lm_codes8_to_bf16((uint32_t)raw[0], (uint32_t)raw[1]);
                        lm_s8v af = a1[s];
                        if (m0 >= P.m_real) af = (lm_s8v)(short)0;
                        part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, part);
                    }
                    const float sc = lm_bscale(sraw[1]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[0][j] = fmaf(part[j], sc, acc[0][j]);
                }
            } else {
#pragma unroll
                for (uint32_t sb = 0u; sb < FKB; ++sb) {
                    lm_f8v part[MT];
#pragma unroll
                    for (uint32_t t = 0u; t < MT; ++t) part[t] = (lm_f8v)(0.0f);
                    constexpr uint32_t kUnrollKs = (MT >= 4u) ? 1u : ((MT >= 2u && FKB >= 2u) ? 2u : 4u);
#pragma unroll kUnrollKs
                    for (uint32_t ks = 0u; ks < kLmBlock; ks += 16u) {
                        const uint32_t kf = sb * kLmBlock + ks;
                        [[maybe_unused]] lm_s8v ac[kPre ? MT : 1];
                        if constexpr (kPre) {
#pragma unroll
                            for (uint32_t t = 0u; t < MT; ++t) ac[t] = an[t];
                            aload(kf + 16u < kFK ? kf + 16u : kf);
                        }
                        const uint32_t lr  = wn * 16u + c;
                        const uint32_t lsw = (lr & 7u) << 4;
                        const lm_i2v   raw = *reinterpret_cast<const lm_i2v*>(
                            s_w + (size_t)lr * kFK + (kf ^ lsw) + h * 8u);
                        const lm_s8v bf = lm_codes8_to_bf16((uint32_t)raw[0], (uint32_t)raw[1]);
#pragma unroll
                        for (uint32_t t = 0u; t < MT; ++t) {
                            const uint32_t m = mo + t * 16u + c;
                            [[maybe_unused]] const uint32_t mr = (m < P.m_real) ? m : (P.m_real - 1u);
                            lm_s8v af;
                            if constexpr (kPre) af = ac[t];
                            else af = *reinterpret_cast<const lm_s8v*>(
                                P.A + (size_t)mr * P.a_ld + kt + kf + h * 8u);
                            if (m >= P.m_real) af = (lm_s8v)(short)0;
                            part[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, part[t]);
                        }
                    }
                    const float sc = lm_bscale(sraw[sb]);
#pragma unroll
                    for (uint32_t t = 0u; t < MT; ++t)
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[t][j] = fmaf(part[t][j], sc, acc[t][j]);
                }
            }
        }

        if (n >= P.rows) continue;
#pragma unroll
        for (uint32_t t = 0u; t < MT; ++t)
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = mo + t * 16u + h * 8u + j;
                if (m < P.m_real) P.C[(size_t)m * P.c_ld + n] = acc[t][j];
            }
    }
}

template <uint32_t MT, uint32_t FKB, uint32_t MH, class CH>
__global__ __launch_bounds__(kLmThreads) G4_LM_MIN_WAVES(g4_lm_min_waves(MT, FKB))
void g4_lm_wmma_kernel(G4LogitsArgs P) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_lm_wmma_body<MT, FKB, MH>(P);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_g4_logits_gemm_i8(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* w = r4d_opt(a, 1);
    const RadTensor* y = r4d_opt(a, 2);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_I8 || y->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", 0);
    if (n_vocab <= 0 || n_embd <= 0 || (n_embd % 128) != 0) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R4D_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);

    const long long w_ld     = g4_lm::lm_row_bytes(n_embd);
    const uint32_t  rows     = (uint32_t)n_vocab;
    const uint32_t  cols     = (uint32_t)n_embd;
    const bool      unbounded = r4d_chain_unbounded();
    const bool      ch_req    = (r4d_geti_or(a, "chain", 0) != 0) && (M <= 64);

    if (M <= 2) {
        const uint32_t raw_b = std::min<uint32_t>(2048u, (rows + kLmWaves - 1u) / kLmWaves);
        const uint32_t blocks = (ch_req && !unbounded)
            ? std::min<uint32_t>(raw_b, 32u)
            : r4d_cliff_rows(raw_b, 1u, kLmWaves);

        G4LogitsArgs ka;
        std::memset(&ka, 0, sizeof(ka));
        ka.W      = static_cast<const uint8_t*>(w->data);
        ka.A      = static_cast<const uint16_t*>(x->data);
        ka.C      = static_cast<float*>(y->data);
        ka.rows   = rows;
        ka.cols   = cols;
        ka.w_ld   = (uint32_t)w_ld;
        ka.a_ld   = (uint32_t)x_ld;
        ka.c_ld   = (uint32_t)y_ld;
        ka.m_real = (uint32_t)M;

        if (M == 1)
            return ch_req ? R4D_EMIT(stream, (g4_lm_mvm_kernel<1u, r4dchain>), dim3(blocks), dim3(kLmThreads), 0, ka)
                          : R4D_EMIT(stream, (g4_lm_mvm_kernel<1u, R4dUnchained>), dim3(blocks), dim3(kLmThreads), 0, ka);
        return ch_req ? R4D_EMIT(stream, (g4_lm_mvm_kernel<2u, r4dchain>), dim3(blocks), dim3(kLmThreads), 0, ka)
                      : R4D_EMIT(stream, (g4_lm_mvm_kernel<2u, R4dUnchained>), dim3(blocks), dim3(kLmThreads), 0, ka);
    }

    for (long long m0 = 0; m0 < M; m0 += 128) {
        const long long Mc = (M - m0 < 128) ? (M - m0) : 128;
        G4LogitsArgs ka;
        std::memset(&ka, 0, sizeof(ka));
        ka.W      = static_cast<const uint8_t*>(w->data);
        ka.A      = static_cast<const uint16_t*>(x->data) + m0 * x_ld;
        ka.C      = static_cast<float*>(y->data) + m0 * y_ld;
        ka.rows   = rows;
        ka.cols   = cols;
        ka.w_ld   = (uint32_t)w_ld;
        ka.a_ld   = (uint32_t)x_ld;
        ka.c_ld   = (uint32_t)y_ld;
        ka.m_real = (uint32_t)Mc;

        if (Mc > 64) {
            constexpr uint32_t fkb = g4_lm_fkb_rule(4u);
            static_assert(fkb == 1u, "MH=2 pass uses FKB=1");
            const uint32_t per    = kLmWaves * 16u / 2u;
            const uint32_t raw_b  = std::min<uint32_t>(4096u, (rows + per - 1u) / per);
            const uint32_t blocks = r4d_cliff_rows(raw_b, 1u, kLmWaves);
            const uint32_t lds_b  = g4_lm_lds_bytes(1u, 2u);
            const int rc = R4D_EMIT(stream, (g4_lm_wmma_kernel<4u, 1u, 2u, R4dUnchained>),
                                    dim3(blocks), dim3(kLmThreads), lds_b, ka);
            if (rc != RAD_OK) return rc;
            continue;
        }

        const uint32_t mt = (uint32_t)((Mc + 15) / 16);
        uint32_t fkb = g4_lm_fkb_rule(mt);
        while (fkb > 1u && (cols % (fkb * kLmBlock)) != 0u) fkb >>= 1;
        const uint32_t per    = kLmWaves * 16u;
        const uint32_t raw_b  = std::min<uint32_t>(4096u, (rows + per - 1u) / per);
        const bool     ch_run = ch_req && (M <= 64);
        const uint32_t blocks = (ch_run && !unbounded)
            ? std::min<uint32_t>(raw_b, 32u)
            : r4d_cliff_rows(raw_b, 1u, kLmWaves);

        int rc = RAD_OK;
#define G4_EMIT_LMW(MTV, FKV)                                                                 \
    rc = ch_run                                                                               \
        ? R4D_EMIT(stream, (g4_lm_wmma_kernel<MTV, FKV, 1u, r4dchain>),                       \
                   dim3(blocks), dim3(kLmThreads), g4_lm_lds_bytes(FKV, 1u), ka)              \
        : R4D_EMIT(stream, (g4_lm_wmma_kernel<MTV, FKV, 1u, R4dUnchained>),                   \
                   dim3(blocks), dim3(kLmThreads), g4_lm_lds_bytes(FKV, 1u), ka)
#define G4_DISP_LMW(MTV) do { if (fkb == 2u) G4_EMIT_LMW(MTV, 2u); else G4_EMIT_LMW(MTV, 1u); } while (0)
        switch (mt) {
            case 1u: G4_DISP_LMW(1u); break;
            case 2u: G4_DISP_LMW(2u); break;
            case 3u: G4_EMIT_LMW(3u, 1u); break;
            default: G4_EMIT_LMW(4u, 1u); break;
        }
#undef G4_DISP_LMW
#undef G4_EMIT_LMW
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}
