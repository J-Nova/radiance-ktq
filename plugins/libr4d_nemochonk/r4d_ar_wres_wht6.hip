// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ar_oneshot_2rank_wht6.h (v2.11.0).
/* r4d_ar_wres_wht6.hip: Fused 2-rank WHT6 (6-bit Walsh-Hadamard rotated) all-reduce
 * + wide-residual write + 1-port / 2-port RMSNorm/FWHT128/i8g or final WideReadout RMSNorm
 * for NemoChonk prefill (M >= 65, n = 3072, world_size = 2, g in {128, 256}).
 *
 * Wire format (both P2P and pinned host-mailbox twins):
 *   - GROUP = 64, BITS = 6, EPL = 8, LPG = 8 (4 groups/wave32 = 256 elems/wave).
 *   - Each wave32 owns column slice [wave*256, wave*256+256) of a row, matching WHT6
 *     (4 groups x 64), wres_write (16B coalesced S), and FWHT128+i8g (2x128/wave).
 *   - Consecutive row pairs (r0=2*rp, r1=2*rp+1) pack 16 x 6-bit symbols = 96 bits = 3 uint32
 *     words per lane (coalesced 128B transactions per wave, odd tail row padded with zeros).
 *   - Scales store bf16 (peer) and rounded f32 (local loc_pack) in the second half of slot_bytes.
 *   - Uses r4d_ar_word_handshake + checksum + host-mailbox VRAM mirror (r4d_archk_keep/moved).
 *   - Uses nontemporal 16B loads/stores on S when M * streams * n * 2 >= 24 MiB.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_ar_seq.h"
#ifndef R4D_ARCHK_U16
#define R4D_ARCHK_U16 0x80000000u
#endif
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

namespace {

constexpr int      kMaxStreams = 8;
constexpr int      kN          = 3072;
constexpr int      kWht6Group  = 64;
constexpr int      kWht6Bits   = 6;
constexpr int      kWht6Epl    = 8;
constexpr int      kWht6Lpg    = 8;        /* kWht6Group / kWht6Epl */
constexpr int      kWht6Gpw    = 4;        /* 32 * 8 / 64 */
constexpr int      kWht6GrpRow = kN / kWht6Group; /* 48 */
constexpr int      kWht6Waves  = 12;       /* 12 waves x 256 elems = 3072 */
constexpr uint32_t kWht6Thr    = 384;      /* kWht6Waves * 32 */
constexpr long     kNtSBytes   = 24L * 1024L * 1024L;

__device__ __forceinline__ uint16_t w6_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float w6_bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float w6_rnd_bf16(float f) {
    return w6_bf_f32(w6_rne_bf16(f));
}
__device__ __forceinline__ float w6_bf16_round_scale(float v) {
    unsigned u = __float_as_uint(v);
    const unsigned lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float w6_sigm_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float w6_coef_f32(const void* p, int is_bf16, long st, int k) {
    return is_bf16 ? w6_bf_f32(((const uint16_t*)p)[(long)k * st])
                   : ((const float*)p)[(long)k * st];
}
__device__ __forceinline__ r4d_u32x4 w6_load_u4(const void* p, int nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x4*>(p));
    return *reinterpret_cast<const r4d_u32x4*>(p);
}
__device__ __forceinline__ void w6_store_u4(void* p, r4d_u32x4 v, int nt) {
    if (nt) __builtin_nontemporal_store(v, reinterpret_cast<r4d_u32x4*>(p));
    else    *reinterpret_cast<r4d_u32x4*>(p) = v;
}
__device__ __forceinline__ uint4 w6_fold2_bf16(uint4 a, uint4 b) {
    const uint32_t wa[4] = { a.x, a.y, a.z, a.w };
    const uint32_t wb[4] = { b.x, b.y, b.z, b.w };
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        o[q] = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(wa[q]) + bf16w_lo(wb[q])),
                            bf16_hi_rne_nan(bf16w_hi(wa[q]) + bf16w_hi(wb[q])));
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ float w6_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}

/* Orthonormal 64-wide WHT over 8 lanes x 8 elems/lane. FMA contraction disabled so both ranks
 * remain bit-identical across opposite operand order on the reduce step. */
template <int M>
__device__ __forceinline__ void w6_xstage(float (&v)[kWht6Epl], int lig) {
#pragma clang fp contract(off)
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

__device__ __forceinline__ void w6_wht64(float (&v)[kWht6Epl], int lig) {
#pragma clang fp contract(off)
#pragma unroll
    for (int h = 1; h < kWht6Epl; h <<= 1) {
#pragma unroll
        for (int i = 0; i < kWht6Epl; ++i) {
            if ((i & h) == 0) {
                const float x = v[i], y = v[i ^ h];
                v[i]     = x + y;
                v[i ^ h] = x - y;
            }
        }
    }
    w6_xstage<1>(v, lig);
    w6_xstage<2>(v, lig);
    w6_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)kWht6Group);
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) v[i] *= nrm;
}

__device__ __forceinline__ void w6_quant_pack_row(
    const uint4 u_word, int row, int g, int lig, int t_slot,
    uint16_t* p_sc, float* l_sc, uint32_t (&acc)[3], unsigned int& hck)
{
    const uint32_t wa[4] = { u_word.x, u_word.y, u_word.z, u_word.w };
    float v[kWht6Epl];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[2 * q]     = w6_bf_f32((uint16_t)wa[q]);
        v[2 * q + 1] = w6_bf_f32((uint16_t)(wa[q] >> 16));
    }
    w6_wht64(v, lig);
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, r4d_xor_lane<1>(a));
    a = fmaxf(a, r4d_xor_lane<2>(a));
    a = fmaxf(a, r4d_xor_lane<4>(a));
    constexpr int qmin = -(1 << (kWht6Bits - 1));   /* -32 */
    constexpr int qmax = (1 << (kWht6Bits - 1)) - 1; /* 31 */
    float sc = (a > 0.0f) ? w6_bf16_round_scale(a * (1.0f / (float)qmax)) : 1.0f;
    if (!(sc > 0.0f)) sc = 1.0f;
    if (lig == 0 && row >= 0) {
        const uint16_t sc16 = (uint16_t)(__float_as_uint(sc) >> 16);
        p_sc[g] = sc16;
        l_sc[g] = sc;
        hck += r4d_archk_mix((unsigned int)sc16, R4D_ARCHK_U16 + (unsigned int)g);
    }
    const float inv = 1.0f / sc;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const int q = min(max((int)rintf(v[i] * inv), qmin), qmax) - qmin;
        const unsigned int sym = (unsigned int)q;
        const int bit = (t_slot * kWht6Epl + i) * kWht6Bits;
        const int wi  = bit >> 5;
        const int bo  = bit & 31;
        acc[wi] |= sym << bo;
        if (bo + kWht6Bits > 32) acc[wi + 1] |= sym >> (32 - bo);
    }
}

/* Exact stock wht6_reduce_chunk rounding: sum pv + lv in f32 (no FMA contraction),
 * apply orthonormal WHT64 in f32, then round once to bf16. */
__device__ __forceinline__ void w6_unpack_reduce_exact(
    const uint32_t (&pac)[3], const uint32_t (&lac)[3],
    float psc, float lsc, int lig, int t_slot, float (&v)[kWht6Epl])
{
#pragma clang fp contract(off)
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    constexpr unsigned int kMask = (1u << kWht6Bits) - 1u;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const int bit = (t_slot * kWht6Epl + i) * kWht6Bits;
        const int wi  = bit >> 5;
        const int bo  = bit & 31;
        unsigned int ps = pac[wi] >> bo;
        unsigned int ls = lac[wi] >> bo;
        if (bo + kWht6Bits > 32) {
            ps |= pac[wi + 1] << (32 - bo);
            ls |= lac[wi + 1] << (32 - bo);
        }
        const float pv = (float)((int)(ps & kMask) + qmin) * psc;
        const float lv = (float)((int)(ls & kMask) + qmin) * lsc;
        v[i] = pv + lv;
    }
    w6_wht64(v, lig);
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) v[i] = w6_rnd_bf16(v[i]);
}

/* Exact 128-wide Walsh-Hadamard transform over 16 sub-lanes x 8 consecutive elems/lane. */
__device__ __forceinline__ void w6_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

template <int SUB>
__device__ __forceinline__ void w6_emit_port_g(
    const float (&rd)[8], float rs, float4 g0, float4 g1,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t tid, int wave, int lane,
    long q_ld, long sc_ld, long x_ld)
{
    const uint32_t c0 = tid * 8u;
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = w6_rne_bf16((rd[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = w6_bf_f32(hb);
    }
    if (xo) {
        const uint4 ou = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        *(uint4*)(xo + (long)row * x_ld + c0) = ou;
    }
    w6_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    mx = (SUB == 2) ? r4d_wave_max(mx) : r4d_xor_max<16>(mx);
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(long)row * sc_ld + wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(long)row * sc_ld + wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
    *(uint2*)(q8 + (long)row * q_ld + c0) = make_uint2(pk0, pk1);
}

__device__ __forceinline__ void w6_add_u2_if_post(
    float (&uv)[8], const uint16_t* u2, uint32_t row, uint32_t c0, long u2_ld, int reduce_u2)
{
    if (!u2 || reduce_u2) return;
    const uint4 u2v = *(const uint4*)(u2 + (long)row * u2_ld + c0);
    const uint32_t wb[4] = { u2v.x, u2v.y, u2v.z, u2v.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = w6_rnd_bf16(uv[2 * q]     + w6_bf_f32((uint16_t)wb[q]));
        uv[2 * q + 1] = w6_rnd_bf16(uv[2 * q + 1] + w6_bf_f32((uint16_t)(wb[q] >> 16)));
    }
}

__device__ __forceinline__ void w6_push_pairs(
    const uint16_t* u, const uint16_t* u2, long u2_ld, int reduce_u2,
    uint32_t M, uint32_t rp0, uint32_t rp1, int wave, int lane, int lig, int gw, uint32_t c0,
    uint32_t* p_pay, uint16_t* p_sc, uint32_t* l_pay, float* l_sc, unsigned int& hck)
{
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t r0 = rp * 2u;
        const uint32_t r1 = r0 + 1u;
        const bool has1 = (r1 < M);
        uint32_t acc[3] = { 0u, 0u, 0u };

        uint4 uv0 = *(const uint4*)(u + (long)r0 * kN + c0);
        if (u2 && reduce_u2) {
            uv0 = w6_fold2_bf16(uv0, *(const uint4*)(u2 + (long)r0 * u2_ld + c0));
        }
        const int g0 = (int)(r0 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        w6_quant_pack_row(uv0, (int)r0, g0, lig, 0, p_sc, l_sc, acc, hck);

        uint4 uv1 = z4;
        if (has1) {
            uv1 = *(const uint4*)(u + (long)r1 * kN + c0);
            if (u2 && reduce_u2) {
                uv1 = w6_fold2_bf16(uv1, *(const uint4*)(u2 + (long)r1 * u2_ld + c0));
            }
        }
        const int g1 = has1 ? (int)(r1 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : -1;
        w6_quant_pack_row(uv1, has1 ? (int)r1 : -1, g1, lig, 1, p_sc, l_sc, acc, hck);

        const long pbase = ((long)rp * kWht6Waves + wave) * 96L + lane;
#pragma unroll
        for (int wi = 0; wi < 3; ++wi) {
            const long o = pbase + (long)wi * 32L;
            p_pay[o] = acc[wi];
            l_pay[o] = acc[wi];
            hck += r4d_archk_mix(acc[wi], (unsigned int)o);
        }
    }
}

__device__ __forceinline__ void w6_rehash_pairs(
    uint32_t M, uint32_t rp0, uint32_t rp1, int wave, int lane, int lig, int gw,
    const uint32_t* m_pay, const uint16_t* m_sc, long md, unsigned int& hck)
{
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const long pbase = ((long)rp * kWht6Waves + wave) * 96L + lane;
#pragma unroll
        for (int wi = 0; wi < 3; ++wi) {
            const long o = pbase + (long)wi * 32L;
            hck += r4d_archk_mix(r4d_archk_keep(&m_pay[o], md), (unsigned int)o);
        }
        const uint32_t r0 = rp * 2u;
        const uint32_t r1 = r0 + 1u;
        if (lig == 0) {
            const int g0 = (int)(r0 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            hck += r4d_archk_mix((unsigned int)r4d_archk_keep(&m_sc[g0], md),
                                 R4D_ARCHK_U16 + (unsigned int)g0);
            if (r1 < M) {
                const int g1 = (int)(r1 * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                hck += r4d_archk_mix((unsigned int)r4d_archk_keep(&m_sc[g1], md),
                                     R4D_ARCHK_U16 + (unsigned int)g1);
            }
        }
    }
}

/* Kernel 1 & 2: Fused 2-rank WHT6 AR + wres_write + 1- or 2-port read/RMSNorm/FWHT128/i8g. */
template <int PORTS, int SUB, int FIXED_NS, class CH>
__global__ __launch_bounds__(kWht6Thr)
void ar_wres_write_read_wht6_i8g_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ r1_l, const float* __restrict__ w1_g,
    const void* __restrict__ r2_l, const float* __restrict__ w2_g,
    int8_t* __restrict__ q8_1, float* __restrict__ s8_1, uint16_t* __restrict__ x_1,
    int8_t* __restrict__ q8_2, float* __restrict__ s8_2, uint16_t* __restrict__ x_2,
    uint32_t M, int ns, int use_nt_s,
    long u2_ld, long s_ld,
    long q1_ld, long sc1_ld, long x1_ld,
    long q2_ld, long sc2_ld, long x2_ld,
    int w_bf16, long w_st, int r_bf16, long r_st, float mf,
    int r1_bf16, long r1_st, int r2_bf16, long r2_st, float eps, int reduce_u2,
    char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    long slot_bytes, long scale_off_bytes, unsigned int nbw, long stage)
{
    if constexpr (CH::on) r4d_chain_wait();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];
    __shared__ float s_f1[kMaxStreams], s_f2[kMaxStreams];
    __shared__ float s_ss1[2][kWht6Waves];
    __shared__ float s_ss2[2][kWht6Waves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;
    const uint32_t c0   = tid * 8u;

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = w6_rnd_bf16(2.0f * w6_sigm_f32(w6_coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * w6_sigm_f32(-w6_coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = w6_rnd_bf16(1.0f - fg);
        s_f1[tid]    = w6_rnd_bf16(w6_sigm_f32(w6_coef_f32(r1_l, r1_bf16, r1_st, (int)tid)));
        if constexpr (PORTS == 2)
            s_f2[tid] = w6_rnd_bf16(w6_sigm_f32(w6_coef_f32(r2_l, r2_bf16, r2_st, (int)tid)));
    }

    const float4 g1_0 = *(const float4*)(w1_g + c0);
    const float4 g1_1 = *(const float4*)(w1_g + c0 + 4u);
    float4 g2_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g2_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (PORTS == 2) {
        g2_0 = *(const float4*)(w2_g + c0);
        g2_1 = *(const float4*)(w2_g + c0 + 4u);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    char*       const pbase = peer_scratch + (size_t)s_slot * (size_t)slot_bytes;
    const char* const mbase = my_scratch   + (size_t)s_slot * (size_t)slot_bytes;
    char*       const lbase = loc_pack     + (size_t)s_slot * (size_t)slot_bytes;
    uint32_t*       const p_pay = reinterpret_cast<uint32_t*>(pbase);
    uint16_t*       const p_sc  = reinterpret_cast<uint16_t*>(pbase + scale_off_bytes);
    const uint32_t*       m_pay = reinterpret_cast<const uint32_t*>(mbase);
    const uint16_t*       m_sc  = reinterpret_cast<const uint16_t*>(mbase + scale_off_bytes);
    uint32_t*       const l_pay = reinterpret_cast<uint32_t*>(lbase);
    float*          const l_sc  = reinterpret_cast<float*>(lbase + scale_off_bytes);
    const long            md    = r4d_archk_md(stage, my_scratch);

    const uint32_t n_pairs = (M + 1u) >> 1;
    const uint32_t rp0 = (uint32_t)(((uint64_t)bk * n_pairs) / nb);
    const uint32_t rp1 = (uint32_t)(((uint64_t)(bk + 1u) * n_pairs) / nb);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            w6_push_pairs(u, u2, u2_ld, reduce_u2, M, rp0, rp1, wave, lane, lig, gw, c0,
                          p_pay, p_sc, l_pay, l_sc, hh);
        },
        [&](unsigned int& hh) {
            w6_rehash_pairs(M, rp0, rp1, wave, lane, lig, gw, m_pay, m_sc, md, hh);
        });
    if (md) {
        m_pay = r4d_archk_moved(m_pay, md);
        m_sc  = r4d_archk_moved(m_sc, md);
    }

    auto process_row = [&](uint32_t row, const uint32_t (&pac)[3], const uint32_t (&lac)[3],
                           int t_slot, uint32_t par) {
        const int g = (int)(row * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        const float psc = __uint_as_float((uint32_t)m_sc[g] << 16);
        const float lsc = l_sc[g];
        float uv[8];
        w6_unpack_reduce_exact(pac, lac, psc, lsc, lig, t_slot, uv);
        w6_add_u2_if_post(uv, u2, row, c0, u2_ld, reduce_u2);

        uint16_t* const srow = S + (long)row * s_ld;
        float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        float a2[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

        auto step_stream = [&](int s) {
            uint16_t* const sp = srow + (long)s * kN + c0;
            const r4d_u32x4 sw = w6_load_u4(sp, use_nt_s);
            const float gm = s_gamma[s], bt = s_beta[s];
            const float f1 = s_f1[s];
            const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
            r4d_u32x4 out;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = w6_rnd_bf16(w6_bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = w6_rnd_bf16(w6_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = w6_rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = w6_rne_bf16(k1 + uv[2 * q + 1] * bt);
                out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                const float sv0 = w6_bf_f32(h0);
                const float sv1 = w6_bf_f32(h1);
                a1[2 * q]     += f1 * sv0;
                a1[2 * q + 1] += f1 * sv1;
                if constexpr (PORTS == 2) {
                    a2[2 * q]     += f2 * sv0;
                    a2[2 * q + 1] += f2 * sv1;
                }
            }
            w6_store_u4(sp, out, use_nt_s);
        };

        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
        } else {
            for (int s = 0; s < ns; ++s) step_stream(s);
        }

        float rd1[8], rd2[8];
        float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v1 = w6_rnd_bf16(a1[j]);
            rd1[j] = v1;
            ss1 = fmaf(v1, v1, ss1);
            if constexpr (PORTS == 2) {
                const float v2 = w6_rnd_bf16(a2[j]);
                rd2[j] = v2;
                ss2 = fmaf(v2, v2, ss2);
            }
        }
        ss1 = w6_wave_sum_f(ss1);
        if constexpr (PORTS == 2) ss2 = w6_wave_sum_f(ss2);
        if (lane == 0) {
            s_ss1[par][wave] = ss1;
            if constexpr (PORTS == 2) s_ss2[par][wave] = ss2;
        }
        lds_barrier();

        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWht6Waves; ++w) {
            t1 += s_ss1[par][w];
            if constexpr (PORTS == 2) t2 += s_ss2[par][w];
        }
        const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
        w6_emit_port_g<SUB>(rd1, rs1, g1_0, g1_1, q8_1, s8_1, x_1, row, tid, wave, lane,
                            q1_ld, sc1_ld, x1_ld);
        if constexpr (PORTS == 2) {
            const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + eps);
            w6_emit_port_g<SUB>(rd2, rs2, g2_0, g2_1, q8_2, s8_2, x_2, row, tid, wave, lane,
                                q2_ld, sc2_ld, x2_ld);
        }
    };

    uint32_t par = 0u;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const long pbase_r = ((long)rp * kWht6Waves + wave) * 96L + lane;
        uint32_t pac[3], lac[3];
#pragma unroll
        for (int wi = 0; wi < 3; ++wi) {
            const long o = pbase_r + (long)wi * 32L;
            pac[wi] = m_pay[o];
            lac[wi] = l_pay[o];
        }
        const uint32_t r0 = rp * 2u;
        process_row(r0, pac, lac, 0, par);
        par ^= 1u;
        const uint32_t r1 = r0 + 1u;
        if (r1 < M) {
            process_row(r1, pac, lac, 1, par);
            par ^= 1u;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Kernel 3: Fused 2-rank WHT6 AR + wres_write + WideReadout + final RMSNorm (n=3072). */
template <int FIXED_NS, class CH>
__global__ __launch_bounds__(kWht6Thr)
void ar_wres_write_readout_wht6_rmsnorm_kernel(
    const uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ ro_l,
    const float* __restrict__ wo_g,
    uint16_t* __restrict__ y,
    uint32_t M, int ns, int use_nt_s,
    long u2_ld, long s_ld, long y_ld,
    int w_bf16, long w_st, int r_bf16, long r_st, float mf,
    int ro_bf16, long ro_st, float eps, int reduce_u2,
    char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    long slot_bytes, long scale_off_bytes, unsigned int nbw, long stage)
{
    if constexpr (CH::on) r4d_chain_wait();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams], s_fo[kMaxStreams];
    __shared__ float s_ss[2][kWht6Waves];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const int      lig  = lane & (kWht6Lpg - 1);
    const int      gw   = lane >> 3;
    const uint32_t c0   = tid * 8u;

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = w6_rnd_bf16(2.0f * w6_sigm_f32(w6_coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * w6_sigm_f32(-w6_coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = w6_rnd_bf16(1.0f - fg);
        s_fo[tid]    = w6_rnd_bf16(w6_sigm_f32(w6_coef_f32(ro_l, ro_bf16, ro_st, (int)tid)));
    }

    const float4 g0 = *(const float4*)(wo_g + c0);
    const float4 g1 = *(const float4*)(wo_g + c0 + 4u);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    char*       const pbase = peer_scratch + (size_t)s_slot * (size_t)slot_bytes;
    const char* const mbase = my_scratch   + (size_t)s_slot * (size_t)slot_bytes;
    char*       const lbase = loc_pack     + (size_t)s_slot * (size_t)slot_bytes;
    uint32_t*       const p_pay = reinterpret_cast<uint32_t*>(pbase);
    uint16_t*       const p_sc  = reinterpret_cast<uint16_t*>(pbase + scale_off_bytes);
    const uint32_t*       m_pay = reinterpret_cast<const uint32_t*>(mbase);
    const uint16_t*       m_sc  = reinterpret_cast<const uint16_t*>(mbase + scale_off_bytes);
    uint32_t*       const l_pay = reinterpret_cast<uint32_t*>(lbase);
    float*          const l_sc  = reinterpret_cast<float*>(lbase + scale_off_bytes);
    const long            md    = r4d_archk_md(stage, my_scratch);

    const uint32_t n_pairs = (M + 1u) >> 1;
    const uint32_t rp0 = (uint32_t)(((uint64_t)bk * n_pairs) / nb);
    const uint32_t rp1 = (uint32_t)(((uint64_t)(bk + 1u) * n_pairs) / nb);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            w6_push_pairs(u, u2, u2_ld, reduce_u2, M, rp0, rp1, wave, lane, lig, gw, c0,
                          p_pay, p_sc, l_pay, l_sc, hh);
        },
        [&](unsigned int& hh) {
            w6_rehash_pairs(M, rp0, rp1, wave, lane, lig, gw, m_pay, m_sc, md, hh);
        });
    if (md) {
        m_pay = r4d_archk_moved(m_pay, md);
        m_sc  = r4d_archk_moved(m_sc, md);
    }

    auto process_row = [&](uint32_t row, const uint32_t (&pac)[3], const uint32_t (&lac)[3],
                           int t_slot, uint32_t par) {
        const int g = (int)(row * kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        const float psc = __uint_as_float((uint32_t)m_sc[g] << 16);
        const float lsc = l_sc[g];
        float uv[8];
        w6_unpack_reduce_exact(pac, lac, psc, lsc, lig, t_slot, uv);
        w6_add_u2_if_post(uv, u2, row, c0, u2_ld, reduce_u2);

        uint16_t* const srow = S + (long)row * s_ld;
        float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

        auto step_stream = [&](int s) {
            uint16_t* const sp = srow + (long)s * kN + c0;
            const r4d_u32x4 sw = w6_load_u4(sp, use_nt_s);
            const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
            r4d_u32x4 out;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = w6_rnd_bf16(w6_bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = w6_rnd_bf16(w6_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = w6_rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = w6_rne_bf16(k1 + uv[2 * q + 1] * bt);
                out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                a1[2 * q]     += fo * w6_bf_f32(h0);
                a1[2 * q + 1] += fo * w6_bf_f32(h1);
            }
            w6_store_u4(sp, out, use_nt_s);
        };

        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
        } else {
            for (int s = 0; s < ns; ++s) step_stream(s);
        }

        float rd[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = w6_rnd_bf16(a1[j]);
            rd[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = w6_wave_sum_f(ss);
        if (lane == 0) s_ss[par][wave] = ss;
        lds_barrier();

        float tt = 0.0f;
#pragma unroll
        for (int w = 0; w < kWht6Waves; ++w) tt += s_ss[par][w];
        const float rs = rsqrtf(tt * (1.0f / (float)kN) + eps);
        const float gw_v[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
        uint16_t ob[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = w6_rne_bf16((rd[j] * rs) * gw_v[j]);
        *(uint4*)(y + (long)row * y_ld + c0) = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
    };

    uint32_t par = 0u;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const long pbase_r = ((long)rp * kWht6Waves + wave) * 96L + lane;
        uint32_t pac[3], lac[3];
#pragma unroll
        for (int wi = 0; wi < 3; ++wi) {
            const long o = pbase_r + (long)wi * 32L;
            pac[wi] = m_pay[o];
            lac[wi] = l_pay[o];
        }
        const uint32_t r0 = rp * 2u;
        process_row(r0, pac, lac, 0, par);
        par ^= 1u;
        const uint32_t r1 = r0 + 1u;
        if (r1 < M) {
            process_row(r1, pac, lac, 1, par);
            par ^= 1u;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

int w6_coef_ok(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (long)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

int ar_wres_write_read_wht6_impl(const RadArgs* a, RadStream s, int ports) {
    NemoArWht6Handles h{};
    if (r4d_nemo_ar_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);

    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tr1  = r4d_opt(a, 5);
    const RadTensor* tw1  = r4d_opt(a, 6);
    const RadTensor* tr2  = (ports == 2) ? r4d_opt(a, 7)  : nullptr;
    const RadTensor* tw2  = (ports == 2) ? r4d_opt(a, 8)  : nullptr;
    const RadTensor* tq1  = (ports == 2) ? r4d_opt(a, 9)  : r4d_opt(a, 7);
    const RadTensor* tc1  = (ports == 2) ? r4d_opt(a, 10) : r4d_opt(a, 8);
    const RadTensor* tx1  = (ports == 2) ? r4d_opt(a, 11) : r4d_opt(a, 9);
    const RadTensor* tq2  = (ports == 2) ? r4d_opt(a, 12) : nullptr;
    const RadTensor* tc2  = (ports == 2) ? r4d_opt(a, 13) : nullptr;
    const RadTensor* tx2  = (ports == 2) ? r4d_opt(a, 14) : nullptr;

    if (!tu || !twl || !trl || !ts || !tr1 || !tw1 || !tq1 || !tc1 ||
        !tu->data || !twl->data || !trl->data || !ts->data ||
        !tr1->data || !tw1->data || !tq1->data || !tc1->data)
        return R4D_NO(RAD_E_INVAL);
    if (ports == 2 && (!tr2 || !tw2 || !tq2 || !tc2 ||
                       !tr2->data || !tw2->data || !tq2->data || !tc2->data))
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tc1->dtype != RAD_F32 ||
        (tu2 && tu2->data && tu2->dtype != RAD_BF16) ||
        (tx1 && tx1->data && tx1->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (ports == 2 && (tw2->dtype != RAD_F32 || tq2->dtype != RAD_I8 || tc2->dtype != RAD_F32 ||
                       (tx2 && tx2->data && tx2->dtype != RAD_BF16)))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t = (long)tu->shape[0];
    const long M   = std::min<long>(M_t, (long)r4d_geti_or(a, "M", M_t));
    const long n   = (long)r4d_geti_or(a, "n", (long)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const long grp = (long)r4d_geti_or(a, "group", 256);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);

    if (M < 3 || M > 65535 || n != kN || ns < 1 || ns > kMaxStreams || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    const long n_pairs = (M + 1L) / 2L;
    if (M * n > h.max_numel || n_pairs * 4608L > h.scale_off_bytes ||
        M * (long)kWht6GrpRow * 4L > (h.slot_bytes - h.scale_off_bytes))
        return R4D_NO(RAD_E_SHAPE);
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (long)ts->shape[1] < (long)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tq1->rank != 2 || tc1->rank != 2 || tq1->stride[1] != 1 || tc1->stride[1] != 1 ||
        (long)tq1->shape[1] < n || (long)tc1->shape[1] < n / grp || r4d_numel(tw1) < n ||
        ((uintptr_t)tw1->data & 15u) || ((uintptr_t)tq1->data & 7u) || (tq1->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ports == 2 && (tq2->rank != 2 || tc2->rank != 2 || tq2->stride[1] != 1 || tc2->stride[1] != 1 ||
                       (long)tq2->shape[1] < n || (long)tc2->shape[1] < n / grp || r4d_numel(tw2) < n ||
                       ((uintptr_t)tw2->data & 15u) || ((uintptr_t)tq2->data & 7u) || (tq2->stride[0] & 7)))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    long u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (long)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (long)tu2->stride[0];
    }
    uint16_t* x1ptr = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    long x1_ld = 0;
    if (x1ptr) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (long)tx1->shape[1] < n ||
            ((uintptr_t)x1ptr & 15u) || (tx1->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x1_ld = (long)tx1->stride[0];
    }
    uint16_t* x2ptr = (tx2 && tx2->data) ? (uint16_t*)tx2->data : nullptr;
    long x2_ld = 0;
    if (x2ptr) {
        if (tx2->rank != 2 || tx2->stride[1] != 1 || (long)tx2->shape[1] < n ||
            ((uintptr_t)x2ptr & 15u) || (tx2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x2_ld = (long)tx2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0, r1_bf16 = 0, r2_bf16 = 0;
    long w_st = 1, r_st = 1, r1_st = 1, r2_st = 1;
    if (w6_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6_coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        (ports == 2 && w6_coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int use_nt_s = ((long)M * (long)ns * (long)kN * 2L >= kNtSBytes) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)h.max_blocks;
    const uint32_t nblk = (uint32_t)std::min<long>(cap_nbw, n_pairs);
    const hipStream_t st = (hipStream_t)s;

#define W6_EMIT(P, SUB, FNS, CH)                                                                   \
    R4D_EMIT(st, (ar_wres_write_read_wht6_i8g_kernel<P, SUB, FNS, CH>),                            \
             dim3(nblk), dim3(kWht6Thr), 0,                                                        \
             (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,          \
             tr1->data, (const float*)tw1->data,                                                   \
             (ports == 2) ? tr2->data : nullptr,                                                   \
             (ports == 2) ? (const float*)tw2->data : nullptr,                                     \
             (int8_t*)tq1->data, (float*)tc1->data, x1ptr,                                         \
             (ports == 2) ? (int8_t*)tq2->data : nullptr,                                          \
             (ports == 2) ? (float*)tc2->data : nullptr, x2ptr,                                    \
             (uint32_t)M, ns, use_nt_s, u2_ld, (long)ts->stride[0],                                \
             (long)tq1->stride[0], (long)tc1->stride[0], x1_ld,                                    \
             (ports == 2) ? (long)tq2->stride[0] : 0L,                                             \
             (ports == 2) ? (long)tc2->stride[0] : 0L, x2_ld,                                      \
             w_bf16, w_st, r_bf16, r_st, mf, r1_bf16, r1_st, r2_bf16, r2_st, eps, red_u2,          \
             (char*)h.peer_scratch, (const char*)h.my_scratch, (char*)h.loc_pack,                  \
             h.peer_flags, h.my_flags, h.seq_ctrs, h.slot_bytes, h.scale_off_bytes,                \
             cap_nbw, h.stage)

    if (ns == 3) {
        if (ports == 2) {
            if (grp == 256) return ch ? W6_EMIT(2, 2, 3, r4dchain) : W6_EMIT(2, 2, 3, R4dUnchained);
            return ch ? W6_EMIT(2, 1, 3, r4dchain) : W6_EMIT(2, 1, 3, R4dUnchained);
        }
        if (grp == 256) return ch ? W6_EMIT(1, 2, 3, r4dchain) : W6_EMIT(1, 2, 3, R4dUnchained);
        return ch ? W6_EMIT(1, 1, 3, r4dchain) : W6_EMIT(1, 1, 3, R4dUnchained);
    }
    if (ports == 2) {
        if (grp == 256) return ch ? W6_EMIT(2, 2, 0, r4dchain) : W6_EMIT(2, 2, 0, R4dUnchained);
        return ch ? W6_EMIT(2, 1, 0, r4dchain) : W6_EMIT(2, 1, 0, R4dUnchained);
    }
    if (grp == 256) return ch ? W6_EMIT(1, 2, 0, r4dchain) : W6_EMIT(1, 2, 0, R4dUnchained);
    return ch ? W6_EMIT(1, 1, 0, r4dchain) : W6_EMIT(1, 1, 0, R4dUnchained);
#undef W6_EMIT
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_wres_write_read_wht6_i8g(const RadArgs* a, RadStream s) {
    return ar_wres_write_read_wht6_impl(a, s, 1);
}

extern "C" int r4d_rad_nemo_ar_wres_write_read2_wht6_i8g(const RadArgs* a, RadStream s) {
    return ar_wres_write_read_wht6_impl(a, s, 2);
}

extern "C" int r4d_rad_nemo_ar_wres_write_readout_wht6_rmsnorm(const RadArgs* a, RadStream s) {
    NemoArWht6Handles h{};
    if (r4d_nemo_ar_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 8) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tro  = r4d_opt(a, 5);
    const RadTensor* two  = r4d_opt(a, 6);
    const RadTensor* ty   = r4d_opt(a, 7);
    if (!tu || !twl || !trl || !ts || !tro || !two || !ty ||
        !tu->data || !twl->data || !trl->data || !ts->data ||
        !tro->data || !two->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || two->dtype != RAD_F32 ||
        ty->dtype != RAD_BF16 || (tu2 && tu2->data && tu2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t = (long)tu->shape[0];
    const long M   = std::min<long>(M_t, (long)r4d_geti_or(a, "M", M_t));
    const long n   = (long)r4d_geti_or(a, "n", (long)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);

    if (M < 3 || M > 65535 || n != kN || ns < 1 || ns > kMaxStreams)
        return R4D_NO(RAD_E_SHAPE);
    const long n_pairs = (M + 1L) / 2L;
    if (M * n > h.max_numel || n_pairs * 4608L > h.scale_off_bytes ||
        M * (long)kWht6GrpRow * 4L > (h.slot_bytes - h.scale_off_bytes))
        return R4D_NO(RAD_E_SHAPE);
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (long)ts->shape[1] < (long)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ty->rank != 2 || ty->stride[1] != 1 || (long)ty->shape[0] < M || (long)ty->shape[1] < n ||
        ((uintptr_t)ty->data & 15u) || (ty->stride[0] & 7) ||
        r4d_numel(two) < n || ((uintptr_t)two->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    long u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (long)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (long)tu2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0, ro_bf16 = 0;
    long w_st = 1, r_st = 1, ro_st = 1;
    if (w6_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6_coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const int use_nt_s = ((long)M * (long)ns * (long)kN * 2L >= kNtSBytes) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)h.max_blocks;
    const uint32_t nblk = (uint32_t)std::min<long>(cap_nbw, n_pairs);
    const hipStream_t st = (hipStream_t)s;

#define W6_RO_EMIT(FNS, CH)                                                                        \
    R4D_EMIT(st, (ar_wres_write_readout_wht6_rmsnorm_kernel<FNS, CH>),                             \
             dim3(nblk), dim3(kWht6Thr), 0,                                                        \
             (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,          \
             tro->data, (const float*)two->data, (uint16_t*)ty->data,                              \
             (uint32_t)M, ns, use_nt_s, u2_ld, (long)ts->stride[0], (long)ty->stride[0],           \
             w_bf16, w_st, r_bf16, r_st, mf, ro_bf16, ro_st, eps, red_u2,                          \
             (char*)h.peer_scratch, (const char*)h.my_scratch, (char*)h.loc_pack,                  \
             h.peer_flags, h.my_flags, h.seq_ctrs, h.slot_bytes, h.scale_off_bytes,                \
             cap_nbw, h.stage)

    if (ns == 3) return ch ? W6_RO_EMIT(3, r4dchain) : W6_RO_EMIT(3, R4dUnchained);
    return ch ? W6_RO_EMIT(0, r4dchain) : W6_RO_EMIT(0, R4dUnchained);
#undef W6_RO_EMIT
}
