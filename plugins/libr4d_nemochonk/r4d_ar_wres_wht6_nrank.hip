// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ar_oneshot_2rank_wht6.h and libr4d_nemochonk/r4d_ar_wres_wht6.hip, modified for Flash-422B TP4/TP8.
/* r4d_ar_wres_wht6_nrank.hip: Row-partitioned 2-shot WHT6 (6-bit Walsh-Hadamard rotated)
 * TP4/TP8 all-reduce + wide-residual write + 1-port / 2-port RMSNorm/FWHT128/i8g or final
 * WideReadout RMSNorm for NemoChonk-Flash-422B prefill (n = 5632, world_size in {4, 8},
 * group in {128, 256}).
 *
 * Protocol (row-partitioned, handles arbitrary M and avoids 44 % 8 != 0):
 *   - Chunk M into slices of C rows fitting inside slot_bytes (P1 + P2 separated inside slot).
 *   - Phase 1 (Reduce-Scatter): each rank encodes owner dst's rows into orthonormal WHT64 +
 *     6-bit symbols + BF16 scale (4400 B/row = 6.25 b/e vs 16 b/e BF16 -> -60.9% wire!).
 *   - Barrier 1 (seq = s_seq): system-scope release/acquire.
 *   - Phase 2 (Reduce + Re-quant WHT6 + All-Gather): owner sums all WS WHT64-domain shards in
 *     ascending rank order 0..WS-1 in FP32 (no FMA contraction), re-quantizes directly in the
 *     WHT64 domain (zero extra forward WHT64!), broadcasts the exact same 6-bit packet to all
 *     peers, and immediately overlaps its own rows' inverse WHT64 + wres_write + read/norm/i8g
 *     with the PCIe write drain.
 *   - Barrier 2 (seq = s_seq + 1): system-scope release/acquire.
 *   - Unpack peers' Phase-2 packets -> inverse WHT64 -> rnd_bf16 -> wres_write + read/norm/i8g.
 *   - Every rank decodes the exact same Phase-2 packet -> bit-identical across all WS ranks.
 *   - Streams S non-temporally when M * streams * n * 2 >= 24 MiB (M >= 745 at n=5632, ns=3).
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_flash_nrank_decl.h"

namespace {

constexpr int      kMaxStreams    = 8;
constexpr int      kMaxPeers      = 7;
constexpr int      kArMaxBlocks   = 64;
constexpr int      kN             = 5632;
constexpr int      kWht6Group     = 64;
constexpr int      kWht6Bits      = 6;
constexpr int      kWht6Epl       = 8;
constexpr int      kWht6Lpg       = 8;                  /* 64 / 8 */
constexpr int      kWht6Gpw       = 4;                  /* 32 * 8 / 64 */
constexpr int      kWht6GrpRow    = kN / kWht6Group;    /* 88 */
constexpr int      kWht6Waves     = 22;                 /* 22 * 256 = 5632 */
constexpr uint32_t kWht6Thr       = 704u;               /* kWht6Waves * 32 */
constexpr uint32_t kWht6MaxBlks   = 32u;                /* 32 * 22 = 704 waves (deadlock-safe) */
constexpr long     kPairPayBytes  = (long)kWht6Waves * 96L * 4L;   /* 8448 B/pair (% 16 == 0) */
constexpr long     kPairScBytes   = (long)kWht6GrpRow * 2L * 2L;   /* 352 B/pair (% 16 == 0) */
constexpr long     kPairTotBytes  = kPairPayBytes + kPairScBytes;  /* 8800 B/pair (4400 B/row) */
constexpr long     kNtSBytes      = 24L * 1024L * 1024L;

constexpr unsigned long long kW6SpinMax      = 4000000000ULL;
constexpr unsigned long long kW6FlagDeadline = 3000000000ULL;

struct W6PeerTab {
    int4*         scratch[kMaxPeers];
    unsigned int* flags[kMaxPeers];
    int           rank[kMaxPeers];
};

__device__ __forceinline__ uint16_t w6n_rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float w6n_bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float w6n_rnd_bf16(float f) {
    return w6n_bf_f32(w6n_rne_bf16(f));
}
__device__ __forceinline__ float w6n_bf16_round_scale(float v) {
    unsigned u = __float_as_uint(v);
    const unsigned lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float w6n_sigm_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float w6n_coef_f32(const void* p, int is_bf16, long st, int k) {
    return is_bf16 ? w6n_bf_f32(((const uint16_t*)p)[(long)k * st])
                   : ((const float*)p)[(long)k * st];
}
__device__ __forceinline__ r4d_u32x4 w6n_load_u4(const void* p, int nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x4*>(p));
    return *reinterpret_cast<const r4d_u32x4*>(p);
}
__device__ __forceinline__ void w6n_store_u4(void* p, r4d_u32x4 v, int nt) {
    if (nt) __builtin_nontemporal_store(v, reinterpret_cast<r4d_u32x4*>(p));
    else    *reinterpret_cast<r4d_u32x4*>(p) = v;
}
__device__ __forceinline__ uint4 w6n_fold2_bf16(uint4 a, uint4 b) {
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
__device__ __forceinline__ float w6n_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}
__device__ __forceinline__ bool w6n_spin_late(unsigned long long z, unsigned long long& t0) {
    if ((z & 0xffffull) != 0ull) return false;
    const unsigned long long now = wall_clock64();
    if (t0 == 0ull) { t0 = now; return false; }
    return (now - t0) > kW6FlagDeadline;
}
/* Advances ctrs[b] by 2 (one sequence id per barrier) and par[b] by 1 (one ping-pong slot per chunk).
 * Matches 1-barrier ops in r4d_ar_wres_nrank.hip so mixed launches never collide on sequence ids. */
__device__ __forceinline__ void w6n_seq_take2(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                              unsigned int& s_seq, unsigned int& s_slot) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = (nt > 32u) ? 32u : 0u;
    if (tid == 0u) s_seq = atomicAdd(&ctrs[b], 2u) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    lds_barrier();
}
template <int WS>
__device__ __forceinline__ void w6n_link_wake(const W6PeerTab* __restrict__ ptab) {
    if (threadIdx.x != 0u) return;
#pragma unroll 1
    for (int p = 0; p < WS - 1; ++p)
        __hip_atomic_store(&ptab->flags[p][(size_t)WS * (size_t)kArMaxBlocks], blockIdx.x,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
template <int WS>
__device__ __forceinline__ void w6n_handshake(const W6PeerTab* __restrict__ ptab,
                                              unsigned int* __restrict__ my_flags,
                                              unsigned int b, int rank, unsigned int val) {
    __threadfence_system();
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            __hip_atomic_store(&ptab->flags[p][(size_t)b * (size_t)WS + (size_t)rank],
                               val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (tid < (unsigned int)(WS - 1)) {
        const unsigned int* const f =
            &my_flags[(size_t)b * (size_t)WS + (size_t)ptab->rank[tid]];
        unsigned long long z = 0ull, t0 = 0ull;
        while ((int)(__hip_atomic_load(f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - val) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > kW6SpinMax || w6n_spin_late(z, t0)) __builtin_trap();
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}
__device__ __forceinline__ void w6n_row_slice(uint32_t C, int world, int r,
                                              uint32_t& r0, uint32_t& rn) {
    const uint32_t base = C / (uint32_t)world;
    const uint32_t rem  = C - base * (uint32_t)world;
    r0 = (uint32_t)r * base + ((uint32_t)r < rem ? (uint32_t)r : rem);
    rn = base + ((uint32_t)r < rem ? 1u : 0u);
}

/* Orthonormal 64-wide WHT over 8 lanes x 8 elems/lane (no FMA contraction). */
template <int M>
__device__ __forceinline__ void w6n_xstage(float (&v)[kWht6Epl], int lig) {
#pragma clang fp contract(off)
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}
__device__ __forceinline__ void w6n_wht64(float (&v)[kWht6Epl], int lig) {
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
    w6n_xstage<1>(v, lig);
    w6n_xstage<2>(v, lig);
    w6n_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)kWht6Group);
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) v[i] *= nrm;
}

__device__ __forceinline__ uint16_t w6n_quant_wht_row(
    const float (&v)[kWht6Epl], bool write_sc, int g, int lig, int t_slot,
    uint16_t* sc_out, uint32_t (&acc)[3]) {
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, r4d_xor_lane<1>(a));
    a = fmaxf(a, r4d_xor_lane<2>(a));
    a = fmaxf(a, r4d_xor_lane<4>(a));
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    constexpr int qmax = (1 << (kWht6Bits - 1)) - 1;
    float sc = (a > 0.0f) ? w6n_bf16_round_scale(a * (1.0f / (float)qmax)) : 1.0f;
    if (!(sc > 0.0f)) sc = 1.0f;
    const uint16_t sc16 = (uint16_t)(__float_as_uint(sc) >> 16);
    if (write_sc && lig == 0) sc_out[g] = sc16;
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
    return sc16;
}

__device__ __forceinline__ void w6n_quant_pack_bf16_row(
    const uint4 u_word, bool live_row, int g, int lig, int t_slot,
    uint16_t* sc_out, uint32_t (&acc)[3]) {
    const uint32_t wa[4] = { u_word.x, u_word.y, u_word.z, u_word.w };
    float v[kWht6Epl];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[2 * q]     = w6n_bf_f32((uint16_t)wa[q]);
        v[2 * q + 1] = w6n_bf_f32((uint16_t)(wa[q] >> 16));
    }
    w6n_wht64(v, lig);
    (void)w6n_quant_wht_row(v, live_row, g, lig, t_slot, sc_out, acc);
}

__device__ __forceinline__ void w6n_unpack_accum(
    const uint32_t (&pac)[3], float psc, int t_slot, float (&acc)[kWht6Epl]) {
#pragma clang fp contract(off)
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    constexpr unsigned int kMask = (1u << kWht6Bits) - 1u;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const int bit = (t_slot * kWht6Epl + i) * kWht6Bits;
        const int wi  = bit >> 5;
        const int bo  = bit & 31;
        unsigned int ps = pac[wi] >> bo;
        if (bo + kWht6Bits > 32) ps |= pac[wi + 1] << (32 - bo);
        acc[i] += (float)((int)(ps & kMask) + qmin) * psc;
    }
}

__device__ __forceinline__ void w6n_unpack_inv_bf16(
    const uint32_t (&pac)[3], float psc, int lig, int t_slot, float (&v)[kWht6Epl]) {
#pragma clang fp contract(off)
    constexpr int qmin = -(1 << (kWht6Bits - 1));
    constexpr unsigned int kMask = (1u << kWht6Bits) - 1u;
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) {
        const int bit = (t_slot * kWht6Epl + i) * kWht6Bits;
        const int wi  = bit >> 5;
        const int bo  = bit & 31;
        unsigned int ps = pac[wi] >> bo;
        if (bo + kWht6Bits > 32) ps |= pac[wi + 1] << (32 - bo);
        v[i] = (float)((int)(ps & kMask) + qmin) * psc;
    }
    w6n_wht64(v, lig);
#pragma unroll
    for (int i = 0; i < kWht6Epl; ++i) v[i] = w6n_rnd_bf16(v[i]);
}

__device__ __forceinline__ void w6n_fwht128_8(float (&v)[8], int lane) {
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
__device__ __forceinline__ void w6n_emit_port_g(
    const float (&rd)[8], float rs, float4 g0, float4 g1,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t tid, int wave, int lane,
    long q_ld, long sc_ld, long x_ld) {
    const uint32_t c0 = tid * 8u;
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = w6n_rne_bf16((rd[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = w6n_bf_f32(hb);
    }
    if (xo) {
        *(uint4*)(xo + (long)row * x_ld + c0) = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
    }
    w6n_fwht128_8(v, lane);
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

__device__ __forceinline__ void w6n_add_u2_if_post(
    float (&uv)[8], const uint16_t* u2, uint32_t row, uint32_t c0, long u2_ld, int reduce_u2) {
    if (!u2 || reduce_u2) return;
    const uint4 u2v = *(const uint4*)(u2 + (long)row * u2_ld + c0);
    const uint32_t wb[4] = { u2v.x, u2v.y, u2v.z, u2v.w };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = w6n_rnd_bf16(uv[2 * q]     + w6n_bf_f32((uint16_t)wb[q]));
        uv[2 * q + 1] = w6n_rnd_bf16(uv[2 * q + 1] + w6n_bf_f32((uint16_t)(wb[q] >> 16)));
    }
}

__device__ __forceinline__ void w6n_push_shard(
    const uint16_t* u, const uint16_t* u2, long u_ld, long u2_ld, int reduce_u2,
    uint32_t row_base, uint32_t dn, uint32_t rp0, uint32_t rp1,
    int wave, int lane, int lig, int gw, uint32_t c0,
    uint32_t* dst_pay, uint16_t* dst_sc) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t lr0 = rp * 2u;
        const uint32_t lr1 = lr0 + 1u;
        const bool has1 = (lr1 < dn);
        uint32_t acc[3] = { 0u, 0u, 0u };

        uint4 uv0 = *(const uint4*)(u + (long)(row_base + lr0) * u_ld + c0);
        if (u2 && reduce_u2)
            uv0 = w6n_fold2_bf16(uv0, *(const uint4*)(u2 + (long)(row_base + lr0) * u2_ld + c0));
        const int g0 = (int)(lr0 * (uint32_t)kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
        w6n_quant_pack_bf16_row(uv0, true, g0, lig, 0, dst_sc, acc);

        uint4 uv1 = z4;
        if (has1) {
            uv1 = *(const uint4*)(u + (long)(row_base + lr1) * u_ld + c0);
            if (u2 && reduce_u2)
                uv1 = w6n_fold2_bf16(uv1, *(const uint4*)(u2 + (long)(row_base + lr1) * u2_ld + c0));
        }
        const int g1 = has1 ? (int)(lr1 * (uint32_t)kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : 0;
        w6n_quant_pack_bf16_row(uv1, has1, g1, lig, 1, dst_sc, acc);

        const long pbase = ((long)rp * kWht6Waves + wave) * 96L + lane;
#pragma unroll
        for (int wi = 0; wi < 3; ++wi) dst_pay[pbase + (long)wi * 32L] = acc[wi];
    }
}

template <class T>
__device__ __forceinline__ const T* w6n_karg_reload() {
    const auto* p4 = __builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(p4));
    return (const T*)p4;
}

struct W6NrankKargs {
    const uint16_t* u;
    const uint16_t* u2;
    const void*     wl;
    const void*     rl;
    uint16_t*       S;
    const void*     r1_l;
    const float*    w1_g;
    const void*     r2_l;
    const float*    w2_g;
    int8_t*         q8_1;
    float*          s8_1;
    uint16_t*       x_1;
    int8_t*         q8_2;
    float*          s8_2;
    uint16_t*       x_2;
    const W6PeerTab* ptab;
    char*           my_scratch;
    char*           loc_pack;
    unsigned int*   my_flags;
    unsigned int*   seq_ctrs;
    uint32_t        M;
    int             ns;
    int             use_nt_s;
    uint32_t        max_chunk_rows;
    uint32_t        u_ld, u2_ld, s_ld;
    uint32_t        q1_ld, sc1_ld, x1_ld;
    uint32_t        q2_ld, sc2_ld, x2_ld;
    int             w_bf16, r_bf16, r1_bf16, r2_bf16;
    uint32_t        w_st, r_st, r1_st, r2_st;
    float           mf, eps;
    int             reduce_u2;
    uint32_t        slot_bytes, loc_slot_bytes;
    unsigned int    nbw;
    int             rank;
};
static_assert(sizeof(W6NrankKargs) < 992, "W6NrankKargs exceeds RAD_CHAIN_KARG_OFF");

/* Shared 2-shot WHT6 kernel for 1-port / 2-port read or final readout (READOUT=true). */
template <int WS, int PORTS, int SUB, int FIXED_NS, bool READOUT>
__global__ __launch_bounds__(kWht6Thr)
void ar_nrank_wres_write_read_wht6_kernel(W6NrankKargs a0) {
    w6n_link_wake<WS>(a0.ptab);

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

    if (tid < (uint32_t)a0.ns) {
        s_beta[tid]  = w6n_rnd_bf16(2.0f * w6n_sigm_f32(w6n_coef_f32(a0.wl, a0.w_bf16, (long)a0.w_st, (int)tid)));
        const float fg = a0.mf * w6n_sigm_f32(-w6n_coef_f32(a0.rl, a0.r_bf16, (long)a0.r_st, (int)tid));
        s_gamma[tid] = w6n_rnd_bf16(1.0f - fg);
        s_f1[tid]    = w6n_rnd_bf16(w6n_sigm_f32(w6n_coef_f32(a0.r1_l, a0.r1_bf16, (long)a0.r1_st, (int)tid)));
        if constexpr (!READOUT && PORTS == 2)
            s_f2[tid] = w6n_rnd_bf16(w6n_sigm_f32(w6n_coef_f32(a0.r2_l, a0.r2_bf16, (long)a0.r2_st, (int)tid)));
    }

    uint32_t par = 0u;
    auto process_row = [&](uint32_t row, const float (&uv_in)[kWht6Epl]) {
        const W6NrankKargs* const kr = w6n_karg_reload<W6NrankKargs>();
        float uv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) uv[j] = uv_in[j];
        w6n_add_u2_if_post(uv, kr->u2, row, c0, (long)kr->u2_ld, kr->reduce_u2);

        uint16_t* const srow = kr->S + (long)row * (long)kr->s_ld;
        const int use_nt = kr->use_nt_s;
        float a1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        float a2[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

        auto step_stream = [&](int s) {
            uint16_t* const sp = srow + (long)s * kN + c0;
            const r4d_u32x4 sw = w6n_load_u4(sp, use_nt);
            const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
            const float f2 = (!READOUT && PORTS == 2) ? s_f2[s] : 0.0f;
            r4d_u32x4 out;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = w6n_rnd_bf16(w6n_bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = w6n_rnd_bf16(w6n_bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = w6n_rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = w6n_rne_bf16(k1 + uv[2 * q + 1] * bt);
                out[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                const float sv0 = w6n_bf_f32(h0), sv1 = w6n_bf_f32(h1);
                a1[2 * q]     += f1 * sv0;
                a1[2 * q + 1] += f1 * sv1;
                if constexpr (!READOUT && PORTS == 2) {
                    a2[2 * q]     += f2 * sv0;
                    a2[2 * q + 1] += f2 * sv1;
                }
            }
            w6n_store_u4(sp, out, use_nt);
        };

        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) step_stream(s);
        } else {
            for (int s = 0; s < kr->ns; ++s) step_stream(s);
        }

        float rd1[8], rd2[8];
        float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v1 = w6n_rnd_bf16(a1[j]);
            rd1[j] = v1;
            ss1 = fmaf(v1, v1, ss1);
            if constexpr (!READOUT && PORTS == 2) {
                const float v2 = w6n_rnd_bf16(a2[j]);
                rd2[j] = v2;
                ss2 = fmaf(v2, v2, ss2);
            }
        }
        ss1 = w6n_wave_sum_f(ss1);
        if constexpr (!READOUT && PORTS == 2) ss2 = w6n_wave_sum_f(ss2);
        if (lane == 0) {
            s_ss1[par][wave] = ss1;
            if constexpr (!READOUT && PORTS == 2) s_ss2[par][wave] = ss2;
        }
        lds_barrier();

        const W6NrankKargs* const ke = w6n_karg_reload<W6NrankKargs>();
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWht6Waves; ++w) {
            t1 += s_ss1[par][w];
            if constexpr (!READOUT && PORTS == 2) t2 += s_ss2[par][w];
        }
        const float4 g1_0 = *(const float4*)(ke->w1_g + c0);
        const float4 g1_1 = *(const float4*)(ke->w1_g + c0 + 4u);
        if constexpr (READOUT) {
            const float rs = rsqrtf(t1 * (1.0f / (float)kN) + ke->eps);
            const float gw_v[8] = { g1_0.x, g1_0.y, g1_0.z, g1_0.w, g1_1.x, g1_1.y, g1_1.z, g1_1.w };
            uint16_t ob[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ob[j] = w6n_rne_bf16((rd1[j] * rs) * gw_v[j]);
            *(uint4*)(ke->x_1 + (long)row * (long)ke->x1_ld + c0) = make_uint4(
                (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        } else {
            const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + ke->eps);
            w6n_emit_port_g<SUB>(rd1, rs1, g1_0, g1_1, ke->q8_1, ke->s8_1, ke->x_1, row, tid, wave, lane,
                                 (long)ke->q1_ld, (long)ke->sc1_ld, (long)ke->x1_ld);
            if constexpr (PORTS == 2) {
                const float4 g2_0 = *(const float4*)(ke->w2_g + c0);
                const float4 g2_1 = *(const float4*)(ke->w2_g + c0 + 4u);
                const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + ke->eps);
                w6n_emit_port_g<SUB>(rd2, rs2, g2_0, g2_1, ke->q8_2, ke->s8_2, ke->x_2, row, tid, wave, lane,
                                     (long)ke->q2_ld, (long)ke->sc2_ld, (long)ke->x2_ld);
            }
        }
        par ^= 1u;
    };

    const uint32_t M_tot = a0.M;
    const uint32_t chunk_step = a0.max_chunk_rows;
    for (uint32_t c_base = 0u; c_base < M_tot; c_base += chunk_step) {
        const W6NrankKargs* const kp1 = w6n_karg_reload<W6NrankKargs>();
        const uint32_t C       = min(chunk_step, M_tot - c_base);
        const uint32_t max_dn  = (C + (uint32_t)WS - 1u) / (uint32_t)WS;
        const uint32_t s_pairs = (max_dn + 1u) >> 1;
        const long p1_sc_off   = (long)s_pairs * kPairPayBytes;
        const long p2_off      = p1_sc_off + (long)s_pairs * kPairScBytes;
        const long p2_sc_off   = p2_off + p1_sc_off;

        w6n_seq_take2(kp1->seq_ctrs, kp1->nbw, s_seq, s_slot);
        const unsigned int sq1 = s_seq;
        const unsigned int sq2 = sq1 + 1u;
        const size_t slot      = (size_t)s_slot;
        const size_t peer_byte_off = (slot * (size_t)WS + (size_t)kp1->rank) * (size_t)kp1->slot_bytes;
        char* const loc_base       = kp1->loc_pack + slot * (size_t)kp1->loc_slot_bytes;

        /* Phase 1: Reduce-Scatter WHT6-encoded row shards to each owner rank. */
        uint32_t my_r0 = 0u, my_dn = 0u;
        w6n_row_slice(C, WS, kp1->rank, my_r0, my_dn);
        const uint32_t my_np  = (my_dn + 1u) >> 1;
        const uint32_t my_rp0 = (uint32_t)(((uint64_t)bk * my_np) / nb);
        const uint32_t my_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * my_np) / nb);
        if (my_rp0 < my_rp1) {
            w6n_push_shard(kp1->u, kp1->u2, (long)kp1->u_ld, (long)kp1->u2_ld, kp1->reduce_u2,
                           c_base + my_r0, my_dn, my_rp0, my_rp1,
                           wave, lane, lig, gw, c0,
                           reinterpret_cast<uint32_t*>(loc_base),
                           reinterpret_cast<uint16_t*>(loc_base + p1_sc_off));
        }
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const int dst_r = kp1->ptab->rank[p];
            uint32_t d_r0 = 0u, d_dn = 0u;
            w6n_row_slice(C, WS, dst_r, d_r0, d_dn);
            const uint32_t d_np  = (d_dn + 1u) >> 1;
            const uint32_t d_rp0 = (uint32_t)(((uint64_t)bk * d_np) / nb);
            const uint32_t d_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * d_np) / nb);
            if (d_rp0 < d_rp1) {
                char* const dst_base = reinterpret_cast<char*>(kp1->ptab->scratch[p]) + peer_byte_off;
                w6n_push_shard(kp1->u, kp1->u2, (long)kp1->u_ld, (long)kp1->u2_ld, kp1->reduce_u2,
                               c_base + d_r0, d_dn, d_rp0, d_rp1,
                               wave, lane, lig, gw, c0,
                               reinterpret_cast<uint32_t*>(dst_base),
                               reinterpret_cast<uint16_t*>(dst_base + p1_sc_off));
            }
        }

        w6n_handshake<WS>(kp1->ptab, kp1->my_flags, bk, kp1->rank, sq1);

        /* Phase 2: Sum WS WHT64-domain shards in ascending rank order, re-quant in WHT64 domain,
         * broadcast to all WS-1 peers, and overlap own rows' wres_write + read with PCIe drain. */
        for (uint32_t rp = my_rp0; rp < my_rp1; ++rp) {
            const W6NrankKargs* const kp2 = w6n_karg_reload<W6NrankKargs>();
            const size_t sb2 = (size_t)kp2->slot_bytes;
            const size_t pbo2 = (slot * (size_t)WS + (size_t)kp2->rank) * sb2;
            char* const msb2  = kp2->my_scratch + slot * (size_t)WS * sb2;
            char* const lb2   = kp2->loc_pack   + slot * (size_t)kp2->loc_slot_bytes;

            const uint32_t lr0 = rp * 2u;
            const uint32_t lr1 = lr0 + 1u;
            const bool has1 = (lr1 < my_dn);
            const long pbase = ((long)rp * kWht6Waves + wave) * 96L + lane;
            const int g0 = (int)(lr0 * (uint32_t)kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
            const int g1 = has1 ? (int)(lr1 * (uint32_t)kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw)) : 0;

            float acc0[kWht6Epl] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            float acc1[kWht6Epl] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll 1
            for (int r = 0; r < WS; ++r) {
                const char* const sbase = (r == kp2->rank) ? lb2 : (msb2 + (size_t)r * sb2);
                const uint32_t* const spay = reinterpret_cast<const uint32_t*>(sbase);
                const uint16_t* const ssc  = reinterpret_cast<const uint16_t*>(sbase + p1_sc_off);
                uint32_t pk[3];
#pragma unroll
                for (int wi = 0; wi < 3; ++wi) pk[wi] = spay[pbase + (long)wi * 32L];
                const float sc0 = __uint_as_float((uint32_t)ssc[g0] << 16);
                w6n_unpack_accum(pk, sc0, 0, acc0);
                if (has1) {
                    const float sc1 = __uint_as_float((uint32_t)ssc[g1] << 16);
                    w6n_unpack_accum(pk, sc1, 1, acc1);
                }
            }

            uint32_t p2_acc[3] = { 0u, 0u, 0u };
            uint16_t sc16_0 = 0u, sc16_1 = 0u;
            sc16_0 = w6n_quant_wht_row(acc0, false, g0, lig, 0, nullptr, p2_acc);
            if (has1) sc16_1 = w6n_quant_wht_row(acc1, false, g1, lig, 1, nullptr, p2_acc);

#pragma unroll 1
            for (int p = 0; p < WS - 1; ++p) {
                char* const dst_base = reinterpret_cast<char*>(kp2->ptab->scratch[p]) + pbo2;
                uint32_t* const dpay = reinterpret_cast<uint32_t*>(dst_base + p2_off);
                uint16_t* const dsc  = reinterpret_cast<uint16_t*>(dst_base + p2_sc_off);
#pragma unroll
                for (int wi = 0; wi < 3; ++wi) dpay[pbase + (long)wi * 32L] = p2_acc[wi];
                if (lig == 0) {
                    dsc[g0] = sc16_0;
                    if (has1) dsc[g1] = sc16_1;
                }
            }

            /* Overlap own rows' inverse WHT64 + wres_write + read with Phase-2 PCIe drain. */
            float uv0[kWht6Epl];
            w6n_unpack_inv_bf16(p2_acc, __uint_as_float((uint32_t)sc16_0 << 16), lig, 0, uv0);
            process_row(c_base + my_r0 + lr0, uv0);
            if (has1) {
                float uv1[kWht6Epl];
                w6n_unpack_inv_bf16(p2_acc, __uint_as_float((uint32_t)sc16_1 << 16), lig, 1, uv1);
                process_row(c_base + my_r0 + lr1, uv1);
            }
        }

        const W6NrankKargs* const kp3 = w6n_karg_reload<W6NrankKargs>();
        w6n_handshake<WS>(kp3->ptab, kp3->my_flags, bk, kp3->rank, sq2);

        /* Unpack each peer's Phase-2 WHT6 packet and run wres_write + read. */
#pragma unroll 1
        for (int p = 0; p < WS - 1; ++p) {
            const W6NrankKargs* const kp4 = w6n_karg_reload<W6NrankKargs>();
            const int owner = kp4->ptab->rank[p];
            uint32_t o_r0 = 0u, o_dn = 0u;
            w6n_row_slice(C, WS, owner, o_r0, o_dn);
            const uint32_t o_np  = (o_dn + 1u) >> 1;
            const uint32_t o_rp0 = (uint32_t)(((uint64_t)bk * o_np) / nb);
            const uint32_t o_rp1 = (uint32_t)(((uint64_t)(bk + 1u) * o_np) / nb);
            const size_t sb4 = (size_t)kp4->slot_bytes;
            const char* const sbase = kp4->my_scratch + (slot * (size_t)WS + (size_t)owner) * sb4;
            const uint32_t* const spay = reinterpret_cast<const uint32_t*>(sbase + p2_off);
            const uint16_t* const ssc  = reinterpret_cast<const uint16_t*>(sbase + p2_sc_off);
            for (uint32_t rp = o_rp0; rp < o_rp1; ++rp) {
                const uint32_t lr0 = rp * 2u;
                const uint32_t lr1 = lr0 + 1u;
                const bool has1 = (lr1 < o_dn);
                const long pbase = ((long)rp * kWht6Waves + wave) * 96L + lane;
                uint32_t pk[3];
#pragma unroll
                for (int wi = 0; wi < 3; ++wi) pk[wi] = spay[pbase + (long)wi * 32L];
                const int g0 = (int)(lr0 * (uint32_t)kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                float uv0[kWht6Epl];
                w6n_unpack_inv_bf16(pk, __uint_as_float((uint32_t)ssc[g0] << 16), lig, 0, uv0);
                process_row(c_base + o_r0 + lr0, uv0);
                if (has1) {
                    const int g1 = (int)(lr1 * (uint32_t)kWht6GrpRow + (uint32_t)(wave * kWht6Gpw + gw));
                    float uv1[kWht6Epl];
                    w6n_unpack_inv_bf16(pk, __uint_as_float((uint32_t)ssc[g1] << 16), lig, 1, uv1);
                    process_row(c_base + o_r0 + lr1, uv1);
                }
            }
        }
        if (c_base + chunk_step < M_tot) lds_barrier();
    }
}

int w6n_coef_ok(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (long)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

int w6n_launch_read_impl(const RadArgs* a, RadStream s, int ports) {
    NemoArNrankWht6Handles h{};
    if (r4d_nemo_ar_nrank_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);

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

    if (M < 1 || M > 65535 || n != kN || ns < 1 || ns > kMaxStreams || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    const long max_s_pairs = std::min<long>(h.slot_bytes / (2L * kPairTotBytes),
                                            h.loc_slot_bytes / kPairTotBytes);
    if (max_s_pairs < 1L) return R4D_NO(RAD_E_STATE);
    const uint32_t max_chunk_rows = (uint32_t)(max_s_pairs * 2L * (long)h.world);

    if (tu->rank != 2 || tu->stride[1] != 1 || (long)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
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
    if (w6n_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6n_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6n_coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        (ports == 2 && w6n_coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK))
        return R4D_NO(RAD_E_SHAPE);

    const int use_nt_s = ((long)M * (long)ns * (long)kN * 2L >= kNtSBytes) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)kArMaxBlocks;
    const uint32_t max_nb  = std::min<uint32_t>(kWht6MaxBlks, (uint32_t)h.max_blocks);
    const long first_c     = std::min<long>(M, (long)max_chunk_rows);
    const long first_np    = (((first_c + h.world - 1) / h.world) + 1) / 2;
    const uint32_t nblk    = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)first_np));
    const hipStream_t st   = (hipStream_t)s;
    const W6PeerTab* const pt = reinterpret_cast<const W6PeerTab*>(h.peer_tab);

    const W6NrankKargs ka{
        (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
        tr1->data, (const float*)tw1->data,
        (ports == 2) ? tr2->data : nullptr,
        (ports == 2) ? (const float*)tw2->data : nullptr,
        (int8_t*)tq1->data, (float*)tc1->data, x1ptr,
        (ports == 2) ? (int8_t*)tq2->data : nullptr,
        (ports == 2) ? (float*)tc2->data : nullptr, x2ptr,
        pt, (char*)h.my_scratch, (char*)h.loc_pack, h.my_flags, h.seq_ctrs,
        (uint32_t)M, ns, use_nt_s, max_chunk_rows,
        (uint32_t)tu->stride[0], (uint32_t)u2_ld, (uint32_t)ts->stride[0],
        (uint32_t)tq1->stride[0], (uint32_t)tc1->stride[0], (uint32_t)x1_ld,
        (ports == 2) ? (uint32_t)tq2->stride[0] : 0u,
        (ports == 2) ? (uint32_t)tc2->stride[0] : 0u, (uint32_t)x2_ld,
        w_bf16, r_bf16, r1_bf16, r2_bf16,
        (uint32_t)w_st, (uint32_t)r_st, (uint32_t)r1_st, (uint32_t)r2_st,
        mf, eps, red_u2,
        (uint32_t)h.slot_bytes, (uint32_t)h.loc_slot_bytes, cap_nbw, h.rank
    };

#define W6N_EMIT(WS_, P_, SUB_, FNS_) \
    R4D_EMIT(st, (ar_nrank_wres_write_read_wht6_kernel<WS_, P_, SUB_, FNS_, false>), \
             dim3(nblk), dim3(kWht6Thr), 0, ka)

#define W6N_DISPATCH(WS_) do { \
    if (ns == 3) { \
        if (ports == 2) return (grp == 256) ? W6N_EMIT(WS_, 2, 2, 3) : W6N_EMIT(WS_, 2, 1, 3); \
        return (grp == 256) ? W6N_EMIT(WS_, 1, 2, 3) : W6N_EMIT(WS_, 1, 1, 3); \
    } \
    if (ports == 2) return (grp == 256) ? W6N_EMIT(WS_, 2, 2, 0) : W6N_EMIT(WS_, 2, 1, 0); \
    return (grp == 256) ? W6N_EMIT(WS_, 1, 2, 0) : W6N_EMIT(WS_, 1, 1, 0); \
} while (0)

    if (h.world == 4) W6N_DISPATCH(4);
    W6N_DISPATCH(8);
#undef W6N_DISPATCH
#undef W6N_EMIT
}

}  /* namespace */

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read_wht6_i8g(const RadArgs* a, RadStream s) {
    return w6n_launch_read_impl(a, s, 1);
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_read2_wht6_i8g(const RadArgs* a, RadStream s) {
    return w6n_launch_read_impl(a, s, 2);
}

extern "C" int r4d_rad_nemo_ar_nrank_wres_write_readout_wht6_rmsnorm(const RadArgs* a, RadStream s) {
    NemoArNrankWht6Handles h{};
    if (r4d_nemo_ar_nrank_wht6_access(a->instance, &h) != RAD_OK) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 8) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tu  = r4d_opt(a, 0);
    const RadTensor* tu2 = r4d_opt(a, 1);
    const RadTensor* twl = r4d_opt(a, 2);
    const RadTensor* trl = r4d_opt(a, 3);
    const RadTensor* ts  = r4d_opt(a, 4);
    const RadTensor* tro = r4d_opt(a, 5);
    const RadTensor* two = r4d_opt(a, 6);
    const RadTensor* ty  = r4d_opt(a, 7);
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

    if (M < 1 || M > 65535 || n != kN || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    const long max_s_pairs = std::min<long>(h.slot_bytes / (2L * kPairTotBytes),
                                            h.loc_slot_bytes / kPairTotBytes);
    if (max_s_pairs < 1L) return R4D_NO(RAD_E_STATE);
    const uint32_t max_chunk_rows = (uint32_t)(max_s_pairs * 2L * (long)h.world);

    if (tu->rank != 2 || tu->stride[1] != 1 || (long)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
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
    if (w6n_coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        w6n_coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        w6n_coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const int use_nt_s = ((long)M * (long)ns * (long)kN * 2L >= kNtSBytes) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)kArMaxBlocks;
    const uint32_t max_nb  = std::min<uint32_t>(kWht6MaxBlks, (uint32_t)h.max_blocks);
    const long first_c     = std::min<long>(M, (long)max_chunk_rows);
    const long first_np    = (((first_c + h.world - 1) / h.world) + 1) / 2;
    const uint32_t nblk    = std::min<uint32_t>(max_nb, std::max<uint32_t>(1u, (uint32_t)first_np));
    const hipStream_t st   = (hipStream_t)s;
    const W6PeerTab* const pt = reinterpret_cast<const W6PeerTab*>(h.peer_tab);

    const W6NrankKargs ka{
        (const uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
        tro->data, (const float*)two->data, nullptr, nullptr,
        nullptr, nullptr, (uint16_t*)ty->data, nullptr, nullptr, nullptr,
        pt, (char*)h.my_scratch, (char*)h.loc_pack, h.my_flags, h.seq_ctrs,
        (uint32_t)M, ns, use_nt_s, max_chunk_rows,
        (uint32_t)tu->stride[0], (uint32_t)u2_ld, (uint32_t)ts->stride[0],
        0u, 0u, (uint32_t)ty->stride[0], 0u, 0u, 0u,
        w_bf16, r_bf16, ro_bf16, 0,
        (uint32_t)w_st, (uint32_t)r_st, (uint32_t)ro_st, 1u,
        mf, eps, red_u2,
        (uint32_t)h.slot_bytes, (uint32_t)h.loc_slot_bytes, cap_nbw, h.rank
    };

#define W6N_RO_EMIT(WS_, FNS_) \
    R4D_EMIT(st, (ar_nrank_wres_write_read_wht6_kernel<WS_, 1, 2, FNS_, true>), \
             dim3(nblk), dim3(kWht6Thr), 0, ka)

    if (h.world == 4) return (ns == 3) ? W6N_RO_EMIT(4, 3) : W6N_RO_EMIT(4, 0);
    return (ns == 3) ? W6N_RO_EMIT(8, 3) : W6N_RO_EMIT(8, 0);
#undef W6N_RO_EMIT
}
