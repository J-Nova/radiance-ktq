// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_qkv_norm_rope_kv.hip -- vectorized RDNA 4 (gfx1201) per-head Q/K/V RMSNorm + NeoX /
 * proportional RoPE + paged KV store and per-step RoPE cos/sin table generator for Gemma 4.
 *
 * Exports three chained ops:
 *   1. g4_rope_table: computes [M, 2 * nfreq] f32 ([cos_0..nfreq-1, sin_0..nfreq-1]) once per
 *      step per attention class (sliding hd=256 rot=256, global hd=512 rot=128 head-ladder).
 *   2. g4_qkv_norm_rope_kv: 1 WG (256 threads = 8 waves) per token row, 1 wave per head
 *      (uint2 for hd=256, uint4 for hd=512 -> 256B/512B coalesced). Reads precomputed cos_sin,
 *      handles weightless v_norm and v_from_k (single raw K read in registers, reused inv_rms),
 *      and writes only Q + paged KV cache (bf16 or i8), skipping dead BF16 k/v writebacks.
 *   3. qkv_norm_rope_kv_store: stock ABI 53 op for head_dim in {256, 512} (bf16/i8 KV). Computes
 *      s_cos/s_sin once per token row in LDS across all heads, uses the same vectorized wave body,
 *      and preserves full stock contract (writing Q, K, V, and paged KV cache).
 *
 * Must compile with -ffp-contract=off.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_g4_qkv_norm_rope_kv.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace {

constexpr uint32_t kWave      = 32u;
constexpr uint32_t kPackThr   = 256u;
constexpr uint32_t kPackWaves = kPackThr / kWave;  /* 8 waves per token row */
constexpr uint32_t kTabThr    = 128u;              /* 4 waves per token row for g4_rope_table */
constexpr uint32_t kTabWaves  = kTabThr / kWave;

enum {
    KV_BF16 = 1,
    KV_I8   = 2,
};

/* ================================================================== g4_rope_table */

struct G4RopeTabArgs {
    const int32_t* pos;
    float*         cs_out;
    uint32_t       M;
    uint32_t       cs_ld;
    uint32_t       nfreq;
    int            den;
    float          theta;
    float          rscale;
};
static_assert(std::is_trivially_copyable_v<G4RopeTabArgs>, "G4RopeTabArgs must be POD");
static_assert(sizeof(G4RopeTabArgs) <= RAD_CHAIN_KARG_OFF, "G4RopeTabArgs exceeds chain kernarg budget");

__device__ __forceinline__ void g4_rope_table_body(G4RopeTabArgs A) {
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t nb  = (uint32_t)gridDim.x;
    const float    div = (A.rscale != 0.0f) ? A.rscale : 1.0f;

    /* Precompute thread's up to 2 inverse frequencies once across persistent token rows (nfreq <= 256). */
    const bool  ok0  = tid < A.nfreq;
    const bool  ok1  = (tid + kTabThr) < A.nfreq;
    const float inv0 = ok0 ? (1.0f / powf(A.theta, (float)(2u * tid) / (float)A.den)) : 0.0f;
    const float inv1 = ok1 ? (1.0f / powf(A.theta, (float)(2u * (tid + kTabThr)) / (float)A.den)) : 0.0f;

    for (uint32_t m = (uint32_t)blockIdx.x; m < A.M; m += nb) {
        const float p0 = (float)A.pos[m] / div;
        float* const dst = A.cs_out + (size_t)m * A.cs_ld;
        if (ok0) {
            float s = 0.0f, c = 1.0f;
            sincosf(p0 * inv0, &s, &c);
            dst[tid]           = c;
            dst[A.nfreq + tid] = s;
        }
        if (ok1) {
            float s = 0.0f, c = 1.0f;
            sincosf(p0 * inv1, &s, &c);
            dst[tid + kTabThr]           = c;
            dst[A.nfreq + tid + kTabThr] = s;
        }
    }
}

template <class CH>
__global__ __launch_bounds__(kTabThr) void g4_rope_table_kernel(G4RopeTabArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_rope_table_body(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== g4_qkv_norm_rope_kv + stock */

struct G4QkvNrKvArgs {
    uint16_t*      q;
    uint16_t*      k;
    uint16_t*      v;
    const int32_t* pos;
    const float*   cos_sin;
    const void*    qw;
    const void*    kw;
    const int32_t* slot;
    void*          kvc;
    uint32_t       M;
    uint32_t       nq;
    uint32_t       nkv;
    uint32_t       q_ld;
    uint32_t       k_ld;
    uint32_t       v_ld;
    uint32_t       cs_ld;
    uint32_t       rot;
    uint32_t       nfreq;
    uint32_t       n_pos;
    uint32_t       n_slot;
    uint32_t       block_size;
    uint32_t       n_blocks;
    int            den;
    uint32_t       vnorm;
    float          eps;
    float          wadd;
    float          q_mult;
    float          theta;
    float          rscale;
};
static_assert(std::is_trivially_copyable_v<G4QkvNrKvArgs>, "G4QkvNrKvArgs must be POD");
static_assert(sizeof(G4QkvNrKvArgs) <= RAD_CHAIN_KARG_OFF, "G4QkvNrKvArgs exceeds chain kernarg budget");

__device__ __forceinline__ uint32_t pack_i8x4(int q0, int q1, int q2, int q3) {
    return ((uint32_t)(uint8_t)(int8_t)q0)       |
           ((uint32_t)(uint8_t)(int8_t)q1 << 8)  |
           ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
           ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}

__device__ __forceinline__ int quant_i8_127(float val, float inv) {
    return (int)fminf(fmaxf(rintf(val * inv), -127.0f), 127.0f);
}

template <uint32_t HD, bool WF32>
__device__ __forceinline__ void load_gain_half(
    const void* __restrict__ w, uint32_t off, float wadd, float (&g)[HD / 64u]) {
    constexpr uint32_t EPL = HD / 64u;
    if (!w) {
#pragma unroll
        for (uint32_t i = 0u; i < EPL; ++i) g[i] = 1.0f;
        return;
    }
    if constexpr (WF32) {
        const float* wf = reinterpret_cast<const float*>(w) + off;
        if constexpr (EPL == 4u) {
            const float4 v = *reinterpret_cast<const float4*>(wf);
            g[0] = v.x + wadd; g[1] = v.y + wadd; g[2] = v.z + wadd; g[3] = v.w + wadd;
        } else {
            const float4 v0 = *reinterpret_cast<const float4*>(wf);
            const float4 v1 = *reinterpret_cast<const float4*>(wf + 4u);
            g[0] = v0.x + wadd; g[1] = v0.y + wadd; g[2] = v0.z + wadd; g[3] = v0.w + wadd;
            g[4] = v1.x + wadd; g[5] = v1.y + wadd; g[6] = v1.z + wadd; g[7] = v1.w + wadd;
        }
    } else {
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(w) + off);
        if constexpr (EPL == 4u) {
            const uint2 v = *reinterpret_cast<const uint2*>(wb);
            g[0] = bf16w_lo(v.x) + wadd; g[1] = bf16w_hi(v.x) + wadd;
            g[2] = bf16w_lo(v.y) + wadd; g[3] = bf16w_hi(v.y) + wadd;
        } else {
            const uint4 v = *reinterpret_cast<const uint4*>(wb);
            g[0] = bf16w_lo(v.x) + wadd; g[1] = bf16w_hi(v.x) + wadd;
            g[2] = bf16w_lo(v.y) + wadd; g[3] = bf16w_hi(v.y) + wadd;
            g[4] = bf16w_lo(v.z) + wadd; g[5] = bf16w_hi(v.z) + wadd;
            g[6] = bf16w_lo(v.w) + wadd; g[7] = bf16w_hi(v.w) + wadd;
        }
    }
}

template <uint32_t HD>
__device__ __forceinline__ void load_bf16_half(
    const uint16_t* __restrict__ ptr, uint32_t lane, uint32_t (&w)[HD / 128u]) {
    constexpr uint32_t WPL = HD / 128u;
    if constexpr (WPL == 2u) {
        const uint2 v = reinterpret_cast<const uint2*>(ptr)[lane];
        w[0] = v.x; w[1] = v.y;
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(ptr)[lane];
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    }
}

template <uint32_t HD>
__device__ __forceinline__ void store_bf16_half(
    uint16_t* __restrict__ ptr, uint32_t lane, const uint32_t (&w)[HD / 128u]) {
    constexpr uint32_t WPL = HD / 128u;
    if constexpr (WPL == 2u) {
        reinterpret_cast<uint2*>(ptr)[lane] = make_uint2(w[0], w[1]);
    } else {
        reinterpret_cast<uint4*>(ptr)[lane] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

template <uint32_t HD, int KV>
__device__ __forceinline__ void store_kv_wave(
    void* __restrict__ kvc, size_t r0, uint32_t lane,
    const uint32_t (&k_lo)[HD / 128u], const uint32_t (&k_hi)[HD / 128u],
    const uint32_t (&v_lo)[HD / 128u], const uint32_t (&v_hi)[HD / 128u]) {
    constexpr uint32_t HALF = HD / 2u;
    constexpr uint32_t WPL  = HD / 128u;
    if constexpr (KV == KV_BF16) {
        uint16_t* const dst = reinterpret_cast<uint16_t*>(kvc) + r0;
        store_bf16_half<HD>(dst,             lane, k_lo);
        store_bf16_half<HD>(dst + HALF,      lane, k_hi);
        store_bf16_half<HD>(dst + HD,        lane, v_lo);
        store_bf16_half<HD>(dst + HD + HALF, lane, v_hi);
    } else {
        float kf_lo[2u * WPL], kf_hi[2u * WPL], vf_lo[2u * WPL], vf_hi[2u * WPL];
        float km = 0.0f, vm = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < WPL; ++j) {
            kf_lo[2u * j]     = bf16w_lo(k_lo[j]);
            kf_lo[2u * j + 1] = bf16w_hi(k_lo[j]);
            kf_hi[2u * j]     = bf16w_lo(k_hi[j]);
            kf_hi[2u * j + 1] = bf16w_hi(k_hi[j]);
            vf_lo[2u * j]     = bf16w_lo(v_lo[j]);
            vf_lo[2u * j + 1] = bf16w_hi(v_lo[j]);
            vf_hi[2u * j]     = bf16w_lo(v_hi[j]);
            vf_hi[2u * j + 1] = bf16w_hi(v_hi[j]);
            km = fmaxf(km, fmaxf(fmaxf(fabsf(kf_lo[2u * j]), fabsf(kf_lo[2u * j + 1])),
                                 fmaxf(fabsf(kf_hi[2u * j]), fabsf(kf_hi[2u * j + 1]))));
            vm = fmaxf(vm, fmaxf(fmaxf(fabsf(vf_lo[2u * j]), fabsf(vf_lo[2u * j + 1])),
                                 fmaxf(fabsf(vf_hi[2u * j]), fabsf(vf_hi[2u * j + 1]))));
        }
        km = r4d_wave_max(km);
        vm = r4d_wave_max(vm);

        const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
        const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
        const float ksc = (float)k16;
        const float vsc = (float)v16;
        const float iks = ksc > 0.0f ? (1.0f / ksc) : 0.0f;
        const float ivs = vsc > 0.0f ? (1.0f / vsc) : 0.0f;

        uint8_t* const dst = reinterpret_cast<uint8_t*>(kvc) + r0;
        uint32_t* const d32 = reinterpret_cast<uint32_t*>(dst);
        if constexpr (WPL == 2u) {
            d32[lane]       = pack_i8x4(quant_i8_127(kf_lo[0], iks), quant_i8_127(kf_lo[1], iks),
                                        quant_i8_127(kf_lo[2], iks), quant_i8_127(kf_lo[3], iks));
            d32[32u + lane] = pack_i8x4(quant_i8_127(kf_hi[0], iks), quant_i8_127(kf_hi[1], iks),
                                        quant_i8_127(kf_hi[2], iks), quant_i8_127(kf_hi[3], iks));
            d32[64u + lane] = pack_i8x4(quant_i8_127(vf_lo[0], ivs), quant_i8_127(vf_lo[1], ivs),
                                        quant_i8_127(vf_lo[2], ivs), quant_i8_127(vf_lo[3], ivs));
            d32[96u + lane] = pack_i8x4(quant_i8_127(vf_hi[0], ivs), quant_i8_127(vf_hi[1], ivs),
                                        quant_i8_127(vf_hi[2], ivs), quant_i8_127(vf_hi[3], ivs));
        } else {
            /* Row stride 2*512+4 = 1028 B is 4-byte aligned (odd slots are not 8-byte aligned). */
            d32[2u * lane]             = pack_i8x4(quant_i8_127(kf_lo[0], iks), quant_i8_127(kf_lo[1], iks),
                                                   quant_i8_127(kf_lo[2], iks), quant_i8_127(kf_lo[3], iks));
            d32[2u * lane + 1u]        = pack_i8x4(quant_i8_127(kf_lo[4], iks), quant_i8_127(kf_lo[5], iks),
                                                   quant_i8_127(kf_lo[6], iks), quant_i8_127(kf_lo[7], iks));
            d32[64u + 2u * lane]       = pack_i8x4(quant_i8_127(kf_hi[0], iks), quant_i8_127(kf_hi[1], iks),
                                                   quant_i8_127(kf_hi[2], iks), quant_i8_127(kf_hi[3], iks));
            d32[64u + 2u * lane + 1u]  = pack_i8x4(quant_i8_127(kf_hi[4], iks), quant_i8_127(kf_hi[5], iks),
                                                   quant_i8_127(kf_hi[6], iks), quant_i8_127(kf_hi[7], iks));
            d32[128u + 2u * lane]      = pack_i8x4(quant_i8_127(vf_lo[0], ivs), quant_i8_127(vf_lo[1], ivs),
                                                   quant_i8_127(vf_lo[2], ivs), quant_i8_127(vf_lo[3], ivs));
            d32[128u + 2u * lane + 1u] = pack_i8x4(quant_i8_127(vf_lo[4], ivs), quant_i8_127(vf_lo[5], ivs),
                                                   quant_i8_127(vf_lo[6], ivs), quant_i8_127(vf_lo[7], ivs));
            d32[192u + 2u * lane]      = pack_i8x4(quant_i8_127(vf_hi[0], ivs), quant_i8_127(vf_hi[1], ivs),
                                                   quant_i8_127(vf_hi[2], ivs), quant_i8_127(vf_hi[3], ivs));
            d32[192u + 2u * lane + 1u] = pack_i8x4(quant_i8_127(vf_hi[4], ivs), quant_i8_127(vf_hi[5], ivs),
                                                   quant_i8_127(vf_hi[6], ivs), quant_i8_127(vf_hi[7], ivs));
        }
        if (lane == 0u) {
            const uint32_t sc_pair =
                (uint32_t)__builtin_bit_cast(uint16_t, k16) |
                ((uint32_t)__builtin_bit_cast(uint16_t, v16) << 16);
            *reinterpret_cast<uint32_t*>(dst + 2u * HD) = sc_pair;
        }
    }
}

/* Vectorized wave-packed body for FULL_HALF (rot_l == HD or rot_l == 0, 100% of Gemma 4 sliding
 * and global layers): zero LDS for head vectors, zero per-head barriers. */
template <uint32_t HD, bool WF32, bool VK, bool HAS_CS, bool WRITE_KV_BUF, int KV>
__device__ __forceinline__ void g4_qkv_norm_rope_kv_body(G4QkvNrKvArgs A) {
    constexpr uint32_t HALF = HD / 2u;
    constexpr uint32_t EPL  = HD / 64u;   /* 4 for hd=256, 8 for hd=512 */
    constexpr uint32_t WPL  = HD / 128u;  /* 2 for hd=256, 4 for hd=512 */
    __shared__ float s_cos[HAS_CS ? 1u : HALF];
    __shared__ float s_sin[HAS_CS ? 1u : HALF];

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t nb    = (uint32_t)gridDim.x;
    const uint32_t heads = A.nq + A.nkv;
    const uint32_t off0  = lane * EPL;
    const uint32_t off1  = HALF + off0;
    const float    div   = (A.rscale != 0.0f) ? A.rscale : 1.0f;

    /* Precompute thread's own inverse frequency once across persistent token rows when !HAS_CS. */
    float inv_t = 0.0f;
    if constexpr (!HAS_CS) {
        if (tid < HALF && tid < A.nfreq)
            inv_t = 1.0f / powf(A.theta, (float)(2u * tid) / (float)A.den);
    }

    /* Preload q_w and k_w gains once per wave across all persistent token rows and heads! */
    float qg_lo[EPL], qg_hi[EPL], kg_lo[EPL], kg_hi[EPL];
    load_gain_half<HD, WF32>(A.qw, off0, A.wadd, qg_lo);
    load_gain_half<HD, WF32>(A.qw, off1, A.wadd, qg_hi);
    load_gain_half<HD, WF32>(A.kw, off0, A.wadd, kg_lo);
    load_gain_half<HD, WF32>(A.kw, off1, A.wadd, kg_hi);

    const bool do_rot = (A.rot == HD) && (A.nfreq > 0u);
    constexpr size_t kRow = (KV == KV_I8) ? (2u * HD + 4u) : (2u * HD);

    for (uint32_t m = (uint32_t)blockIdx.x; m < A.M; m += nb) {
        float cs_c[EPL], cs_s[EPL];
        bool apply_rope = false;
        if (do_rot) {
            if constexpr (HAS_CS) {
                const float* const row = A.cos_sin + (size_t)m * A.cs_ld;
#pragma unroll
                for (uint32_t j = 0u; j < EPL; ++j) {
                    const uint32_t idx = off0 + j;
                    if (idx < A.nfreq) {
                        cs_c[j] = row[idx];
                        cs_s[j] = row[A.nfreq + idx];
                    } else {
                        cs_c[j] = 1.0f;
                        cs_s[j] = 0.0f;
                    }
                }
                apply_rope = true;
            } else {
                if (A.pos && m < A.n_pos) {
                    if (tid < HALF) {
                        if (tid < A.nfreq) {
                            const float p0 = (float)A.pos[m] / div;
                            float s = 0.0f, c = 1.0f;
                            sincosf(p0 * inv_t, &s, &c);
                            s_cos[tid] = c;
                            s_sin[tid] = s;
                        } else {
                            s_cos[tid] = 1.0f;
                            s_sin[tid] = 0.0f;
                        }
                    }
                    lds_barrier();
#pragma unroll
                    for (uint32_t j = 0u; j < EPL; ++j) {
                        cs_c[j] = s_cos[off0 + j];
                        cs_s[j] = s_sin[off0 + j];
                    }
                    apply_rope = true;
                }
            }
        }

        bool sl_ok = false;
        size_t sl_base = 0u;
        if (A.slot && m < A.n_slot) {
            const int32_t sl = A.slot[m];
            if (sl >= 0 && (uint32_t)sl / A.block_size < A.n_blocks) {
                sl_ok = true;
                sl_base = ((size_t)((uint32_t)sl / A.block_size) * A.nkv * A.block_size +
                           (size_t)((uint32_t)sl % A.block_size)) * kRow;
            }
        }
        const size_t head_step = (size_t)A.block_size * kRow;

        for (uint32_t hh = wave; hh < heads; hh += kPackWaves) {
            const bool     isq = hh < A.nq;
            const uint32_t h   = isq ? hh : (hh - A.nq);
            uint16_t* const xptr = isq
                ? (A.q + (size_t)m * A.q_ld + (size_t)h * HD)
                : (A.k + (size_t)m * A.k_ld + (size_t)h * HD);

            uint32_t xw_lo[WPL], xw_hi[WPL];
            load_bf16_half<HD>(xptr,        lane, xw_lo);
            load_bf16_half<HD>(xptr + HALF, lane, xw_hi);

            float f_lo[EPL], f_hi[EPL];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < WPL; ++j) {
                const float a0 = bf16w_lo(xw_lo[j]), a1 = bf16w_hi(xw_lo[j]);
                const float b0 = bf16w_lo(xw_hi[j]), b1 = bf16w_hi(xw_hi[j]);
                f_lo[2u * j]     = a0; f_lo[2u * j + 1] = a1;
                f_hi[2u * j]     = b0; f_hi[2u * j + 1] = b1;
                ss += (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
            }
            ss = r4d_wave_sum(ss);
            const float inv_rms = rsqrtf(ss / (float)HD + A.eps);

            uint32_t out_lo[WPL], out_hi[WPL];
            const float mult = isq ? A.q_mult : 1.0f;
#pragma unroll
            for (uint32_t j = 0u; j < WPL; ++j) {
                const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                const float g0 = isq ? qg_lo[e0] : kg_lo[e0];
                const float g1 = isq ? qg_lo[e1] : kg_lo[e1];
                const float h0 = isq ? qg_hi[e0] : kg_hi[e0];
                const float h1 = isq ? qg_hi[e1] : kg_hi[e1];
                out_lo[j] = bf16x2_rne_nan((f_lo[e0] * inv_rms * g0) * mult,
                                           (f_lo[e1] * inv_rms * g1) * mult);
                out_hi[j] = bf16x2_rne_nan((f_hi[e0] * inv_rms * h0) * mult,
                                           (f_hi[e1] * inv_rms * h1) * mult);
            }

            if (apply_rope && off0 < A.nfreq) {
#pragma unroll
                for (uint32_t j = 0u; j < WPL; ++j) {
                    const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                    const float n0 = bf16w_lo(out_lo[j]), n1 = bf16w_hi(out_lo[j]);
                    const float n2 = bf16w_lo(out_hi[j]), n3 = bf16w_hi(out_hi[j]);
                    out_lo[j] = bf16x2_rne_nan(n0 * cs_c[e0] - n2 * cs_s[e0],
                                               n1 * cs_c[e1] - n3 * cs_s[e1]);
                    out_hi[j] = bf16x2_rne_nan(n0 * cs_s[e0] + n2 * cs_c[e0],
                                               n1 * cs_s[e1] + n3 * cs_c[e1]);
                }
            }

            if (isq) {
                store_bf16_half<HD>(xptr,        lane, out_lo);
                store_bf16_half<HD>(xptr + HALF, lane, out_hi);
            } else {
                if constexpr (WRITE_KV_BUF) {
                    store_bf16_half<HD>(xptr,        lane, out_lo);
                    store_bf16_half<HD>(xptr + HALF, lane, out_hi);
                }

                uint32_t vout_lo[WPL], vout_hi[WPL];
                if constexpr (VK) {
                    /* v_from_k == 1: weightless v_norm reuses raw K + inv_rms already in registers! */
#pragma unroll
                    for (uint32_t j = 0u; j < WPL; ++j) {
                        const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                        vout_lo[j] = bf16x2_rne_nan(f_lo[e0] * inv_rms, f_lo[e1] * inv_rms);
                        vout_hi[j] = bf16x2_rne_nan(f_hi[e0] * inv_rms, f_hi[e1] * inv_rms);
                    }
                    if constexpr (WRITE_KV_BUF) {
                        uint16_t* const vptr = A.v + (size_t)m * A.v_ld + (size_t)h * HD;
                        store_bf16_half<HD>(vptr,        lane, vout_lo);
                        store_bf16_half<HD>(vptr + HALF, lane, vout_hi);
                    }
                } else {
                    uint16_t* const vptr = A.v + (size_t)m * A.v_ld + (size_t)h * HD;
                    load_bf16_half<HD>(vptr,        lane, vout_lo);
                    load_bf16_half<HD>(vptr + HALF, lane, vout_hi);
                    if (A.vnorm) {
                        float vf_lo[EPL], vf_hi[EPL];
                        float vss = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < WPL; ++j) {
                            const float a0 = bf16w_lo(vout_lo[j]), a1 = bf16w_hi(vout_lo[j]);
                            const float b0 = bf16w_lo(vout_hi[j]), b1 = bf16w_hi(vout_hi[j]);
                            vf_lo[2u * j]     = a0; vf_lo[2u * j + 1] = a1;
                            vf_hi[2u * j]     = b0; vf_hi[2u * j + 1] = b1;
                            vss += (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
                        }
                        vss = r4d_wave_sum(vss);
                        const float v_inv = rsqrtf(vss / (float)HD + A.eps);
#pragma unroll
                        for (uint32_t j = 0u; j < WPL; ++j) {
                            const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                            vout_lo[j] = bf16x2_rne_nan(vf_lo[e0] * v_inv, vf_lo[e1] * v_inv);
                            vout_hi[j] = bf16x2_rne_nan(vf_hi[e0] * v_inv, vf_hi[e1] * v_inv);
                        }
                        if constexpr (WRITE_KV_BUF) {
                            store_bf16_half<HD>(vptr,        lane, vout_lo);
                            store_bf16_half<HD>(vptr + HALF, lane, vout_hi);
                        }
                    }
                }

                if (sl_ok) {
                    const size_t r0 = sl_base + (size_t)h * head_step;
                    store_kv_wave<HD, KV>(A.kvc, r0, lane, out_lo, out_hi, vout_lo, vout_hi);
                }
            }
        }
        if constexpr (!HAS_CS) {
            if (do_rot && m + nb < A.M) lds_barrier();
        }
    }
}

/* Fallback body for non-Gemma4 partial rotary ladder (0 < rot < HD && ladder == "rotary") in stock
 * qkv_norm_rope_kv_store: uses a small per-wave LDS buffer for pairing [0..half-1] with [half..rot-1]. */
template <uint32_t HD, bool WF32, bool VK, int KV>
__device__ __forceinline__ void g4_qkv_norm_rope_kv_partial_body(G4QkvNrKvArgs A) {
    constexpr uint32_t HALF = HD / 2u;
    constexpr uint32_t EPL  = HD / 64u;
    constexpr uint32_t WPL  = HD / 128u;
    __shared__ float    s_cos[HALF];
    __shared__ float    s_sin[HALF];
    __shared__ uint16_t s_nb[kPackWaves * HD];

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t nb    = (uint32_t)gridDim.x;
    const uint32_t heads = A.nq + A.nkv;
    const uint32_t off0  = lane * EPL;
    const uint32_t off1  = HALF + off0;
    const uint32_t rhalf = A.rot >> 1;
    const float    div   = (A.rscale != 0.0f) ? A.rscale : 1.0f;
    uint16_t* const wnb  = s_nb + wave * HD;

    float inv_t = 0.0f;
    if (tid < rhalf && tid < A.nfreq)
        inv_t = 1.0f / powf(A.theta, (float)(2u * tid) / (float)A.den);

    float qg_lo[EPL], qg_hi[EPL], kg_lo[EPL], kg_hi[EPL];
    load_gain_half<HD, WF32>(A.qw, off0, A.wadd, qg_lo);
    load_gain_half<HD, WF32>(A.qw, off1, A.wadd, qg_hi);
    load_gain_half<HD, WF32>(A.kw, off0, A.wadd, kg_lo);
    load_gain_half<HD, WF32>(A.kw, off1, A.wadd, kg_hi);

    constexpr size_t kRow = (KV == KV_I8) ? (2u * HD + 4u) : (2u * HD);

    for (uint32_t m = (uint32_t)blockIdx.x; m < A.M; m += nb) {
        bool apply_rope = false;
        if (A.pos && m < A.n_pos) {
            if (tid < rhalf) {
                if (tid < A.nfreq) {
                    const float p0 = (float)A.pos[m] / div;
                    float s = 0.0f, c = 1.0f;
                    sincosf(p0 * inv_t, &s, &c);
                    s_cos[tid] = c;
                    s_sin[tid] = s;
                } else {
                    s_cos[tid] = 1.0f;
                    s_sin[tid] = 0.0f;
                }
            }
            lds_barrier();
            apply_rope = true;
        }

        bool sl_ok = false;
        size_t sl_base = 0u;
        if (A.slot && m < A.n_slot) {
            const int32_t sl = A.slot[m];
            if (sl >= 0 && (uint32_t)sl / A.block_size < A.n_blocks) {
                sl_ok = true;
                sl_base = ((size_t)((uint32_t)sl / A.block_size) * A.nkv * A.block_size +
                           (size_t)((uint32_t)sl % A.block_size)) * kRow;
            }
        }
        const size_t head_step = (size_t)A.block_size * kRow;

        for (uint32_t hh = wave; hh < heads; hh += kPackWaves) {
            const bool     isq = hh < A.nq;
            const uint32_t h   = isq ? hh : (hh - A.nq);
            uint16_t* const xptr = isq
                ? (A.q + (size_t)m * A.q_ld + (size_t)h * HD)
                : (A.k + (size_t)m * A.k_ld + (size_t)h * HD);

            uint32_t xw_lo[WPL], xw_hi[WPL];
            load_bf16_half<HD>(xptr,        lane, xw_lo);
            load_bf16_half<HD>(xptr + HALF, lane, xw_hi);

            float f_lo[EPL], f_hi[EPL];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < WPL; ++j) {
                const float a0 = bf16w_lo(xw_lo[j]), a1 = bf16w_hi(xw_lo[j]);
                const float b0 = bf16w_lo(xw_hi[j]), b1 = bf16w_hi(xw_hi[j]);
                f_lo[2u * j]     = a0; f_lo[2u * j + 1] = a1;
                f_hi[2u * j]     = b0; f_hi[2u * j + 1] = b1;
                ss += (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
            }
            ss = r4d_wave_sum(ss);
            const float inv_rms = rsqrtf(ss / (float)HD + A.eps);

            uint32_t out_lo[WPL], out_hi[WPL];
            const float mult = isq ? A.q_mult : 1.0f;
#pragma unroll
            for (uint32_t j = 0u; j < WPL; ++j) {
                const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                const float g0 = isq ? qg_lo[e0] : kg_lo[e0];
                const float g1 = isq ? qg_lo[e1] : kg_lo[e1];
                const float h0 = isq ? qg_hi[e0] : kg_hi[e0];
                const float h1 = isq ? qg_hi[e1] : kg_hi[e1];
                out_lo[j] = bf16x2_rne_nan((f_lo[e0] * inv_rms * g0) * mult,
                                           (f_lo[e1] * inv_rms * g1) * mult);
                out_hi[j] = bf16x2_rne_nan((f_hi[e0] * inv_rms * h0) * mult,
                                           (f_hi[e1] * inv_rms * h1) * mult);
            }

            if (apply_rope) {
                store_bf16_half<HD>(wnb,        lane, out_lo);
                store_bf16_half<HD>(wnb + HALF, lane, out_hi);
                __builtin_amdgcn_wave_barrier();
                for (uint32_t d = lane; d < rhalf; d += kWave) {
                    const float c  = s_cos[d], s = s_sin[d];
                    const float x0 = bf16_to_f32(wnb[d]);
                    const float x1 = bf16_to_f32(wnb[d + rhalf]);
                    wnb[d]         = f32_to_bf16_quiet(x0 * c - x1 * s);
                    wnb[d + rhalf] = f32_to_bf16_quiet(x0 * s + x1 * c);
                }
                __builtin_amdgcn_wave_barrier();
                load_bf16_half<HD>(wnb,        lane, out_lo);
                load_bf16_half<HD>(wnb + HALF, lane, out_hi);
            }

            store_bf16_half<HD>(xptr,        lane, out_lo);
            store_bf16_half<HD>(xptr + HALF, lane, out_hi);

            if (!isq) {
                uint32_t vout_lo[WPL], vout_hi[WPL];
                if constexpr (VK) {
#pragma unroll
                    for (uint32_t j = 0u; j < WPL; ++j) {
                        const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                        vout_lo[j] = bf16x2_rne_nan(f_lo[e0] * inv_rms, f_lo[e1] * inv_rms);
                        vout_hi[j] = bf16x2_rne_nan(f_hi[e0] * inv_rms, f_hi[e1] * inv_rms);
                    }
                    uint16_t* const vptr = A.v + (size_t)m * A.v_ld + (size_t)h * HD;
                    store_bf16_half<HD>(vptr,        lane, vout_lo);
                    store_bf16_half<HD>(vptr + HALF, lane, vout_hi);
                } else {
                    uint16_t* const vptr = A.v + (size_t)m * A.v_ld + (size_t)h * HD;
                    load_bf16_half<HD>(vptr,        lane, vout_lo);
                    load_bf16_half<HD>(vptr + HALF, lane, vout_hi);
                    if (A.vnorm) {
                        float vf_lo[EPL], vf_hi[EPL];
                        float vss = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < WPL; ++j) {
                            const float a0 = bf16w_lo(vout_lo[j]), a1 = bf16w_hi(vout_lo[j]);
                            const float b0 = bf16w_lo(vout_hi[j]), b1 = bf16w_hi(vout_hi[j]);
                            vf_lo[2u * j]     = a0; vf_lo[2u * j + 1] = a1;
                            vf_hi[2u * j]     = b0; vf_hi[2u * j + 1] = b1;
                            vss += (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
                        }
                        vss = r4d_wave_sum(vss);
                        const float v_inv = rsqrtf(vss / (float)HD + A.eps);
#pragma unroll
                        for (uint32_t j = 0u; j < WPL; ++j) {
                            const uint32_t e0 = 2u * j, e1 = e0 + 1u;
                            vout_lo[j] = bf16x2_rne_nan(vf_lo[e0] * v_inv, vf_lo[e1] * v_inv);
                            vout_hi[j] = bf16x2_rne_nan(vf_hi[e0] * v_inv, vf_hi[e1] * v_inv);
                        }
                        store_bf16_half<HD>(vptr,        lane, vout_lo);
                        store_bf16_half<HD>(vptr + HALF, lane, vout_hi);
                    }
                }
                if (sl_ok) {
                    const size_t r0 = sl_base + (size_t)h * head_step;
                    store_kv_wave<HD, KV>(A.kvc, r0, lane, out_lo, out_hi, vout_lo, vout_hi);
                }
            }
        }
        if (m + nb < A.M) lds_barrier();
    }
}

template <uint32_t HD, bool WF32, bool VK, bool HAS_CS, bool WRITE_KV_BUF, int KV, class CH>
__global__ __launch_bounds__(kPackThr) void g4_qkv_norm_rope_kv_kernel(G4QkvNrKvArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_qkv_norm_rope_kv_body<HD, WF32, VK, HAS_CS, WRITE_KV_BUF, KV>(A);
    if constexpr (CH::on) r4d_chain_done();
}

template <uint32_t HD, bool WF32, bool VK, int KV, class CH>
__global__ __launch_bounds__(kPackThr) void g4_qkv_norm_rope_kv_partial_kernel(G4QkvNrKvArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_qkv_norm_rope_kv_partial_body<HD, WF32, VK, KV>(A);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_g4_rope_table(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tpos = r4d_opt(a, 0);
    const RadTensor* tcs  = r4d_opt(a, 1);
    if (!tpos || !tcs || !tpos->data || !tcs->data) return R4D_NO(RAD_E_INVAL);
    if (tpos->dtype != RAD_I32 || tcs->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tpos)) return R4D_NO(RAD_E_STRIDE);

    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    if (hd < 128 || hd > 512 || (hd % 128) != 0) return R4D_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > hd || (rot & 1) != 0) return R4D_NO(RAD_E_SHAPE);

    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;

    long long Mcs = 0;
    const long long cs_ld = r4d_rows_pitch(tcs, 2 * nfreq, &Mcs);
    if (cs_ld < 0 || (cs_ld & 1) != 0) return R4D_NO(RAD_E_STRIDE);
    if (Mcs < 1 || r4d_numel(tpos) < Mcs) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(tcs->data, 8)) return R4D_NO(RAD_E_ALIGN);

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (Mcs <= 64 || unbounded);
    const uint32_t cap   = (chain && !unbounded) ? 32u : 512u;
    uint32_t blocks      = (Mcs < (long long)cap) ? (uint32_t)Mcs : cap;
    if (!chain || unbounded) blocks = r4d_cliff_rows(blocks, 1u, kTabWaves);

    G4RopeTabArgs ka{};
    ka.pos    = static_cast<const int32_t*>(tpos->data);
    ka.cs_out = static_cast<float*>(tcs->data);
    ka.M      = (uint32_t)Mcs;
    ka.cs_ld  = (uint32_t)cs_ld;
    ka.nfreq  = (uint32_t)nfreq;
    ka.den    = (int)den;
    ka.theta  = (float)r4d_getf(a, "theta", 10000.0);
    ka.rscale = (float)r4d_getf(a, "scale", 1.0);

    if (chain)
        return R4D_EMIT(stream, (g4_rope_table_kernel<r4dchain>), dim3(blocks), dim3(kTabThr), 0, ka);
    return R4D_EMIT(stream, (g4_rope_table_kernel<R4dUnchained>), dim3(blocks), dim3(kTabThr), 0, ka);
}

static int launch_g4_qkv_common(const RadArgs* a, RadStream stream, bool fast_cs) {
    if (!a || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tq   = r4d_opt(a, 0);
    const RadTensor* tk   = r4d_opt(a, 1);
    const RadTensor* tv   = r4d_opt(a, 2);
    const RadTensor* t3   = r4d_opt(a, 3);  /* cos_sin if fast_cs, else positions */
    const RadTensor* tqw  = r4d_opt(a, 4);
    const RadTensor* tkw  = r4d_opt(a, 5);
    const RadTensor* tsl  = r4d_opt(a, 6);
    const RadTensor* tkv  = r4d_opt(a, 7);

    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    const long long vk  = r4d_geti_or(a, "v_from_k", 0);
    const long long vn  = r4d_geti_or(a, "v_norm", 1);
    const long long bs  = r4d_geti_or(a, "block_size", 0);
    if (hd != 256 && hd != 512) return R4D_NO(RAD_E_SHAPE);
    if (nq < 0 || nkv <= 0 || bs <= 0 || rot < 0 || rot > hd || (rot & 1) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (vk && !vn) return R4D_NO(RAD_E_INVAL);

    if (!tk || !tk->data || !tsl || !tsl->data || !tkv || !tkv->data) return R4D_NO(RAD_E_INVAL);
    if (nq > 0 && (!tq || !tq->data)) return R4D_NO(RAD_E_INVAL);
    if ((!vk || !fast_cs) && (!tv || !tv->data)) return R4D_NO(RAD_E_INVAL);
    if (tk->dtype != RAD_BF16 || tsl->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    if (nq > 0 && tq->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (tv && tv->data && tv->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    bool wf32 = false;
    if (tqw && tqw->data) {
        if (tqw->dtype != RAD_BF16 && tqw->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(tqw) != hd || !r4d_contig(tqw)) return R4D_NO(RAD_E_SHAPE);
        wf32 = (tqw->dtype == RAD_F32);
    }
    if (tkw && tkw->data) {
        if (tkw->dtype != RAD_BF16 && tkw->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(tkw) != hd || !r4d_contig(tkw)) return R4D_NO(RAD_E_SHAPE);
        if (tqw && tqw->data && tkw->dtype != tqw->dtype) return R4D_NO(RAD_E_DTYPE);
        wf32 = (tkw->dtype == RAD_F32);
    }

    const char* mode = r4d_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_getf(a, "yarn_factor", 0.0) != 0.0) return R4D_NO(RAD_E_UNSUPPORTED);

    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;
    if (fast_cs && rot_l != hd && rot_l != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = (nq > 0) ? r4d_rows_pitch(tq, nq * hd, &M) : 0;
    const long long k_ld = r4d_rows_pitch(tk, nkv * hd, &Mk);
    const long long v_ld = (tv && tv->data) ? r4d_rows_pitch(tv, nkv * hd, &Mv) : 0;
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (nq == 0) M = Mk;
    if (M < 1 || Mk != M || (tv && tv->data && Mv != M)) return R4D_NO(RAD_E_SHAPE);

    const long long align_e = (hd == 512) ? 8 : 4;
    const size_t    align_b = (hd == 512) ? 16u : 8u;
    if (((q_ld | k_ld | v_ld) & (align_e - 1)) != 0) return R4D_NO(RAD_E_ALIGN);
    if ((nq > 0 && !r4d_aligned(tq->data, align_b)) || !r4d_aligned(tk->data, align_b) ||
        (tv && tv->data && !r4d_aligned(tv->data, align_b)))
        return R4D_NO(RAD_E_ALIGN);

    if (!r4d_contig(tsl) || !r4d_contig(tkv)) return R4D_NO(RAD_E_STRIDE);
    const long long nslot = r4d_numel(tsl);
    if (nslot < 1 || nslot > M) return R4D_NO(RAD_E_SHAPE);

    int kvw = 0;
    long long want_row = 2 * hd;
    if (tkv->dtype == RAD_BF16) {
        kvw = KV_BF16;
        want_row = 2 * hd;
        if (!r4d_aligned(tkv->data, align_b)) return R4D_NO(RAD_E_ALIGN);
    } else if (tkv->dtype == RAD_I8) {
        kvw = KV_I8;
        want_row = 2 * hd + 4;
        if (!r4d_aligned(tkv->data, 4)) return R4D_NO(RAD_E_ALIGN);
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    if (tkv->rank != 4 || tkv->shape[0] < 1 || tkv->shape[1] != nkv ||
        tkv->shape[2] != bs || tkv->shape[3] != want_row)
        return R4D_NO(RAD_E_SHAPE);

    const int32_t* pos_p = nullptr;
    const float*   cs_p  = nullptr;
    uint32_t       n_pos = 0u;
    uint32_t       cs_ld = 0u;
    if (fast_cs) {
        if (rot_l > 0) {
            if (!t3 || !t3->data) return R4D_NO(RAD_E_INVAL);
            if (t3->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
            long long Mcs = 0;
            const long long ld = r4d_rows_pitch(t3, 2 * nfreq, &Mcs);
            if (ld < 0 || (ld & 1) != 0) return R4D_NO(RAD_E_STRIDE);
            if (Mcs < M) return R4D_NO(RAD_E_SHAPE);
            if (!r4d_aligned(t3->data, 8)) return R4D_NO(RAD_E_ALIGN);
            cs_p  = static_cast<const float*>(t3->data);
            cs_ld = (uint32_t)ld;
        }
    } else {
        if (t3 && t3->data) {
            if (t3->dtype != RAD_I32 || !r4d_contig(t3)) return R4D_NO(RAD_E_DTYPE);
            const long long np = r4d_numel(t3);
            if (np < 1 || np > M) return R4D_NO(RAD_E_SHAPE);
            pos_p = static_cast<const int32_t*>(t3->data);
            n_pos = (uint32_t)np;
        }
    }

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (M <= 64 || unbounded);
    const uint32_t cap   = (chain && !unbounded) ? 32u : 2048u;
    uint32_t blocks      = (M < (long long)cap) ? (uint32_t)M : cap;
    if (!chain || unbounded) blocks = r4d_cliff_rows(blocks, 1u, kPackWaves);

    G4QkvNrKvArgs ka{};
    ka.q          = (nq > 0) ? static_cast<uint16_t*>(tq->data) : nullptr;
    ka.k          = static_cast<uint16_t*>(tk->data);
    ka.v          = (tv && tv->data) ? static_cast<uint16_t*>(tv->data) : nullptr;
    ka.pos        = pos_p;
    ka.cos_sin    = cs_p;
    ka.qw         = (tqw && tqw->data) ? tqw->data : nullptr;
    ka.kw         = (tkw && tkw->data) ? tkw->data : nullptr;
    ka.slot       = static_cast<const int32_t*>(tsl->data);
    ka.kvc        = tkv->data;
    ka.M          = (uint32_t)M;
    ka.nq         = (uint32_t)nq;
    ka.nkv        = (uint32_t)nkv;
    ka.q_ld       = (uint32_t)q_ld;
    ka.k_ld       = (uint32_t)k_ld;
    ka.v_ld       = (uint32_t)v_ld;
    ka.cs_ld      = cs_ld;
    ka.rot        = (uint32_t)rot_l;
    ka.nfreq      = (uint32_t)nfreq;
    ka.n_pos      = n_pos;
    ka.n_slot     = (uint32_t)nslot;
    ka.block_size = (uint32_t)bs;
    ka.n_blocks   = (uint32_t)tkv->shape[0];
    ka.den        = (int)den;
    ka.vnorm      = vn ? 1u : 0u;
    ka.eps        = (float)r4d_getf(a, "eps", 1e-6);
    ka.wadd       = (float)r4d_getf(a, "wadd", 0.0);
    ka.q_mult     = (float)r4d_getf(a, "q_mult", 1.0);
    ka.theta      = (float)r4d_getf(a, "theta", 10000.0);
    ka.rscale     = (float)r4d_getf(a, "scale", 1.0);

    if (!fast_cs && rot_l > 0 && rot_l < hd) {
#define EMIT_PART(HDV, WF, VKB, KVV)                                                            \
    return chain                                                                                \
        ? R4D_EMIT(stream, (g4_qkv_norm_rope_kv_partial_kernel<HDV, WF, VKB, KVV, r4dchain>),   \
                   dim3(blocks), dim3(kPackThr), 0, ka)                                         \
        : R4D_EMIT(stream, (g4_qkv_norm_rope_kv_partial_kernel<HDV, WF, VKB, KVV, R4dUnchained>),\
                   dim3(blocks), dim3(kPackThr), 0, ka)
#define DISP_PART_KV(HDV, WF, VKB)                                                              \
    do { if (kvw == KV_I8) EMIT_PART(HDV, WF, VKB, KV_I8);                                      \
         else              EMIT_PART(HDV, WF, VKB, KV_BF16); } while (0)
#define DISP_PART(HDV)                                                                          \
    do { if (wf32) { if (vk) DISP_PART_KV(HDV, true, true);  else DISP_PART_KV(HDV, true, false); } \
         else      { if (vk) DISP_PART_KV(HDV, false, true); else DISP_PART_KV(HDV, false, false); } } while (0)
        if (hd == 256) DISP_PART(256u);
        else           DISP_PART(512u);
#undef DISP_PART
#undef DISP_PART_KV
#undef EMIT_PART
    }

#define EMIT_FAST(HDV, WF, VKB, CS, WKV, KVV)                                                   \
    return chain                                                                                \
        ? R4D_EMIT(stream, (g4_qkv_norm_rope_kv_kernel<HDV, WF, VKB, CS, WKV, KVV, r4dchain>),  \
                   dim3(blocks), dim3(kPackThr), 0, ka)                                         \
        : R4D_EMIT(stream, (g4_qkv_norm_rope_kv_kernel<HDV, WF, VKB, CS, WKV, KVV, R4dUnchained>),\
                   dim3(blocks), dim3(kPackThr), 0, ka)
#define DISP_KV(HDV, WF, VKB, CS, WKV)                                                          \
    do { if (kvw == KV_I8) EMIT_FAST(HDV, WF, VKB, CS, WKV, KV_I8);                             \
         else              EMIT_FAST(HDV, WF, VKB, CS, WKV, KV_BF16); } while (0)
#define DISP_VK(HDV, WF, CS, WKV)                                                               \
    do { if (vk) DISP_KV(HDV, WF, true, CS, WKV);                                               \
         else    DISP_KV(HDV, WF, false, CS, WKV); } while (0)
#define DISP_HD(HDV)                                                                            \
    do {                                                                                        \
        if (fast_cs) {                                                                          \
            if (wf32) DISP_VK(HDV, true,  true,  false);                                        \
            else      DISP_VK(HDV, false, true,  false);                                        \
        } else {                                                                                \
            if (wf32) DISP_VK(HDV, true,  false, true);                                         \
            else      DISP_VK(HDV, false, false, true);                                         \
        }                                                                                       \
    } while (0)

    if (hd == 256) DISP_HD(256u);
    else           DISP_HD(512u);
#undef DISP_HD
#undef DISP_VK
#undef DISP_KV
#undef EMIT_FAST
}

extern "C" int r4d_rad_g4_qkv_norm_rope_kv(const RadArgs* a, RadStream stream) {
    return launch_g4_qkv_common(a, stream, /*fast_cs=*/true);
}

extern "C" int r4d_rad_g4_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream) {
    return launch_g4_qkv_common(a, stream, /*fast_cs=*/false);
}
