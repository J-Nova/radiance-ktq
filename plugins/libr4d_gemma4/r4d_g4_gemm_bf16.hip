// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_gemm_bf16.hip -- chained 0-spill RDNA 4 (gfx1201) Wave32 BF16 skinny MVM kernels:
 *   1. g4_gemm_bf16_mvm (op "gemm_nt", M = 1..16, K % 128 == 0, N % 8 == 0, N <= 1024, bf16 -> bf16):
 *      Coalesced 128-bit weight streaming + LDS-staged activations + v_dot2_f32_bf16 dual-accum,
 *      adapting NR in {1, 2, 4} output rows per wave so narrow N=1024 matrices (Gemma 4 Assistant
 *      pre_proj, attn_o, ffn_down) launch 1024 waves (128 WGs across all 64 CUs) without 15/16
 *      dummy WMMA row waste or strided split-K reductions.
 *   2. g4_logits_gemm_bf16 (op "logits_gemm", M = 1..16, n_embd % 128 == 0, bf16 -> f32):
 *      Same chained Wave32 MVM writing f32 logits (closes n_embd=1024 BF16 MTP head chain breaks).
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
#include "r4d_plugin.h"

namespace {

constexpr uint32_t kMvmWave    = 32u;
constexpr uint32_t kMvmWaves   = 8u;
constexpr uint32_t kMvmThreads = kMvmWaves * kMvmWave;
constexpr uint32_t kMvmKC      = 4096u;  /* 8 KiB/row in LDS -> <= 32 KiB at MT=4 (2 WGs/CU) */

typedef __bf16 g4_v2bf __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float g4_bfdot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(g4_v2bf, a),
                                           __builtin_bit_cast(g4_v2bf, b), acc, false);
}

struct G4Bf16GemmArgs {
    const uint16_t* A;
    const uint16_t* B;
    void*           Y;
    uint32_t        M;
    uint32_t        N;
    uint32_t        K;
    uint32_t        a_ld;
    uint32_t        b_ld;
    uint32_t        y_ld;
    uint32_t        total_bgs;
};
static_assert(std::is_trivially_copyable_v<G4Bf16GemmArgs>, "G4Bf16GemmArgs must be POD");
static_assert(sizeof(G4Bf16GemmArgs) <= RAD_CHAIN_KARG_OFF,
              "G4Bf16GemmArgs exceeds chain kernarg budget");

template <uint32_t MT, uint32_t NR, bool OUT_F32>
__device__ __forceinline__ void g4_bf16_mvm_body(G4Bf16GemmArgs P) {
    __shared__ __align__(16) uint4 s_a[MT][kMvmKC / 8u];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kMvmWave - 1u);
    const uint32_t wave = tid >> 5;

    auto stage_a = [&](uint32_t m0, uint32_t k0, uint32_t n8) __attribute__((always_inline)) {
#pragma unroll
        for (uint32_t m = 0u; m < MT; ++m) {
            const uint32_t mr = (m0 + m < P.M) ? (m0 + m) : (P.M - 1u);
            const uint4* __restrict__ src =
                reinterpret_cast<const uint4*>(P.A + (size_t)mr * P.a_ld + k0);
            for (uint32_t i = tid; i < n8; i += kMvmThreads) s_a[m][i] = src[i];
        }
    };

    auto dot_chunk = [&](uint32_t row0, uint32_t k0, uint32_t n8,
                         float (&acc0)[MT][NR], float (&acc1)[MT][NR]) __attribute__((always_inline)) {
        const uint16_t* wptr[NR];
#pragma unroll
        for (uint32_t r = 0u; r < NR; ++r) {
            const uint32_t rn = (row0 + r < P.N) ? (row0 + r) : (P.N - 1u);
            wptr[r] = P.B + (size_t)rn * P.b_ld + k0;
        }
        /* Each wave step covers 32 lanes * 8 bf16 = 256 elements (n8_step = 32 uint4s). */
        uint32_t i = lane;
        for (; i + kMvmWave < n8; i += 2u * kMvmWave) {
            uint4 w0[NR], w1[NR];
#pragma unroll
            for (uint32_t r = 0u; r < NR; ++r) {
                const uint4* __restrict__ wr = reinterpret_cast<const uint4*>(wptr[r]);
                w0[r] = wr[i];
                w1[r] = wr[i + kMvmWave];
            }
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) {
                const uint4 a0 = s_a[m][i];
                const uint4 a1 = s_a[m][i + kMvmWave];
#pragma unroll
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc0[m][r] = g4_bfdot2(a0.x, w0[r].x, acc0[m][r]);
                    acc1[m][r] = g4_bfdot2(a0.y, w0[r].y, acc1[m][r]);
                    acc0[m][r] = g4_bfdot2(a0.z, w0[r].z, acc0[m][r]);
                    acc1[m][r] = g4_bfdot2(a0.w, w0[r].w, acc1[m][r]);
                    acc0[m][r] = g4_bfdot2(a1.x, w1[r].x, acc0[m][r]);
                    acc1[m][r] = g4_bfdot2(a1.y, w1[r].y, acc1[m][r]);
                    acc0[m][r] = g4_bfdot2(a1.z, w1[r].z, acc0[m][r]);
                    acc1[m][r] = g4_bfdot2(a1.w, w1[r].w, acc1[m][r]);
                }
            }
        }
        for (; i < n8; i += kMvmWave) {
            uint4 w0[NR];
#pragma unroll
            for (uint32_t r = 0u; r < NR; ++r)
                w0[r] = reinterpret_cast<const uint4*>(wptr[r])[i];
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m) {
                const uint4 a0 = s_a[m][i];
#pragma unroll
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc0[m][r] = g4_bfdot2(a0.x, w0[r].x, acc0[m][r]);
                    acc1[m][r] = g4_bfdot2(a0.y, w0[r].y, acc1[m][r]);
                    acc0[m][r] = g4_bfdot2(a0.z, w0[r].z, acc0[m][r]);
                    acc1[m][r] = g4_bfdot2(a0.w, w0[r].w, acc1[m][r]);
                }
            }
        }
    };

    auto store_out = [&](uint32_t m0, uint32_t row0, float (&acc0)[MT][NR], float (&acc1)[MT][NR])
        __attribute__((always_inline)) {
#pragma unroll
        for (uint32_t m = 0u; m < MT; ++m) {
#pragma unroll
            for (uint32_t r = 0u; r < NR; ++r) {
                const float sum = r4d_wave_sum(acc0[m][r] + acc1[m][r]);
                if (lane == 0u && m0 + m < P.M && row0 + r < P.N) {
                    if constexpr (OUT_F32) {
                        static_cast<float*>(P.Y)[(size_t)(m0 + m) * P.y_ld + row0 + r] = sum;
                    } else {
                        static_cast<uint16_t*>(P.Y)[(size_t)(m0 + m) * P.y_ld + row0 + r] =
                            f32_to_bf16(sum);
                    }
                }
            }
        }
    };

    /* Fast path: entire K <= 4096 fits in LDS once per MT batch band across persistent blocks. */
    if (P.K <= kMvmKC) {
        const uint32_t n8 = P.K >> 3;
        for (uint32_t m0 = 0u; m0 < P.M; m0 += MT) {
            if (m0 > 0u) lds_barrier();
            stage_a(m0, 0u, n8);
            lds_barrier();
            for (uint32_t bg = (uint32_t)blockIdx.x; bg < P.total_bgs; bg += (uint32_t)gridDim.x) {
                const uint32_t row0 = (bg * kMvmWaves + wave) * NR;
                if (row0 >= P.N) continue;
                float acc0[MT][NR], acc1[MT][NR];
#pragma unroll
                for (uint32_t m = 0u; m < MT; ++m)
#pragma unroll
                    for (uint32_t r = 0u; r < NR; ++r) { acc0[m][r] = 0.0f; acc1[m][r] = 0.0f; }
                dot_chunk(row0, 0u, n8, acc0, acc1);
                store_out(m0, row0, acc0, acc1);
            }
        }
        return;
    }

    /* Multi-chunk K > 4096: m0, bg, and k0 are workgroup-uniform so every wave hits lds_barrier(). */
    for (uint32_t m0 = 0u; m0 < P.M; m0 += MT) {
        for (uint32_t bg = (uint32_t)blockIdx.x; bg < P.total_bgs; bg += (uint32_t)gridDim.x) {
            const uint32_t row0 = (bg * kMvmWaves + wave) * NR;
            float acc0[MT][NR], acc1[MT][NR];
#pragma unroll
            for (uint32_t m = 0u; m < MT; ++m)
#pragma unroll
                for (uint32_t r = 0u; r < NR; ++r) { acc0[m][r] = 0.0f; acc1[m][r] = 0.0f; }
            for (uint32_t k0 = 0u; k0 < P.K; k0 += kMvmKC) {
                const uint32_t ct = (P.K - k0 < kMvmKC) ? (P.K - k0) : kMvmKC;
                const uint32_t n8 = ct >> 3;
                if (k0 > 0u || bg > (uint32_t)blockIdx.x || m0 > 0u) lds_barrier();
                stage_a(m0, k0, n8);
                lds_barrier();
                if (row0 < P.N) dot_chunk(row0, k0, n8, acc0, acc1);
            }
            if (row0 < P.N) store_out(m0, row0, acc0, acc1);
        }
    }
}

template <uint32_t MT, uint32_t NR, bool OUT_F32, class CH>
__global__ __launch_bounds__(kMvmThreads) void g4_bf16_mvm_kernel(G4Bf16GemmArgs P) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_bf16_mvm_body<MT, NR, OUT_F32>(P);
    if constexpr (CH::on) r4d_chain_done();
}

template <uint32_t NR, bool OUT_F32>
int emit_bf16_mvm(RadStream stream, bool chain, uint32_t blocks, const G4Bf16GemmArgs& ka) {
    if (ka.M <= 1u)
        return chain ? R4D_EMIT(stream, (g4_bf16_mvm_kernel<1u, NR, OUT_F32, r4dchain>),
                                dim3(blocks), dim3(kMvmThreads), 0, ka)
                     : R4D_EMIT(stream, (g4_bf16_mvm_kernel<1u, NR, OUT_F32, R4dUnchained>),
                                dim3(blocks), dim3(kMvmThreads), 0, ka);
    if (ka.M == 2u)
        return chain ? R4D_EMIT(stream, (g4_bf16_mvm_kernel<2u, NR, OUT_F32, r4dchain>),
                                dim3(blocks), dim3(kMvmThreads), 0, ka)
                     : R4D_EMIT(stream, (g4_bf16_mvm_kernel<2u, NR, OUT_F32, R4dUnchained>),
                                dim3(blocks), dim3(kMvmThreads), 0, ka);
    return chain ? R4D_EMIT(stream, (g4_bf16_mvm_kernel<4u, NR, OUT_F32, r4dchain>),
                            dim3(blocks), dim3(kMvmThreads), 0, ka)
                 : R4D_EMIT(stream, (g4_bf16_mvm_kernel<4u, NR, OUT_F32, R4dUnchained>),
                            dim3(blocks), dim3(kMvmThreads), 0, ka);
}

template <bool OUT_F32>
int launch_bf16_mvm_common(const RadArgs* a, RadStream stream, const char* n_key, const char* k_key) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* ta = r4d_opt(a, 0);
    const RadTensor* tb = r4d_opt(a, 1);
    const RadTensor* ty = r4d_opt(a, 2);
    if (!ta || !tb || !ty || !ta->data || !tb->data || !ty->data) return R4D_NO(RAD_E_INVAL);
    if (ta->dtype != RAD_BF16 || tb->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (ty->dtype != (OUT_F32 ? RAD_F32 : RAD_BF16)) return R4D_NO(RAD_E_DTYPE);

    const long long N = r4d_geti_or(a, n_key, 0);
    const long long K = r4d_geti_or(a, k_key, 0);
    if (N <= 0 || (!OUT_F32 && N > 1024) || K < 128 || (K % 128) != 0 || K > 24576 || (N % 8) != 0)
        return R4D_NO(RAD_E_SHAPE);

    long long Ma = 0, Nb = 0, My = 0;
    const long long a_ld = r4d_rows_pitch(ta, K, &Ma);
    const long long b_ld = r4d_rows_pitch(tb, K, &Nb);
    const long long y_ld = r4d_rows_pitch(ty, N, &My);
    if (a_ld < 0 || b_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (Ma <= 0 || Ma > 16 || My < Ma || Nb != N) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(ta->data, 16) || !r4d_aligned(tb->data, 16) ||
        ((a_ld & 7) != 0) || ((b_ld & 7) != 0))
        return R4D_NO(RAD_E_ALIGN);
    if (!r4d_aligned(ty->data, OUT_F32 ? 4 : 2)) return R4D_NO(RAD_E_ALIGN);

    const uint32_t nr = (N <= 1024 || (N % 2) != 0) ? 1u
                      : ((N <= 2048 || (N % 4) != 0) ? 2u : 4u);
    const uint32_t rows_per_bg = kMvmWaves * nr;
    const uint32_t total_bgs   = (uint32_t)((N + rows_per_bg - 1) / rows_per_bg);

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0);
    const uint32_t cap   = (chain && !unbounded) ? 32u : 4096u;
    uint32_t blocks      = (total_bgs < cap) ? total_bgs : cap;
    if (!chain || unbounded) blocks = r4d_cliff_rows(blocks, 1u, kMvmWaves);

    G4Bf16GemmArgs ka{};
    ka.A         = static_cast<const uint16_t*>(ta->data);
    ka.B         = static_cast<const uint16_t*>(tb->data);
    ka.Y         = ty->data;
    ka.M         = (uint32_t)Ma;
    ka.N         = (uint32_t)N;
    ka.K         = (uint32_t)K;
    ka.a_ld      = (uint32_t)a_ld;
    ka.b_ld      = (uint32_t)b_ld;
    ka.y_ld      = (uint32_t)y_ld;
    ka.total_bgs = total_bgs;

    if (nr == 1u) return emit_bf16_mvm<1u, OUT_F32>(stream, chain, blocks, ka);
    if (nr == 2u) return emit_bf16_mvm<2u, OUT_F32>(stream, chain, blocks, ka);
    return emit_bf16_mvm<4u, OUT_F32>(stream, chain, blocks, ka);
}

}  /* namespace */

extern "C" int r4d_rad_g4_gemm_bf16(const RadArgs* a, RadStream stream) {
    return launch_bf16_mvm_common<false>(a, stream, "N", "K");
}

extern "C" int r4d_rad_g4_logits_gemm_bf16(const RadArgs* a, RadStream stream) {
    return launch_bf16_mvm_common<true>(a, stream, "n_vocab", "n_embd");
}
