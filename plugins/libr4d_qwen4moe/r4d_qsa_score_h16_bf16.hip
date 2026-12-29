// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// r4d_qsa_score_h16_bf16.hip -- QSA indexer block score for 9..16 query heads on RDNA 4 (gfx12xx).
//
// Qwen 4 dense sets `indexer_n_heads = 16` and `indexer_head_dim = 256`. This kernel serves
// `heads` in [1, 16] and `n` in {32..256} (multiples of 32) using RDNA 4 Wave32
// `v_wmma_f32_16x16x16_bf16` Matrix-Core contractions (`[16_heads, N] x [16_paged_blocks, N]^T`
// per query row, 1-way bank-conflict-free +16B padded LDS `sh_q`, direct register-streamed paged
// `bk`, and single-cycle `v_permlanex16_b32` head sum) with level-2 kernel chaining.
//
// Formula (matches stock libr4d qsa_score_bf16):
//   score[m][b] = ( sum_{h=0..heads-1} relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
// A negative page id in `bt` scores -INFINITY.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gdn_wmma.h"
#include "r4d_plugin.h"

namespace {

constexpr int kWave   = 32;
constexpr int kMaxH   = 16;
constexpr int kMaxVPL = 8;     // n / kWave, so n <= 256
constexpr int kBPW    = 16;    // 16 paged block keys per wave (one 16x16x16 WMMA N-tile)

__device__ __forceinline__ v8bf qsa_u4_to_v8bf(uint4 u) {
    union { uint4 u; v8bf v; } r;
    r.u = u;
    return r.v;
}

__device__ __forceinline__ uint4 qsa_load_bk_u128(const uint16_t* kp, int kalign) {
    if (kalign == 4) {
        return *(const uint4*)kp;
    }
    if (kalign == 2) {
        const uint32_t* p32 = (const uint32_t*)kp;
        return make_uint4(p32[0], p32[1], p32[2], p32[3]);
    }
    return make_uint4(
        (uint32_t)kp[0] | ((uint32_t)kp[1] << 16),
        (uint32_t)kp[2] | ((uint32_t)kp[3] << 16),
        (uint32_t)kp[4] | ((uint32_t)kp[5] << 16),
        (uint32_t)kp[6] | ((uint32_t)kp[7] << 16));
}

template <int VPL, int KQT, int KWAVES>
__device__ __forceinline__ void qsa_score_h16_wmma_body(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int heads, int nb, int nseq, int pages, int q_ld, int bk_ld, int bt_ld, int out_ld,
    uint32_t gx) {

    constexpr int kThreads   = KWAVES * kWave;
    constexpr int kBT        = KWAVES * kBPW;
    constexpr int N          = VPL * kWave;
    constexpr bool kSwiz     = ((VPL & 1) == 0);
    constexpr int NPAD       = kSwiz ? N : (N + 8);
    constexpr int kWmmaSteps = 2 * VPL;
    constexpr int kChunk     = 2;

    union alignas(16) SharedQsa {
        uint16_t q[KQT * kMaxH * NPAD];
        int seq;
    };
    __shared__ SharedQsa sh;

    const int lane = threadIdx.x & (kWave - 1);
    const int wave = threadIdx.x >> 5;
    const int col  = lane & 15;
    const int hh   = lane >> 4;
    const float inv = rsqrtf((float)N);
    const uintptr_t bk_addr = (uintptr_t)bk;
    const int kalign = (((bk_addr & 15u) == 0u) && ((bk_ld & 7) == 0)) ? 4
                     : (((bk_addr & 3u) == 0u)  && ((bk_ld & 1) == 0)) ? 2 : 1;
    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const int bx = (int)(lin % gx);
    const int by = (int)(lin / gx);
    const int m0 = by * KQT;

    if (nseq <= 0) return;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < m0 + KQT; ) {
        if (threadIdx.x == 0) sh.seq = -1;
        lds_barrier();
        for (int i = (int)threadIdx.x; i < nseq; i += kThreads)
            if (m >= cu[i] && m < cu[i + 1]) sh.seq = i;
        lds_barrier();
        const int seq = sh.seq;
        if (seq < 0) return;
        const int mend = cu[seq + 1] < m0 + KQT ? cu[seq + 1] : m0 + KQT;
        const int nq   = mend - m;

        const int nbs = nc[seq] < nb ? nc[seq] : nb;
        const int b0  = bx * kBT;
        if (nbs <= 0 || b0 >= nbs) {
            m = mend;
            if (m < m0 + KQT) lds_barrier();
            continue;
        }
        const int b1 = (b0 + kBT) < nbs ? (b0 + kBT) : nbs;

        /* Stage nq x 16 x N bf16 query elements in 1-way conflict-free LDS (XOR chunk swizzle for even VPL). */
        const int n_rows16 = nq * kMaxH;
        for (int r = wave; r < n_rows16; r += KWAVES) {
            const int mi = r >> 4;
            const int h  = r & 15;
            const int sw = kSwiz ? ((h & 7) << 3) : 0;
            uint16_t* row_sp = sh.q + (size_t)r * NPAD;
            if (h < heads) {
                const uint16_t* qp = (const uint16_t*)q + (size_t)(m + mi) * q_ld
                                   + (size_t)h * N + lane * VPL;
#pragma unroll
                for (int j = 0; j < VPL; ++j) row_sp[(lane * VPL + j) ^ sw] = qp[j];
            } else {
#pragma unroll
                for (int j = 0; j < VPL; ++j) row_sp[(lane * VPL + j) ^ sw] = 0u;
            }
        }
        lds_barrier();

        /* Wave owns 16 paged block keys `b_col = b0 + wave * 16 + col` (`col = lane & 15`). */
        const int b_col = b0 + wave * kBPW + col;
        const int raw_p = (b_col < b1) ? bt[(size_t)seq * bt_ld + b_col] : -1;
        const int pg    = (raw_p >= 0 && raw_p < pages) ? raw_p : -1;
        const uint16_t* kp_base = (const uint16_t*)bk + (size_t)(pg >= 0 ? pg : 0) * bk_ld + 8 * hh;

        v8f acc[KQT];
#pragma unroll
        for (int mi = 0; mi < KQT; ++mi)
            acc[mi] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        const int csw = kSwiz ? ((col & 7) << 3) : 0;
#pragma unroll 1
        for (int kc = 0; kc < kWmmaSteps; kc += kChunk) {
            uint4 br[kChunk];
#pragma unroll
            for (int s = 0; s < kChunk; ++s) {
                if (pg >= 0) {
                    br[s] = qsa_load_bk_u128(kp_base + (kc + s) * 16, kalign);
                } else {
                    br[s] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            /* Keep WMMA outside lane-divergent `pg >= 0` predicate so EXEC == 0xFFFFFFFF. */
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int s = 0; s < kChunk; ++s) {
                const v8bf fb = qsa_u4_to_v8bf(br[s]);
#pragma unroll
                for (int mi = 0; mi < KQT; ++mi) {
                    const int mi_safe = (mi < nq) ? mi : 0;
                    const uint4 qa = *(const uint4*)(sh.q + (size_t)(mi_safe * kMaxH + col) * NPAD
                                                   + (((kc + s) * 16 + 8 * hh) ^ csw));
                    acc[mi] = mma(qsa_u4_to_v8bf(qa), fb, acc[mi]);
                }
            }
        }

        /* Keep all QK WMMAs convergent under full EXEC=0xffffffff: LLVM does not treat the
         * gfx12 WMMA builtin as convergent and can sink it into `if (8 * hh + e < heads)` when
         * heads <= 8 (upstream #1501). */
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
        for (int mi = 0; mi < KQT; ++mi) asm volatile("" : "+v"(acc[mi]));
#endif

        /* Per-lane ReLU over 8 heads (`8*hh + 0..7`), then single-cycle `swap16` across wave halves. */
#pragma unroll
        for (int mi = 0; mi < KQT; ++mi) {
            if (mi < nq) {
                float part = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (8 * hh + e < heads) part += fmaxf(acc[mi][e], 0.0f);
                }
                part += swap16(part);
                if (hh == 0 && b_col < b1) {
                    out[(size_t)(m + mi) * out_ld + b_col] = (pg < 0) ? -INFINITY : (part * inv);
                }
            }
        }
        m = mend;
        lds_barrier();
    }
}

constexpr int qsa_max_wpe(int vpl, int kqt) {
    const int npad = ((vpl & 1) == 0) ? (vpl * kWave) : (vpl * kWave + 8);
    const int lds_bytes = kqt * kMaxH * npad * 2;
    const int wgs_per_wgp = 131072 / lds_bytes;
    const int wpe = (wgs_per_wgp * kqt) / 4;
    return wpe > 8 ? 8 : (wpe < 1 ? 1 : wpe);
}

template <int VPL, int KQT, int KWAVES, class CH>
__global__ __launch_bounds__(KWAVES * kWave)
__attribute__((amdgpu_waves_per_eu(qsa_max_wpe(VPL, KQT), qsa_max_wpe(VPL, KQT))))
void qsa_score_h16_wmma_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int heads, int nb, int nseq, int pages, int q_ld, int bk_ld, int bt_ld, int out_ld,
    uint32_t gx) {
    if (CH::on) r4d_chain_wait();
    qsa_score_h16_wmma_body<VPL, KQT, KWAVES>(
        q, bk, bt, cu, nc, out, heads, nb, nseq, pages, q_ld, bk_ld, bt_ld, out_ld, gx);
    if (CH::on) r4d_chain_done();
}

int r4d_qsa_score_h16_bf16_emit(long q, long bk, long bt, long cu, long nc, long out,
                                int M, int n, int heads, int nb, int nseq, int pages,
                                int q_ld, int bk_ld, int bt_ld, int out_ld, RadStream stream,
                                bool chain) {
    int emit_rc = RAD_OK;
    if (!q || !bk || !bt || !cu || !nc || !out) return R4D_NO(RAD_E_INVAL);
    if (M <= 0 || n <= 0 || heads <= 0 || nb <= 0 || nseq <= 0 || pages <= 0) return R4D_NO(RAD_E_SHAPE);
    if ((n % kWave) != 0 || n / kWave > kMaxVPL || heads > kMaxH) return R4D_NO(RAD_E_SHAPE);
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (!bt_ld) bt_ld = nb;
    if (!out_ld) out_ld = nb;

    const bool small_m = (M <= 2);

#define RAD_QSA_H16_E(V, KQT_, KW_, CH_)                                                           \
    do {                                                                                           \
        const uint32_t gx_ = (uint32_t)((nb + (KW_) * kBPW - 1) / ((KW_) * kBPW));                 \
        const uint32_t gy_ = (uint32_t)((M + (KQT_) - 1) / (KQT_));                                \
        if ((uint64_t)gx_ * (uint64_t)gy_ > 0x7FFFFFFFULL) return R4D_NO(RAD_E_SHAPE);             \
        emit_rc = R4D_EMIT(stream, (qsa_score_h16_wmma_kernel<V, KQT_, KW_, CH_>),                 \
                           dim3(gx_ * gy_), dim3((unsigned)((KW_) * kWave)), 0,                    \
                           (const __hip_bfloat16*)q, (const __hip_bfloat16*)bk,                    \
                           (const int32_t*)bt, (const int32_t*)cu, (const int32_t*)nc,             \
                           (float*)out, heads, nb, nseq, pages, q_ld, bk_ld, bt_ld, out_ld, gx_);  \
    } while (0)
#define RAD_QSA_H16_TIER(V, KQT_, KW_)                                                             \
    do { if (chain) RAD_QSA_H16_E(V, KQT_, KW_, r4dchain); else RAD_QSA_H16_E(V, KQT_, KW_, R4dUnchained); } while (0)
#define RAD_QSA_H16(V)                                                                             \
    do { if (small_m) RAD_QSA_H16_TIER(V, 2, 2); else RAD_QSA_H16_TIER(V, 4, 4); } while (0)

    switch (n / kWave) {
        case 1: RAD_QSA_H16(1); break;
        case 2: RAD_QSA_H16(2); break;
        case 3: RAD_QSA_H16(3); break;
        case 4: RAD_QSA_H16(4); break;
        case 5: RAD_QSA_H16(5); break;
        case 6: RAD_QSA_H16(6); break;
        case 7: RAD_QSA_H16(7); break;
        case 8: RAD_QSA_H16(8); break;
        default: return R4D_NO(RAD_E_SHAPE);
    }
#undef RAD_QSA_H16
#undef RAD_QSA_H16_TIER
#undef RAD_QSA_H16_E
    return emit_rc;
}

}  // namespace

enum { QS_Q = 0, QS_BK = 1, QS_BT = 2, QS_CU = 3, QS_NC = 4, QS_OUT = 5, QS_POS = 6 };

extern "C" int r4d_rad_qsa_score_h16(const RadArgs* a, RadStream stream) {
    const RadTensor* q   = r4d_opt(a, QS_Q);
    const RadTensor* bk  = r4d_opt(a, QS_BK);
    const RadTensor* bt  = r4d_opt(a, QS_BT);
    const RadTensor* cu  = r4d_opt(a, QS_CU);
    const RadTensor* nc  = r4d_opt(a, QS_NC);
    const RadTensor* o   = r4d_opt(a, QS_OUT);
    const RadTensor* pos = r4d_opt(a, QS_POS);
    if (!q || !bk || !bt || !cu || !nc || !o) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || o->dtype != RAD_F32 ||
        bt->dtype != RAD_I32 || cu->dtype != RAD_I32 || nc->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (bk->rank < 2 || bt->rank != 2 || o->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long n     = r4d_geti_or(a, "n", 0);
    const long long heads = r4d_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0) return R4D_NO(RAD_E_INVAL);
    const long long M  = o->shape[0];
    if (pos) {
        if (pos->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(pos) < M) return R4D_NO(RAD_E_SHAPE);
    }
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    if (M < 1 || nb < 1) return R4D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] < 2) return R4D_NO(RAD_E_SHAPE);
    const long long nseq = cu->shape[0] - 1;
    if (bt->shape[0] < nseq || r4d_numel(nc) < nseq) return R4D_NO(RAD_E_SHAPE);
    if (bk->shape[0] < 1 || bk->shape[0] > 0x7FFFFFFFLL || r4d_numel(bk) / bk->shape[0] != n)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(q) < M * heads * n) return R4D_NO(RAD_E_SHAPE);
    const long long qp = r4d_row_pitch(q), kp = r4d_row_pitch(bk);
    const long long tp = r4d_row_pitch(bt), op = r4d_row_pitch(o);
    if (qp < 0 || kp < 0 || tp < 0 || op < 0) return R4D_NO(RAD_E_STRIDE);
    return r4d_qsa_score_h16_bf16_emit(r4d_addr(q), r4d_addr(bk), r4d_addr(bt), r4d_addr(cu),
                                       r4d_addr(nc), r4d_addr(o),
                                       (int)M, (int)n, (int)heads, (int)nb, (int)nseq,
                                       (int)bk->shape[0],
                                       (int)qp, (int)kp, (int)tp, (int)op, stream,
                                       r4d_geti_or(a, "chain", 0) != 0);
}
