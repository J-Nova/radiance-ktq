// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// Per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation, the input to the fp8a8
// GEMMs. The checkpoint's activation_scheme is "dynamic" (no stored activation scale), and a GEMM
// cannot compute one without a reduction across every M block.
//
// Output is plain row-major, unlike r4d_quant_act_i8 (which writes gemm_w4a8_nt_m64's register
// fragment order): the fp8a8 GEMMs stage both operands through the same `stage8` copy and fragment
// read, and row-major lets the activation be the B operand of the narrow instantiation.
//
// The group is fixed at 128, the checkpoint's weight-scale block width (unlike
// R4D_GEMM_W4A8_GROUP); another group would make the GEMM's fold read the wrong scale. No LDS: the
// input is already row-major per token.
//
// Not obvious:
//   - The scale is `amax / 448` (E4M3's largest finite value), a dequant multiplier like the
//     checkpoint's `weight_scale_inv`, so the GEMM's fold only multiplies.
//   - A zero block gets scale 1 and quantises to zeros.
//   - The clamp is required: `amax * (1/scale)` can land an ulp above 448, and v_cvt_pk_fp8_f32
//     returns NaN for out-of-range input instead of saturating, so every block's maximum would
//     become NaN.
//
// Returns a negative code rather than throwing, for the reason given in r4d_gemm_fp8a8.hip.

#include "r4d.h"
#include "r4d_emit.h"
#include "r4d_fp8_args.h"
#include "r4d_fp8_wmma.h"
#include "r4d_fwht.h"
#include "r4d_chain.h"

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves = kThreads / kWave;
constexpr uint32_t kGroup = 128;

// One block per row; a wave owns one 128-column group, a lane four consecutive columns (one dword
// store, 128 contiguous bytes per wave, two v_cvt_pk_fp8_f32), and a block's waves run the groups
// of its row kWaves at a time.
//
// A launch whose wavefront count lands on a multiple of the card's 2048 wavefronts is about five
// times slower per byte (r4d_common.h), and a launch of M blocks has 8*M of them: at M 256 and its
// multiples the whole grid is in that window. The launcher pads the row count with
// r4d_cliff_rows, and the kernel returns at once in a row that is not there - still reaching
// r4d_chain_done, which is what the chained form's target counts (r4d_chain.h). Measured on
// gfx1201 (kbench, 5 rounds): K 3072 M 256 21.2 -> 6.4 us, M 512 25.4 -> 9.0, K 1536 M 256
// 21.2 -> 3.8.
//
// Spreading a row's groups over several blocks (one group a wave, three blocks for the 24 groups of
// a K 3072 row) was measured and not taken: it is faster under kbench alone (a K 16384 row at M 1
// 7.7 -> 2.4 us) but costs 0.3 us a launch in the served chain, where 213 of them run a decode
// pass against a 2.7-3.3 us launch, and the class went 635 -> 700 us (K-22).
//
// ROT applies r4d_fwht_wave<128> in registers between the load and the absmax; the mapping (four
// values per lane) is the one it expects, so no LDS or barrier is needed, and the absmax sees the
// rotated values. The sqrt(128) factor of the unnormalised transform is not removed here:
// <Hw, Ha> = 128 <w, a>, and r4d_layout.cpp folds that into the stored weight scale at convert.
//
// I8 is the same quantiser at int8 codes (quant_act_i8g, had_quant_act_i8g): scale amax/127,
// round-to-nearest-even into -127..127, same row-major layout and per-(row, 128) scales.
//
// CHAIN brackets the body with the chained launch's wait and add (r4d_chain.h); a block of a row
// the launch padded in does nothing but reach r4d_chain_done. quant_act_fp8_kernel and
// r4dchain_quant_act_fp8 below are the plain and chained forms.
//
// SUB is the 128-column blocks one scale covers: 1, or 2 for IQ8R's 256-wide group (int8 only),
// where a wave owns both blocks of a group, rotates each on its own (the rotation stays 128 wide)
// and takes the amax over the pair. `nkb` counts scale groups.
template <bool ROT, bool I8 = false, bool CHAIN = false, uint32_t SUB = 1>
__device__ __forceinline__ void quant_act_fp8_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld, uint32_t m_rows) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if (CHAIN) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    // A row the launch added past the full-card cliff (r4d_cliff_rows): it reads, writes and scales
    // nothing, but the block still reaches r4d_chain_done, which the chained form's target counts.
    if (row >= m_rows) {
        if (CHAIN) r4d_chain_done();
        return;
    }
    const size_t xrow = (size_t)row * x_ld;
    const size_t qrow = (size_t)row * q_ld;

    for (uint32_t kb = wave; kb < nkb; kb += kWaves) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = c0 + (uint32_t)j;
                v[h][j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
            }
            // The rotated launcher requires K % 128 == 0: a partial block would rotate real values
            // with padding zeros, and the weight has no matching block.
            if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v[h], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
        }
        m = r4d_wave_max(m);
        constexpr float kTop = I8 ? 127.0f : 448.0f;
        const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
        if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
            int pk = 0;
            if constexpr (I8) {
                uint32_t b = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = (int)rintf(fminf(fmaxf(v[h][j] * inv, -127.0f), 127.0f));
                    b |= ((uint32_t)c & 0xFFu) << (8 * j);
                }
                pk = (int)b;
            } else {
                pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[h][0] * inv, -448.0f), 448.0f),
                                                     fminf(fmaxf(v[h][1] * inv, -448.0f), 448.0f),
                                                     pk, false);
                pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[h][2] * inv, -448.0f), 448.0f),
                                                     fminf(fmaxf(v[h][3] * inv, -448.0f), 448.0f),
                                                     pk, true);
            }
            // A ragged last group is written zero-padded; the GEMM's bounds guard keeps the
            // padding out of the accumulators. The caller must own K rounded up to 4 bytes of `q`.
            if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
        }
    }
    if (CHAIN) r4d_chain_done();
}

#define R4D_QAF_PARAMS const uint16_t* __restrict__ x, uint8_t* __restrict__ q,                  \
    float* __restrict__ s, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld,  \
    uint32_t m_rows
template <bool ROT, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_kernel(R4D_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, false, SUB>(x, q, s, K, nkb, x_ld, q_ld, s_ld, m_rows);
}
template <bool ROT, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(kThreads) void r4dchain_quant_act_fp8(R4D_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, true, SUB>(x, q, s, K, nkb, x_ld, q_ld, s_ld, m_rows);
}
#undef R4D_QAF_PARAMS

}  // namespace

static int had_quant_act_fp8_launch(long a, long q, long s, int M, int K,
                                    int x_ld, int q_ld, int s_ld, RadStream stream,
                                    bool chain) {
    if (!a || !q || !s) return -1;
    if (M <= 0 || K <= 0) return -2;
    if (K % (int)kGroup) return -5;
    if (!x_ld) x_ld = K;
    if (!q_ld) q_ld = K;
    const int nkb = K / (int)kGroup;
    if (!s_ld) s_ld = nkb;
    const unsigned rows = r4d_cliff_rows((uint32_t)M, 1u, kWaves);
    const bool ch = chain && M <= 64;
    const int emit_rc = ch
        ? R4D_EMIT(stream, (r4dchain_quant_act_fp8<true, false, 1u>), dim3(rows), dim3(kThreads), 0,
                   (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, (uint32_t)nkb,
                   (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, (uint32_t)M)
        : R4D_EMIT(stream, (quant_act_fp8_kernel<true, false, 1u>), dim3(rows), dim3(kThreads), 0,
                   (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, (uint32_t)nkb,
                   (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, (uint32_t)M);
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int r4d_rad_had_quant_act_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = r4d_opt(a, QF_X);
    const RadTensor* q  = r4d_opt(a, QF_Q);
    const RadTensor* sc = r4d_opt(a, QF_S);
    if (!x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = r4d_numel(x) / (x->shape[0] > 0 ? x->shape[0] : 1);
    const long long grp = r4d_geti_or(a, "group", (long long)kGroup);
    if (grp != (long long)kGroup) return R4D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (q->shape[0] != M || q->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0) return R4D_NO(RAD_E_STRIDE);
    const int e = had_quant_act_fp8_launch(r4d_addr(x), r4d_addr(q), r4d_addr(sc), (int)M, (int)K,
                                           (int)xp, (int)qp, (int)sp, stream,
                                           r4d_geti_or(a, "chain", 0) != 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

// ============================================================== quant_act_fp8 at a narrow group
// The same quantiser as above (scale amax/448 in f32, 1 for an all-zero group, codes of
// clamp(x * (1/scale), +-448) to nearest even) for a group narrower than the weight block: a
// group of codes that feeds no GEMM. Hy4-flash's Engram rows go through an E4M3 round trip one
// head (96 values) a group, as the checkpoint's FP8 table was trained to read them. The rows are
// the FLAT groups of contiguous tensors: x read as [rows, n] whatever its declared rank ([T,
// heads * hd] against q's [T * heads, hd]), so one group never straddles two rows.
//
// A wave a (row, group), a lane four consecutive columns (group <= 128, a multiple of 4), eight
// waves a workgroup. Unused lanes hold zeros, which the amax ignores.
namespace {

__device__ __forceinline__ void quant_act_fp8_grp_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t rows, uint32_t n, uint32_t g, uint32_t nkb) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const size_t unit = (size_t)blockIdx.x * kWaves + wave;
    if (unit >= (size_t)rows * nkb) return;          // a whole wave leaves together
    const uint32_t row = (uint32_t)(unit / nkb), kb = (uint32_t)(unit % nkb);
    const uint32_t k0 = kb * g, k1 = min(k0 + g, n);
    const uint32_t c0 = k0 + lane * 4u;
    const bool mine = lane * 4u < g && c0 < k1;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = c0 + (uint32_t)j;
        v[j] = mine && c < k1 ? __uint_as_float((uint32_t)x[(size_t)row * n + c] << 16) : 0.0f;
    }
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    if (lane == 0) s[(size_t)row * nkb + kb] = sc;
    const float inv = 1.0f / sc;
    if (!mine) return;
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    uint8_t* qr = q + (size_t)row * n;
    if (c0 + 4u <= k1) {
        *(uint32_t*)(qr + c0) = (uint32_t)pk;         // n % 4 == 0: the dword is aligned
    } else {
        for (uint32_t j = 0; c0 + j < k1; ++j) qr[c0 + j] = (uint8_t)((uint32_t)pk >> (8 * j));
    }
}

// CH `r4dchain`: the chained forms of this pair (r4d_chain.h); the body keeps its early returns.
template <class CH>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_grp_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t rows, uint32_t n, uint32_t g, uint32_t nkb) {
    if (CH::on) r4d_chain_wait();
    quant_act_fp8_grp_body(x, q, s, rows, n, g, nkb);
    if (CH::on) r4d_chain_done();
}

// dequant over E4M3 (or int8, quant_act_i8g's) codes: y = bf16(code * scale), one f32 scale per
// (row, group). The round trip's second half; exact up to the one rounding to bf16. Flat
// contiguous rows as above.
__device__ __forceinline__ float dq_code(uint8_t b, bool i8) {
    return i8 ? (float)(int8_t)b : r4d_fp8::e4m3(b);
}
template <bool I8, class CH>
__global__ __launch_bounds__(kThreads) void dequant_fp8_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ s, uint16_t* __restrict__ y,
    size_t total, uint32_t n, uint32_t g, uint32_t nkb) {
    if (CH::on) r4d_chain_wait();
    for (size_t i = (size_t)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (size_t)gridDim.x * kThreads) {
        const size_t row = i / n;
        const uint32_t c = (uint32_t)(i % n);
        const float v = dq_code(q[i], I8) * s[row * nkb + c / g];
        y[i] = f32_to_bf16(v);
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

/* `n` is the group's row (rows = numel(q) / n); x, q and scale contiguous. */
extern "C" int r4d_rad_quant_act_fp8_grp(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = r4d_opt(a, QF_X);
    const RadTensor* q  = r4d_opt(a, QF_Q);
    const RadTensor* sc = r4d_opt(a, QF_S);
    if (!x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (q->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    if (sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(x) || !r4d_contig(q) || !r4d_contig(sc)) return R4D_NO(RAD_E_STRIDE);
    const long long n = r4d_geti_or(a, "n", 0), g = r4d_geti_or(a, "group", 0);
    if (n <= 0 || n % 4 || g <= 0 || g % 4 || g > (long long)kGroup) return R4D_NO(RAD_E_SHAPE);
    const long long rows = r4d_numel(q) / n, nkb = (n + g - 1) / g;
    if (rows <= 0 || r4d_numel(x) < rows * n || r4d_numel(sc) < rows * nkb)
        return R4D_NO(RAD_E_SHAPE);
    const long long units = rows * nkb;
    const long long blocks = (units + kWaves - 1) / kWaves;
    if (blocks > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && rows <= 1024;   /* decode rows times heads */
#define R4D_QFG(C_)                                                                              \
    R4D_EMIT(stream, (quant_act_fp8_grp_kernel<C_>), dim3((uint32_t)blocks), dim3(kThreads), 0,  \
             (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, (uint32_t)rows,      \
             (uint32_t)n, (uint32_t)g, (uint32_t)nkb)
    return ch ? R4D_QFG(r4dchain) : R4D_QFG(R4dUnchained);
#undef R4D_QFG
}

enum { DQ_Q = 0, DQ_S = 1, DQ_Y = 2 };

extern "C" int r4d_rad_dequant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* q  = r4d_opt(a, DQ_Q);
    const RadTensor* sc = r4d_opt(a, DQ_S);
    const RadTensor* y  = r4d_opt(a, DQ_Y);
    if (!q || !sc || !y) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(q) || !r4d_contig(sc) || !r4d_contig(y)) return R4D_NO(RAD_E_STRIDE);
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    /* libref's rule: the rows are y's, the group count the scale's extent a row; `group` 0
     * derives the group from it. */
    const long long rows = r4d_numel(y) / n;
    if (rows <= 0 || r4d_numel(q) < rows * n) return R4D_NO(RAD_E_SHAPE);
    const long long ngrp = r4d_numel(sc) / rows > 0 ? r4d_numel(sc) / rows : 1;
    long long g = r4d_geti_or(a, "group", 0);
    if (g <= 0) g = (n + ngrp - 1) / ngrp;
    if ((n + g - 1) / g != ngrp) return R4D_NO(RAD_E_SHAPE);
    const size_t total = (size_t)rows * (size_t)n;
    const size_t want = (total + kThreads - 1) / kThreads;
    const uint32_t grid = (uint32_t)(want < 65536 ? want : 65536);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && rows <= 1024;
#define R4D_DQF(I_, C_)                                                                          \
    R4D_EMIT(stream, (dequant_fp8_kernel<I_, C_>), dim3(grid), dim3(kThreads), 0,                \
             (const uint8_t*)q->data, (const float*)sc->data, (uint16_t*)y->data, total,         \
             (uint32_t)n, (uint32_t)g, (uint32_t)ngrp)
    return q->dtype == RAD_I8 ? (ch ? R4D_DQF(true, r4dchain) : R4D_DQF(true, R4dUnchained))
                              : (ch ? R4D_DQF(false, r4dchain) : R4D_DQF(false, R4dUnchained));
#undef R4D_DQF
}
