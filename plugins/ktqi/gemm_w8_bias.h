/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance (libr4d/r4d_vit_bf16.hip), modified for an int8 weight. */
/* gemm_w8_bias.h -- `ktq_gemm_nt_w8_bias`, stock gemm_nt_bias over a weight stored as int8 codes and bf16 scales
 * (weight-only int8: the activation, the bias, the residual and the output stay bf16).
 *
 * The weight is what radiance's rtn quantiser writes for
 *
 *   <linear>.weight  rtn  codes=i8 scale=bf16 group=<0 | G>
 *
 * the affine scheme with two planes: codes i8 [N, K] (one code a value) and a bf16 scale per row ([1 x 0], group 0)
 * or per (row, G columns) ([1 x G]; the last group of a row may be short), no zero point, no transform. Each weight
 * value is decoded to bf16 exactly as the core's affine decoder gives it and then rounded once:
 *
 *   w[n, k] = bf16(f32(code[n, k]) * f32(scale[n, k / G]))     round to nearest even
 *
 * (the product of an int8 and a bf16 is exact in f32, so this is the bf16 weight a converter's own dequantisation
 * writes), and the op is then gemm_nt_bias on that weight, step for step:
 *
 *   y = res + act(a @ w^T + bias)    f32 accumulation; RNE bf16 roundings after the biased product, after the
 *                                    activation and after the residual (libref's ref_gemm.cpp order)
 *
 * The device row is libr4d's tower GEMM (r4d_vit_bf16.hip: the 64 x 64 LDS tile and the 128 x 128 tile with the
 * weight in registers, the same tile choice, K order and store) with only the weight's source changed (decoded as it is
 * staged in the small tile; decoded into the op's scratch, N x K bf16, ahead of the large tile), so at the same
 * (M, N, K) it stores the bits libr4d's gemm_bf16_nt_bias_tiled stores for the dequantised weight.
 *
 *   params    M (rows), N, K (% 16), group (0 = one scale a row, else a multiple of 32), act (gemm_nt_bias's), dtype
 *             "bf16"
 *   operands  a (in bf16 [M, K]), w (weight i8 [N, K]), w_scale (weight bf16 [N, G]), bias (weight bf16 or f32 [N]),
 *             res (in, optional, bf16 [M, N]; may be y itself), y (out bf16 [M, N])
 */
#ifndef KTQ_GEMM_W8_BIAS_H
#define KTQ_GEMM_W8_BIAS_H

#include "rad_abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQ_GEMM_W8_BIAS_OP "ktq_gemm_nt_w8_bias"

enum { GW8_A = 0, GW8_W, GW8_WS, GW8_BIAS, GW8_RES, GW8_Y, GW8_N_OPD };

/* The activations gemm_nt_bias names, in libr4d's numbering (r4d_bias_epi.h): 0 none, 1 gelu (erf), 2 gelu_tanh,
 * 3 lrelu (0.2), 4 mish, 5 sigmoid, 6 lrelu001. */
typedef struct GemmW8BiasCall {
    const uint16_t* a;        /* bf16 [M][lda] */
    const int8_t*   w;        /* [N][K] */
    const uint16_t* ws;       /* bf16 [N][G] */
    const void*     bias;     /* bf16 or f32 [N] */
    const uint16_t* res;      /* bf16 [M][ldr], or null */
    uint16_t*       y;        /* bf16 [M][ldc] */
    int64_t         lda, ldr, ldc;
    int64_t         M, N, K;
    int64_t         group;    /* columns a scale; K when the weight has one scale a row */
    int64_t         n_groups; /* G = ceil(K / group) */
    int32_t         act;
    int32_t         bias_f32;
    void*           scratch;  /* the decoded weight, bf16 [N][K], when gemm_w8_bias_big */
    int64_t         scratch_bytes;
} GemmW8BiasCall;

/* libr4d's tile choice: the 128 x 128 tile (and so the decoded weight in scratch) once the grid reaches 32 blocks of
 * 128 x 128. */
static inline int gemm_w8_bias_big(int64_t M, int64_t N) { return ((N + 127) / 128) * ((M + 127) / 128) >= 32; }

const RadOpSchema* gemm_w8_bias_schema(void);
int gemm_w8_bias_act_code(const char* act);
int gemm_w8_bias_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int gemm_w8_bias_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const RadTensor* planes, int n_planes, RadLayout* out);
int gemm_w8_bias_args(const RadArgs* a, GemmW8BiasCall* out);
int64_t gemm_w8_bias_scratch(const RadArgs* a);
int gemm_w8_bias_host_launch(const RadArgs* a, RadStream s);
int gemm_w8_bias_device_launch(const RadArgs* a, RadStream s);

#ifdef __cplusplus
}
#endif

#endif /* KTQ_GEMM_W8_BIAS_H */
