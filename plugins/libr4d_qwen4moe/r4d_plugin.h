// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_plugin.h -- host declarations shared by libr4d_qwen4moe translation units (ABI 48).
 *
 * r4d_rows.cpp and r4d_shapes.cpp are pure host C++ and include only this header and the
 * Radiance ABI headers (no r4d.h or <hip/hip_runtime.h>), so host tests and schema checks
 * build without ROCm.
 */
#ifndef RAD_R4D_QWEN4MOE_PLUGIN_H
#define RAD_R4D_QWEN4MOE_PLUGIN_H

#include "r4d_args.h"

enum {
    R4D_PRIO_ONLY = 50,
};

extern "C" {

/* QSA indexer block score for 9..16 query heads (Qwen4 dense indexer_n_heads=16). */
int r4d_rad_qsa_score_h16(const RadArgs*, RadStream);

/* Fused DFlash2 prepare convolution + 128-wide FWHT + symmetric int8 quantization. */
int r4d_rad_dflash_conv_had_quant_i8g(const RadArgs*, RadStream);

/* Fused DFlash2 finish convolution + in-place residual add + RMSNorm. */
int r4d_rad_dflash_conv_add_rmsnorm(const RadArgs*, RadStream);

/* Fused Qwen4 QSA key-side op: work list + block-key mean/norm/rope + bounded tail store. */
int r4d_rad_qsa_work_bkey_tail(const RadArgs*, RadStream);

/* Shape hooks (r4d_shapes.cpp). */
int r4d_shape_qsa_score(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_dflash_conv_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_dflash_conv_add_rmsnorm(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_qsa_work_bkey_tail(const RadParam*, int, int, RadOpdDesc*);

}  /* extern "C" */

#endif /* RAD_R4D_QWEN4MOE_PLUGIN_H */
