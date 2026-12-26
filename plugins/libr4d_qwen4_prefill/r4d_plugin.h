// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- host declarations shared by libr4d_qwen4_prefill translation units (ABI 53).
 *
 * Pure host C++ (no <hip/hip_runtime.h>) so host tests and schema checks build without ROCm.
 */
#ifndef RAD_R4D_QWEN4_PREFILL_PLUGIN_H
#define RAD_R4D_QWEN4_PREFILL_PLUGIN_H

#include "r4d_args.h"

enum {
    /* Outranks stock libr4d R4D_PRIO_ATTN_DECODE (70) for the QSA q_len=1 i8 band. */
    R4D_PRIO_QWEN4_PREFILL = 250,
};

extern "C" {

/* Zero-LDS BQ=2 (gqa=8) / BQ=4 (gqa=4) sparse QSA attention + sigmoid gate + FWHT128 + int8 quant
 * (head_dim=256, gqa in {4, 8}, block_size=4, q_len=1, kv_dtype=i8, group=128, act=sigmoid). */
int     r4d_rad_attn_qsa_pair_ghq_i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_qsa_pair_ghq_i8_scratch(const RadArgs*);

/* Shape hook (r4d_shapes.cpp). */
int r4d_shape_attn_qsa_ghq(const RadParam*, int, int, RadOpdDesc*);

/* Fusion equivalence hook (r4d_rows.cpp). */
int r4d_fuse_attn_paged_gate_had_quant(const RadParam*, int, uint64_t, int, RadFuseStep*);

/* KFD gfx12 topology gate (also unit-tested directly by host tests). */
int r4d_qwen4_prefill_check_kfd_topology(const char* root);

}  /* extern "C" */

#endif /* RAD_R4D_QWEN4_PREFILL_PLUGIN_H */
