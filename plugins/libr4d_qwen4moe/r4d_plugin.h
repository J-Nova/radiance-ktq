// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* r4d_plugin.h -- host declarations shared by libr4d_qwen4moe translation units (ABI 53).
 *
 * r4d_rows.cpp and r4d_shapes.cpp are pure host C++ and include only this header and the
 * Radiance ABI headers (no <hip/hip_runtime.h>), so host tests and schema checks build without ROCm.
 */
#ifndef RAD_R4D_QWEN4MOE_PLUGIN_H
#define RAD_R4D_QWEN4MOE_PLUGIN_H

#include "r4d_args.h"

enum {
    R4D_PRIO_ONLY  = 50,
    R4D_PRIO_QWEN4 = 600,
};

extern "C" {

/* QSA indexer block score for 9..16 query heads (Qwen4 dense indexer_n_heads=16). */
int r4d_rad_qsa_score_h16(const RadArgs*, RadStream);

/* Shared scratch sizing helper for BF16 HyperConn junction read tails (r4d_hc_bf16.hip). */
int64_t r4d_rad_hc_read_scratch(const RadArgs*);

/* TP1 fused BF16 HyperConn MoE-gather junctions (r4d_hc_junction_bf16.hip). */
int r4d_rad_gather_hc_write(const RadArgs*, RadStream);
int r4d_rad_gather_hc_write_read(const RadArgs*, RadStream);

/* TP2 exact-wire BF16 HyperConn junctions (r4d_ar_hc_junction.hip). */
int  r4d_rad_q4_ar_init(const RadParam*, int, int, int, void**);
int  r4d_rad_q4_ar_host_init(const RadParam*, int, int, int, void**);
void r4d_rad_q4_ar_fini(void*);
int  r4d_rad_ar_hc_write_read(const RadArgs*, RadStream);
int  r4d_rad_ar_gather_hc_write_read(const RadArgs*, RadStream);

/* F32-logit MoE router ops (r4d_router_f32.hip). */
int  r4d_rad_router_topk_f32(const RadArgs*, RadStream);
int  r4d_rad_router_topk_scatter_f32(const RadArgs*, RadStream);
int  r4d_rad_router_gemm_topk_scatter_f32_init(const RadParam*, int, int, int, void**);
void r4d_rad_router_gemm_topk_scatter_f32_fini(void*);
int  r4d_rad_router_gemm_topk_scatter_f32(const RadArgs*, RadStream);

/* Opt-in f32-residual HyperConn kernels (r4d_hc_f32.hip). */
int     r4d_rad_hc_enter_f32(const RadArgs*, RadStream);
int     r4d_rad_hc_write_f32(const RadArgs*, RadStream);
int64_t r4d_rad_hc_read_f32_scratch(const RadArgs*);
int     r4d_rad_hc_read_f32(const RadArgs*, RadStream);
int     r4d_rad_hc_write_read_f32(const RadArgs*, RadStream);

/* Opt-in f32-residual TP1/TP2 HyperConn junctions (r4d_hc_junction_f32.hip, r4d_ar_hc_junction_f32.hip). */
int r4d_rad_gather_hc_write_f32(const RadArgs*, RadStream);
int r4d_rad_gather_hc_write_read_f32(const RadArgs*, RadStream);
int r4d_rad_ar_hc_write_read_f32(const RadArgs*, RadStream);
int r4d_rad_ar_gather_hc_write_read_f32(const RadArgs*, RadStream);

/* Opt-in f32-residual PLE and stream utilities (r4d_ple_f32.hip). */
int r4d_rad_ple_gate_f32(const RadArgs*, RadStream);
int r4d_rad_add_f32_bf16(const RadArgs*, RadStream);
int r4d_rad_gather_rows_f32(const RadArgs*, RadStream);

/* Shape hooks (r4d_shapes.cpp). */
int r4d_shape_qsa_score(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_ar_hc_write_read(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_gather_hc_write(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_gather_hc_write_read(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_router_topk_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_router_topk_scatter_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_router_gemm_topk_scatter_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_hc_enter_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_hc_write_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_hc_read_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_hc_write_read_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_gather_hc_write_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_gather_hc_write_read_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_ar_hc_write_read_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_ple_gate_f32(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_add_f32_bf16(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_gather_rows_f32(const RadParam*, int, int, RadOpdDesc*);

}  /* extern "C" */

#endif /* RAD_R4D_QWEN4MOE_PLUGIN_H */
