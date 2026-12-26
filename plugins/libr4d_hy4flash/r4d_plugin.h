// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash, StillDeadcode/radiance (v2.13.0),
// and Pearcenator/RadianceTP4-Lab, modified for KTQ.
/* r4d_plugin.h -- host declarations shared by libr4d_hy4flash translation units.
 *
 * r4d_rows.cpp, r4d_shapes.cpp, and r4d_fuse.cpp are pure host C++ and include only this header
 * and the Radiance ABI headers. Nothing in this file may include r4d.h or <hip/hip_runtime.h>
 * so schema tables, shape hooks, and host unit tests compile without ROCm.
 */
#ifndef RAD_R4D_PLUGIN_H
#define RAD_R4D_PLUGIN_H

#include "r4d_args.h"

/* Priority levels: R4D_PRIO_ONLY (50) for pure OOT delta bands, and R4D_PRIO_HY4 (600) for
 * upgraded RDNA 4 Hy4/Hy4.1-flash overrides above stock libr4d.so (50). */
enum {
    R4D_PRIO_ONLY = 50,
    R4D_PRIO_HY4  = 600,
};

extern "C" {

/* KFD topology check (r4d_rows.cpp). */
int     r4d_check_kfd_topology(const char* root);

/* 16-head and INT8 DSA indexer (r4d_dsa.hip). */
int     r4d_rad_dsa_query_i8(const RadArgs*, RadStream);
int     r4d_rad_dsa_score(const RadArgs*, RadStream);

/* Hy4-flash i8 latent KV store, MLA row front, silu_mul_split, and DFly2.1 fused LC head (r4d_model_bf16.hip). */
int     r4d_rad_kv_store_i8(const RadArgs*, RadStream);
int     r4d_rad_kv_store_streamed(const RadArgs*, RadStream);
int     r4d_rad_mla_row_norm_rope_store(const RadArgs*, RadStream);
int     r4d_rad_silu_mul_split(const RadArgs*, RadStream);
int     r4d_rad_logits_gemm_k128_scale_add_topk(const RadArgs*, RadStream);
int64_t r4d_rad_logits_gemm_k128_scale_add_topk_scratch(const RadArgs*);

/* Hy4-flash sparse page select (r4d_qsa_select_bf16.hip). */
int     r4d_rad_qsa_select(const RadArgs*, RadStream);

/* Fused MoE gather plus rotated i8g quantizer (r4d_moe_gather_i8g.hip). */
int     r4d_rad_moe_gather_inv_i8g(const RadArgs*, RadStream);

/* Fused cast plus row top-k (r4d_rowtopk_bf16.hip). */
int     r4d_rad_cast_rowtopk(const RadArgs*, RadStream);
int64_t r4d_rad_rowtopk_scratch(const RadArgs*);

/* Engram dequant, small-group FP8 quant, and rotated FP8 quant (r4d_quant_act_fp8.hip). */
int     r4d_rad_dequant_fp8(const RadArgs*, RadStream);
int     r4d_rad_quant_act_fp8_grp(const RadArgs*, RadStream);
int     r4d_rad_had_quant_act_fp8(const RadArgs*, RadStream);

/* DFly2.1 32-thread dfly_sel and aligned q_split_rope (r4d_dfly.hip). */
int     r4d_rad_dfly_sel(const RadArgs*, RadStream);
int     r4d_rad_q_split_rope(const RadArgs*, RadStream);

/* Upgraded <32 KiB MLA paged and selected sink attention (r4d_mla_sink.hip). */
int     r4d_rad_mla_attn_paged_sink(const RadArgs*, RadStream);
int64_t r4d_rad_mla_attn_paged_sink_scratch(const RadArgs*);
int     r4d_rad_mla_attn_sel_sink(const RadArgs*, RadStream);
int64_t r4d_rad_mla_attn_sel_sink_scratch(const RadArgs*);

/* 0-spill rotated MLA KV project and staged expand_gate fusions (r4d_mla_kv_bf16.hip). */
int     r4d_rad_mla_project_kv(const RadArgs*, RadStream);
int     r4d_rad_mla_expand_gate(const RadArgs*, RadStream);
int     r4d_rad_mla_expand_gate_had_quant_i8g(const RadArgs*, RadStream);

/* 2-rank and 4-rank P2P and host-mailbox AR iHC junctions (r4d_ar_entry.hip). */
int     r4d_rad_ar_ln_init(const RadParam*, int, int rank, int world, void** out);
int     r4d_rad_ar_ln_host_init(const RadParam*, int, int rank, int world, void** out);
int     r4d_rad_ar_hc_wide_init(const RadParam*, int, int rank, int world, void** out);
int     r4d_rad_ar_hc_wide_host_init(const RadParam*, int, int rank, int world, void** out);
void    r4d_rad_ar_fini(void*);
int     r4d_rad_ar_rmsnorm_ihc_junction(const RadArgs*, RadStream);
int     r4d_rad_ar_rmsnorm_ihc_junction_4rank(const RadArgs*, RadStream);

/* Operand shape hooks (r4d_shapes.cpp). */
int     r4d_shape_dsa_query_i8(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_dsa_score(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_kv_store(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_kv_store_streamed(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_qsa_select(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_moe_gather_inv_i8g(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_row_topk(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_dequant_fp8(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_quant_act_fp8_grp(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_quant_act_fp8(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_rmsnorm_ihc_junction(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_mla_attn_paged_sink(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_mla_attn_sel_sink(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_mla_project_kv(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_mla_expand_gate(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_mla_expand_gate_had_quant_i8g(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_dfly_sel(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_q_split_rope(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_silu_mul_split(const RadParam*, int, int operand, RadOpdDesc*);
int     r4d_shape_logits_gemm_k128_scale_add_topk(const RadParam*, int, int operand, RadOpdDesc*);

/* Fusion equivalence hook (r4d_fuse.cpp). */
int     r4d_fuse_ar_rmsnorm_ihc_junction(const RadParam*, int, uint64_t, int, RadFuseStep*);

}  /* extern "C" */

#endif  /* RAD_R4D_PLUGIN_H */
