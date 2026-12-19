// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- declarations shared between libr4d_deepseek41 host and HIP units (ABI 51). */
#ifndef R4D_DEEPSEEK41_PLUGIN_H
#define R4D_DEEPSEEK41_PLUGIN_H

#include "r4d_args.h"
#include "rad_abi_layout.h"
#include <stddef.h>
#include <stdint.h>

enum {
    /* Outranks stock libr4d and libgeneric rows cleanly when loaded ahead of libr4d. */
    R4D_PRIO_DS41    = 250,
    R4D_PRIO_DS41_TS = 260,
};

#ifdef __cplusplus
extern "C" {
#endif

/* 8-rank chained P2P and host-mailbox collectives + mHC junctions. */
int  r4d_rad_ds41_ar8_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_ds41_ar8_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_ds41_ar8_fini(void* inst);
int  r4d_rad_ds41_ar8_exact(const RadArgs* a, RadStream s);
int  r4d_rad_ds41_ag8(const RadArgs* a, RadStream s);
int  r4d_rad_ds41_ar8_mhc_pcn(const RadArgs* a, RadStream s);
int  r4d_rad_ds41_ar8_gather_mhc_pcn(const RadArgs* a, RadStream s);

int r4d_shape_ds41_all_reduce(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_ds41_all_gather(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_ds41_ar_mhc_pcn(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_ds41_ar_gather_mhc_pcn(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained router_scored_topk_scatter (sqrtsoftplus, sigmoid, softmax). */
int r4d_rad_ds41_router_scored_topk_scatter(const RadArgs* a, RadStream s);
int r4d_shape_ds41_router_scored_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained Q8_0 paired WMMA GEMM (q_a + kv_g fused). */
int r4d_rad_ds41_gemm_nt_ggml_pair(const RadArgs* a, RadStream s);
int r4d_shape_ds41_gemm_nt_ggml_pair(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_ds41_ggml_pair_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                              const int* sel, const RadTensor* planes, int n_planes, RadLayout* out);
int r4d_ds41_ggml_pair_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                const int* sel, const RadTensor* planes, int n_planes, void* dst,
                                int64_t dst_bytes);
int r4d_ds41_ggml_pair_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                  const int* sel, const void* src, int64_t src_bytes,
                                  const RadTensor* planes, int n_planes);

/* Chained rmsnorm + gptj rope + roundtrip + paged bf16 kv_store. */
int r4d_rad_ds41_rmsnorm_rope_rt_kv_store(const RadArgs* a, RadStream s);
int r4d_shape_ds41_rmsnorm_rope_rt_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained streamed 8-key FP8 index_score and register-held top-512 index_topk. */
int     r4d_rad_ds41_index_score_fp8(const RadArgs* a, RadStream s);
int     r4d_shape_ds41_index_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     r4d_rad_ds41_index_topk_512(const RadArgs* a, RadStream s);
int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs* a);
int     r4d_shape_ds41_index_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained DSpark full-vocabulary Markov walk step. */
int r4d_rad_ds41_dspark_walk_step(const RadArgs* a, RadStream s);
int r4d_shape_ds41_dspark_walk_step(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained persistent direct-dot MXFP4 MoE decode and clamped SwiGLU FP8 quant. */
int r4d_rad_ds41_moe_mxfp4_decode(const RadArgs* a, RadStream s);
int r4d_shape_ds41_moe_gemm_q(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_ds41_layout_moe_mxfp4(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                              const int* sel, const RadTensor* planes, int n_planes,
                              RadLayout* out);
int r4d_rad_ds41_swiglu_clamped_quant_fp8(const RadArgs* a, RadStream s);
int r4d_shape_ds41_swiglu_clamped_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Prefill fast paths: vectorized rope_rows_roundtrip and LDS-tiled gemm_nt_f32. */
int r4d_rad_ds41_rope_rt_prefill(const RadArgs* a, RadStream s);
int r4d_shape_ds41_rope_rt(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_rad_ds41_gemm_nt_f32_prefill(const RadArgs* a, RadStream s);
int r4d_shape_ds41_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* KFD gfx12 topology gate. */
int r4d_ds41_check_kfd_topology(const char* root);

#ifdef __cplusplus
}
#endif

#endif /* R4D_DEEPSEEK41_PLUGIN_H */
