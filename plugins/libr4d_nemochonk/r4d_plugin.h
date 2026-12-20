// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h: Shared declarations for libr4d_nemochonk host and HIP units (ABI 52). */
#ifndef R4D_NEMOCHONK_PLUGIN_H
#define R4D_NEMOCHONK_PLUGIN_H

#include "r4d_args.h"
#include <stddef.h>
#include <stdint.h>

enum {
    /* Priority outranks stock libr4d R4D_PRIO_ONLY and attention rows when loaded. */
    R4D_PRIO_NEMOCHONK = 250,
};

#ifdef __cplusplus
extern "C" {
#endif

/* Prefill accelerators for M >= 65 (M <= 64 stays on stock chained libr4d). */
int r4d_rad_nemo_gemm_nt_f32_wmma(const RadArgs* a, RadStream s);
int r4d_shape_nemo_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_mqa_sparse_pair_h256(const RadArgs* a, RadStream s);
int r4d_shape_nemo_mqa_sparse_h256(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Level-2 chained NemoChonk fused decode and prefill kernels. */
int r4d_rad_nemo_gdp_post_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_gdp_post_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_relu2_clamped_quant_fp8(const RadArgs* a, RadStream s);
int r4d_shape_nemo_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_read_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_wres_read_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_read2_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int r4d_shape_nemo_wres_read2_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int r4d_rad_nemo_wres_write_read_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_wres_write_read2_i8g(const RadArgs* a, RadStream s);
int r4d_rad_nemo_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s);

int  r4d_rad_nemo_ar_wres_write_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_nemo_ar_wres_write_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_ar_wres_write_fini(void* inst);
int  r4d_rad_nemo_ar_wres_write(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_read_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_read_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_read2_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_read2_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_readout_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_ar_wres_write_read_moe_gather_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ar_wres_write_read_moe_gather_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_tp2_q_exchange(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_tp2_q_exchange(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_tp2_o_exchange_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_tp2_o_exchange_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained SDSA Lightning Indexer fusions and exact short-context dense bypass. */
int  r4d_rad_nemo_sdsa_dense_slots(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_dense_slots(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_idx_k_store_gate(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_idx_k_store_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_layernorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_layernorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_sdsa_dense_prep_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_sdsa_dense_prep_fini(void* inst);
int  r4d_rad_nemo_sdsa_dense_prep(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_sdsa_dense_prep(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Persistent chained direct-dot MXFP4 MoE decode kernels. */
int  r4d_rad_nemo_moe_mxfp4_up_relu2_fp8(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_moe_mxfp4_up_relu2_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_moe_mxfp4_down_decode(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_moe_mxfp4_down_decode(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_router_sigmoid_gemm_topk_scatter_fini(void* inst);
int  r4d_rad_nemo_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_router_sigmoid_gemm_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_gdp_update_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_nemo_gdp_update_fini(void* inst);
int  r4d_rad_nemo_gdp_update_rsplit(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_gdp_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained LayerNorm (SDSA indexer) and MTP shortlist ID remap. */
int  r4d_rad_nemo_layernorm_bf16(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_layernorm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_draft_ids_remap(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_draft_ids_remap(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_ple_conv_w4_bf16(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_ple_conv_w4_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_enorm_hnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

int  r4d_rad_nemo_mtp_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_join_dual_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained TP2 collective MTP AR and junction fusions (reuse NemoArInst). */
int  r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_rad_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Upstream StillDeadcode/radiance PR #1455 and #1456 ports (C_Tamas). */
int  r4d_rad_nemo_verify_had_quant_i8g(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_verify_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_dsp8_merge(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_dsp8_merge(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_rad_nemo_proposal_wave(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_proposal_wave(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Chained paired K-parallel i8a8h g=128 decode GEMMs (fc2, gdp_out, and extended N >= 2048 shapes). */
static inline int r4d_nemo_i8_kpar2_pick(long long N, long long K, int allow_ext,
                                         int* out_np, int* out_kw, int* out_grid) {
    if (N == 3072 && (K == 384 || K == 768)) {
        if (out_np)   *out_np   = 1;
        if (out_kw)   *out_kw   = 3;
        if (out_grid) *out_grid = 96;
        return 1;
    }
    if (!allow_ext || K < 1024 || K > 12288 || (K % 128) != 0) return 0;
    const long long ngrp = K / 128;
    int np = 0;
    if (N >= 2048 && N <= 3072 && (N % 32) == 0)       np = 1;
    else if (N >= 4096 && N <= 6144 && (N % 64) == 0)  np = 2;
    else if (N >= 6240 && N <= 9216 && (N % 96) == 0)  np = 3;
    else if (N >= 9344 && N <= 12288 && (N % 128) == 0) np = 4;
    else return 0;
    const int grid = (int)(N / (32LL * np));
    if (grid < 1 || grid > 96) return 0;
    int kw = 3;
    if (np == 1 && grid * 4 < 384 && (ngrp % 4) == 0)      kw = 4;
    else if (np == 2 && grid * 4 <= 288 && (ngrp % 4) == 0) kw = 4;
    if (grid * kw >= 384) return 0;
    if (out_np)   *out_np   = np;
    if (out_kw)   *out_kw   = kw;
    if (out_grid) *out_grid = grid;
    return 1;
}
int  r4d_rad_nemo_gemm_i8a8_kpar2(const RadArgs* a, RadStream s);
int  r4d_shape_nemo_gemm_i8a8_kpar2(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int  r4d_layout_nemo_i8h_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const RadTensor* pl, int n, RadLayout* out);
int  r4d_relayout_nemo_i8h_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                 const int* sel, const RadTensor* pl, int n, void* dst,
                                 int64_t dst_bytes);
int  r4d_unrelayout_nemo_i8h_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const void* src, int64_t src_bytes,
                                   const RadTensor* pl, int n);

/* KFD gfx12 topology gate. */
int r4d_nemochonk_check_kfd_topology(const char* root);

#ifdef __cplusplus
}
#endif

#endif /* R4D_NEMOCHONK_PLUGIN_H */
