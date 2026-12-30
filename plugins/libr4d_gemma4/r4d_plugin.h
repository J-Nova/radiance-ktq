// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_plugin.h -- internal host/device entrypoints for libr4d_gemma4 (ABI 53). */
#ifndef R4D_GEMMA4_PLUGIN_H
#define R4D_GEMMA4_PLUGIN_H

#include "rad_abi.h"
#include "rad_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Priority above stock libr4d (500) and libgeneric (100) for chained Gemma 4 ops
 * (ar_sandwich_rmsnorm, q_norm_rope, rmsnorm_quant_i8, cast bf16->bf16). */
#define R4D_PRIO_G4           600
/* Priority above stock libr4d R4D_PRIO_ONLY (50) for TP4 M=1..4 wide chained AR+quant. */
#define R4D_PRIO_G4_AR4       60
/* Priority above stock libr4d R4D_PRIO_LOGITS_8BIT (60) for chained i8 logits_gemm. */
#define R4D_PRIO_G4_LOGITS    65
/* Priority above stock libr4d R4D_PRIO_ATTN_DECODE (70) / WINDOW (50) for windowed h256 WMMA. */
#define R4D_PRIO_G4_ATTN_DEC  75
/* Priority above stock libr4d R4D_PRIO_ATTN_WINDOW (50) and ATTN_PREFILL (60) for h512 decode and prefill. */
#define R4D_PRIO_G4_ATTN_H512 65

/* KFD topology check helper (also tested directly by libr4d_gemma4_claim_test). */
int r4d_gemma4_check_kfd_topology(const char* root);

/* Collective AR + sandwich norm / quant entrypoints. */
int  r4d_rad_g4_ar_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
int  r4d_rad_g4_ar_host_init(const RadParam* p, int n_p, int rank, int world_size, void** out_inst);
void r4d_rad_g4_ar_fini(void* inst);
int  r4d_rad_g4_ar_sandwich_rmsnorm(const RadArgs* a, RadStream s);
int  r4d_rad_g4_ar_sandwich_rmsnorm_rot(const RadArgs* a, RadStream s);
int  r4d_rad_g4_ar_rmsnorm_quant_i8_4rank(const RadArgs* a, RadStream s);

/* Standalone chained pure-BF16 sandwich RMSNorm and RMSNorm + per-row int8 quantiser. */
int r4d_rad_g4_sandwich_rmsnorm(const RadArgs* a, RadStream s);
int r4d_rad_g4_rmsnorm_quant_i8(const RadArgs* a, RadStream s);

/* Chained int8 and BF16 lm_head logits_gemm and skinny BF16 gemm_nt. */
int r4d_rad_g4_logits_gemm_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_gemm_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_logits_gemm_bf16(const RadArgs* a, RadStream s);

/* Chained elementwise and Q/K/V norm+RoPE(+KV store) ops. */
int r4d_rad_g4_cast_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_gelu_mul_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_q_norm_rope(const RadArgs* a, RadStream s);
int r4d_rad_g4_rope_table(const RadArgs* a, RadStream s);
int r4d_rad_g4_qkv_norm_rope_kv(const RadArgs* a, RadStream s);
int r4d_rad_g4_qkv_norm_rope_kv_store(const RadArgs* a, RadStream s);

/* Chained split-KV attention entrypoints (h256 windowed WMMA + h512 decode). */
int64_t r4d_rad_g4_attn_h256_scratch(const RadArgs* a);
int64_t r4d_rad_g4_attn_h512_scratch(const RadArgs* a);
int r4d_rad_g4_attn_h256_gqa2_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h256_gqa2_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h256_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h256_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h256_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h256_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa2_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa2_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_h512_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h256_gqa2_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h256_gqa2_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h256_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h256_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h256_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h256_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa2_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa2_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_tree_h512_gqa16_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h256_gqa2_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h256_gqa2_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h256_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h256_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h256_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h256_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa2_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa2_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa4_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa4_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa8_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa8_i8(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa16_bf16(const RadArgs* a, RadStream s);
int r4d_rad_g4_attn_rot_h512_gqa16_i8(const RadArgs* a, RadStream s);

/* Pure host shape hooks. */
int r4d_shape_g4_ar_sandwich_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_ar_sandwich_rmsnorm_rot(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_ar_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_sandwich_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_logits_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_cast_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_gelu_mul_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_q_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_qkv_norm_rope_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_qkv_norm_rope_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_attn_paged_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r4d_shape_g4_attn_paged_rot(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* Pure host weight layout / relayout / unrelayout hooks for i8 logits_gemm (r4d.i8lm.r128). */
int r4d_rad_g4_layout_i8_logits(const RadParam* p, int n_p, int operand,
                                const RadEncoding* enc, const int* sel,
                                const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_rad_g4_relayout_i8_logits(const RadParam* p, int n_p, int operand,
                                  const RadEncoding* enc, const int* sel,
                                  const RadTensor* planes, int n_sel,
                                  void* dst, int64_t dst_bytes);
int r4d_rad_g4_unrelayout_i8_logits(const RadParam* p, int n_p, int operand,
                                    const RadEncoding* enc, const int* sel,
                                    const void* src, int64_t src_bytes,
                                    const RadTensor* planes, int n_sel);
int r4d_rad_g4_layout_suh(const RadParam* p, int n_p, int operand,
                          const RadEncoding* enc, const int* sel,
                          const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_rad_g4_relayout_suh(const RadParam* p, int n_p, int operand,
                            const RadEncoding* enc, const int* sel,
                            const RadTensor* planes, int n_sel,
                            void* dst, int64_t dst_bytes);
int r4d_rad_g4_unrelayout_suh(const RadParam* p, int n_p, int operand,
                              const RadEncoding* enc, const int* sel,
                              const void* src, int64_t src_bytes,
                              const RadTensor* planes, int n_sel);
int r4d_rad_g4_layout_attn_suh(const RadParam* p, int n_p, int operand,
                               const RadEncoding* enc, const int* sel,
                               const RadTensor* planes, int n_sel, RadLayout* out);
int r4d_rad_g4_relayout_attn_suh(const RadParam* p, int n_p, int operand,
                                 const RadEncoding* enc, const int* sel,
                                 const RadTensor* planes, int n_sel,
                                 void* dst, int64_t dst_bytes);
int r4d_rad_g4_unrelayout_attn_suh(const RadParam* p, int n_p, int operand,
                                   const RadEncoding* enc, const int* sel,
                                   const void* src, int64_t src_bytes,
                                   const RadTensor* planes, int n_sel);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* R4D_GEMMA4_PLUGIN_H */
