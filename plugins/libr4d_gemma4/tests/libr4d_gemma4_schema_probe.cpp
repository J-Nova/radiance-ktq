// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_gemma4_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_args.h"
#include "r4d_plugin.h"

extern "C" {
int  r4d_rad_g4_ar_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_g4_ar_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_g4_ar_fini(void*) {}
int  r4d_rad_g4_ar_sandwich_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_g4_ar_sandwich_rmsnorm_rot(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_g4_ar_rmsnorm_quant_i8_4rank(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

int r4d_rad_g4_sandwich_rmsnorm(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_rmsnorm_quant_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_logits_gemm_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_gemm_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_logits_gemm_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_cast_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_gelu_mul_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_q_norm_rope(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_rope_table(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_qkv_norm_rope_kv(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_qkv_norm_rope_kv_store(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

int64_t r4d_rad_g4_attn_h256_scratch(const RadArgs*) {
    const int64_t cap = r4d_chain_unbounded() ? 128 : 32;
    return cap * 64 * (256 + 4) * (int64_t)sizeof(float) + 128 * 2 * (int64_t)sizeof(int);
}
int64_t r4d_rad_g4_attn_h512_scratch(const RadArgs*) {
    const int64_t cap = r4d_chain_unbounded() ? 192 : 48;
    return cap * 32 * (512 + 4) * (int64_t)sizeof(float) + 128 * 2 * (int64_t)sizeof(int);
}
int r4d_rad_g4_attn_h256_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h256_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h256_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h256_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa2_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa2_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_h512_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h256_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h256_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h256_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h256_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa2_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa2_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_tree_h512_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h256_gqa2_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h256_gqa2_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h256_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h256_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h256_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h256_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa2_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa2_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa8_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa8_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa16_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_g4_attn_rot_h512_gqa16_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
}
