/* r4d_plugin.h -- host declarations shared by libr4d_qwen4moe translation units (ABI 46).
 *
 * r4d_rows.cpp and r4d_shapes.cpp are pure host C++ and include only this header and the
 * Radiance ABI headers (no r4d.h or <hip/hip_runtime.h>), so host tests and schema checks
 * build without ROCm.
 */
#ifndef RAD_R4D_QWEN4MOE_PLUGIN_H
#define RAD_R4D_QWEN4MOE_PLUGIN_H

#include "r4d_args.h"

enum {
    R4D_PRIO_ATTN_DECODE  = 70,
    R4D_PRIO_ATTN_PREFILL = 60,
    R4D_PRIO_ONLY         = 50,
};

extern "C" {

/* head_dim 256, gqa 8, block_size 4 (TP1/TP2 Qwen4-MoE / Qwen4-35B-A3B). */
int64_t r4d_rad_attn_prefill_h256_gqa8_bs4_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa8_bs4_bf16(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa8_bs4_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa8_bs4_bf16(const RadArgs*, RadStream);

int64_t r4d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa8_bs4_i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa8_bs4_i8(const RadArgs*, RadStream);

int64_t r4d_rad_attn_prefill_h256_gqa8_bs4_i4r_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa8_bs4_i4r(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa8_bs4_i4r(const RadArgs*, RadStream);

int64_t r4d_rad_attn_prefill_h256_gqa8_bs4_i6r_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa8_bs4_i6r(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa8_bs4_i6r(const RadArgs*, RadStream);

/* head_dim 256, gqa 4, block_size 4 (TP4 Qwen4-MoE / Qwen4-35B-A3B). */
int64_t r4d_rad_attn_prefill_h256_gqa4_bs4_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa4_bs4_bf16(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa4_bs4_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa4_bs4_bf16(const RadArgs*, RadStream);

int64_t r4d_rad_attn_prefill_h256_gqa4_bs4_i8_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa4_bs4_i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa4_bs4_i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa4_bs4_i8(const RadArgs*, RadStream);

int64_t r4d_rad_attn_prefill_h256_gqa4_bs4_i4r_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa4_bs4_i4r(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa4_bs4_i4r_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa4_bs4_i4r(const RadArgs*, RadStream);

int64_t r4d_rad_attn_prefill_h256_gqa4_bs4_i6r_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa4_bs4_i6r(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa4_bs4_i6r_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa4_bs4_i6r(const RadArgs*, RadStream);

/* head_dim 128, gqa 8, block_size 16, sliding window (TP1/TP2 Qwen4-35B-A3B DFlash2). */
int     r4d_rad_attn_prefill_h128_gqa8_bs16_win_bf16(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h128_gqa8_bs16_win_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h128_gqa8_bs16_win_bf16(const RadArgs*, RadStream);

int     r4d_rad_attn_prefill_h128_gqa8_bs16_win_i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h128_gqa8_bs16_win_i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h128_gqa8_bs16_win_i8(const RadArgs*, RadStream);

/* QSA indexer block score for 9..16 query heads (Qwen4 dense indexer_n_heads=16). */
int     r4d_rad_qsa_score_h16(const RadArgs*, RadStream);

/* Shape hooks (r4d_shapes.cpp). */
int     r4d_shape_attn_paged(const RadParam*, int, int, RadOpdDesc*);
int     r4d_shape_qsa_score(const RadParam*, int, int, RadOpdDesc*);

}  /* extern "C" */

#endif /* RAD_R4D_QWEN4MOE_PLUGIN_H */
