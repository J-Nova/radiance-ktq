/* r4d_attn_paged_h256_gqa4_bs4.hip -- RDNA4 paged attention at head_dim 256, gqa 4, block_size 4.
 *
 * Serves Qwen4-MoE / Qwen4-35B-A3B QSA full-attention layers at TP4 (two KV heads replicated
 * across rank pairs, so each rank holds 4 query heads over 1 KV head, block_size = 4).
 * Decode verify width: 64 / 4 = 16. Prefill block width: 384 / 4 = 96.
 */
#define R4D_ATTN_GQA  4
#define R4D_ATTN_H128 0
#define G8_BLOCK_SIZE 4
#define GQ_SYM(pre, suf) GQ_JOIN(pre, 4_bs4, suf)

#include "r4d_attn_paged_gqa8.hip"
