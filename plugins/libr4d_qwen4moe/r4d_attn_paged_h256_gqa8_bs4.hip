/* r4d_attn_paged_h256_gqa8_bs4.hip -- RDNA4 paged attention at head_dim 256, gqa 8, block_size 4.
 *
 * Serves Qwen4-MoE / Qwen4-35B-A3B QSA full-attention layers (16 query heads over 2 KV heads,
 * indexer_compress_ratio = 4) at TP1 (16Q/2KV) and TP2 (8Q/1KV).
 * Decode verify width: 64 / 8 = 8. Prefill block width: 384 / 8 = 48.
 */
#define R4D_ATTN_GQA  8
#define R4D_ATTN_H128 0
#define G8_BLOCK_SIZE 4
#define GQ_SYM(pre, suf) GQ_JOIN(pre, 8_bs4, suf)

#include "r4d_attn_paged_gqa8.hip"
