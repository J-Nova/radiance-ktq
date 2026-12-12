// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Code000, Deadcode, keptn42, and the radiance contributors
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_plugin.h -- what libr4d's translation units share.
 *
 * The row table (r4d_rows.cpp) and the weight layouts (r4d_layout.cpp) are pure host C++ and
 * include only this file and the ABI; the launch shims include r4d.h and so <hip/hip_runtime.h>.
 * The split lets the constraint table compile and be checked without ROCm, and is why every shim
 * is declared here rather than beside its definition.
 *
 * Nothing in this header may include r4d.h.
 */
#ifndef RAD_R4D_PLUGIN_H
#define RAD_R4D_PLUGIN_H

#include "r4d_args.h"

/* ================================================================== the priority ladder
 *
 * The selector ranks candidate rows by an integer priority (spec sec. 2.1); where two rows of one op
 * can match a geometry, it decides which serves. Each group states the reason for its order.
 * Values are spaced by ten so a row can be slipped between two without renumbering.
 */
enum {
    /* A two-shot row's constraints are a superset of the one-shot's at the same world_size, so it
     * must rank higher to be reachable. Its lower bound on `numel` keeps small messages on the
     * one-shot. */
    R4D_PRIO_AR_TWOSHOT   = 70,
    R4D_PRIO_AR_ONESHOT   = 60,

    /* `attn_paged` is banded on q_len, and the decode row's bound (q_len<=10 at h256, q_len<=16 at
     * h128) is a bucket boundary, not a partition: both rows match in the low band, so decode must
     * outrank prefill. */
    R4D_PRIO_ATTN_DECODE  = 70,
    R4D_PRIO_ATTN_PREFILL = 60,
    /* A lossy prefill row (e4m3 products) matches only a caller that states `prefill_fp8`, where
     * the exact row matches too, so it ranks above it and below decode. */
    R4D_PRIO_ATTN_PREFILL_FP8 = 61,
    /* The windowed kernels (r4d_attn_paged_window.hip) serve every q_len, so where their geometry
     * meets another leg's (h256 at gqa 2) they match in both of that leg's bands and rank below
     * both: on R9700 at the 31B's shapes (window 1024, fp8 cache) the h256/gqa2 decode kernel takes
     * 0.26-0.71 of the windowed kernel's time at q_len 1..32 and its prefill kernel 0.43-0.67 at
     * 33..512, bf16 cache similar. The windowed rows keep that geometry's non-causal band past
     * q_len 32, and attn_paged_qrow, which no other kernel serves. */
    R4D_PRIO_ATTN_WINDOW  = 50,

    /* At M<=16 with K%256==0 both bf16 skinny rows match and the m16 (dot2) kernel is taken. The
     * m64 WMMA kernel is faster on every shape measured, so a caller wanting it at low M asks with
     * M=64 to exclude m16. */
    R4D_PRIO_GEMM_M16     = 60,
    R4D_PRIO_GEMM_SKINNY  = 50,
    /* The MXFP4 decode row outranks the MXFP4 skinny row, whose band it shares up to N = 36864. */
    R4D_PRIO_GEMM_MXDEC   = 55,
    /* The MXFP4 gemv row (one to eight rows) outranks the decode row, whose band it shares there. */
    R4D_PRIO_GEMM_MXGEMV  = 58,
    /* The decode kernel's short-K row outranks gemv_wide in the one corner of its band where the
     * decode kernel is faster (33..64 rows, N >= 8192, K <= 2560). */
    R4D_PRIO_GEMM_MXDEC_SHORTK = 59,
    /* The skinny m64 row has no upper bound on M, so the tiled bf16 row (M > 64 only) must outrank
     * it, and stays below m16, whose band it never enters. */
    R4D_PRIO_GEMM_BF16_TILED = 55,

    /* Bands already separate these from the skinny kernels (skinny is M<=64, these unbounded), so
     * this pair only decides M>64. `pf` is the newer kernel and its tuned picks fall back to the
     * tiled one, so it outranks. Not expressible here: the optimum crosses between the two kernels
     * at a shape-dependent M, and tuning varies only within a kernel. */
    R4D_PRIO_GEMM_PREFILL = 40,
    R4D_PRIO_GEMM_TILED   = 30,

    /* The block-scaled fp8 family. fp8a16 is a separate dtype and needs no ordering against these;
     * the narrow fp8a8 row's M <= 16 is a subset of the tiled row's unbounded M, so it must
     * outrank. No dtype string reaches both these and the skinny int8 GEMMs. */
    R4D_PRIO_GEMM_FP8_M16   = 60,
    R4D_PRIO_GEMM_FP8_TILED = 40,
    /* The lm_head at fp8 (and int8), above the bf16 projection, which reads twice the bytes.
     * The head's encoding, fixed at conversion, decides which rows are candidates (spec sec. 4.3):
     * these rows' layout hooks refuse a bf16 head, and the bf16 row has no hook for a scaled
     * one. */
    R4D_PRIO_LOGITS_FP8     = 60,
    /* The bf16 head's column form, above the block-per-column row whose bytes it gives, at the
     * n_embd it is built for. */
    R4D_PRIO_LOGITS_COLS    = 55,

    /* Runtime LoRA: the tiled rows serve a subset of the scalar rows' dtypes at every M, so they
     * must outrank them to be reached; the scalar rows keep f16 / f32 activations (no exact WMMA)
     * and a coded activation whose scale group is not whole 32-wide steps, and stay reachable by
     * name. The choice never depends on M -- a row's bytes would then depend on its batch. */
    R4D_PRIO_LORA_TILED   = 60,
    R4D_PRIO_LORA_SCALAR  = 50,

    /* Exactly one candidate row per (op, geometry). The value carries no ordering; it leaves a
     * user's override plugin room above and below. */
    R4D_PRIO_ONLY         = 50,
};

/* ================================================================== the shims
 *
 * Declared here, defined in the HIP translation units. r4d_rows.cpp takes their addresses and so
 * stays free of r4d.h.
 */
extern "C" {

/* -- attention (r4d_attn_*.hip) -- */
/* The prefill rows' KV-split partials (r4d_attn_paged_h256_gqa6.hip, prefill_scratch), by cache
 * row: fp8 and bf16, fp8_v4, k6_v4. */
/* The i8 cache on the same geometry (int8 K and V, an f16 scale each per token and head). */
/* Gemma 4 dense sliding window (r4d_attn_paged_h256_gqa2.hip): head_dim 256, 2 queries per KV
 * head. Both bands: decode (q_len*gqa <= 64, verify width 32 against the gqa6 leg's 10) and
 * windowed prefill (the gqa6 leg's r4d_attn_prefill_kernel with WIN on). */
/* Gemma 3 sliding window (r4d_attn_paged_h128_gqa2w.hip): head_dim 128, 2 queries per KV head,
 * window >= 1. Decode (q_len*gqa <= 64) and windowed prefill, as the h256/gqa2 pair above. */
/* attn_paged_qrow on the split-KV decode kernel: the h256/gqa2 decode with q at its own pitch, and
 * head_dim 128 at gqa 8 as the gqa-4 kernel with two query groups a kv head (R4DArgs::kv_rep). */
/* Paged attention at head_dim 256 and 512, 1/2/4/8 queries per KV head, any window, causal or not
 * (r4d_attn_paged_window.hip): one entry point per geometry and cache dtype, every q_len and any q
 * row pitch, so they serve both attn_paged and attn_paged_qrow. */
/* h128 gqa16: Muse Glimmer's 32 query heads over 2 KV heads. */
/* The same kernels under attn_paged_sink (a sink logit a query head). */
/* attn_kv_sink at head_dim 256 (Hy4-flash's non-absorbed prefill, r4d_attn_kv_sink_h256.hip) */
int     r4d_rad_attn_kv_sink_h256(const RadArgs*, RadStream);
/* attn_paged_qrow_tree (radiance:docs/OPS.md): the h256/gqa2 split-KV decode and the windowed kernels with a
 * tree verify's mask from operand 8, `spec_parent`. */
/* attn_paged_ahead and attn_paged_qrow_ahead (radiance:docs/OPS.md): the windowed kernels with a non-causal
 * window that bounds the keys behind only. */
/* dflash_tree (r4d_dflash_tree_bf16.hip): dflash_select's lattice grown best-first into a tree. */
/* The top-1 of a row of all-gathered (id, value) pairs, written one id a row: the vocab-sharded
 * draft head's merge (r4d_pair_argmax_f32.hip). */
/* LiLiCorr's correlator (r4d_lili.hip). */
/* Gemma 4's two sandwich-norm joins, each one kernel for a chain of rmsnorm / add / mul_weight
 * launches (r4d_norm_join_bf16.hip), and expert_scale, the embed_lookup + mul pair that scales
 * each routing weight by its expert's scale (r4d_expert_scale_bf16.hip). */
/* Runtime LoRA's two halves, each row's adapter named by its slot (r4d_lora_bf16.hip): the scalar
 * rows, and the tiled rows (a WMMA shrink over row tiles with a K split fixed by K and R, its
 * partials in the op's scratch, and an expand that stages B[s] in LDS for a tile of rows). */
/* Unlimited-OCR's SAM tower: windowed tiles with decomposed relative position
 * (r4d_sam_attn_bf16.hip). */
/* The image generator's attention (r4d_attn_gen.hip): a paged prefix and the pass's own rows, the
 * causal-capable dense form at head_dim 128 (a text encoder's prompt), and one 1152-wide head
 * (an image decoder's mid block). */
/* The image generator's other ops (r4d_gen.hip). */
/* r4d_audio.hip */
int     r4d_rad_encoder_rope          (const RadArgs*, RadStream);
/* r4d_video.hip */
/* r4d_upscaler.hip: a video latent upscaler's 3D convolution, group norm, temporal depthwise
 * convolution and resize, the patch fold and the re-noise. */
/* r4d_vsa.hip: video sparse attention's selection (scratch for the tile means) and attention. */
/* r4d_quant_act_fp8.hip: E4M3 codes with a scale per column over every row (an attention's V). */
int     r4d_rad_quant_cols_fp8        (const RadArgs*, RadStream);
int64_t r4d_rad_quant_cols_fp8_scratch(const RadArgs*);
/* Eight queries per KV head (r4d_attn_paged_gqa8.hip): the routed 35B-A3B at head_dim 256 and
 * MiniCPM5-2B at 128. A decode workgroup holds 64 rows of q_len*gqa, so the verify width (the
 * row's constraint value) is 8, against the gqa6 leg's 10. */
/* The i8 cache at head_dim 128 (R4D_ATTN_I8 in r4d_attn_paged_gqa8.hip). */
/* SEVEN queries a KV head, head_dim 128 -- Nanbeige4.3-33B (56 over 8). Same body at 21 warps and
 * a 63-row decode cap (r4d_attn_paged_h128_gqa7.hip). */
/* ONE query a KV head, head_dim 128 -- plain MHA, the Unlimited-OCR decoder (10 over 10). Both
 * legs from the generic body instantiated at ratio 1 (r4d_attn_paged_h128_gqa1.hip). */
/* Four queries per KV head, head_dim 256 only (Qwen3.5-0.8B); same body, another instantiation
 * (r4d_attn_paged_h256_gqa4.hip). */
/* ...and its head_dim 64 prefill leg, LFM2's geometry, serving every query length. */
/* Two queries per KV head at head_dim 128 (Qwen3-1.7B, Qwen3-ASR's decoder): the gqa8 body at
 * gqa 2 (r4d_attn_paged_h128_gqa2.hip). */
/* Sixteen queries per KV head at head_dim 128 (Nemotron-H): the gqa8 body at gqa 16
 * (r4d_attn_paged_h128_gqa16.hip). */
/* Twelve queries per KV head, head_dim 256 only: Qwen3.8-Flash-Next's QSA layers. Same body,
 * another instantiation (r4d_attn_paged_h256_gqa12.hip). */
/* Six queries per KV head, head_dim 256, paged block 4: the same QSA layers at four ranks, with
 * the KV head replicated across a rank pair. The verify width is 64/6 = 10 against gqa12's 5,
 * the decode rows' constraint value. */
/* The same two merges with the output gate and the quantiser, at the four-rank ratio. The body
 * instantiates these at every ratio (`R4D_ATTN_GQA` pastes them), so this needed a row, not a
 * kernel; see attn_decode_gq_h256_gqa6_fp8kv. */
/* The fp8_v4 and k6_v4 caches on both: prefill, decode, and decode with the gate and quantiser in
 * the merge (R4D_ATTN_V4 in r4d_attn_paged_gqa8.hip). */
/* The i8 cache on the same two (gqa 12, and gqa 6 at 4-token pages) and at gqa 8 with 16-token
 * pages (Qwen3.6-35B-A3B): prefill, decode, and decode with the gate and quantiser in the merge
 * (`_gq`: gate_quant_fp8's codes, `_ghq`: gate_had_quant_i8g's). */

/* -- gated delta net (r4d_gdn_*.hip) -- */
/* gdn_conv_update folded into the recurrent update's prologue for the decode shape; q/k/v are
 * never written (r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip). */

/* -- the gated residual (r4d_hc_bf16.hip) -- */
int r4d_rad_ihc_pre(const RadArgs*, RadStream);
int r4d_rad_ihc_post(const RadArgs*, RadStream);
int r4d_rad_rmsnorm_ihc_junction(const RadArgs*, RadStream);
int r4d_rad_ar_rmsnorm_ihc_junction(const RadArgs*, RadStream);
int r4d_rad_ar_rmsnorm_ihc_junction_4rank(const RadArgs*, RadStream);
int r4d_rad_gate_mul(const RadArgs*, RadStream);
int r4d_rad_mla_project_kv(const RadArgs*, RadStream);
int r4d_rad_mla_expand_gate(const RadArgs*, RadStream);
int r4d_rad_mla_expand_gate_had_quant_i8g(const RadArgs*, RadStream);
int r4d_rad_mla_kv_split(const RadArgs*, RadStream);
int r4d_rad_mla_row_norm_rope_store(const RadArgs*, RadStream);
int r4d_rad_dfly_sel(const RadArgs*, RadStream);
int r4d_rad_engram_ids(const RadArgs*, RadStream);
int r4d_rad_engram_ids_multi(const RadArgs*, RadStream);
int r4d_rad_engram_norm(const RadArgs*, RadStream);
int r4d_rad_engram_gate(const RadArgs*, RadStream);
int r4d_rad_engram_gate_ihc_attn(const RadArgs*, RadStream);

/* -- all-reduce (r4d_ar_entry.hip) -- */
void r4d_rad_ar_fini(void*);
/* The same three inits with every rank's exchange buffers in pinned host memory, for the host
 * twins of the collective rows (r4d_rows.cpp); launches and fini are shared. */
int  r4d_rad_ar_ln_host_init(const RadParam*, int, int rank, int world, void** out);
int  r4d_rad_ar_hc_wide_host_init(const RadParam*, int, int rank, int world, void** out);
/* The gather at a wide group's handshake (r4d_ar_gather_Nrank.hip launches it). */
/* The fused all-reduce + norm shares the IPC set, so it shares init/fini. */
int  r4d_rad_ar_ln_init(const RadParam*, int, int rank, int world, void** out);
/* ar_hc_write at four ranks, exact wire only, on an instance of the wide family keyed by its own
 * M bound. */
int  r4d_rad_ar_hc_wide_init(const RadParam*, int, int rank, int world, void** out);
/* ar_gather_hc_write at four ranks, exact wire only, on an instance from the same init. */

/* -- GEMM (r4d_gemm_*.hip) -- */
/* M2XFP4 (the paper's weight-side Sg-EM): the same GEMM bands at the m2xfp4 encoding, one meta
 * plane more (r4d_layout.cpp, m2xfp4). */
int r4d_rad_rowtopk         (const RadArgs*, RadStream);
int r4d_rad_cast_rowtopk    (const RadArgs*, RadStream);
int64_t r4d_rad_rowtopk_scratch(const RadArgs*);
int r4d_rad_rowtopk_merge   (const RadArgs*, RadStream);
int r4d_rad_logit_rerank_i8 (const RadArgs*, RadStream);

/* -- the routed mixture of experts (r4d_moe.hip) --
 *
 * `moe_gemm_q`'s weight operands are tables (RAD_OPD_WTAB): the core resolves a run of declared
 * weights to a device array of per-expert pointers, since after placement a layer's experts are
 * not contiguous. See abi/rad_runtime.h. */
/* The router GEMM, selection and sort in one launch, optionally with the shared gate. init takes
 * the instance's arrival counter (r4d_moe.hip, "the arrival counter") and fini returns it; a
 * launch with no instance is refused. */
/* Scratch for the run map that aligns the prefill form. Zero in the decode band and for a shape
 * whose parameters do not describe one, so a caller that never asks still gets a correct uniform
 * grid. */
/* The same grouped GEMM with a 4-bit expert weight: same operands, schema and inner loop; only the
 * LDS staging and scale grid differ. See r4d_layout.cpp's moe w4 section for the stored plane. */
/* `moe_gemm_q_mod4`: the same two kernels over four classes of experts, by the expert's number
 * mod 4. The scratch hooks are the two-class ones. */
/* The grouped GEMM against an int8 activation (the iu8 WMMA): int8 experts with a bf16 scale per
 * (row, 128 of K), and the four-bit experts' stored planes read at int8 levels. The scratch hooks
 * are the E4M3 rows'. */
/* `moe_gemm` at bf16: one weight table of the checkpoint's row-major planes, no scales. Same
 * grouping and three forms; its scratch hook sizes the same run map. */

/* -- quantisation, norms and the fusions (r4d_*quant*.hip, r4d_qk_norm_rope_gate.hip) -- */
int r4d_rad_add_rmsnorm           (const RadArgs*, RadStream);

/* -- block-scaled fp8, and the device sampler (r4d_gemm_fp8*.hip / r4d_fp8_layout.cpp) --
 *
 * These return a negative code instead of throwing, unlike the rest of libr4d's GEMMs, so their
 * shims carry no R4D_TRY. */
/* `gemm_nt_q_short`: the narrow row with the short-prompt split rule (narrow_ksplit). */
/* `logits_gemm_vocab`: the head as width classes of the vocabulary's rows (r4d_logits_vocab.hip). */
int r4d_rad_logit_rerank_iqr(const RadArgs*, RadStream);
/* Container-form int8 GEMM (row-major codes and per-row scales), selected by w_rb 1. */
/* The IQR weights, decoded from their codes where they are read (r4d_gemm_iqr.hip). */
/* `gemm_nt_q_dual`: two IQR weights of one activation in one launch -- the two launches' blocks in
 * one grid, each part's the blocks of its own launch (K-02: q_nope and q_rope at a decode step). */
/* The routed experts as IQR weights, a run's rows against each decoded tile (r4d_moe_iqr.hip). */
int r4d_rad_quant_act_i8g(const RadArgs*, RadStream);
int r4d_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int r4d_rad_had_quant_act_fp8(const RadArgs*, RadStream);
int r4d_rad_quant_act_fp8   (const RadArgs*, RadStream);
int r4d_rad_quant_act_fp8_grp(const RadArgs*, RadStream);
int r4d_rad_dequant_fp8     (const RadArgs*, RadStream);
int r4d_rad_had_quant_act_fp8 (const RadArgs*, RadStream);
/* The same accumulator over a plain bf16 activation, no scale operand. */
int r4d_rad_qsa_select      (const RadArgs*, RadStream);
int64_t r4d_rad_qsa_select_scratch(const RadArgs*);
int r4d_rad_kv_store_streamed(const RadArgs*, RadStream);
int r4d_rad_idx_pool_gated  (const RadArgs*, RadStream);
int r4d_rad_qsa_work_pool_tail(const RadArgs*, RadStream);   /* K-24: work + pool + the tail rows */
int r4d_rad_idx_pool_gated_fp8(const RadArgs*, RadStream);
int r4d_rad_idx_pool_gated_i8(const RadArgs*, RadStream);
int r4d_rad_idx_score       (const RadArgs*, RadStream);

/* -- what each weight-reading kernel stores, from a weight's canonical planes --
 *
 * RadLayoutFn / RadRelayoutFn / RadUnrelayoutFn (rad_abi.h, spec sec. 4.3). r4d_fp8_layout.cpp holds
 * the fp8 families (block-fp8 codes in fragment order; the lm_head, hyper-connection and MTP rows
 * with scales in each row's tail), r4d_layout.cpp the packed integer ones. Each refuses an
 * encoding its kernel does not read. A family whose kernel reads the canonical plane unchanged
 * (the row-major fp8 matvec, the fp8 experts) has only the layout hook, to check its input. */
#define R4D_HOOKS(name)                                                                         \
    int r4d_rad_layout_##name(const RadParam*, int, int, const RadEncoding*, const int*,       \
                              const RadTensor*, int, RadLayout*);                              \
    int r4d_rad_relayout_##name(const RadParam*, int, int, const RadEncoding*, const int*,     \
                                const RadTensor*, int, void*, int64_t);                        \
    int r4d_rad_unrelayout_##name(const RadParam*, int, int, const RadEncoding*, const int*,   \
                                  const void*, int64_t, const RadTensor*, int);
R4D_HOOKS(iqr_logits)
R4D_HOOKS(i8_logits)
#undef R4D_HOOKS
/* embed_lookup_bf16's check that its table is plain bf16 (r4d_fp8_layout.cpp), and the IQR
 * table's hooks and gather (r4d_iqr_layout.cpp, r4d_iqr_embed.hip). */
int r4d_rad_layout_embed_bf16(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, RadLayout*);
int r4d_rad_layout_embed_q(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, RadLayout*);
/* The grouped GEMM's int8 experts: codes and the bf16 scale per (row, 128 of K) row-major as
 * stored, `i8a8h` from an encoding rotated 128 wide and `i8a8` from one that is not. */
/* conv2d_nhwc's weight, PyTorch's [cout][cin][k][k] stored tap-major [cout][k][k][cin]
 * (r4d_layout.cpp). */
/* conv3d_ndhwc's weight, PyTorch's [cout][cin][kt][k][k] stored tap-major [cout][kt][k][k][cin]
 * (r4d_layout.cpp). */
/* conv1d's weight, PyTorch's [cout][cin][k] stored [cout][k][cin], and conv_t1d's, PyTorch's
 * [cin][cout][2s] stored [s][cout][2][cin] (r4d_layout.cpp). */
/* The f32 rows' weights: conv1d's stored as bf16's, conv_t1d's [s][cout][ceil(k/s)][cin] with the
 * taps past k zero (r4d_layout.cpp). */

/* -- the small bf16 model ops (r4d_model_bf16.hip) --
 *
 * The embedding gather, norm, adds, rotary and KV scatter. Required because the buffers are in
 * VRAM and an op with no device launch is a fatal issue. `logits_gemm` is declared with them. */
int r4d_rad_embed_lookup    (const RadArgs*, RadStream);
/* The quantised gather (embed_lookup_q) for the n-gram table, read from VRAM or from pinned host
 * memory over the link. */
int r4d_rad_embed_lookup_q  (const RadArgs*, RadStream);
int r4d_rad_cast            (const RadArgs*, RadStream);
int r4d_rad_gather_rows     (const RadArgs*, RadStream);
int r4d_rad_gather_rows_u8  (const RadArgs*, RadStream);
int r4d_rad_scatter_rows_u8 (const RadArgs*, RadStream);
int r4d_rad_scatter_rows_bf16(const RadArgs*, RadStream);
int r4d_rad_rmsnorm         (const RadArgs*, RadStream);
/* The same row choosing the short-row form when it serves (`rmsnorm_rows`, rmsnorm_short_kernel). */
int r4d_rad_rmsnorm_rows    (const RadArgs*, RadStream);
int r4d_rad_rmsnorm_p       (const RadArgs*, RadStream);
int r4d_rad_add             (const RadArgs*, RadStream);
int r4d_rad_mul             (const RadArgs*, RadStream);
int r4d_rad_mul_weight      (const RadArgs*, RadStream);
int r4d_rad_sigmoid         (const RadArgs*, RadStream);
int r4d_rad_fill            (const RadArgs*, RadStream);
int r4d_rad_logit_softcap   (const RadArgs*, RadStream);
int r4d_rad_scale           (const RadArgs*, RadStream);
int r4d_rad_silu_mul        (const RadArgs*, RadStream);
int r4d_rad_dsa_pool(const RadArgs*, RadStream);
int r4d_shape_dsa_pool(const RadParam*, int, int, RadOpdDesc*);
int r4d_rad_dsa_query(const RadArgs*, RadStream);
int r4d_rad_dsa_query_i8(const RadArgs*, RadStream);
int r4d_shape_dsa_query_i8(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_dsa_query(const RadParam*, int, int, RadOpdDesc*);
int r4d_rad_dsa_score(const RadArgs*, RadStream);
int r4d_shape_dsa_score(const RadParam*, int, int, RadOpdDesc*);
int r4d_rad_mla_attn_paged_sink(const RadArgs*, RadStream);
int r4d_rad_mla_attn_sel_sink(const RadArgs*, RadStream);
int64_t r4d_rad_mla_attn_paged_sink_scratch(const RadArgs*);
int64_t r4d_rad_mla_attn_sel_sink_scratch(const RadArgs*);
int r4d_shape_mla_attn_paged_sink(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mla_attn_sel_sink(const RadParam*, int, int, RadOpdDesc*);
/* `moe_gather_inv` also writing the sum's rotated int8 codes and their per-group scales (K-19), so
 * the int8 linear that reads the sum needs no quantiser launch of its own. */
int r4d_rad_moe_gather_inv_i8g(const RadArgs*, RadStream);
int r4d_shape_moe_gather_inv_i8g(const RadParam*, int, int, RadOpdDesc*);
int r4d_rad_gelu_mul        (const RadArgs*, RadStream);
int r4d_rad_rope            (const RadArgs*, RadStream);
/* The same row choosing the per-(token, pair) angles form when it serves (`rope_rows`). */
int r4d_rad_rope_rows       (const RadArgs*, RadStream);
/* -- the vision tower's ops (r4d_vit_bf16.hip) -- */
int r4d_rad_layernorm       (const RadArgs*, RadStream);
int r4d_rad_grid_embed      (const RadArgs*, RadStream);
int r4d_rad_grid_embed_aa    (const RadArgs*, RadStream);
int r4d_rad_grid_embed_cpe   (const RadArgs*, RadStream);
int r4d_rad_grid_embed_sf    (const RadArgs*, RadStream);
/* Muse's vision-tower coordinate ops (r4d_vit_muse.hip). */
int r4d_rad_gemm_nt_bias    (const RadArgs*, RadStream);
/* gemm_nt_bias at f32 (r4d_gemm_f32_nt_bias.hip). */
int r4d_rad_kv_store        (const RadArgs*, RadStream);
int r4d_rad_kv_store_fp8    (const RadArgs*, RadStream);
int r4d_rad_kv_store_i8     (const RadArgs*, RadStream);
int r4d_rad_logits_gemm     (const RadArgs*, RadStream);
int r4d_rad_logits_gemm_cols(const RadArgs*, RadStream);

/* -- the decomposed sampler chain (r4d_sample_stages_f32.hip) --
 *
 * radiance:docs/OPS.md's eleven ops, beside r4d_rad_sample_chain's fused form. The fused one suits a
 * speculative verify; these let an engine compose the chain per request and carry the stages the
 * fused one lacks. */
/* The windowed no-repeat-ngram ban (r4d_sample_ngram_f32.hip): the row's history, one -infinity
 * a banned column. */

/* -- operand descriptions (r4d_shapes.cpp, pure host) --
 *
 * `RadKernelInfo::opd_shape`: the size and allowed contents of operand i of this op at this
 * geometry. One function per op, not per row, because the description belongs to the operand list,
 * not the tiling: all six `attn_paged` rows share one and read the cache width off `kv_dtype`.
 * Where rows genuinely differ they take different functions, or carry NULL and are skipped by name
 * (`logits_gemm`'s fp8 row). r4d_shapes.cpp's header lists every decline and its reason.
 *
 * Pure host code called before allocation, so like r4d_rows.cpp and r4d_layout.cpp it includes
 * neither r4d.h nor <hip/hip_runtime.h>. */
int r4d_shape_embed_lookup   (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_embed_lookup_q (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_gather_rows    (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_gather_rows_u8 (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_scatter_rows_u8(const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_cast           (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_rmsnorm        (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_ihc_pre(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_ihc_post(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_rmsnorm_ihc_junction(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_gate_mul(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mla_project_kv(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mla_expand_gate(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mla_expand_gate_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mla_kv_split(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_dfly_sel(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_engram_ids(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_engram_ids_multi(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_engram_norm(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_engram_gate(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_engram_gate_ihc_attn(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_binary         (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_mul_weight     (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_scatter_rows_bf16(const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_layernorm      (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_grid_embed     (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_grid_embed_cpe (const RadParam*, int, int operand, RadOpdDesc*);
/* Muse's vision-tower coordinate ops. */
int r4d_shape_gemm_nt_bias   (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_unary          (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_fill           (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_silu_mul       (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_rope           (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_kv_store       (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_kv_store_streamed (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_logits_gemm    (const RadParam*, int, int operand, RadOpdDesc*);

int r4d_shape_attn_kv_sink      (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_add_rmsnorm(const RadParam*, int, int operand, RadOpdDesc*);

int r4d_shape_row_topk       (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_scale          (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_row_topk_merge (const RadParam*, int, int operand, RadOpdDesc*);

int r4d_shape_quant_act_fp8      (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_quant_act_fp8_grp  (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_dequant_fp8        (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_qsa_select         (const RadParam*, int, int operand, RadOpdDesc*);
int r4d_shape_qsa_work_pool_tail (const RadParam*, int, int operand, RadOpdDesc*);

/* -- declared fusions (r4d_fuse.cpp, pure host) --
 *
 * `RadKernelInfo::replaces`: the chain of conventional ops this kernel computes in one launch, so a
 * tool can run the chain on this plugin's own unfused rows and compare bytes. One function per
 * fused row, not per op: two rows of one op could fold different things.
 *
 * Only some rows declare one. r4d_fuse.cpp's header lists each decline with the libr4d line that
 * decides it: the int8 rotated family runs its Hadamard before the norm closes and keeps the
 * product in f32, so `silu_mul` + `had_quant_act_i8` is a different function, and
 * `ar_ln_had_quant_i8` reduces without the bf16 round its unfused pair stores. A chain that is only
 * close publishes no hook, because a false failure is worse than a skip.
 *
 * Pure host code, like r4d_rows.cpp, r4d_layout.cpp and r4d_shapes.cpp. */
int r4d_fuse_add_rmsnorm(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_mla_expand_gate(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_mla_expand_gate_had_quant_i8g(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_qsa_work_pool_tail (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_rmsnorm_ihc_junction (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_ar_rmsnorm_ihc_junction(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r4d_fuse_engram_gate_ihc_attn(const RadParam*, int, uint64_t, int, RadFuseStep*);

}  /* extern "C" */

#endif /* RAD_R4D_PLUGIN_H */
