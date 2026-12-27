// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/deepseek41, adapted for KTQ and hybrid MXFP4.
/* deepseek41 -- DeepSeek-V4.1 (GGUF `general.architecture: deepseek41`, the layout llama.cpp's
 * converter writes): `hc` hyper-connection residual streams over latent attention layers that
 * attend a sliding window of raw keys plus, past the first layers, a two-level sparse top-k of
 * compressed keys; sqrt(softplus)-routed MoE with one shared expert; Engram n-gram lookups written
 * into the streams at a few layers. Every dimension comes from the checkpoint's metadata, so the
 * same graph serves the released model and any reduced one.
 *
 * The numerics follow the official inference/model.py (DeepSeek's release): the window keys, the
 * compressed keys and the index keys are quantised and dequantised exactly where the reference
 * does it (quant_roundtrip), so the bf16 caches hold the reference's values.
 *
 * Per layer, in issue order:
 *   engram (at ple layers)   token_map -> ngram_ids -> embed_lookup -> cast to the card -> gemm ->
 *                            (all_gather, RADIANCE_DS41_E2) -> stream_gate_add (every layer's
 *                            ngram_ids issued before the first block, see step())
 *   attention connection     mhc_mix (this layer's gates) ; mhc_collapse (the previous gates)
 *   attention                q path, window key into the window cache, the compressor at a
 *                            kv-source layer (qsa_work / softmax_pool, or one entry a token at
 *                            ratio 1), the indexer at an index-source layer, attn_sparse_sink,
 *                            the inverse rotation, the grouped output projection ; mhc_post
 *   ffn connection           mhc_mix ; mhc_collapse ; MoeQ (norm, router, experts) ; mhc_post
 * then mhc_collapse with the last gates, the final norm and the head.
 *
 * The checkpoint's DSpark drafter (mtp.0 .. mtp.{n-1}, when the container carries its stages as
 * blk.{n_layer}.. with `nextn_predict_layers`) runs on the block-drafter protocol: see struct Dsp.
 * Non-MoE linear weights stored in block fp8 or MXFP4 are refused by name (`lw()`), while MXFP4
 * MoE experts (trunk and DSpark) are allowed via `mxfp4a8`. */
#include "rad_block_moe_q_ktq.h"
#include "rad_deepseek41_chat.h"
#include <rad_expert_split.h>
#include <rad_kv_fp8.h>

#include "ds41_walk_geom.h"
#include "ds41_vision.h"
#include <arch/rad_block_vit.h>
#include <arch/rad_block_hc.h>
#include <rad_spechub.h>
#include "ktq_dense_op.h"
#include "ktq_host_table.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace deepseek41 {
using namespace rad::arch;
using namespace rad::ktq;
using MoeQ = MoeQKTQ;

/* RAD_ARCH_TRY that names the call that failed: a refused declaration otherwise surfaces only as
 * the plugin's return code. */
#define DS_TRY(e)                                                                                \
    do {                                                                                         \
        const int rc_ = (e);                                                                     \
        if (rc_ < 0) {                                                                           \
            fprintf(stderr, "radiance: deepseek41: %s refused (%d)\n", #e, rc_);                  \
            return rc_;                                                                          \
        }                                                                                        \
    } while (0)

/* ------------------------------------------------------------------ the configuration */
struct Cfg {
    int64_t n_layer = 0, n_embd = 0, n_head = 0, head_dim = 0, rope = 0, q_lora = 0;
    int64_t o_groups = 0, o_rank = 0, window = 0;
    int64_t n_expert = 0, top_k = 0, n_ff = 0, n_shared = 0;
    double  route_scale = 1.0, swiglu_limit = 0.0;
    int     norm_topk = 1;
    int64_t ih = 0, idim = 0, itopk = 0, cand = -1, cand_blocks = 0, cand_block = 0;
    int64_t hc = 0, hc_iters = 0;
    double  hc_eps = 0, eps = 0;
    double  theta = 0, comp_theta = 0, yarn_factor = 0, yarn_low = 0, yarn_high = 0;
    std::vector<int64_t> ratio, kv_src, idx_src, ple;
    int64_t ngram = 0, ple_heads = 0, ple_dim = 0, ple_rows = 0, pad = 0;
    int64_t n_vocab = 0;
    /* derived, per layer */
    std::vector<int> src_of, idx_of;
    bool is_src(int l) const { for (int64_t s : kv_src) if (s == l) return true; return false; }
    bool is_idx(int l) const { for (int64_t s : idx_src) if (s == l) return true; return false; }
    int  ple_index(int l) const {
        for (size_t i = 0; i < ple.size(); ++i) if (ple[i] == l) return (int)i;
        return -1;
    }
};

static std::string key(const char* k) { return std::string("deepseek41.") + k; }
/* DeepSeek's release states the same values in its config.json (text_config's keys, which the
 * core also reads bare). Each deepseek41.* key read here and the release's name for it; a key the
 * release does not state (the Engram's bucket sizes, derived from its primes) has none. */
static const char* release_key(const char* k) {
    static const struct { const char* gguf; const char* hf; } t[] = {
        { "rope.dimension_count", "qk_rope_head_dim" },
        { "attention.q_lora_rank", "q_lora_rank" },
        { "attention.output_group_count", "o_groups" },
        { "attention.output_lora_rank", "o_lora_rank" },
        { "attention.sliding_window", "sliding_window" },
        { "expert_feed_forward_length", "moe_intermediate_size" },
        { "expert_weights_scale", "routed_scaling_factor" },
        { "expert_weights_norm", "norm_topk_prob" },
        { "swiglu_clamp_exp", "swiglu_limit" },
        { "attention.indexer.head_count", "index_n_heads" },
        { "attention.indexer.key_length", "index_head_dim" },
        { "attention.indexer.top_k", "index_topk" },
        { "attention.indexer.candidate_source_layer", "candidate_source_layer_id" },
        { "attention.indexer.candidate_top_k_blocks", "candidate_topk_blocks" },
        { "attention.indexer.candidate_block_size", "candidate_block_size" },
        { "hyper_connection.count", "hc_mult" },
        { "hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters" },
        { "hyper_connection.epsilon", "hc_eps" },
        { "attention.compress_rope_freq_base", "compress_rope_theta" },
        { "attention.compress_ratios", "compress_ratios" },
        { "attention.kv_source_layers", "kv_source_layer_ids" },
        { "attention.indexer.source_layers", "index_source_layer_ids" },
        { "ple.layers", "engram_layer_ids" },
        { "ple.ngram_size", "engram_max_ngram_size" },
        { "ple.heads_per_ngram", "engram_n_heads" },
        { "embedding_length_per_layer_input", "engram_head_dim" },
        { "engram.pad_token_id", "engram_pad_token_id" },
        { "nextn_predict_layers", "num_nextn_predict_layers" },
        { "dspark.block_size", "dspark_block_size" },
        { "dspark.noise_token_id", "dspark_noise_token_id" },
        { "dspark.target_layers", "dspark_target_layer_ids" },
        { "dspark.markov_rank", "dspark_markov_rank" },
        { "dspark.expert_count", "dspark_n_routed_experts" },
        { "dspark.expert_used_count", "dspark_num_experts_per_tok" } };
    for (const auto& e : t)
        if (std::strcmp(e.gguf, k) == 0) return e.hf;
    return nullptr;
}
/* deepseek41.<k>, else the release's spelling of it; null when neither is there. */
static const char* gs(const RadModelMeta* m, const char* k) {
    const char* s = rad_meta_gets(m, key(k).c_str(), nullptr);
    if (!s)
        if (const char* r = release_key(k)) s = rad_meta_gets(m, r, nullptr);
    if (!s) s = rad_meta_gets(m, k, nullptr);
    return s;
}
static int64_t gi(const RadModelMeta* m, const char* k, int64_t d) {
    const char* s = gs(m, k);
    return s && *s ? std::strtoll(s, nullptr, 10) : d;
}
static double gf(const RadModelMeta* m, const char* k, double d) {
    const char* s = gs(m, k);
    return s && *s ? std::strtod(s, nullptr) : d;
}
/* Whether the checkpoint is DeepSeek's release (config.json, inference/model.py's tensor names)
 * rather than a GGUF in llama.cpp's names: it states no deepseek41.block_count. */
static bool is_release(const RadModelMeta* m) {
    return rad_meta_gets(m, key("block_count").c_str(), nullptr) == nullptr &&
           rad_meta_gets(m, "num_hidden_layers", nullptr) != nullptr;
}
/* An integer array spelled out, comma-separated (core/format/checkpoint.cpp, meta_from_gguf) or
 * space-separated (a config.json array). */
static std::vector<int64_t> int_list(const char* s) {
    std::vector<int64_t> v;
    if (!s || !*s || *s == '[') return v;
    while (*s) {
        char* e = nullptr;
        v.push_back(std::strtoll(s, &e, 10));
        if (e == s) return {};
        s = *e == ',' ? e + 1 : e;
    }
    return v;
}
static std::vector<int64_t> gl(const RadModelMeta* m, const char* k) { return int_list(gs(m, k)); }

static int read_cfg(Cfg& c, const RadModelMeta* m) {
    c.n_layer = m->n_layers;
    c.n_embd = m->n_embd;
    c.n_head = m->n_head;
    c.head_dim = m->head_dim;
    c.n_vocab = m->n_vocab;
    c.rope = gi(m, "rope.dimension_count", 0);
    c.q_lora = gi(m, "attention.q_lora_rank", 0);
    c.o_groups = gi(m, "attention.output_group_count", 0);
    c.o_rank = gi(m, "attention.output_lora_rank", 0);
    c.window = gi(m, "attention.sliding_window", 0);
    c.n_expert = m->n_expert;
    c.top_k = m->n_expert_used;
    c.n_ff = gi(m, "expert_feed_forward_length", 0);
    c.n_shared = m->n_expert_shared;
    c.route_scale = gf(m, "expert_weights_scale", 1.0);
    c.norm_topk = (int)gi(m, "expert_weights_norm", 1);
    {
        /* One clamp for every layer and arm; a per-layer schedule is refused. */
        const char* s = gs(m, "swiglu_clamp_exp");
        c.swiglu_limit = s && *s && *s != '[' ? std::atof(s) : 10.0;
    }
    c.ih = gi(m, "attention.indexer.head_count", 0);
    c.idim = gi(m, "attention.indexer.key_length", 0);
    c.itopk = gi(m, "attention.indexer.top_k", 0);
    c.cand = gi(m, "attention.indexer.candidate_source_layer", -1);
    c.cand_blocks = gi(m, "attention.indexer.candidate_top_k_blocks", 0);
    c.cand_block = gi(m, "attention.indexer.candidate_block_size", 0);
    c.hc = gi(m, "hyper_connection.count", 0);
    c.hc_iters = gi(m, "hyper_connection.sinkhorn_iterations", 0);
    c.hc_eps = gf(m, "hyper_connection.epsilon", 0.0);
    c.eps = m->rms_eps;
    c.theta = m->rope_theta;
    c.comp_theta = gf(m, "attention.compress_rope_freq_base", 0.0);
    c.ratio = gl(m, "attention.compress_ratios");
    c.kv_src = gl(m, "attention.kv_source_layers");
    c.idx_src = gl(m, "attention.indexer.source_layers");
    c.ple = gl(m, "ple.layers");
    c.ngram = gi(m, "ple.ngram_size", 0);
    c.ple_heads = (c.ngram - 1) * gi(m, "ple.heads_per_ngram", 0);
    c.ple_dim = gi(m, "embedding_length_per_layer_input", 0);
    c.pad = gi(m, "engram.pad_token_id", -1);
    for (int64_t v : gl(m, "ple.head_vocab_sizes")) c.ple_rows += v;
    /* The release states each Engram table's rows; their sum is the joined table's. */
    if (!c.ple_rows)
        for (int64_t v : int_list(rad_meta_gets(m, "engram_num_embeddings", nullptr))) c.ple_rows += v;
    /* The compressed layers' rotary: YaRN with the bounds the reference derives from the
     * training length (model.py, precompute_freqs_cis). */
    c.yarn_factor = rad_meta_getf(m, "rope_scaling.factor", 0.0);
    const double orig = rad_meta_getf(m, "rope_scaling.original_max_position_embeddings", 0.0);
    const double bf = rad_meta_getf(m, "rope_scaling.beta_fast", 32.0);
    const double bs = rad_meta_getf(m, "rope_scaling.beta_slow", 1.0);
    if (c.yarn_factor > 1.0 && orig > 0 && c.comp_theta > 0 && c.rope > 0) {
        auto corr = [&](double r) {
            return (double)c.rope * std::log(orig / (r * 2.0 * M_PI)) / (2.0 * std::log(c.comp_theta));
        };
        c.yarn_low = std::max(std::floor(corr(bf)), 0.0);
        c.yarn_high = std::min(std::ceil(corr(bs)), (double)c.rope - 1);
    }

    const struct { const char* what; int64_t v; } need[] = {
        { "block_count", c.n_layer }, { "embedding_length", c.n_embd },
        { "attention.head_count", c.n_head }, { "attention.key_length", c.head_dim },
        { "rope.dimension_count", c.rope }, { "attention.q_lora_rank", c.q_lora },
        { "attention.output_group_count", c.o_groups }, { "attention.output_lora_rank", c.o_rank },
        { "attention.sliding_window", c.window }, { "expert_count", c.n_expert },
        { "expert_used_count", c.top_k }, { "expert_feed_forward_length", c.n_ff },
        { "hyper_connection.count", c.hc }, { "hyper_connection.sinkhorn_iterations", c.hc_iters },
        { "attention.indexer.head_count", c.ih }, { "attention.indexer.key_length", c.idim },
        { "attention.indexer.top_k", c.itopk } };
    for (const auto& n : need)
        if (n.v <= 0) {
            fprintf(stderr, "radiance: deepseek41: the checkpoint has no deepseek41.%s\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    /* The kv and index sources may be absent where no layer compresses (a model cut to its first
     * layers); a compressing layer without one is refused below. */
    if ((int64_t)c.ratio.size() < c.n_layer) {
        fprintf(stderr, "radiance: deepseek41: compress_ratios has %zu values for %lld layers\n",
                c.ratio.size(), (long long)c.n_layer);
        return RAD_E_UNSUPPORTED;
    }
    if (c.n_shared != 1 || c.head_dim % 2 || c.rope > c.head_dim || c.rope > c.idim ||
        (c.n_head * c.head_dim) % c.o_groups || c.n_expert % 2 || c.hc > 8) {
        fprintf(stderr, "radiance: deepseek41: unsupported geometry (shared experts %lld, head_dim "
                        "%lld, rope %lld, groups %lld, experts %lld, hc %lld)\n",
                (long long)c.n_shared, (long long)c.head_dim, (long long)c.rope,
                (long long)c.o_groups, (long long)c.n_expert, (long long)c.hc);
        return RAD_E_UNSUPPORTED;
    }
    /* Each compressing layer reads the latest kv source and index source at or below it; their
     * ratios must agree. */
    c.src_of.assign((size_t)c.n_layer, -1);
    c.idx_of.assign((size_t)c.n_layer, -1);
    int s = -1, x = -1;
    for (int l = 0; l < c.n_layer; ++l) {
        if (c.is_src(l)) s = l;
        if (c.is_idx(l)) x = l;
        const int64_t r = c.ratio[(size_t)l];
        if (r <= 0) continue;
        if (s < 0 || x < 0 || c.ratio[(size_t)s] != r || c.ratio[(size_t)x] != r ||
            c.head_dim % (2 * r) || c.idim % (2 * r)) {
            fprintf(stderr, "radiance: deepseek41: layer %d (ratio %lld) has no kv or index source "
                            "of its ratio\n", l, (long long)r);
            return RAD_E_UNSUPPORTED;
        }
        c.src_of[(size_t)l] = s;
        c.idx_of[(size_t)l] = x;
    }
    if (!c.ple.empty() && (c.ngram < 2 || c.ple_heads <= 0 || c.ple_dim <= 0 || c.pad < 0 ||
                           c.ple_rows <= 0)) {
        fprintf(stderr, "radiance: deepseek41: the Engram layout is incomplete\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the model */
struct Layer {
    int l = 0;
    int64_t r = 0;            /* compress ratio, 0 for window only */
    bool src = false, idx = false;
    /* weights */
    rad_weight hc_a_fn = 0, hc_a_scale = 0, hc_a_base = 0, hc_f_fn = 0, hc_f_scale = 0,
               hc_f_base = 0;
    rad_weight attn_norm = 0, wq_a = 0, q_norm = 0, wq_b = 0, wkv = 0, kv_norm = 0, sinks = 0,
               wo_b = 0;
    std::vector<rad_weight> wo_a;
    rad_weight comp_w = 0, comp_norm = 0, ik_w = 0, ik_norm = 0, iq_w = 0, iproj = 0;
    rad_weight e_mult = 0, e_vsz = 0, e_off = 0, e_kv = 0, e_kv_rows = 0, e_gate = 0;
    std::vector<int32_t> expert_order;
    bool reuse_qa = false, reuse_kv = false, reuse_qb = false, reuse_context = false;
    /* ops, in issue order */
    rad_op e_ids = 0, e_emb = 0, e_copy = 0, e_copy_s = 0, e_gather = 0, e_gemm = 0, e_gemm1 = 0, e_gate_op = 0, e_back = 0;
    /* Under RADIANCE_DS41_E2 (or 1-token row-sharding fallback m.e_cols) the all_gather joining
     * every rank's engram_kv rows; 0 otherwise. */
    rad_op e_gath = 0;
    /* This Engram layer's row ids [T, heads]: one buffer a layer, since step() writes every
     * layer's ids before the first block runs (see there). */
    rad_buf ids = 0;
    rad_op mix_a = 0, col_a = 0, norm_a = 0;
    KtqAq xn_aq{}, qb_aq{};
    KtqNtPrep xn_prep{}, qb_prep{};
    rad_op q_a = 0, q_an = 0, qb_f = 0, q_b = 0, q_rope = 0;
    rad_op kv_g = 0, kv_n = 0, kv_rope = 0, kv_q = 0, kv_st = 0;
    /* q_a and kv_g as one op (linear_pair), 0 unless RADIANCE_DS41_GQ; a step takes it up to kGqRows rows. */
    rad_op q_kv = 0;
    rad_op c_gemm = 0, c_work = 0, c_pool = 0, c_norm = 0, c_tab = 0;
    rad_op k_gemm = 0, k_norm = 0, k_rope = 0, k_q = 0, k_st = 0;
    rad_op l_rope = 0, l_q = 0, l_st = 0, c_tail = 0;
    rad_op i_q = 0, i_rope = 0, i_qq = 0, i_w = 0, i_score = 0, i_cand = 0, i_topk = 0, i_cand_s = 0, i_topk_s = 0, i_keep_g = 0, i_sel_g = 0;
    /* index_score over run p of a step's rows (row_part p); i_runs[0] is i_score. */
    std::vector<rad_op> i_runs;
    rad_op attn = 0, o_rope = 0, o_q = 0, o_b = 0, post_a = 0, attn_fill = 0, ar_attn = 0, ar_attn_ov = 0;
    std::vector<rad_op> o_a, o_a_copy;
    /* The fused chains (fused()), each 0 where its chain above is declared instead: kv_n + kv_rope
     * + kv_q, k_norm + k_rope + k_q, o_rope + o_q, l_rope + l_q, i_rope + i_qq, col_a + norm_a,
     * col_f + norm_f. */
    rad_op kv_f = 0, k_f = 0, o_f = 0, l_f = 0, i_f = 0, cn_a = 0, cn_f = 0;
    /* RADIANCE_DS41_K1 (norm_rope_rt_store(), attn_rope_rt()), 0 unless asked, at a window-only
     * layer: kv_fs = kv_f (or its chain) + kv_st, attn_of = attn + o_f (or its chain); a step takes
     * them up to kK1Rows rows. */
    rad_op kv_fs = 0, attn_of = 0;
    /* mhc_post into the next sublayer's collapse + norm (post_collapse_norm()): pcn_f = post_a +
     * col_f + norm_f, issued for post_a; pcn_a = the previous layer's post_f + this layer's col_a +
     * norm_a, issued for that post_f (so before this layer's Engram-free tap and mix_a). */
    rad_op pcn_f = 0, pcn_a = 0;
    /* The four-rank fused form of pcn_a (ar_post_collapse_norm). Zero where the world is not
     * four (or three, opted in: ar_pcn_world). Declared beside pcn_a; the step takes it only
     * while the row count is inside its cap. */
    rad_op ar_pcn_a = 0;
    /* RADIANCE_DS41_ARGATHER: ar_pcn_a with the previous layer's MoE gather in front
     * (ar_gather_post_collapse_norm); zero otherwise. */
    rad_op ar_gpcn_a = 0;
    /* The same form for pcn_f, the attention's all-reduce with it: at three ranks opted in
     * (ar_pcn_world), at eight under RADIANCE_DS41_ATTN_PCN (attn_pcn_asked); zero otherwise. */
    rad_op ar_pcn_f = 0;
    rad_weight ffn_norm = 0;
    rad_op mix_f = 0, col_f = 0, norm_f = 0, norm_fq = 0, post_f = 0;
    rad_op op_pf_attn = 0, op_pf_next = 0;
    rad_weight pf_attn_w = 0, pf_next_w = 0;
    /* GLP fold-site control vector steers: cv_fold projects the mean of the streams post_f leaves
     * (direction l), cv_attn the summed attention output (direction l + 1, GLP's companion writer),
     * and cv_cn collapses and norms them again when a later layer activates after a fold. */
    rad_op cv_fold = 0, cv_cn = 0;
    const float* cv_dir = nullptr;
    HcProject cv_attn{};
    MoeQ moe{};
    /* A DSpark target layer: the hc mean of its input streams (after its Engram) into column slice
     * `tap_col` of the drafter's source rows. */
    rad_op tap = 0;
    int tap_col = -1;
    /* A DSpark stage's context pass: its window key from the projected trunk rows. */
    rad_op d_kv = 0, d_kvn = 0, d_kvrope = 0, d_kvq = 0, d_kvst = 0, d_kv_f = 0, d_kv_fs = 0;
};

/* The DSpark block drafter (the checkpoint's mtp.0 .. mtp.{n-1}; official inference/model.py DSparkBlock,
 * forward_spec), on the engine's block-drafter protocol (docs/PLUGIN.md, RAD_DRAFT_BLOCK):
 *
 *   trunk step    each target layer's input streams (after its Engram) collapse to their hc mean
 *                 (mhc_contract) into one column slice of `src` [T, n_taps * D]: model.py's main_hiddens.
 *   context pass  one row per trunk row: main_x = main_norm(main_proj(src)); per stage the window key
 *                 kv_norm(wkv(main_x)), rotated at the row's position, fp8 round trip, into the stage's
 *                 layer of the drafter's window cache. The stages' blocks never run over the context
 *                 (DSparkBlock.forward at start_pos 0 only seeds the cache, and each decode step writes the
 *                 committed token's key from its main_x).
 *   query pass    `block` rows a sequence, [anchor, noise x (block - 1)] at the anchor's position on: the
 *                 trunk's embedding into hc copies, identity pre gates, then each stage a full V4 block
 *                 (hc mix, window-only latent attention, MoE) whose attention reads the last `window`
 *                 context keys before the anchor plus all `block` keys of its own rows, non-causal
 *                 (get_dspark_topk_idxs): attn_sparse_sink over the drafter's cache with window
 *                 `window + block` and every row placed at its block's last position (iota + add over
 *                 the positions), while rope uses each row's own. The head: hc collapse with the last
 *                 stage's ffn gates, the stage's norm, the trunk's lm_head; the Markov bias
 *                 W2 . W1[prev] walked greedily over the head's top `cand` (dflash_select, as
 *                 arch/common/rad_block_dspark.h) into the proposal buffer. Every row predicts the token
 *                 after it (forward_head: logits[i] + bias(output_ids[i]) -> output_ids[i + 1]), so the
 *                 block is the depth.
 *   not applied   the confidence head (adaptive block length; it changes no proposal), and, by default,
 *                 the bias from outside the head's top `cand` (the walk's only approximation, acceptance
 *                 only); dspark-walk walks the whole vocabulary instead (below). */
struct HeadState {
    rad_op  qa = 0, op = 0, cast = 0, span_op = 0, gather_op = 0, slice_op = 0;
    rad_buf bf = 0, pad_buf = 0, span_buf = 0;
    int64_t span_rows = 0, slice_off = 0, slice_cols = 0;
};

struct Dsp {
    bool on = false;
    int base = 0, n_stage = 0;            /* stages at absolute layers base .. base + n_stage - 1 */
    int64_t block = 0, noise = -1, rank = 0, n_expert = 0, top_k = 0, cand = 0, Q = 0;
    int64_t ne_rank = 0, ne_base = 0;     /* this rank's routed experts [ne_base, ne_base + ne_rank) */
    double q_temp = 0.6;
    std::vector<int64_t> taps;            /* target layers, ascending (main_hiddens' order) */
    rad_kvgroup kv = 0;
    int64_t kv_bs = 0;
    /* the trunk's taps and the context pass, max_tok rows */
    rad_buf src = 0, c = 0, cn = 0, ckv = 0, ckvn = 0;
    /* the query pass, Q rows */
    rad_buf x = 0, xn = 0, h0 = 0, h1 = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
    rad_buf qr = 0, qrn = 0, q = 0, kv_ = 0, kvn = 0, o = 0, oa = 0, oa_group = 0, attn_out = 0, poff = 0, apos = 0;
    rad_buf fin = 0, rows = 0, head_bf = 0, logits = 0, cand_ = 0, unary = 0, pairs = 0, gath = 0, tokens = 0;
    rad_buf draws = 0, state = 0;
    rad_buf sh_in_q8 = 0, sh_in_s8 = 0, sh_iqr_q8 = 0, sh_iqr_s8 = 0;
    rad_buf moe_in_q8 = 0, moe_in_s8 = 0, moe_ff_q8 = 0, moe_ff_s8 = 0;
    ActQ act{};
    MoeQ::Wire mw{};
    rad_weight fc = 0, main_norm = 0, norm = 0, mk1 = 0, mk2 = 0;
    KtqAq ctx_aq{};
    KtqNtPrep ctx_prep{};
    rad_op c_tab = 0, c_fc = 0, c_norm = 0, sizing = 0;
    rad_op embed = 0, embed_ar = 0, expand = 0, pre0 = 0, pre1 = 0, q_tab = 0, poff_op = 0, apos_op = 0;
    rad_op shared_one = 0;
    rad_op contract = 0, fnorm = 0, cn_fin = 0, pcn_fin = 0, ar_pcn_fin = 0, ar_gpcn_fin = 0;
    rad_op gather = 0, head_qa = 0, head = 0, head_cast = 0, topk = 0, pgather = 0, merge = 0, select = 0, propose = 0;
    HeadState head_st{};
    /* The full-vocabulary walk (dspark-walk; dsp_walk_form). world > 1: a
     * dspark_walk_step a step (wstep[0 .. block - 1], at `wform`) + the last merge (wstep[block]); the
     * keys a step [block * wseqs, 4] f32 (a u64 in a 16-byte slot, ds41_walk_geom.h) zeroed by wfill and
     * gathered by wag into wgath [block * wseqs, world * 4]. world 1: dflash_markov_greedy_f32 (wmarkov)
     * with its tile scratch. All zero: the walk over the head's top `cand`. */
    int64_t wseqs = 0;
    int wform = 0;
    rad_buf wkeys = 0, wgath = 0, wts = 0, wtt = 0;
    rad_op wfill = 0, wag = 0, wmarkov = 0;
    std::vector<rad_op> wstep;
    std::vector<Layer> st;
};

/* A dense linear's int8 activation pair, keyed by the GEMM op a linear() declared: the quantiser
 * writes the pair and the GEMM reads it. Pairs are shared by (K, group, rotated) across the model. */
struct IqrQOp {
    rad_op  op = 0;
    int64_t K  = 0;
    int64_t group = RAD_SCALE_GROUP;
    bool    rotated = false;
    rad_buf q8 = 0;
    rad_buf s8 = 0;
};

/* The step's trims (Model::trim), neither of which changes a byte of the output: each layer's
 * router writes its own row of the routing table, and the shared arm's ones plane is filled once a
 * step instead of once a layer. Declare applies step_trims; a test sets 0 for the untrimmed
 * program. */
enum { kTrimRouteTable = 2, kTrimOnes = 4 };
static int step_trims = kTrimRouteTable | kTrimOnes;

struct Model {
    Names nm{};
    Geom g{};
    Cfg c{};
    std::vector<Layer> layers;
    int64_t work = 0, cmax = 0;
    /* --calib-layers, hi exclusive. Both 0: the tap is off. */
    int calib_lo = 0, calib_hi = 0;
    /* The indexer scores a step's rows in runs of at most `irows` rows into one [irows, cmax] score
     * plane (index_runs()), at most `iparts` runs a step; `kwords` is index_candidates' keep, a bit
     * a block of the candidate layer's width, i32 words a row (0: the model has no candidates). */
    int64_t irows = 0, iparts = 0, kwords = 0;
    int64_t idx_slice_max = 0, idx_rows_pad = 0;
    bool idx_split = false, overlap = false;
    /* The attention world (geometry()): attention ranks [0, aw), this rank's index `ar` in it and
     * its `gr` output groups; `zero` for an attention-zero rank. */
    int aw = 1, ar = 0;
    int64_t gr = 0;
    bool zero = false;
    /* This rank's columns [sh_lo, sh_hi) of the shared expert when its width does not split
     * evenly into whole blocks (shared_slice); 0, 0 is the even split. */
    int64_t sh_lo = 0, sh_hi = 0;
    /* This rank's routed experts [ne_base, ne_base + ne_rank) of the model's numbering (rad_expert_split). */
    int64_t ne_rank = 0, ne_base = 0;
    /* RADIANCE_DS41_ETP (etp_slices): a layer of KTQ experts holds every expert's slice instead, columns
     * [etp_lo[q], etp_hi[q]) of the experts numbered q mod 4; `etp_layers` counts the layers that took it. */
    bool etp = false;
    int64_t etp_lo[4] = { 0, 0, 0, 0 }, etp_hi[4] = { 0, 0, 0, 0 };
    int etp_layers = 0;
    /* RADIANCE_DS41_E2 (e2_rows): this rank's rows [e2_lo, e2_hi) of every Engram layer's engram_kv, computed into
     * `ekvp` and gathered into `ekv`. When E2 is off on world > 1, 1-token steps still shard engram_kv across
     * ranks via `e_cols`/`e_n` and `ekv_part` (stock row-sharding). */
    bool e2 = false;
    int64_t e2_lo = 0, e2_hi = 0;
    int64_t e_cols = 0, e_n = 0;
    bool custom_split = false;
    std::vector<int32_t> trunk_order;
    bool fuse_qb = true, dedup_q = true;
    /* The all-reduce wire is exact unless --tp-wire wht6 asks for the lossy one;
     * buffers: */
    rad_buf h0 = 0, h1 = 0, xcol = 0, xn = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
    rad_buf qr = 0, qrn = 0, q = 0, kv = 0, kvn = 0, o = 0, oa = 0, oa_group = 0, attn_out = 0;
    rad_buf kvs = 0, stage = 0, page = 0, bpos = 0, nc = 0, pooled = 0, lat = 0, latn = 0,
            ik = 0, ikn = 0;
    rad_buf iq = 0, iw = 0, score = 0, keep = 0, keep_s = 0, sel = 0, sel_s = 0, cs_a = 0, cs_b = 0;
    rad_buf ctok = 0, emb = 0, embd = 0, embd_s = 0, ekv = 0, ekvp = 0, ekv_part = 0;
    int64_t e_rows_pad = 0, e_slice_max = 0;
    bool e_split = false;
    rad_buf final_hidden = 0, logit_input = 0, head_q8 = 0, head_s8 = 0, head_bf = 0, logits = 0;
    ActQ act{};
    MoeQ::Wire mw{};
    /* RADIANCE_DS41_NOFILL or RADIANCE_DS41_STEP_TRIM's kTrimOnes: the step's one fill of
     * `mw.sgate`; 0 otherwise. */
    rad_op shared_one = 0;
    /* KV groups */
    rad_kvgroup win = 0, tok = 0;
    std::map<int64_t, rad_kvgroup> comp, index, tail;
    /* --kv-cache-dtype fp8: the compressed latent and index-key entries as block-scaled E4M3
     * (rad_kv_fp8.h; kv_fmt()), the very values the bf16 cache holds. 0 keeps them bf16. */
    int lat_kvf = 0, idx_kvf = 0;
    /* The GGUF type of each linear weight the model ships in llama.cpp's blocks (lw()). */
    std::map<rad_weight, const char*> wty;
    /* IQR dense weights: lw()'s code view is `w`, its scale view `wsc`; `wdt` is the GEMM's dtype
     * (`i8a8h`, or an asymmetric rotated form) and `wrb` a trellis's rows per int8 scale. */
    std::map<rad_weight, rad_weight>   wsc;
    std::map<rad_weight, const char*>  wdt;
    std::map<rad_weight, int64_t>      wrb, wgroup;
    std::map<rad_weight, KtqDenseWeight> wktq;
    std::map<std::tuple<int64_t, int64_t, bool>, std::pair<rad_buf, rad_buf>> dense_pairs;
    int64_t head_group = RAD_SCALE_GROUP;
    KtqDenseWeight head_ktq{};
    int64_t head_rows = 0, head_vocab = 0, head_col_off = 0;
    bool head_padded = false;
    KtqAqBuf aq_buf{};
    KtqNtPrepBuf prep_buf{};
    /* The vision tower (config's vision_config): its encoder pass writes `vis.out` rows, which the
     * processor stages into the image-span token rows. Declared at TP1, replicated, like every
     * 0.9 GiB tower. */
    Ds41Vision vis;
    /* The quantiser each dense GEMM waits for (linear()): the op and the K its pair was declared at. */
    std::map<rad_op, IqrQOp>           qops;
    struct KtqOpInfo {
        rad_weight w = 0;
        const KtqAq* aq = nullptr;
        const KtqNtPrep* prep = nullptr;
    };
    std::map<rad_op, KtqOpInfo>        ktq_ops;
    rad_buf sh_in_q8 = 0, sh_in_s8 = 0;    /* lazy [max_tok, D] i8 / f32 for IQR/i8 shared gate_up */
    rad_buf sh_iqr_q8 = 0, sh_iqr_s8 = 0;  /* lazy [max_tok, g.n_ff] i8 / f32 for IQR/i8 shared down */
    rad_buf moe_in_q8 = 0, moe_in_s8 = 0, moe_ff_q8 = 0, moe_ff_s8 = 0;
    int64_t win_bs = 0;
    /* model-wide weights and ops */
    rad_weight token = 0, head = 0, final_gain = 0, tmap = 0, ple_table = 0;
    /* The Engram table stored as affine planes (a GGUF's IQ4_NL) or KtqHostTable (ktq_eblock /
     * ktq_hpack / affine planes). */
    KtqHostTable ple_host{};
    RadEncoding ple_te{};
    bool ple_te_known = false;
    rad_weight ple_codes = 0, ple_scale = 0, ple_tab = 0;
    int64_t ple_group = 0;
    rad_op embed = 0, expand = 0, pre0 = 0, pre1 = 0, rope_a = 0, rope_b_step = 0, tok_map = 0;
    /* The encoder rows overwrite the token lookup before its reduction (MediaRows). */
    MediaRows mrows{};
    rad_op contract = 0, fnorm = 0, gather = 0, head_qa = 0, head_op = 0, head_cast = 0, embed_ar = 0;
    HeadState head_st{};
    rad_op cn_fin = 0;   /* contract + fnorm fused (fused()), or 0 */
    rad_op pcn_fin = 0;  /* the last post_f + contract + fnorm fused, or 0 */
    rad_op ar_pcn_fin = 0;  /* the last MoE AR + post_f + contract + fnorm fused, or 0 */
    rad_op ar_gpcn_fin = 0; /* the last MoE gather + AR + post_f + contract + fnorm fused, or 0 */
    const RadControlVector* cvec = nullptr;
    rad_buf cv_on = 0;
    Dsp dsp{};
    /* The checkpoint is DeepSeek's release (is_release): the name map reads its tensors by
     * inference/model.py's names (ckpt_name), `n_stage` DSpark stages (mtp.*) after the trunk. */
    bool release = false;
    /* Images are served (the engine found the tower's weights, mm-max-patches > 0), so the routers
     * need the image-span corrections (bias_vl / exp_probs_b_vl). A container converted without
     * the tower keeps vision_config in its metadata but carries neither, and serves text. */
    bool vl = false;
    int n_stage = 0;
    /* The trims declare applies (kTrim*, from step_trims). */
    int trim = 0;
};
static std::unique_ptr<Model> models[MAX_SLOTS];
/* A sizing declare's model (RadBuildCtx::shape_probe): the core declares again at smaller step sizes
 * to lend the activation arena above them to the expert slab, and the step keeps reading the real
 * declare's model, so a sizing declare writes here (one per thread: the core runs the levels and
 * ranks in parallel). */
static thread_local std::unique_ptr<Model> probe_model;
/* The model whose name map is being declared (declare() on this thread). */
static thread_local Model* naming = nullptr;

/* The checkpoint tensor a declared weight is read from. The declared names are llama.cpp's GGUF
 * names (`blk.N.attn_q_a.weight`, the drafter's stages as blk.{n_layer + s}), which a GGUF ships as
 * they are. DeepSeek's release ships the same tensors under inference/model.py's names, and
 * llama.cpp's converter (conversion/deepseek41.py, DeepseekV4Model._map_dsv4_tensor_name) only
 * renames them: no permutation, split or transpose. So this is a table of renames; the joins and
 * products the converter makes (the experts' stacks, the Engram tables, the Engram gate) are maps
 * of their own at their call sites. A name the table does not know is returned unchanged. */
static const char* ckpt_name(const char* declared) {
    Model* m = naming;
    if (!m || !m->release) return declared;
    static const struct { const char* gguf; const char* rel; } layer_t[] = {
        { "attn_norm.weight", "attn_norm.weight" },
        { "ffn_norm.weight", "ffn_norm.weight" },
        { "hc_attn_fn.weight", "hc_attn_fn" }, { "hc_attn_base.weight", "hc_attn_base" },
        { "hc_attn_scale.weight", "hc_attn_scale" }, { "hc_ffn_fn.weight", "hc_ffn_fn" },
        { "hc_ffn_base.weight", "hc_ffn_base" }, { "hc_ffn_scale.weight", "hc_ffn_scale" },
        { "attn_sinks.weight", "attn.attn_sink" },
        { "attn_q_a.weight", "attn.wq_a.weight" },
        { "attn_q_a_norm.weight", "attn.q_norm.weight" },
        { "attn_q_b.weight", "attn.wq_b.weight" },
        { "attn_kv.weight", "attn.wkv.weight" },
        { "attn_kv_a_norm.weight", "attn.kv_norm.weight" },
        { "attn_output_a.weight", "attn.wo_a.weight" },
        { "attn_output_b.weight", "attn.wo_b.weight" },
        { "attn_compressor_kv.weight", "attn.compressor.wkv.weight" },
        { "attn_compressor_gate.weight", "attn.compressor.wgate.weight" },
        { "attn_compressor_norm.weight", "attn.compressor.norm.weight" },
        { "indexer.attn_k.weight", "attn.indexer.wk.weight" },
        { "indexer.k_norm.weight", "attn.indexer.k_norm.weight" },
        { "indexer.attn_q_b.weight", "attn.indexer.wq_b.weight" },
        { "indexer.proj.weight", "attn.indexer.weights_proj.weight" },
        { "ffn_gate_inp.weight", "ffn.gate.weight" },
        { "exp_probs_b.bias", "ffn.gate.bias" },
        { "exp_probs_b_vl.bias", "ffn.gate.bias_vl" },
        { "ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight" },
        { "ffn_up_shexp.weight", "ffn.shared_experts.w3.weight" },
        { "ffn_down_shexp.weight", "ffn.shared_experts.w2.weight" },
        { "engram_kv.weight", "engram.wkv.weight" } };
    const int last = m->n_stage - 1;
    const std::string d = declared;
    if (d == "token_embd.weight") return "embed.weight";
    if (d == "output.weight") return "head.weight";
    if (d == "output_norm.weight") return "norm.weight";
    if (d == "deepseek41.engram.token_map") return "engram.token_map";
    if (d == "dspark.fc.weight") return "mtp.0.main_proj.weight";
    if (d == "dspark.enc.output_norm.weight") return "mtp.0.main_norm.weight";
    if (d == "dspark.output_norm.weight") return m->nm.ckpt("mtp.%d.norm.weight", last);
    if (d == "dspark.markov_w1.weight") return m->nm.ckpt("mtp.%d.markov_head.embed.weight", last);
    if (d == "dspark.markov_w2.weight") return m->nm.ckpt("mtp.%d.markov_head.head.weight", last);
    int l = -1, at = 0;
    if (std::sscanf(declared, "blk.%d.%n", &l, &at) != 1 || at <= 0) return declared;
    const char* suffix = declared + at;
    for (const auto& e : layer_t)
        if (std::strcmp(e.gguf, suffix) == 0)
            return l < m->c.n_layer ? m->nm.ckpt("layers.%d.%s", l, e.rel)
                                    : m->nm.ckpt("mtp.%d.%s", l - (int)m->c.n_layer, e.rel);
    return declared;
}

/* Set while a tailed source (ratio > 1) declares the compressor's per-row ops
 * (pool, norm, angles, the index key's and the latent's norm/rope/round trip and stores): their
 * declared row range is pinned at m.work, so each keeps the kernel that m.work selects while step()
 * issues them over ceil(T / ratio) + sequences rows, the most work items qsa_work can fill. A row's
 * bytes then don't depend on how many rows run. The index key GEMM is declared unpinned: its split
 * rule follows its rows, so it stays at m.work. */
static thread_local bool t_pin_rows = false;
static int64_t m_lo(int64_t rows) { return t_pin_rows ? rows : 1; }
struct PinRows {
    explicit PinRows(bool on) { t_pin_rows = on; }
    ~PinRows() { t_pin_rows = false; }
    PinRows(const PinRows&) = delete;
    PinRows& operator=(const PinRows&) = delete;
};

static rad_op op(RadBuilder* b, const char* name, std::vector<RadParam> ps,
                 std::vector<rad_weight> ws, std::initializer_list<rad_buf> rd,
                 std::initializer_list<rad_buf> wr) {
    const rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                 ws.empty() ? nullptr : ws.data(), (int)ws.size());
    return rw(b, h, rd, wr);
}
static rad_weight wt(RadBuilder* b, const char* name, uint32_t dt,
                     std::initializer_list<int64_t> shape, RadWeightGroup grp,
                     int access = RAD_ACCESS_PER_TOKEN) {
    if (map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    return decl_w(b, name, dt, shape, access, RAD_SHARD_NONE, grp);
}
/* A weight split over the ranks: this rank's [lo, hi) of its split dimension (rows for
 * RAD_SHARD_ROW, columns for RAD_SHARD_COL), declared at `shape`, which must already be that
 * extent. An explicit span because the attention world can be smaller than the world. */
static rad_weight wts(RadBuilder* b, const Geom& g, const char* name, uint32_t dt,
                      std::initializer_list<int64_t> shape, RadWeightGroup grp, int shard, int64_t lo,
                      int64_t hi, int access = RAD_ACCESS_PER_TOKEN) {
    if (map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    const rad_weight w = decl_w(b, name, dt, shape, access, g.world > 1 ? shard : RAD_SHARD_NONE, grp);
    if (!w) {
        fprintf(stderr, "radiance: deepseek41: weight %s refused\n", name);
        return 0;
    }
    if (g.world > 1 && rad_weight_shard_span(b, w, lo, hi) != RAD_OK) {
        fprintf(stderr, "radiance: deepseek41: %s's span [%lld, %lld) refused\n", name, (long long)lo,
                (long long)hi);
        return 0;
    }
    return w;
}
/* A linear's weight, [n, k] at this rank's extents: llama.cpp's blocks when the model ships it
 * so (a GGUF weight, imported as its type's planes; rad_ggml.h), declared at the codes' dtype and
 * read by gemm_nt_ggml, else bf16. A block's values run along k, so k and a column span must cut
 * whole blocks. With `shard` and a world above one, this rank holds [lo, hi) of the split
 * dimension. */
static int decl_ktq_weight_view_span(RadBuilder* b, const char* name, const char* src,
                                     const RadEncoding& enc, int64_t rows, int64_t cols,
                                     int shard, RadWeightGroup grp, KtqDenseWeight* out,
                                     int world, int64_t span_lo, int64_t span_hi,
                                     int64_t span_total) {
    if (!b || !name || !src || !out || rows <= 0 || cols <= 0 || world < 1 || span_total < 0)
        return RAD_E_INVAL;
    const bool spanned = span_total > 0;
    if (spanned) {
        if (world == 1) return RAD_E_INVAL;
        if (shard != RAD_SHARD_ROW && shard != RAD_SHARD_COL) return RAD_E_INVAL;
        if (span_lo < 0 || span_lo >= span_hi || span_hi > span_total) return RAD_E_INVAL;
        if ((span_hi - span_lo) != (shard == RAD_SHARD_ROW ? rows : cols)) return RAD_E_INVAL;
    }
    *out = KtqDenseWeight{};
    int m_rate = 0, cb = 0, stacked = 0, r16 = 0;
    int64_t er = 0, ec = 0;
    if (ktqi_encoding_read_r16(&enc, &m_rate, &cb, &stacked, &er, &ec, &r16) != RAD_OK)
        return RAD_E_FORMAT;
    if (r16 && spanned) return RAD_E_UNSUPPORTED;
    const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                            ? span_total
                            : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
    const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                            ? span_total
                            : ((shard == RAD_SHARD_COL) ? cols * world : cols);
    if (er != erw || ec != ecw) return RAD_E_SHAPE;
    if (r16 && world > 1) {
        rows = er;
        cols = ec;
        shard = RAD_SHARD_NONE;
        out->replicated = true;
    }
    if ((rows % 128 != 0) || (cols % 128 != 0)) return RAD_E_SHAPE;
    if (spanned && shard == RAD_SHARD_ROW &&
        ((span_lo % 128 != 0) || (span_hi % 128 != 0) || (span_total % 128 != 0)))
        return RAD_E_SHAPE;
    if (spanned && shard == RAD_SHARD_COL &&
        ((span_lo % 128 != 0) || ((span_hi - span_lo) % 128 != 0)))
        return RAD_E_SHAPE;

    out->is_ktq = true;
    out->is_ktqi = true;
    out->r16 = r16;
    out->rows = rows;
    out->span_lo = (spanned && shard == RAD_SHARD_ROW) ? span_lo : 0;
    ktqi_rate_str(m_rate, out->rate);
    out->bits = m_rate;
    out->codebook = cb;
    out->cb_name = ktqi_codebook_name(cb);
    if (rad::ktq::ktq_act_of(src, out->act) != RAD_OK) return RAD_E_FORMAT;
    if (!rad::ktq::ktq_grid_cb(cb) && (r16 || !rad::ktq::ktq_act_is_twopass_prefill_str(out->act)))
        std::snprintf(out->act, sizeof out->act, "f16");
    out->name = rad::ktq::ktq_name(name);

    auto fmt_plane = [&](char* dst, size_t cap, const char* suf) -> bool {
        const int len = std::snprintf(dst, cap, "%s.%s", name, suf);
        return len > 0 && (size_t)len < cap;
    };
    char wname[256];

    RadWeightDecl dc{};
    dc.source = src;
    dc.planes = "record";
    dc.dtype = RAD_U32;
    dc.rank = 2;
    dc.shape[0] = rows / 16;
    dc.shape[1] = ktqi_row_words(cols, m_rate);
    dc.access = RAD_ACCESS_PER_TOKEN;
    dc.shard = shard;
    dc.group = grp;
    if (!fmt_plane(wname, sizeof wname, "record")) return RAD_E_INVAL;
    out->w_codes = rad_decl_weight(b, wname, &dc);
    out->codes_bytes = (rows / 16) * ktqi_row_words(cols, m_rate) * 4;

    RadWeightDecl dsuh{};
    dsuh.source = src;
    dsuh.planes = "suh";
    dsuh.dtype = RAD_F16;
    dsuh.rank = 2;
    dsuh.shape[0] = 1;
    dsuh.shape[1] = cols;
    dsuh.access = RAD_ACCESS_PER_TOKEN;
    dsuh.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
    dsuh.group = grp;
    if (!fmt_plane(wname, sizeof wname, "suh")) return RAD_E_INVAL;
    out->w_suh = rad_decl_weight(b, wname, &dsuh);

    RadWeightDecl dsvh{};
    dsvh.source = src;
    dsvh.planes = "svh";
    dsvh.dtype = RAD_F16;
    dsvh.rank = 2;
    dsvh.shape[0] = rows;
    dsvh.shape[1] = 1;
    dsvh.access = RAD_ACCESS_PER_TOKEN;
    dsvh.shard = shard == RAD_SHARD_ROW ? RAD_SHARD_ROW : RAD_SHARD_NONE;
    dsvh.group = grp;
    if (!fmt_plane(wname, sizeof wname, "svh")) return RAD_E_INVAL;
    out->w_svh = rad_decl_weight(b, wname, &dsvh);

    if (stacked) {
        RadWeightDecl dsuh1{};
        dsuh1.source = src;
        dsuh1.planes = "suh.1";
        dsuh1.dtype = RAD_F16;
        dsuh1.rank = 2;
        dsuh1.shape[0] = 1;
        dsuh1.shape[1] = cols;
        dsuh1.access = RAD_ACCESS_PER_TOKEN;
        dsuh1.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
        dsuh1.group = grp;
        if (!fmt_plane(wname, sizeof wname, "suh1")) return RAD_E_INVAL;
        out->w_suh1 = rad_decl_weight(b, wname, &dsuh1);
    }

    if (!out->w_codes || !out->w_suh || !out->w_svh || (stacked && !out->w_suh1))
        return RAD_E_INVAL;

    if (spanned && world > 1) {
        if (shard == RAD_SHARD_ROW) {
            if (rad_weight_shard_span(b, out->w_codes, span_lo / 16, span_hi / 16) != RAD_OK)
                return RAD_E_SHAPE;
            if (rad_weight_shard_span(b, out->w_svh, span_lo, span_hi) != RAD_OK)
                return RAD_E_SHAPE;
        } else {
            if (rad_weight_shard_span(b, out->w_codes, ktqi_row_words(span_lo, m_rate),
                                      ktqi_row_words(span_hi, m_rate)) != RAD_OK)
                return RAD_E_SHAPE;
            if (rad_weight_shard_span(b, out->w_suh, span_lo, span_hi) != RAD_OK)
                return RAD_E_SHAPE;
            if (out->w_suh1 &&
                rad_weight_shard_span(b, out->w_suh1, span_lo, span_hi) != RAD_OK)
                return RAD_E_SHAPE;
        }
    }
    return RAD_OK;
}

static rad_weight lw(RadBuilder* b, Model& m, const char* name, int64_t n, int64_t k,
                     RadWeightGroup grp, int shard = RAD_SHARD_NONE, int64_t lo = 0, int64_t hi = 0,
                     bool mapped = false, int access = RAD_ACCESS_PER_TOKEN,
                     const char* src = nullptr, int64_t span_total = 0) {
    if (!mapped && !src && map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    RadEncoding e{};
    int64_t blk = 0;
    const bool known = weight_enc(b, src ? src : name, &e);
    /* Block fp8 and MXFP4 have no GEMM in this build: such a weight is refused by name rather than
     * declared at a dtype it is not stored at. */
    if (const char* gone = known ? linear_retired(e) : nullptr) {
        linear_refuse_retired(name, gone);
        return 0;
    }
    const char* ty = known ? ggml_type_of(e, &blk) : nullptr;
    const bool split = m.g.world > 1 && shard != RAD_SHARD_NONE;
    if (known && ktqi_encoding_is(&e)) {
        const int sp_world = (span_total > 0) ? m.g.world
                           : (split && m.aw != m.g.world) ? m.aw : m.g.world;
        const int64_t stot = span_total > 0 ? span_total
                           : (split && m.aw != m.g.world && sp_world > 1 && shard == RAD_SHARD_ROW)
                                 ? (int64_t)m.aw * n
                           : (split && m.aw != m.g.world && sp_world > 1 && shard == RAD_SHARD_COL)
                                 ? (int64_t)m.aw * k
                                 : 0;
        const int sp_shard = sp_world > 1 ? shard : RAD_SHARD_NONE;
        KtqDenseWeight kw{};
        const int rc = src ? decl_ktq_weight_view_span(b, name, src, e, n, k, sp_shard, grp, &kw,
                                                       sp_world, lo, hi, stot)
                           : decl_ktq_weight_span(b, name, n, k, sp_shard, grp, 0, nullptr, &kw,
                                                  sp_world, lo, hi, stot);
        if (rc != RAD_OK) return 0;
        m.wktq[kw.w_codes] = kw;
        return kw.w_codes;
    }
    const W8hForm form = known ? linear_w8h_form(e) : W8hForm::None;
    const bool w8 = known && linear_is_w8(e);
    const bool wnh = known && linear_is_wnh(e);
    /* A rotated or int8 narrow weight: lw()'s codes are a view of the stored planes, its scale
     * plane a second view; the GEMM decodes them where it reads them (libr4d's IQR/IQ8R rows). */
    if (form != W8hForm::None || w8 || wnh) {
        const bool trellis = form == W8hForm::Trellis;
        const bool iq8r = form != W8hForm::None && linear_is_iq8r(e);
        const int64_t group = form != W8hForm::None ? linear_w8h_group(e) : (int64_t)RAD_SCALE_GROUP;
        const RadEncPlane* tpl = trellis ? rad_enc_plane(&e, "trellis") : nullptr;
        const int64_t wb = trellis && tpl ? tpl->block[1] : 0;
        const int64_t k_align = trellis ? 256 : group;
        if ((n % 16) || (k % k_align)) {
            fprintf(stderr, "radiance: deepseek41: %s is an IQR/int8 weight; a dense GEMM takes rows in "
                            "16s and K in whole %llds, this rank reads %lldx%lld\n",
                    name, (long long)k_align, (long long)n, (long long)k);
            return 0;
        }
        if (split && shard == RAD_SHARD_COL && (lo % group || hi % group)) {
            fprintf(stderr, "radiance: deepseek41: %s is an IQR/int8 weight, and this rank's column slice "
                            "[%lld, %lld) cuts a %lld-column scale group\n",
                    name, (long long)lo, (long long)hi, (long long)group);
            return 0;
        }
        const char* cv = form == W8hForm::Zero    ? "codes,zero"
                       : form == W8hForm::Table ? "codes,table"
                       : form == W8hForm::Grid  ? "codes,grid"
                       : form == W8hForm::Trellis
                             ? (linear_w8h_mad(e) ? "codes,trellis,trellis.mad" : "codes,trellis")
                       : wnh                    ? "codes,zero"
                                                : "codes";
        std::string base(name);
        const bool suffix = base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0;
        if (suffix) base.resize(base.size() - 7);
        const char* sn = m.nm.f("%s.scale", base.c_str());
        const bool rowf = form != W8hForm::None && linear_w8h_rowf(e);
        const bool two = (form != W8hForm::None && linear_w8h_scale2(e)) || iq8r;
        const char* sv = wnh ? "scale,zero" : rowf ? "scale,scale.col" : two ? "scale,scale.1" : "scale";
        const uint32_t sdt = wnh ? (uint32_t)RAD_F16 : rowf ? (uint32_t)RAD_F32
                           : two ? (uint32_t)(iq8r ? RAD_U8 : RAD_F8E4M3) : (uint32_t)RAD_BF16;
        const bool logical = wnh || rowf || two;
        const rad_weight w = decl_view(b, name, src, cv, e.plane[0].dtype, { n, k }, access,
                                       split ? shard : RAD_SHARD_NONE, grp);
        const rad_weight ws = decl_view(b, sn, src ? src : name, sv, sdt,
                                        { n, logical ? k : k / group }, access,
                                        split ? shard : RAD_SHARD_NONE, grp);
        if (!w || !ws) {
            fprintf(stderr, "radiance: deepseek41: IQR weight %s refused\n", name);
            return 0;
        }
        if (split && (rad_weight_shard_span(b, w, lo, hi) != RAD_OK ||
                      rad_weight_shard_span(b, ws, logical || shard == RAD_SHARD_ROW ? lo : lo / group,
                                            logical || shard == RAD_SHARD_ROW ? hi : hi / group) != RAD_OK)) {
            fprintf(stderr, "radiance: deepseek41: %s's IQR span [%lld, %lld) refused\n",
                    name, (long long)lo, (long long)hi);
            return 0;
        }
        m.wsc[w] = ws;
        m.wdt[w] = wnh ? (e.plane[0].dtype == RAD_U5 ? "w5a8i8" : "w4a8i8_asym")
                       : form != W8hForm::None ? "i8a8h" : "i8a8";
        m.wrb[w] = wb;
        m.wgroup[w] = group;
        return w;
    }
    if (known && !ty && !rad_enc_is(&e, "plain")) {
        char en[256];
        rad_enc_format(&e, en, sizeof en);
        fprintf(stderr, "radiance: deepseek41: %s has unsupported encoding %s; dense weights "
                        "require bf16, GGUF blocks, ktqi, or IQR/IQ8R int8\n", name, en);
        return 0;
    }
    const bool split_ggml = split;
    if (ty && (k % blk || (split_ggml && shard == RAD_SHARD_COL && (lo % blk || hi % blk)))) {
        fprintf(stderr, "radiance: deepseek41: %s is GGUF %s, whose blocks cover %lld of K; this rank "
                        "reads %lld columns%s\n", name, ty, (long long)blk, (long long)k,
                split_ggml && shard == RAD_SHARD_COL ? " of a slice" : "");
        return 0;
    }
    const rad_weight w = decl_view(b, name, src, nullptr, ty ? ggml_codes_dtype(e) : (uint32_t)RAD_BF16,
                                   { n, k }, access, split_ggml ? shard : RAD_SHARD_NONE, grp);
    if (!w) {
        fprintf(stderr, "radiance: deepseek41: weight %s refused\n", name);
        return 0;
    }
    if (split_ggml && rad_weight_shard_span(b, w, lo, hi) != RAD_OK) {
        fprintf(stderr, "radiance: deepseek41: %s's span [%lld, %lld) refused\n", name, (long long)lo,
                (long long)hi);
        return 0;
    }
    if (ty) m.wty[w] = ty;
    return w;
}
/* y = x . w^T over lw()'s weight: ktqi_dense for ktqi, gemm_nt_ggml for GGUF, gemm_nt_q for IQR/int8,
 * otherwise gemm_nt at bf16. */
static rad_op linear(RadBuilder* b, Model& m, int64_t rows, rad_weight w, int64_t n,
                     int64_t k, rad_buf x, rad_buf y,
                     const KtqAq* aq = nullptr, int aq_plane = 0,
                     const KtqNtPrep* prep = nullptr) {
    if (!w || !x || !y) return 0;
    const auto kw = m.wktq.find(w);
    if (kw != m.wktq.end()) {
        const KtqAq* use_aq = (aq && aq->any()) ? aq : nullptr;
        const KtqNtPrep* use_prep = (prep && prep->serves(&kw->second)) ? prep : nullptr;
        const rad_op h = decl_ktq_proj(b, rows, n, k, m.g.dtype, kw->second, x, y,
                                       use_aq, use_aq ? aq_plane : 0, use_prep);
        if (h) m.ktq_ops[h] = { w, use_aq, use_prep };
        return h;
    }
    const auto s = m.wsc.find(w);
    if (s != m.wsc.end()) {
        const char* qdt = m.wdt.at(w);
        const int64_t group = m.wgroup.at(w);
        const bool rot = std::strcmp(qdt, "i8a8") != 0;
        auto& pair = m.dense_pairs[{ k, group, rot }];
        if (!pair.first) {
            const int64_t height = std::max<int64_t>(
                { m.g.max_tok + m.g.max_seqs, m.work, m.g.max_logit_rows, m.dsp.on ? m.dsp.Q : 0, 1 });
            pair.first = decl_b(b, m.nm.f("dense_i8_%lld_%lld_%d", (long long)k,
                                          (long long)group, rot ? 1 : 0),
                                RAD_I8, { height, k });
            pair.second = decl_b(b, m.nm.f("dense_scale_%lld_%lld_%d", (long long)k,
                                           (long long)group, rot ? 1 : 0),
                                 RAD_F32, { height, k / group });
        }
        if (!pair.first || !pair.second) return 0;
        const rad_op qop = op(b, rot ? "had_quant_act_i8g" : "quant_act_i8g",
                              { RAD_RANGE("M", 1, rows), RAD_INT("n", k), RAD_INT("group", group),
                                RAD_STR("dtype", "bf16") },
                              {}, { x }, { pair.first, pair.second });
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k),
                                     RAD_INT("group", group), RAD_STR("dtype", qdt) };
        const int64_t wrb = m.wrb.at(w);
        if (wrb > 1) ps.push_back(RAD_INT("w_rb", wrb));
        std::vector<rad_weight> wts = { w, s->second };
        const rad_op h = op(b, "gemm_nt_q", ps, wts, { pair.first, pair.second }, { y });
        if (qop && h) m.qops[h] = IqrQOp{ qop, k, group, rot, pair.first, pair.second };
        return h;
    }
    const auto t = m.wty.find(w);
    if (t != m.wty.end())
        return op(b, "gemm_nt_ggml",
                  { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("type", t->second),
                    RAD_STR("dtype", m.g.dtype) },
                  { w }, { x }, { y });
    return op(b, "gemm_nt",
              { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", m.g.dtype) },
              { w }, { x }, { y });
}
/* Issue a dense linear: ktqi_dense (with AQ/NtPrep when active), else quantizer + gemm_nt_q, else gemm_nt*. */
static void lin_issue(RadCtx* x, Model& m, rad_op h, int64_t rows, RadOperand a, rad_weight w,
                      RadOperand y, bool reuse = false) {
    const auto ko = m.ktq_ops.find(h);
    if (ko != m.ktq_ops.end()) {
        const auto& wt = m.wktq.at(w);
        const KtqAq* use_aq = (ko->second.aq && ko->second.aq->takes(rows)) ? ko->second.aq : nullptr;
        const KtqNtPrep* use_prep = (!use_aq && ko->second.prep && ko->second.prep->takes(rows))
                                        ? ko->second.prep : nullptr;
        if (use_aq) {
            RAD_ISSUE_N(x, h, rows, a,
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                        wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                        y, brows(use_aq->buf_at(rows), rows));
        } else if (use_prep) {
            RAD_ISSUE_N(x, h, rows, a,
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                        wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                        y, brows(use_prep->buf, rows));
        } else {
            RAD_ISSUE_N(x, h, rows, a,
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                        wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE, y);
        }
        return;
    }
    const auto q = m.qops.find(h);
    if (q != m.qops.end()) {
        const int64_t K = q->second.K;
        const RadOperand q8 = bcol(q->second.q8, 0, K, rows);
        const RadOperand s8 = bcol(q->second.s8, 0, K / q->second.group, rows);
        if (!reuse) RAD_ISSUE_N(x, q->second.op, rows, a, q8, s8);
        RAD_ISSUE_N(x, h, rows, q8, s8, RAD_W(w), RAD_W(m.wsc.at(w)), y, RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(x, h, rows, a, RAD_W(w), y);
}

/* Quantized LM head: ktqi (natural sharded/padded or R16 span + all_gather) or IQR/IQ8R/i8a8/wnh
 * sliced in chunks of at most kHeadSliceRows rows, else logits_gemm / logits_gemm_ggml. */
static constexpr int64_t kHeadSliceRows = 64;
static int declare_head(RadBuilder* b, Model& m, int64_t rows, rad_buf in, rad_buf out,
                        const char* bf_name, const char* pad_name, const char* span_name,
                        int64_t out_vocab, bool is_dsp, HeadState* st) {
    const int64_t D = m.c.n_embd;
    *st = HeadState{};
    if (m.head_ktq.is_ktqi) {
        if (!is_dsp && m.head_ktq.replicated && m.head_ktq.r16 && m.g.world > 1 &&
            m.head_rows == m.g.n_vocab_all) {
            const int64_t V = m.g.n_vocab_all, Vr = V / m.g.world;
            if (V % (128 * m.g.world) == 0 && (Vr / 8) % 4 == 0) {
                const int64_t srows = std::min<int64_t>(rows, KTQI_SPAN_MAX_ROWS);
                st->span_buf = decl_b(b, m.nm.f("%s", span_name), RAD_F32, { srows, Vr });
                if (!st->span_buf) return RAD_E_INVAL;
                st->span_op = decl_ktq_proj_span(b, srows, Vr, D, m.head_ktq, m.g.rank * Vr, V,
                                                 in, st->span_buf);
                st->gather_op = op(b, "all_gather",
                                   { RAD_INT("world_size", m.g.world),
                                     RAD_RANGE("numel", Vr, srows * Vr),
                                     RAD_STR("dtype", "f32"), RAD_INT("row", Vr / 8) },
                                   {}, { st->span_buf }, { out });
                if (st->span_op && st->gather_op && rad_op_resolved(b, st->span_op) &&
                    rad_op_resolved(b, st->gather_op)) {
                    st->span_rows = srows;
                    st->slice_cols = Vr;
                } else {
                    st->span_op = st->gather_op = 0;
                }
            }
        }
        const bool need_pad = m.head_rows != out_vocab;
        if (need_pad) {
            st->slice_off = m.head_ktq.replicated ? m.g.vocab_off : m.head_col_off;
            st->slice_cols = out_vocab;
            st->pad_buf = decl_b(b, m.nm.f("%s", pad_name), RAD_F32, { rows, m.head_rows });
            if (!st->pad_buf) return RAD_E_INVAL;
            st->slice_op = op(b, "cast",
                              { RAD_RANGE("M", 1, rows), RAD_INT("n", out_vocab),
                                RAD_STR("from", "f32"), RAD_STR("to", "f32") },
                              {}, { st->pad_buf }, { out });
            if (!st->slice_op) return RAD_E_INVAL;
        }
        st->op = decl_ktq_proj(b, rows, m.head_rows, D, "bf16", m.head_ktq, in,
                               need_pad ? st->pad_buf : out);
        return st->op ? RAD_OK : RAD_E_INVAL;
    }
    const int64_t V = m.g.n_vocab;
    const auto ws = m.wsc.find(m.head);
    if (ws != m.wsc.end()) {
        const int64_t R = std::min<int64_t>(rows, kHeadSliceRows);
        const int64_t group = m.wgroup.at(m.head);
        const char* qdt = m.wdt.at(m.head);
        const bool rot = std::strcmp(qdt, "i8a8") != 0;
        if (!m.head_q8) {
            const int64_t H = std::min<int64_t>(
                std::max<int64_t>(m.g.max_logit_rows, m.dsp.on ? m.dsp.Q : 0), kHeadSliceRows);
            m.head_group = group;
            m.head_q8 = decl_b(b, m.nm.f("head_q8"), RAD_I8, { H, D });
            m.head_s8 = decl_b(b, m.nm.f("head_s8"), RAD_F32, { H, D / group });
        }
        st->bf = decl_b(b, m.nm.f("%s", bf_name), RAD_BF16, { R, V });
        if (!m.head_q8 || !m.head_s8 || !st->bf) return RAD_E_INVAL;
        st->qa = op(b, rot ? "had_quant_act_i8g" : "quant_act_i8g",
                    { RAD_RANGE("M", 1, R), RAD_INT("n", D), RAD_INT("group", group),
                      RAD_STR("dtype", "bf16") },
                    {}, { in }, { m.head_q8, m.head_s8 });
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, R), RAD_INT("N", V), RAD_INT("K", D),
                                     RAD_INT("group", group), RAD_STR("dtype", qdt) };
        const int64_t wrb = m.wrb.at(m.head);
        if (wrb > 1) ps.push_back(RAD_INT("w_rb", wrb));
        st->op = op(b, "gemm_nt_q", ps, { m.head, ws->second }, { m.head_q8, m.head_s8 }, { st->bf });
        st->cast = op(b, "cast",
                      { RAD_RANGE("M", 1, R), RAD_INT("n", V), RAD_STR("from", "bf16"),
                        RAD_STR("to", "f32") },
                      {}, { st->bf }, { out });
        return st->qa && st->op && st->cast ? RAD_OK : RAD_E_INVAL;
    }
    const auto ht = m.wty.find(m.head);
    if (ht != m.wty.end())
        st->op = op(b, "logits_gemm_ggml",
                    { RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", V), RAD_INT("n_embd", D),
                      RAD_STR("type", ht->second), RAD_STR("dtype", "bf16") },
                    { m.head }, { in }, { out });
    else
        st->op = op(b, "logits_gemm",
                    { RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", V), RAD_INT("n_embd", D),
                      RAD_STR("dtype", "bf16") },
                    { m.head }, { in }, { out });
    return st->op ? RAD_OK : RAD_E_INVAL;
}
static void issue_head(RadCtx* x, const Model& m, const HeadState& st,
                       int64_t N, rad_buf in, rad_buf out) {
    if (st.span_op && N <= st.span_rows) {
        const int64_t Vr = st.slice_cols;
        RAD_ISSUE_N(x, st.span_op, N, brows(in, N),
                    RAD_W(m.head_ktq.w_codes), RAD_W(m.head_ktq.w_suh), RAD_W(m.head_ktq.w_svh),
                    m.head_ktq.w_suh1 ? RAD_W(m.head_ktq.w_suh1) : RAD_NONE,
                    brows(st.span_buf, N));
        RAD_ISSUE_N(x, st.gather_op, N * Vr, brows(st.span_buf, N), brows(out, N));
        return;
    }
    if (m.head_ktq.is_ktqi) {
        const rad_buf dst = st.slice_op ? st.pad_buf : out;
        issue_ktq_proj(x, st.op, N, m.head_ktq, in, dst);
        if (st.slice_op)
            RAD_ISSUE_N(x, st.slice_op, N, bcol(st.pad_buf, st.slice_off, st.slice_cols, N),
                        brows(out, N));
        return;
    }
    if (st.qa) {
        const int64_t D = m.c.n_embd, V = m.g.n_vocab;
        for (int64_t first = 0; first < N; first += kHeadSliceRows) {
            const int64_t n = std::min<int64_t>(kHeadSliceRows, N - first);
            const RadOperand aq = brows(m.head_q8, n), as = brows(m.head_s8, n),
                             obf = brows(st.bf, n);
            RAD_ISSUE_N(x, st.qa, n, brow_slice(in, first, n, D), aq, as);
            RAD_ISSUE_N(x, st.op, n, aq, as, RAD_W(m.head), RAD_W(m.wsc.at(m.head)), obf,
                        RAD_NONE, RAD_NONE);
            RAD_ISSUE_N(x, st.cast, n, obf, brow_slice(out, first, n, V));
        }
        return;
    }
    RAD_ISSUE_N(x, st.op, N, brows(in, N), RAD_W(m.head), brows(out, N));
}

static rad_op rmsnorm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                      rad_buf x, rad_buf y) {
    return op(b, "rmsnorm",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_F64("eps", m.c.eps),
                RAD_STR("dtype", "bf16") },
              { w }, { x }, { y });
}
static rad_op rope_rows(RadBuilder* b, const Model& m, int64_t rows, int64_t heads, int64_t hd,
                        int inverse, rad_buf x, rad_buf cs, rad_buf pos = 0) {
    const rad_op h = op(b, "ds41_rope_rows",
                        { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n_head", heads), RAD_INT("head_dim", hd),
                          RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                          RAD_INT("inverse", inverse), RAD_STR("dtype", "bf16") },
                        {}, { x, cs }, { x });
    if (h && pos) rad_op_reads(b, h, &pos, 1);
    return h;
}
static rad_op roundtrip(RadBuilder* b, int64_t rows, int64_t n, int64_t block, const char* fmt,
                        const char* scale, rad_buf x) {
    return op(b, "quant_roundtrip",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_INT("block", block),
                RAD_STR("format", fmt), RAD_STR("scale", scale), RAD_STR("dtype", "bf16") },
              {}, { x }, { x });
}
static rad_op entry_store(RadBuilder* b, int64_t rows, int64_t n, int64_t bs, rad_buf x,
                          rad_buf page, const char* format) {
    std::vector<RadParam> ps = { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_INT("block_size", bs),
                                 RAD_STR("dtype", "bf16") };
    if (format) ps.push_back(RAD_STR("format", format));
    return op(b, "entry_store", ps, {}, { x, page }, {});
}

/* ---- fused chains (docs/OPS.md rmsnorm_rope_roundtrip, rope_rows_roundtrip,
 * mhc_collapse_rmsnorm): one launch for a chain of two or three dependent ops on the same rows,
 * the same bytes as the chain (a kernel library's `replaces`). A decode step pays a fixed cost per
 * dependent launch, so this is most of what the small ops cost there. They are device-only (libr4d
 * declares them; libref has no row): each declares the fused op only where a loaded library
 * declares and serves it, and returns 0 otherwise, and the caller then declares the chain. */
static rad_op fused(RadBuilder* b, const char* name, std::vector<RadParam> ps,
                    std::vector<rad_weight> ws, std::initializer_list<rad_buf> rd,
                    std::initializer_list<rad_buf> wr, rad_buf pos = 0) {
    if (!rad_op_declared(b, name)) return 0;
    const rad_op h = rad_decl_op_optional(b, name, ps.data(), (int)ps.size(),
                                          ws.empty() ? nullptr : ws.data(), (int)ws.size());
    if (!h || !rad_op_resolved(b, h)) return 0;
    /* `positions` from a work buffer (the compressor tail's comp_bpos) is a read like any other. */
    const rad_op r = rw(b, h, rd, wr);
    if (r && pos) rad_op_reads(b, r, &pos, 1);
    return r;
}

static int ktq_plane_of(const std::vector<const KtqDenseWeight*>& ws, const KtqDenseWeight* w) {
    int p = 0;
    for (const KtqDenseWeight* v : ws) {
        if (v == w) return p;
        p += v->w_suh1 ? 2 : 1;
    }
    return -1;
}

static int decl_ktq_aq_vec(KtqAq& aq, RadBuilder* b, int64_t max_tok, int64_t K, const char* pre,
                           double eps, double wadd, uint32_t act_dtype,
                           const std::vector<const KtqDenseWeight*>& ws, KtqAqBuf* ab,
                           rad_buf x_buf, rad_weight gain, rad_buf h_buf, bool allow_xb) {
    switch (ws.size()) {
    case 1: return aq.declare(b, max_tok, K, pre, eps, wadd, act_dtype, { ws[0] }, ab, x_buf, 0, gain, h_buf, allow_xb);
    case 2: return aq.declare(b, max_tok, K, pre, eps, wadd, act_dtype, { ws[0], ws[1] }, ab, x_buf, 0, gain, h_buf, allow_xb);
    case 3: return aq.declare(b, max_tok, K, pre, eps, wadd, act_dtype, { ws[0], ws[1], ws[2] }, ab, x_buf, 0, gain, h_buf, allow_xb);
    case 4: return aq.declare(b, max_tok, K, pre, eps, wadd, act_dtype, { ws[0], ws[1], ws[2], ws[3] }, ab, x_buf, 0, gain, h_buf, allow_xb);
    case 5: return aq.declare(b, max_tok, K, pre, eps, wadd, act_dtype, { ws[0], ws[1], ws[2], ws[3], ws[4] }, ab, x_buf, 0, gain, h_buf, allow_xb);
    case 6: return aq.declare(b, max_tok, K, pre, eps, wadd, act_dtype, { ws[0], ws[1], ws[2], ws[3], ws[4], ws[5] }, ab, x_buf, 0, gain, h_buf, allow_xb);
    default: return RAD_OK;
    }
}

static int decl_ktq_prep_vec(KtqNtPrep& prep, RadBuilder* b, int64_t max_tok, int64_t K,
                             uint32_t act_dtype, const std::vector<const KtqDenseWeight*>& ws,
                             KtqNtPrepBuf* pb, rad_buf x_buf, const KtqAq* aq_site,
                             const char* pre_in, double eps_in, double wadd_in,
                             rad_weight g_wt, rad_buf h_buf, bool allow_single) {
    switch (ws.size()) {
    case 1: return prep.declare(b, max_tok, K, act_dtype, { ws[0] }, pb, x_buf, aq_site, pre_in, eps_in, wadd_in, 0, g_wt, h_buf, allow_single);
    case 2: return prep.declare(b, max_tok, K, act_dtype, { ws[0], ws[1] }, pb, x_buf, aq_site, pre_in, eps_in, wadd_in, 0, g_wt, h_buf, allow_single);
    case 3: return prep.declare(b, max_tok, K, act_dtype, { ws[0], ws[1], ws[2] }, pb, x_buf, aq_site, pre_in, eps_in, wadd_in, 0, g_wt, h_buf, allow_single);
    case 4: return prep.declare(b, max_tok, K, act_dtype, { ws[0], ws[1], ws[2], ws[3] }, pb, x_buf, aq_site, pre_in, eps_in, wadd_in, 0, g_wt, h_buf, allow_single);
    case 5: return prep.declare(b, max_tok, K, act_dtype, { ws[0], ws[1], ws[2], ws[3], ws[4] }, pb, x_buf, aq_site, pre_in, eps_in, wadd_in, 0, g_wt, h_buf, allow_single);
    case 6: return prep.declare(b, max_tok, K, act_dtype, { ws[0], ws[1], ws[2], ws[3], ws[4], ws[5] }, pb, x_buf, aq_site, pre_in, eps_in, wadd_in, 0, g_wt, h_buf, allow_single);
    default: return RAD_OK;
    }
}

/* The fused norm writes both outputs of the unfused chain. The indexer can
 * still read the unrotated, rounded BF16 query while Q-B reads the codes. */
static rad_op query_norm_pair(RadBuilder* b, const Model& m, const Layer& L, int64_t rows,
                              rad_buf input, rad_buf output) {
    const auto q = m.qops.find(L.q_b);
    if (!m.fuse_qb || q == m.qops.end() || !q->second.rotated) return 0;
    const auto& p = q->second;
    return fused(b, "rmsnorm_had_quant_i8g",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.q_lora), RAD_F64("eps", m.c.eps),
                   RAD_INT("group", m.wgroup.at(L.wq_b)), RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0) },
                 { L.q_norm }, { input }, { p.q8, p.s8, output });
}

static void issue_query_norm(RadCtx* x, const Model& m, const Layer& L, int64_t rows,
                             rad_buf input, rad_buf output) {
    if (L.qb_aq.issue(x, rows)) return;
    if (L.qb_prep.issue(x, rows)) return;
    if (L.qb_f) {
        const auto& p = m.qops.at(L.q_b);
        RAD_ISSUE_N(x, L.qb_f, rows, brows(input, rows), RAD_NONE, RAD_W(L.q_norm),
                    bcol(p.q8, 0, p.K, rows), bcol(p.s8, 0, p.K / p.group, rows), brows(output, rows));
    } else {
        RAD_ISSUE_N(x, L.q_an, rows, brows(input, rows), RAD_W(L.q_norm), brows(output, rows));
    }
}

static void plan_query_pairs(Model& m) {
    if (!m.fuse_qb && !m.dedup_q) return;
    /* Only consecutive consumers of the same input share a pair. Pair identity
     * checks K, scale group, and rotation. */
    const auto share = [&](rad_op a, rad_op b) {
        if (!m.dedup_q || !a || !b) return false;
        const auto x = m.qops.find(a), y = m.qops.find(b);
        return x != m.qops.end() && y != m.qops.end() && x->second.q8 == y->second.q8 &&
               x->second.s8 == y->second.s8 && x->second.rotated == y->second.rotated;
    };
    for (auto& L : m.layers) {
        /* The compressor, Q-A and KV consume xn. The index projection issues
         * between query norm and Q-B, so its quantiser may overwrite the pair. */
        L.reuse_qa = L.src && L.r == 1 && share(L.c_gemm, L.q_a);
        L.reuse_kv = share(L.q_a, L.kv_g);
        if (L.i_score && m.qops.count(L.i_q)) {
            L.qb_f = 0;
            L.reuse_qb = share(L.i_q, L.q_b);
        }
    }
    rad_op previous = 0;
    for (auto& L : m.dsp.st) {
        /* Unlike the trunk, DSpark issues Q-B between Q-A and KV. All context
         * projections read a single, unchanged set of normalized tap rows. */
        const auto qb = m.qops.find(L.q_b);
        L.reuse_kv = share(L.q_a, L.kv_g) &&
                     (qb == m.qops.end() || m.qops.at(L.q_a).q8 != qb->second.q8);
        L.reuse_context = share(previous, L.d_kv);
        previous = L.d_kv;
    }
}
/* rmsnorm (x, w -> y) then rope_rows and roundtrip over y, as one op: one head of n columns. */
static rad_op norm_rope_rt(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                           int64_t block, const char* fmt, const char* scale, rad_buf x, rad_buf y,
                           rad_buf cs, rad_buf pos = 0) {
    return fused(b, "rmsnorm_rope_roundtrip",
                 { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_F64("eps", m.c.eps),
                   RAD_INT("n_head", 1), RAD_INT("head_dim", n), RAD_INT("rot", m.c.rope),
                   RAD_INT("off", n - m.c.rope), RAD_STR("mode", "gptj"), RAD_INT("inverse", 0),
                   RAD_INT("block", block), RAD_STR("format", fmt), RAD_STR("scale", scale),
                   RAD_STR("dtype", "bf16") },
                 { w }, { x, cs }, { y }, pos);
}
/* rope_rows then roundtrip over all heads * hd columns of x, in place, as one op. */
static rad_op rope_rt(RadBuilder* b, const Model& m, int64_t rows, int64_t heads, int64_t hd,
                      int inverse, int64_t block, const char* fmt, const char* scale, rad_buf x,
                      rad_buf cs, rad_buf pos = 0) {
    return fused(b, "rope_rows_roundtrip",
                 { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n_head", heads), RAD_INT("head_dim", hd),
                   RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                   RAD_INT("inverse", inverse), RAD_INT("block", block), RAD_STR("format", fmt),
                   RAD_STR("scale", scale), RAD_STR("dtype", "bf16") },
                 {}, { x, cs }, { x }, pos);
}
/* mhc_collapse (h, pre -> x) then rmsnorm (x, w -> y), as one op. */
static rad_op collapse_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, rad_buf h,
                            rad_buf pre, rad_buf x, rad_buf y) {
    const std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd),
                                       RAD_INT("hc", m.c.hc), RAD_F64("eps", m.c.eps),
                                       RAD_STR("dtype", "bf16") };
    return fused(b, "mhc_collapse_rmsnorm", ps, { w }, { h, pre }, { x, y });
}
/* mhc_post (in, h, post, comb -> out), mhc_collapse (out, pre -> x), rmsnorm (x, w -> y), as one
 * op. */
static rad_op post_collapse_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w,
                                 rad_buf in, rad_buf h, rad_buf post, rad_buf comb,
                                 rad_buf out, rad_buf pre, rad_buf x, rad_buf y) {
    const std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd),
                                       RAD_INT("hc", m.c.hc), RAD_F64("eps", m.c.eps),
                                       RAD_STR("dtype", "bf16") };
    return fused(b, "mhc_post_collapse_rmsnorm", ps, { w }, { in, h, post, comb, pre },
                 { out, x, y });
}

/* Optional fusion toggle: default ON (resolved via rad_decl_op_optional so absent kernel libraries
 * fall back cleanly with zero missing-op failures; set env to "0" to disable for A/B). */
static bool ds41_opt_on(const char* name) {
    const char* e = std::getenv(name);
    return !e || e[0] != '0';
}

/* RADIANCE_DS41_GQ (default on): the query's first projection and the window key's read the same normed row,
 * and at decode heights (up to kGqRows rows) one gemm_nt_ggml_pair launch computes both, each output with its
 * own linear's bytes. Declared beside the two linears via rad_decl_op_optional; set =0 to disable. */
static constexpr int64_t kGqRows = 48;
static bool gq_asked() { return ds41_opt_on("RADIANCE_DS41_GQ"); }
static rad_op linear_pair(RadBuilder* b, Model& m, int64_t rows, rad_weight wa, rad_weight wb, int64_t na,
                          int64_t nb, int64_t k, rad_buf x, rad_buf ya, rad_buf yb) {
    if (!gq_asked()) return 0;
    const auto ta = m.wty.find(wa), tb = m.wty.find(wb);
    if (ta == m.wty.end() || tb == m.wty.end() || std::strcmp(ta->second, tb->second) != 0) return 0;
    return fused(b, "gemm_nt_ggml_pair",
                 { RAD_RANGE("M", 1, std::min<int64_t>(rows, kGqRows)), RAD_INT("N", na), RAD_INT("N2", nb),
                   RAD_INT("K", k), RAD_STR("type", ta->second), RAD_STR("dtype", m.g.dtype) },
                 { wa, wb }, { x }, { ya, yb });
}

/* RADIANCE_DS41_K1 (default on): at decode heights, the window key's norm, rope and round trip run with its
 * kv_store as one rmsnorm_rope_roundtrip_kv_store launch (nothing reads kvn except kv_store on any layer).
 * Declared optionally beside the unfused path; set =0 to disable. */
static constexpr int64_t kK1Rows = 48;
static bool k1_asked() { return ds41_opt_on("RADIANCE_DS41_K1"); }
static rad_op norm_rope_rt_store(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                                 int64_t block, const char* fmt, const char* scale, int64_t block_size,
                                 rad_buf x, rad_buf cs) {
    if (!k1_asked()) return 0;
    return fused(b, "rmsnorm_rope_roundtrip_kv_store",
                 { RAD_RANGE("M", 1, std::min<int64_t>(rows, kK1Rows)), RAD_INT("n", n),
                   RAD_F64("eps", m.c.eps), RAD_INT("n_head", 1), RAD_INT("head_dim", n),
                   RAD_INT("rot", m.c.rope), RAD_INT("off", n - m.c.rope), RAD_STR("mode", "gptj"),
                   RAD_INT("inverse", 0), RAD_INT("block", block), RAD_STR("format", fmt),
                   RAD_STR("scale", scale), RAD_STR("dtype", "bf16"), RAD_INT("block_size", block_size),
                   RAD_STR("kv_dtype", "bf16") },
                 { w }, { x, cs }, {});
}
/* `aps` is attn_sparse_sink's parameter list, its M taken down to kK1Rows. */
static rad_op attn_rope_rt(RadBuilder* b, const Model& m, int64_t rows, std::vector<RadParam> aps,
                           int64_t hd, int64_t block, const char* fmt, const char* scale, rad_weight sinks,
                           rad_buf q, rad_buf sel, rad_buf o, rad_buf cs) {
    if (!k1_asked()) return 0;
    for (RadParam& p : aps)
        if (std::strcmp(p.key, "M") == 0) p = RAD_RANGE("M", 1, std::min<int64_t>(rows, kK1Rows));
    for (const RadParam& p : { RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                               RAD_INT("inverse", 1), RAD_INT("block", block), RAD_STR("format", fmt),
                               RAD_STR("scale_format", scale) })
        aps.push_back(p);
    if (sel)
        return fused(b, "attn_sparse_sink_rope_roundtrip", std::move(aps), { sinks }, { q, sel, cs }, { o });
    return fused(b, "attn_sparse_sink_rope_roundtrip", std::move(aps), { sinks }, { q, cs }, { o });
}

/* RADIANCE_DS41_SH_FIRST=<n>: issue the shared expert's down projection ahead of the routed KTQ down
 * GEMM for steps of [n, 64] rows (bit-identical: independent operands, lets sh_down overlap KTQ down). */
static int64_t sh_first_rows() {
    const char* e = std::getenv("RADIANCE_DS41_SH_FIRST");
    if (!e || !*e) return 0;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end != e && !*end && v >= 1 && v <= 64 ? (int64_t)v : 0;
}

/* Row cap of stock libr4d's ar_mhc_post_collapse_rmsnorm at three and four ranks (eight ranks
 * use libr4d_deepseek41 up to kAr8WideNormRowsKtq = 64). Declaration and the MoE handoff share
 * this bound, so steps wider than it keep the separate all_reduce. */
static constexpr int64_t kArPcnMaxRows = kArWideNormRowsKtq;
static_assert(kArWideNormRowsKtq <= 32,
              "stock libr4d rad_ar_entry.h caps 3/4-rank ar_mhc_post_collapse_rmsnorm at M <= 32");
static_assert(kAr8WideNormRowsKtq <= 64,
              "libr4d_deepseek41 caps 8-rank ar_mhc_post_collapse_rmsnorm at M <= 64");
static_assert(kArPcnMaxRows <= 32,
              "kArPcnMaxRows must stay <= 32 for stock 3/4-rank ar_mhc_post_collapse_rmsnorm");

/* Whether prefill shards the Engram host gather and H2D copy across ranks, then all-gathers the
 * device rows (default on at world > 1; RADIANCE_DS41_ENGRAM_SPLIT=0 restores replicated gather). */
static bool engram_split_on(const Geom& g) {
    if (g.world <= 1) return false;
    const char* e = std::getenv("RADIANCE_DS41_ENGRAM_SPLIT");
    return !e || e[0] != '0';
}

/* Whether prefill shards index_score, index_candidates and index_topk query rows across ranks and
 * all-gathers the selected indices (and candidate mask at the candidate layer). Requires every rank
 * to participate in attention (aw == world) so collectives stay paired (RADIANCE_DS41_IDX_SPLIT=0
 * restores replicated scoring). */
static bool idx_split_on(const Geom& g, int aw, bool zero) {
    if (g.world <= 1 || aw != g.world || zero) return false;
    const char* e = std::getenv("RADIANCE_DS41_IDX_SPLIT");
    return !e || e[0] != '0';
}

/* Whether prefill overlaps two-slice post-attention, FFN and next-layer dense GEMMs on lane 0 with
 * each slice's all-reduces on lane 1 (RADIANCE_DS41_OVERLAP=0 turns it off). Requires every rank
 * in attention (aw == world) and max_tok >= 1024 so both halves stay in the coded AR8 band. */
static bool overlap_on(const Geom& g, int aw, bool zero) {
    if (g.world <= 1 || aw != g.world || zero || g.max_tok < 1024) return false;
    const char* e = std::getenv("RADIANCE_DS41_OVERLAP");
    return !e || e[0] != '0';
}

/* Worlds where fused all-reduce + post + collapse runs: four always; three on the exact wire (tests
 * clear `ar_pcn3` for separate all-reduce); eight by default (`RADIANCE_DS41_AR8`, set `=0` to disable). */
static bool ar_pcn3 = true;
static bool ar_pcn_world(const Model& m) {
    if (m.g.world == 4) return true;
    if (m.g.world == 3) return ar_pcn3 && m.g.wire_exact;
    if (m.g.world != 8) return false;
    return ds41_opt_on("RADIANCE_DS41_AR8");
}

/* RADIANCE_DS41_AR8_TAIL=<n>: from n rows the eight-rank fused norm runs its two-shot tail instead of
 * the one-shot (`tail_min`). At eight rows the one-shot sends every peer the whole message, seven
 * times 80 KB a rank, the two-shot about 140 KB, over links of which three are PCIe x8. Each word is
 * folded over the same ascending ranks either way, so the bytes do not change. Unset or 0: the
 * one-shot at every height. */
static int64_t ar8_tail_rows() {
    const char* e = std::getenv("RADIANCE_DS41_AR8_TAIL");
    if (!e || !*e) return 0;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end && !*end && v > 0 ? (int64_t)v : 0;
}

/* The all_reduce fused into mhc_post_collapse_rmsnorm (`in` is read and written): wire 0 is the
 * exact sum, wire 6 the tiered int8 one (four ranks only). Zero where ar_pcn_world declines, or the
 * shape is outside the kernel's. The plain post_collapse_norm stays declared beside it and is what
 * runs when this one is not taken (ar_wide_norm_takes). */
static rad_op ar_post_collapse_norm(RadBuilder* b, const Model& m, int64_t rows, int wire,
                                    rad_weight w, rad_buf in, rad_buf h, rad_buf post, rad_buf comb,
                                    rad_buf out, rad_buf pre, rad_buf x, rad_buf y) {
    if (!ar_pcn_world(m) || rows < 1 || m.c.n_embd < 16 || m.c.n_embd > 16384 ||
        (m.c.n_embd % 16) != 0 || m.c.hc < 2 || m.c.hc > 8)
        return 0;
    if (wire == 6 && (m.g.world != 4 || m.g.wire_exact || m.c.n_embd < 128 ||
                      (m.c.n_embd % 32) != 0))
        return 0;
    if (wire == 0 && ar_wide_write_rows(m.g) < 1) return 0;
    const int64_t world_cap = (m.g.world == 8) ? std::min<int64_t>(ar_wide_norm_max_rows_ktq(m.g), 64)
                                               : std::min<int64_t>(ar_wide_norm_max_rows_ktq(m.g), 32);
    const int64_t ar_rows = std::min<int64_t>(rows, world_cap);
    if (ar_rows < 1) return 0;
    std::vector<RadParam> ps = { RAD_RANGE("M", 1, ar_rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                                 RAD_F64("eps", m.c.eps), RAD_INT("world_size", m.g.world),
                                 RAD_STR("dtype", "bf16"), RAD_INT("wire", wire) };
    /* libr4d_deepseek41 reads RADIANCE_DS41_AR8_TAIL directly from env to keep the stock op schema untouched. */
    return fused(b, "ar_mhc_post_collapse_rmsnorm", std::move(ps), { w }, { in, h, post, comb, pre },
                 { out, in, x, y });
}

/* RADIANCE_DS41_ATTN_PCN (default on): at eight ranks, the attention all-reduce runs as the prologue
 * of the FFN post + collapse + norm (`pcn_f`), saving one launch and one read of reduced rows.
 * Declared beside the pair under the MoE conditions (`RADIANCE_DS41_AR8`, `--tp-wire exact`, decode
 * or verify step); set `=0` to disable. */
static bool attn_pcn_asked() { return ds41_opt_on("RADIANCE_DS41_ATTN_PCN"); }

/* RADIANCE_DS41_ARGATHER (default on): at eight ranks the MoE block's gather runs as the prologue of the
 * next layer's ar_mhc_post_collapse_rmsnorm (ar_gather_mhc_post_collapse_rmsnorm), saving one launch and
 * one HBM round trip per layer. Declared optionally beside ar_pcn_a; set =0 to disable. */
static bool argather_asked() { return ds41_opt_on("RADIANCE_DS41_ARGATHER"); }
static rad_op ar_gather_post_collapse_norm(RadBuilder* b, const Model& m, const MoeQ& moe, int64_t rows,
                                           rad_weight w, rad_buf h, rad_buf post, rad_buf comb, rad_buf out,
                                           rad_buf pre, rad_buf x, rad_buf y) {
    if (!argather_asked() || m.g.world != 8 || moe.gather_inv || moe.op_combine || !moe.op_gather ||
        ar_wide_write_rows(m.g) < 1 || rows < 1 || m.c.n_embd < 16 || m.c.n_embd > 16384 ||
        (m.c.n_embd % 16) != 0 || m.c.hc < 2 || m.c.hc > 8 || moe.c.top_k < 1 || moe.c.top_k > 32)
        return 0;
    const MoeQ::Wire& mw = moe.w;
    const rad_buf in = mw.h.x;
    const int64_t world_cap = std::min<int64_t>(ar_wide_norm_max_rows_ktq(m.g), 64);
    const int64_t ar_rows = std::min<int64_t>(std::min<int64_t>(rows, world_cap), moe.c.rows);
    if (ar_rows < 1) return 0;
    const char* act = moe.gfold && !moe.c.shared_ungated ? "sigmoid" : "none";
    std::vector<RadParam> ps = { RAD_RANGE("M", 1, ar_rows), RAD_INT("n", m.c.n_embd),
                                 RAD_INT("hc", m.c.hc), RAD_F64("eps", m.c.eps),
                                 RAD_INT("top_k", moe.c.top_k), RAD_INT("world_size", m.g.world),
                                 RAD_STR("dtype", "bf16"), RAD_STR("act", act), RAD_INT("wire", 0) };
    if (ar8_tail_rows() > 0) ps.push_back(RAD_INT("tail_min", ar8_tail_rows()));
    if (moe.gfold)
        return fused(b, "ar_gather_mhc_post_collapse_rmsnorm", ps, { w },
                     { mw.edn, mw.ew, mw.sorted, mw.sout, mw.sgate, h, post, comb, pre }, { out, in, x, y });
    return fused(b, "ar_gather_mhc_post_collapse_rmsnorm", ps, { w },
                 { mw.edn, mw.ew, mw.sorted, h, post, comb, pre }, { out, in, x, y });
}

/* The shared expert is split by width, and a rank's K slice of its down projection must fall on
 * the encoding's block boundary along K: 256 columns for the GGUF k- and i-quant superblocks, 128 for
 * block fp8, 32 for legacy GGUF, 1 for bf16. A slice on a 256-column boundary is on every
 * one's. The even split is kept wherever each rank's share is whole 256-column blocks (and wherever
 * the width is no whole number of them, where the encoding decides at declare); otherwise
 * the width splits by whole blocks, the first nb % world ranks one block more. DeepSeek-V4.1-Flash's
 * 2304 columns are nine blocks: three ranks take three each, and four ranks 768/512/512/512 where
 * the even 576 would cut a superblock. Each rank computes its gate/up columns and K slice of down,
 * and the all-reduce sums the partials (MoeQ::Config::shared_lo). */
static constexpr int64_t kSharedBlock = 256;

static void shared_slice(int64_t n_ff, int world, int rank, int64_t* lo, int64_t* hi) {
    *lo = *hi = 0;
    if (world <= 1 || n_ff % kSharedBlock) return;
    if (n_ff % world == 0 && (n_ff / world) % kSharedBlock == 0) return;
    const int64_t nb = n_ff / kSharedBlock, base = nb / world, extra = nb % world;
    const int64_t b0 = rank * base + std::min<int64_t>(rank, extra);
    *lo = b0 * kSharedBlock;
    *hi = (b0 + base + (rank < extra ? 1 : 0)) * kSharedBlock;
}

/* RADIANCE_DS41_ETP=1 slices the routed KTQ experts by width instead of handing each rank n_expert / world whole
 * ones: every rank holds whole 128-column blocks of every expert and computes its share of every routed token, so
 * no rank waits on the experts its tokens happened to pick (MoeQKTQ declares the slices and rounding). A switch,
 * default off, so the two can be measured against each other; layers whose experts are not KTQ, and the DSpark
 * drafter's, stay whole on their rank (etp_layer).
 *
 * Expert e is in class e mod 4 (the _mod4 ops' rule), and class q's cut is the even split of the width in 128-column
 * blocks with this rank's place moved by q times the blocks left over, so each class's extra blocks go to the ranks
 * after the previous class's. DeepSeek-V4.1-Flash's 2304 columns are 18 blocks, two left over at eight ranks, which
 * class q gives ranks 2q and 2q + 1: every rank takes three blocks of one class and two of the others, nine per four
 * experts like every rank, where by parity the four left-over blocks of each pair of experts would fall on four of
 * the eight ranks. Every block still has one owner in each class. */
static bool etp_asked() {
    const char* e = std::getenv("RADIANCE_DS41_ETP");
    return e && e[0] == '1';
}

static int etp_slices(Model& m, const RadBuildCtx* ctx, int world) {
    const auto& c = m.c;
    m.etp = world > 1 && etp_asked();
    m.etp_layers = 0;
    if (!m.etp) return RAD_OK;
    if (ctx->expert_split && ctx->expert_split[0]) {
        fprintf(stderr, "radiance: deepseek41: RADIANCE_DS41_ETP gives every rank a slice of every expert, and "
                        "expert-split %s whole experts a rank; ask for one of them\n", ctx->expert_split);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t nb = c.n_ff / 128;
    if (c.n_ff % 128 || nb < world || c.n_expert % 4) {
        fprintf(stderr, "radiance: deepseek41: RADIANCE_DS41_ETP cuts every expert into 128-column blocks, at "
                        "least one a rank, over four classes of experts by number mod 4; %lld experts of %lld "
                        "columns over %d ranks are not that\n", (long long)c.n_expert, (long long)c.n_ff, world);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t extra = nb % world;
    for (int q = 0; q < 4; ++q)
        block_slice_128(c.n_ff, world, (int)(((ctx->rank - q * extra) % world + world) % world), &m.etp_lo[q],
                        &m.etp_hi[q]);
    return RAD_OK;
}

/* A layer's MoE config under RADIANCE_DS41_ETP, after MoeQ::probe read its format: KTQ experts take every
 * expert's class slice (etp_slices), any other format keeps this rank's whole experts. */
static void etp_layer(RadBuilder* b, Model& m, int l, MoeQ::Config* cfg) {
    if (!m.etp) return;
    if (!cfg->expert_ktqi) {
        rad_note(b, "layer %d: RADIANCE_DS41_ETP slices KTQ experts only; this layer's stay whole on their rank", l);
        return;
    }
    cfg->n_expert = m.c.n_expert;
    cfg->expert_base = 0;
    cfg->n_ff_exp = 0;
    cfg->n_ff_exp_full = m.c.n_ff;
    for (int q = 0; q < 4; ++q) {
        cfg->ff_lo4[q] = m.etp_lo[q];
        cfg->ff_hi4[q] = m.etp_hi[q];
        cfg->n_ff_exp = std::max(cfg->n_ff_exp, m.etp_hi[q] - m.etp_lo[q]);
    }
    ++m.etp_layers;
}

/* RADIANCE_DS41_E2=1 splits every Engram layer's engram_kv ((hc + 1) * n_embd rows) by output rows over the ranks:
 * rank r computes rows [r * N / world, (r + 1) * N / world) of the projection into `ekvp`, and a row-interleaved
 * all_gather lays the ranks' rows side by side in `ekv`, the model's row order, as one rank computing all of them
 * would. Bit for bit: gemm_nt_ggml over q8_0 blocks computes an output row with the same kernel and sum order at
 * any N -- the decode band's WMMA (r4d_ggml_wmma.hip) splits K over a block's waves alone, the prefill WMMA runs a
 * row's whole K in one block -- so only q8_0 is served, and a share must be whole 16-row tiles, the decode WMMA's
 * unit (a share it declines would run the multi-row kernel, chosen by N). A switch, default off, so the two can be
 * measured against each other. */
static bool e2_asked() {
    const char* e = std::getenv("RADIANCE_DS41_E2");
    return e && e[0] == '1';
}

static int e2_rows(Model& m) {
    const auto& c = m.c;
    const auto& g = m.g;
    m.e2 = g.world > 1 && !c.ple.empty() && e2_asked();
    if (!m.e2) return RAD_OK;
    const int64_t n = (c.hc + 1) * c.n_embd;
    if (n % g.world || (n / g.world) % 16) {
        fprintf(stderr, "radiance: deepseek41: RADIANCE_DS41_E2 gives every rank whole 16-row tiles of engram_kv; "
                        "its %lld rows over %d ranks are not that\n", (long long)n, g.world);
        return RAD_E_UNSUPPORTED;
    }
    m.e2_lo = g.rank * (n / g.world);
    m.e2_hi = m.e2_lo + n / g.world;
    return RAD_OK;
}

static int geometry(Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const auto& c = m.c;
    g.n_layer = c.n_layer;
    g.n_embd = c.n_embd;
    g.head_dim = c.head_dim;
    const int world = ctx->world_size ? ctx->world_size : 1;
    g.world = world;
    g.rank = ctx->rank;
    /* The attention world: the largest d <= world that divides both the output groups and the
     * heads; the ranks past it are attention-zero (Geom::attn_world). There is one latent KV head,
     * so geom_from's KV-head rule does not apply: three ranks attend on two, four on four. */
    int aw = 1;
    for (int d = world; d >= 1; --d)
        if (c.o_groups % d == 0 && c.n_head % d == 0) {
            aw = d;
            break;
        }
    g.attn_world = aw;
    g.attn_zero = ctx->rank >= aw;
    g.attn_rank = g.attn_zero ? aw - 1 : ctx->rank;
    m.aw = aw;
    m.ar = g.attn_rank;
    m.zero = g.attn_zero;
    m.gr = c.o_groups / aw;
    g.n_head_all = c.n_head;
    g.n_head = c.n_head / aw;
    g.n_head_kv = g.n_head_kv_all = 1;
    /* Routed experts are expert-parallel: each rank holds n_expert / world whole experts, an even
     * count (the grouped GEMM takes two parity tables), and the router stays replicated. Whole
     * experts are what the bf16 and quantised expert paths both serve, at any world (an expert's
     * width split into whole quant blocks holds at three ranks but not at four); KTQ experts are
     * sliced by width instead under RADIANCE_DS41_ETP (etp_slices). The shared expert is split by
     * width. */
    int64_t sh_lo = 0, sh_hi = 0;
    shared_slice(c.n_ff, world, ctx->rank, &sh_lo, &sh_hi);
    /* The routed experts a rank holds: n_expert / world each, or the expert-split list
     * (RadBuildCtx::expert_split, rad_expert_split.h). Even counts: the grouped GEMM takes two
     * tables by parity. */
    const int etp_rc = etp_slices(m, ctx, world);
    if (etp_rc != RAD_OK) return etp_rc;
    bool split_given = false;
    if (!rad_expert_split(c.n_expert, world, ctx->rank, 2, ctx->expert_split, &m.ne_rank, &m.ne_base,
                          &split_given)) {
        if (split_given)
            fprintf(stderr, "radiance: deepseek41: expert-split %s does not split %lld experts over "
                            "%d ranks (one even count a rank, comma-separated, summing to the model's)\n",
                    ctx->expert_split, (long long)c.n_expert, world);
        else
            fprintf(stderr, "radiance: deepseek41: %lld experts do not split over %d ranks (an even count of "
                            "whole experts each)\n", (long long)c.n_expert, world);
        return RAD_E_UNSUPPORTED;
    }
    if (sh_hi == 0 && c.n_ff % world) {
        fprintf(stderr, "radiance: deepseek41: the shared expert's width %lld does not split over %d ranks\n",
                (long long)c.n_ff, world);
        return RAD_E_UNSUPPORTED;
    }
    m.custom_split = split_given;
    const char* rates = std::getenv("RADIANCE_DS41_EXPERT_RATES");
    const char* order = std::getenv("RADIANCE_DS41_EXPERT_ORDER");
    if ((!rates || !std::strcmp(rates, "1")) && order && *order) {
        /* 1214 cook matrix: one int32 permutation per trunk layer, validated before declare. */
        if (c.n_layer != 40 || c.n_expert != 384 || split_given || m.etp)
            return RAD_E_UNSUPPORTED;
        std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(order, "rb"), std::fclose);
        if (!file) return RAD_E_IO;
        uint8_t row[384 * 4];
        for (int l = 0; l < 40; ++l) {
            if (std::fread(row, 1, sizeof row, file.get()) != sizeof row) return RAD_E_IO;
            bool seen[384]{};
            for (int i = 0; i < 384; ++i) {
                const uint8_t* q = row + 4 * i;
                const int id = q[0] + 256 * q[1];
                if (q[2] || q[3] || id >= 384 || seen[id]) return RAD_E_FORMAT;
                seen[id] = true;
                m.trunk_order.push_back(id);
            }
        }
        if (std::fgetc(file.get()) != EOF || std::ferror(file.get())) return RAD_E_FORMAT;
    }
    g.n_ff_all = c.n_ff;
    /* This rank's width of the shared expert (its buffers and the MoE block's n_ff_shared). */
    g.n_ff = sh_hi ? sh_hi - sh_lo : c.n_ff / world;
    m.sh_lo = sh_lo;
    m.sh_hi = sh_hi;
    g.n_vocab_all = c.n_vocab;
    g.n_vocab = shard_extent(c.n_vocab, world, ctx->rank);
    g.vocab_off = shard_begin(c.n_vocab, world, ctx->rank);
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = (float)c.eps;
    g.theta = (float)c.theta;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.w_bf16 = true;
    /* The all-reduce wire is exact unless --tp-wire wht6 asks for the lossy one (libr4d has the
     * tiered-int8 two-shot at three and four ranks and the rotated 6-bit at two, for bf16 messages
     * from --tp-wire-min-kb up, which here are the prefill chunks'). A world or a message libr4d has
     * no lossy row for stops the start by name. */
    g.wire_exact = ctx->tp_wire_lossy ? 0 : 1;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 ? RAD_E_INVAL : RAD_OK;
}

/* index_candidates' keep words a row (docs/OPS.md): a bit a block of `block` positions. */
static int64_t keep_words(int64_t width, int64_t block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

/* The indexer's score plane is a row's score of every compressed position, [rows, cmax] f32 with
 * cmax = max_ctx / (the smallest ratio) + 1: at ratio 1, 8192-row chunks and 256k of context a
 * whole step's plane would be 8 GiB, and the candidates' mask (live from the candidate layer to the
 * last that reads it) as much again. So a step is scored in runs of rows into one plane of at most
 * kScorePlane bytes (but never fewer than kScoreRunMin rows), each run selected from before the next
 * overwrites it, and the mask is a bit a block (index_candidates).
 *
 * A step of T rows takes n = ceil(T / irows) runs of R = ceil(T / n) rows. Rows are independent,
 * so every run is the unsplit op's rows bit for bit, provided each run is scored by the kernel the
 * whole step would have taken: kernels pick their form by the pass height (libr4d's index_score
 * runs WMMA above 48 rows, a different dot order from the decode form's), and a run of a split
 * step is over irows / 2 >= 128 rows, as tall as any form's threshold. A step of at most irows
 * rows is one run, the unsplit op. */
static constexpr int64_t kScorePlane = 256ll << 20;
static constexpr int64_t kScoreRunMin = 256;
static void index_runs(Model& m, const Model* real = nullptr) {
    const auto& g = m.g;
    const auto& c = m.c;
    m.irows = std::min(g.max_tok, std::max(kScoreRunMin, kScorePlane / (4 * m.cmax)));
    if (real) m.irows = std::min(m.irows, real->irows);
    m.iparts = (g.max_tok + m.irows - 1) / m.irows;
    m.kwords = 0;
    if (c.cand >= 0 && c.cand < c.n_layer && c.cand_block > 0 && c.ratio[(size_t)c.cand] > 0)
        m.kwords = keep_words(g.max_ctx / c.ratio[(size_t)c.cand] + 1, c.cand_block);
    m.idx_split = real ? real->idx_split
                       : (idx_split_on(g, m.aw, m.zero) && c.itopk > 0 && ((c.itopk * 4) % 16 == 0));
    if (m.idx_split) {
        /* Pad kwords to whole 16-byte words (4 i32s) so all_gather satisfies 16-byte alignment. */
        if (m.kwords > 0) m.kwords = (m.kwords + 3) & ~3LL;
        const int64_t per_rank = (g.max_tok + g.world - 1) / g.world;
        const int64_t k_max = (per_rank + m.irows - 1) / m.irows;
        const int64_t np_max = g.world * k_max;
        m.idx_slice_max = per_rank + k_max;
        m.idx_rows_pad = m.idx_slice_max * g.world;
        if (np_max > m.iparts) m.iparts = np_max;
    } else {
        m.idx_slice_max = 0;
        m.idx_rows_pad = g.max_tok;
    }
    if (real) {
        m.iparts = real->iparts;
        if (m.idx_split) {
            m.idx_slice_max = std::min(m.idx_slice_max, real->idx_slice_max);
            m.idx_rows_pad = std::min(m.idx_rows_pad, real->idx_rows_pad);
        }
    }
}

/* MoE decode launch toggles (same numerics):
 *   RADIANCE_DS41_RTAB     (default off) writes routing counts directly to `rad_route_table` per layer.
 *   RADIANCE_DS41_NOFILL   (default off) fills the shared arm's ones plane once per step instead of
 *                          per layer (`MoeQ::Config::shared_one_external`); skipped when ROUTER1 fills it.
 *   RADIANCE_DS41_ROUTER1  (default on, set `=0` to disable) fuses `sqrt(softplus)` selection, sort, and
 *                          ones fill into `router_scored_topk_scatter` up to `kRouter1Rows` rows. */
static bool ds41_switch(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1';
}
static bool engram_1tok_split = true;
static constexpr int64_t kRouter1Rows = 64;

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t T = g.max_tok, D = c.n_embd, W = m.work;
    const int64_t HN = c.hc * D, HD = g.n_head * c.head_dim;
    auto bf = [&](const char* n, std::initializer_list<int64_t> s) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, s);
    };
    m.h0 = bf("streams", { T, HN });
    m.h1 = bf("streams_next", { T, HN });
    m.xcol = bf("collapsed", { T, D });
    m.xn = bf("normed", { T, D });
    m.pre_a = decl_b(b, nm.f("pre_attn"), RAD_F32, { T, c.hc });
    m.pre_f = decl_b(b, nm.f("pre_ffn"), RAD_F32, { T, c.hc });
    m.post = decl_b(b, nm.f("post"), RAD_F32, { T, c.hc });
    m.comb = decl_b(b, nm.f("comb"), RAD_F32, { T, c.hc * c.hc });
    m.qr = bf("q_lora", { T, c.q_lora });
    m.qrn = bf("q_lora_normed", { T, c.q_lora });
    m.q = bf("q", { T, HD });
    m.kv = bf("window_kv", { T, c.head_dim });
    m.kvn = bf("window_kv_normed", { T, c.head_dim });
    m.o = bf("attn_o", { T, HD });
    m.oa = bf("attn_o_lora", { T, m.gr * c.o_rank });
    m.attn_out = bf("attn_out", { T, D });
    m.kvs = decl_b(b, nm.f("comp_kv_score"), RAD_F32, { T, 2 * c.head_dim });
    m.stage = decl_b(b, nm.f("comp_stage"), RAD_F32, { 2 * W, 2 * c.head_dim });
    m.page = decl_b(b, nm.f("comp_page"), RAD_I32, { W });
    m.bpos = decl_b(b, nm.f("comp_bpos"), RAD_I32, { W });
    m.nc = decl_b(b, nm.f("comp_nc"), RAD_I32, { g.max_seqs });
    const int64_t LR = std::max(T, W);
    m.pooled = bf("comp_pooled", { LR, c.head_dim });
    m.lat = bf("comp_latent", { LR, c.head_dim });
    m.latn = bf("comp_latent_normed", { LR, c.head_dim });
    m.ik = bf("index_k", { LR, c.idim });
    m.ikn = bf("index_k_normed", { LR, c.idim });
    m.iq = bf("index_q", { T, c.ih * c.idim });
    m.iw = bf("index_w", { T, c.ih });
    m.score = decl_b(b, nm.f("index_score"), RAD_F32, { m.irows, m.cmax });
    if (m.kwords > 0) {
        m.keep = decl_b(b, nm.f("index_keep"), RAD_I32, { m.idx_rows_pad, m.kwords });
        if (m.idx_split)
            m.keep_s = decl_b(b, nm.f("index_keep_rank"), RAD_I32, { m.idx_slice_max, m.kwords });
    }
    m.sel = decl_b(b, nm.f("index_sel"), RAD_I32, { m.idx_rows_pad, c.itopk });
    if (m.idx_split)
        m.sel_s = decl_b(b, nm.f("index_sel_rank"), RAD_I32, { m.idx_slice_max, c.itopk });
    /* Attention-zero ranks never read either rotary table, including in DSpark. */
    if (!m.zero) {
        m.cs_a = decl_b(b, nm.f("rope_window"), RAD_F32, { g.max_ctx, c.rope }, RAD_BUF_PERSIST);
        m.cs_b = decl_b(b, nm.f("rope_compressed"), RAD_F32, { g.max_ctx, c.rope }, RAD_BUF_PERSIST);
    }
    if (!c.ple.empty()) {
        const int64_t ew = c.ple_heads * c.ple_dim;
        m.e_split = engram_split_on(g) && ((ew * 2) % 16 == 0);
        m.e_slice_max = m.e_split ? (T + g.world - 1) / g.world : 0;
        m.e_rows_pad = m.e_split ? m.e_slice_max * g.world : T;
        m.ctok = decl_b(b, nm.f("engram_tokens"), RAD_I32, { T });
        /* The gathered rows are host domain, as rad_block_ple.h's: a host gather (the table on the
         * disk or RAM tier) whose operands are all host-arena buffers joins on the last device op
         * that touched the host arena, where a device-domain operand drains the stream
         * (core/runtime/issue.cpp). A cast copies them onto the card for the GEMM, which reads
         * each row band once per column block. */
        const int ple_dom = m.ple_host.eblock_device() ? RAD_DOMAIN_DEVICE : RAD_DOMAIN_HOST;
        m.emb = decl_b(b, nm.f("engram_rows"), RAD_BF16, { T, ew },
                       RAD_BUF_TRANSIENT, ple_dom);
        m.embd = bf("engram_rows_dev", { m.e_rows_pad, ew });
        if (m.e_split) m.embd_s = bf("engram_rows_dev_rank", { m.e_slice_max, ew });
        const int64_t E = (c.hc + 1) * D, R = g.world;
        m.e_cols = m.e_n = 0;
        if (!m.e2 && engram_1tok_split && R > 1) {
            const int64_t cols = E % R == 0 && (E / R * 2) % 16 == 0
                                     ? E / R
                                     : ((E + R - 1) / R + 15) / 16 * 16;
            if (E - (R - 1) * cols > 0) {
                m.e_cols = cols;
                m.e_n = std::min(cols, E - g.rank * cols);
            }
        }
        m.ekv = bf("engram_kv", { T, m.e_cols ? R * m.e_cols : E });
        if (m.e2) m.ekvp = bf("engram_kv_rank", { T, m.e2_hi - m.e2_lo });
        else if (m.e_cols) m.ekv_part = bf("engram_kv_part", { 1, m.e_cols });
    }
    /* The routed FFN's wires (rad_block_moe_q.h), bf16 throughout. */
    /* bf16 linears: each ActQ carries only its activation (`x`); the plugin norms the FFN input
     * itself (MoeQ's external-input form) and the block leaves its delta in `act.x`. */
    m.act.x = bf("ffn_normed", { T, D });
    m.act.group = RAD_SCALE_GROUP;
    m.act.q = decl_b(b, nm.f("ffn_normed_q"), RAD_F8E4M3, { T, D });
    m.act.s = decl_b(b, nm.f("ffn_normed_s"), RAD_F32, { T, D / RAD_SCALE_GROUP });
    auto& mw = m.mw;
    mw.x = m.xcol;
    mw.h = m.act;
    mw.logits = decl_b(b, nm.f("router_logits"), RAD_F32, { T, c.n_expert });
    mw.ids = decl_b(b, nm.f("expert_ids"), RAD_I32, { T, c.top_k });
    mw.ew = decl_b(b, nm.f("expert_weights"), RAD_F32, { T, c.top_k });
    mw.eoff = decl_b(b, nm.f("expert_offsets"), RAD_I32, { c.n_expert + 1 });
    if (ds41_switch("RADIANCE_DS41_RTAB")) {
        /* A row a reporting layer, the trunk's and the drafter's stages, at the model's expert count:
         * the core's pitch whatever share of the experts this rank sorts. PERSIST, since no declared
         * op reads the counts. */
        const int64_t rows = c.n_layer + (m.dsp.on ? m.dsp.n_stage : 0);
        mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { rows, c.n_expert }, RAD_BUF_PERSIST);
        if (!mw.ecnt) return RAD_E_INVAL;
        DS_TRY(rad_route_table(b, mw.ecnt));
        mw.ecnt_pitch = c.n_expert;
    } else if ((m.trim & kTrimRouteTable) && !m.dsp.on) {
        /* The model's routing table (rad_route_table): each layer's router writes its own row at
         * the model's expert count, so its report copies nothing. Not with the drafter, whose
         * stages report as layers past the trunk from a wire of their own. */
        mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { c.n_layer, c.n_expert },
                         RAD_BUF_PERSIST);
        DS_TRY(rad_route_table(b, mw.ecnt));
        mw.ecnt_pitch = c.n_expert;
    } else {
        /* Persistent, not transient: the routing counts are what the file stager reads at each routed
         * layer's first expert op (Ctx::route_counts_device), and a transient buffer moves with the
         * arena level and shares its bytes by liveness (no declared op reads it after the experts), so
         * the core refuses it and the stager reads every routed layer's file-tier experts whole on
         * every step -- on DeepSeek-V4.1 IQ3_XXS at tp 2 the whole 48.7 GiB a rank on disk per decode
         * step instead of the experts the step routes. One buffer every layer's router rewrites, read
         * at each layer's trigger in stream order, as glm5next shares its own. */
        mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { c.n_expert }, RAD_BUF_PERSIST);
    }
    mw.sorted = decl_b(b, nm.f("expert_sorted"), RAD_I32, { T * c.top_k });
    mw.egu = bf("expert_gate_up", { T * c.top_k, 2 * c.n_ff });
    mw.eff.x = bf("expert_ff", { T * c.top_k, c.n_ff });
    mw.eff.group = RAD_SCALE_GROUP;
    mw.eff.q = decl_b(b, nm.f("expert_ff_q"), RAD_F8E4M3, { T * c.top_k, c.n_ff });
    mw.eff.s = decl_b(b, nm.f("expert_ff_s"), RAD_F32, { T * c.top_k, c.n_ff / RAD_SCALE_GROUP });
    mw.edn = bf("expert_down", { T * c.top_k, D });
    /* the shared expert: this rank's width; none where its slice is empty (shared_slice) */
    if (g.n_ff > 0) {
        mw.sgu = bf("shared_gate_up", { T, 2 * g.n_ff });
        mw.sff.x = bf("shared_ff", { T, g.n_ff });
    }
    mw.sout = bf("shared_out", { T, D });
    mw.sgate = bf("shared_one", { T, 1 });
    if (g.n_ff > 0 && (ds41_switch("RADIANCE_DS41_NOFILL") || (m.trim & kTrimOnes))) {
        m.shared_one = op(b, "fill",
                          { RAD_RANGE("M", 1, T), RAD_INT("n", 1), RAD_STR("dtype", "bf16"),
                            RAD_F64("value", 1.0) },
                          {}, {}, { mw.sgate });
        if (!m.shared_one) return RAD_E_INVAL;
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, D }, RAD_BUF_PERSIST);
    m.logit_input = bf("logit_input", { g.max_logit_rows, D });
    const int64_t lcols = m.head_vocab > 0 ? m.head_vocab : g.n_vocab;
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, lcols });
    return rad_declare_logits(b, m.logits);
}

/* The caches. The window holds the whole rotated latent per slot (K then V halves); a compressed or
 * index group holds one entry a block of `ratio` slots (entry_store fixes the block size); the
 * compressor's tail is a per-sequence ring of r + max_spec f32 rows. Declared identically on every
 * rank (an attention-zero rank zeroes them). */
static rad_kvgroup win_group(RadBuilder* b, Model& m) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_WINDOW;
    d.dtype = RAD_BF16;
    d.window = m.c.window + m.g.max_spec;
    d.n_head_kv = 1;
    d.head_dim = m.c.head_dim / 2;
    return rad_decl_kv_group(b, m.nm.f("kv_window"), &d);
}
static rad_kvgroup tail_group(RadBuilder* b, Model& m, int64_t r) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_LINEAR;
    d.dtype = RAD_F32;
    d.n_head_kv = 1;
    d.state_dim[0] = r + m.g.max_spec;
    d.state_dim[1] = 2 * m.c.head_dim;
    return rad_decl_kv_group(b, m.nm.f("kv_comp_tail_r%lld", (long long)r), &d);
}
/* An entry format `kvf` (rad_kv_fp8.h) for a group of n values one entry a block of r slots: kvf
 * when its bytes fill the r slots' K and V halves evenly, else 0 (bf16). */
static int kv_fmt(int kvf, int64_t n, int64_t r) {
    if (kvf <= 0 || r < 1) return 0;
    const int64_t e = rad_kvf_bytes(kvf, n);
    return e % (2 * r) == 0 ? kvf : 0;
}
static const char* kv_fmt_name(int kvf) {
    return kvf == RAD_KVF_E4M3_E4M3_16 ? "e4m3_e4m3_16" : (kvf == RAD_KVF_E4M3_UE8M0_32 ? "e4m3_ue8m0_32" : nullptr);
}
/* A compressed or index group: bf16 rows of n values, or (kvf) E4M3 rows of the entry's bytes. */
static rad_kvgroup full_group(RadBuilder* b, Model& m, const char* fmt, int64_t n, int64_t r, int kvf) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    d.dtype = kvf ? RAD_F8E4M3 : RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = (kvf ? rad_kvf_bytes(kvf, n) : n) / r / 2;
    return rad_decl_kv_group(b, m.nm.f(fmt, (long long)r), &d);
}

/* The routed FFN's checkpoint tensors at (absolute) layer `l`: a GGUF's stacks (ffn_gate_exps,
 * ffn_up_exps, ffn_down_exps, each [n_expert, ...]), or the release's experts one by one
 * (`<layer>.ffn.experts.<e>.w1/w3/w2`, gate/up/down as model.py's Expert names them). */
static void moe_names(Model& m, int l, MoeQ::Src* s) {
    auto& nm = m.nm;
    s->router = ckpt_name(nm.f("blk.%d.ffn_gate_inp.weight", l));
    s->router_bias = ckpt_name(nm.f("blk.%d.exp_probs_b.bias", l));
    s->router_bias_vl = !m.vl ? nullptr
        : m.release ? (l < m.c.n_layer ? nm.ckpt("layers.%d.ffn.gate.bias_vl", l)
                                       : nm.ckpt("mtp.%d.ffn.gate.bias_vl", l - (int)m.c.n_layer))
                    : ckpt_name(nm.f("blk.%d.exp_probs_b_vl.bias", l));
    s->shared_mlp_gate = ckpt_name(nm.f("blk.%d.ffn_gate_shexp.weight", l));
    s->shared_mlp_up = ckpt_name(nm.f("blk.%d.ffn_up_shexp.weight", l));
    s->shared_mlp_down = ckpt_name(nm.f("blk.%d.ffn_down_shexp.weight", l));
    if (m.release) {
        s->experts = l < m.c.n_layer ? nm.ckpt("layers.%d.ffn.experts", l)
                                     : nm.ckpt("mtp.%d.ffn.experts", l - (int)m.c.n_layer);
        s->expert_gate = "w1";
        s->expert_up = "w3";
        s->expert_down = "w2";
        return;
    }
    s->experts_gate = nm.f("blk.%d.ffn_gate_exps.weight", l);
    s->experts_up = nm.f("blk.%d.ffn_up_exps.weight", l);
    s->experts_down = nm.f("blk.%d.ffn_down_exps.weight", l);
}

static int64_t shared_w8h_group(RadBuilder* b, const char* stacked, const char* src) {
    RadEncoding enc{};
    int64_t sh[RAD_MAX_RANK]{};
    uint32_t rank = 0;
    if (stacked && rad_weight_encoding(b, stacked, &enc, sh, &rank) == RAD_OK)
        return rad::arch::linear_w8h_group(enc);
    if (src && rad_weight_encoding(b, src, &enc, sh, &rank) == RAD_OK)
        return rad::arch::linear_w8h_group(enc);
    return RAD_SCALE_GROUP;
}

static bool shared_is_i8(RadBuilder* b, const char* stacked, const char* s0, bool q_active) {
    RadEncoding enc{};
    if (!weight_enc(b, stacked, &enc) && (!s0 || !weight_enc(b, s0, &enc))) return false;
    if (ktqi_encoding_is(&enc)) return false;
    if (!q_active && rad::ktq::ktq_i8_encoding(enc)) return false;
    return linear_is_w8(enc) || linear_is_w8h(enc) || linear_is_wnh(enc);
}

static int expert_labels(RadBuilder* b, Names& nm, int l, Layer& L, MoeQ::Config& cfg,
                         int world, bool draft) {
    std::vector<int> rate;
    const int64_t n = cfg.n_expert_all;
    DS_TRY(MoeQ::rate_groups(b, nm, l, n, &rate));
    if (*std::max_element(rate.begin(), rate.end()) == 0) return RAD_OK;
    auto& ids = L.expert_order;
    ids.resize((size_t)n);
    for (int64_t i = 0; i < n; ++i) ids[(size_t)i] = (int32_t)i;
    std::map<int, std::vector<int32_t>> groups;
    for (auto id : ids) groups[rate[(size_t)id]].push_back(id);
    bool deal = !draft && n % world == 0;
    for (const auto& group : groups)
        if (group.second.size() % (size_t)(2 * world)) deal = false;
    if (deal) {
        auto dst = ids.begin();
        for (int rank = 0; rank < world; ++rank)
            for (const auto& group : groups) {
                const size_t len = group.second.size() / (size_t)world;
                const auto first = group.second.begin() + (size_t)rank * len;
                dst = std::copy_n(first, len, dst);
            }
    } else {
        const int64_t per = (n / world) & ~int64_t(1);
        int64_t start = 0;
        for (int rank = 0; rank < world; ++rank) {
            const int64_t len = draft ? per + (rank * 2 < n - per * world ? 2 : 0) : n / world;
            std::stable_sort(ids.begin() + start, ids.begin() + start + len,
                             [&](int32_t i, int32_t j) { return rate[(size_t)i] < rate[(size_t)j]; });
            start += len;
        }
    }
    cfg.expert_ids = ids.data() + cfg.expert_base;
    cfg.probed_expert = cfg.expert_ids[0];
    return RAD_OK;
}

static int moe_iqr_pairs(RadBuilder* b, Model& m, MoeQ::Wire& w, const char* prefix,
                         int64_t rows, int64_t top_k) {
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t D = c.n_embd;
    const bool dsp = prefix && prefix[0] != '\0';
    rad_buf& in_q8 = dsp ? m.dsp.moe_in_q8 : m.moe_in_q8;
    rad_buf& in_s8 = dsp ? m.dsp.moe_in_s8 : m.moe_in_s8;
    rad_buf& ff_q8 = dsp ? m.dsp.moe_ff_q8 : m.moe_ff_q8;
    rad_buf& ff_s8 = dsp ? m.dsp.moe_ff_s8 : m.moe_ff_s8;
    if (!in_q8) {
        in_q8 = decl_b(b, nm.f("%smoe_in_q8", prefix), RAD_I8, { rows, D });
        in_s8 = decl_b(b, nm.f("%smoe_in_s8", prefix), RAD_F32, { rows, scale_groups(D) });
        ff_q8 = decl_b(b, nm.f("%smoe_ff_q8", prefix), RAD_I8, { rows * top_k, c.n_ff });
        ff_s8 = decl_b(b, nm.f("%smoe_ff_s8", prefix), RAD_F32, { rows * top_k, scale_groups(c.n_ff) });
    }
    if (!in_q8 || !in_s8 || !ff_q8 || !ff_s8) return RAD_E_INVAL;
    w.hr.g8 = RAD_SCALE_GROUP;
    w.hr.q8 = in_q8;
    w.hr.s8 = in_s8;
    w.hr.q8_fed = w.hr.q8_rot = true;
    w.eff.g8 = RAD_SCALE_GROUP;
    w.eff.q8 = ff_q8;
    w.eff.s8 = ff_s8;
    w.eff.q8_fed = w.eff.q8_rot = true;
    return RAD_OK;
}

static int declare_experts(RadBuilder* b, Model& m, Layer& L, int l, MoeQ::Src& src,
                           MoeQ::Wire& w, bool draft) {
    auto& cfg = src.cfg;
    auto& nm = m.nm;
    const auto& g = m.g;
    const int64_t rows = cfg.rows;
    const char* opt = std::getenv("RADIANCE_DS41_EXPERT_RATES");
    bool enabled = opt && !std::strcmp(opt, "1");
    if (!opt && !cfg.calib && (draft || (!m.custom_split && !m.etp))) {
        RadEncoding enc{};
        if (weight_enc(b, nm.f("blk.%d.ffn_gate_up_exps.0.weight", l), &enc)) {
            const auto* codes = rad_enc_plane(&enc, "codes");
            enabled = ktqi_encoding_is(&enc) || rad_enc_is(&enc, "trellis") ||
                      (rad_enc_is(&enc, "affine") && codes &&
                       (codes->dtype == RAD_FP4E2M1 || codes->dtype == RAD_I8));
        }
        if (!draft && !m.trunk_order.empty()) enabled = true;
    }
    cfg.allow_mxfp4 = 1;
    if (enabled) {
        if (!draft && (m.custom_split || m.etp)) return RAD_E_UNSUPPORTED;
        if (cfg.calib) return RAD_E_UNSUPPORTED;
        if (!draft && !m.trunk_order.empty()) {
            const auto first = m.trunk_order.begin() + (ptrdiff_t)l * cfg.n_expert_all;
            L.expert_order.assign(first, first + cfg.n_expert_all);
            cfg.expert_ids = L.expert_order.data() + cfg.expert_base;
            cfg.probed_expert = cfg.expert_ids[0];
        } else {
            DS_TRY(expert_labels(b, nm, l, L, cfg, g.world, draft));
        }
    }
    DS_TRY(MoeQ::probe(b, nm, l, src, &cfg));
    w.h.g8 = shared_w8h_group(b, nm.f("blk.%d.ffn_gate_up_shexp.weight", l), src.shared_mlp_gate);
    w.sff.g8 = shared_w8h_group(b, nm.f("blk.%d.ffn_down_shexp.weight", l), src.shared_mlp_down);
    if (cfg.expert_mx) {
        L.norm_fq = decl_quant_act(b, "quant_act_fp8", rows, g.n_embd, (int)RAD_SCALE_GROUP, w.h.x,
                                   w.h.q, w.h.s);
        if (!L.norm_fq) return RAD_E_UNSUPPORTED;
    } else {
        /* Non-MXFP4 layers read BF16 activations; clearing FP8 handles lets MoeQKTQ route
         * IQ8R/IQR shared gate_up projections through KtqI8In at the weight's own group size. */
        w.h.q = 0;
        w.h.s = 0;
    }
    const char* prefix = draft ? "dspark_" : "";
    if ((cfg.expert_iqr || cfg.expert_i8) && !w.eff.q8)
        DS_TRY(moe_iqr_pairs(b, m, w, prefix, rows, cfg.top_k));
    if (g.n_ff > 0) {
        rad_buf& sh_in_q8 = draft ? m.dsp.sh_in_q8 : m.sh_in_q8;
        rad_buf& sh_in_s8 = draft ? m.dsp.sh_in_s8 : m.sh_in_s8;
        rad_buf& sh_ff_q8 = draft ? m.dsp.sh_iqr_q8 : m.sh_iqr_q8;
        rad_buf& sh_ff_s8 = draft ? m.dsp.sh_iqr_s8 : m.sh_iqr_s8;
        if (shared_is_i8(b, nm.f("blk.%d.ffn_gate_up_shexp.weight", l), src.shared_mlp_gate,
                         cfg.expert_mx != 0)) {
            if (!sh_in_q8) {
                sh_in_q8 = decl_b(b, nm.f("%sshared_in_q8", prefix), RAD_I8, { rows, g.n_embd });
                sh_in_s8 = decl_b(b, nm.f("%sshared_in_s8", prefix), RAD_F32,
                                  { rows, scale_groups(g.n_embd) });
            }
            if (!sh_in_q8 || !sh_in_s8) return RAD_E_INVAL;
            w.h.q8 = sh_in_q8;
            w.h.s8 = sh_in_s8;
        }
        if (shared_is_i8(b, nm.f("blk.%d.ffn_down_shexp.weight", l), src.shared_mlp_down, false)) {
            if (!sh_ff_q8) {
                sh_ff_q8 = decl_b(b, nm.f("%sshared_ff_q8", prefix), RAD_I8, { rows, g.n_ff });
                sh_ff_s8 = decl_b(b, nm.f("%sshared_ff_s8", prefix), RAD_F32,
                                  { rows, scale_groups(g.n_ff) });
            }
            if (!sh_ff_q8 || !sh_ff_s8) return RAD_E_INVAL;
            w.sff.q8 = sh_ff_q8;
            w.sff.s8 = sh_ff_s8;
        }
    }
    if (!draft) etp_layer(b, m, l, &cfg);
    if (!draft && m.overlap && g.world > 1) L.moe.ar_overlap = 1;
    DS_TRY(L.moe.declare(b, nm, g, l, w, src, false, false));
    if (!L.expert_order.empty()) {
        const auto& r = L.moe.glm_router;
        for (rad_weight weight : { r.projection, r.correction, r.correction_vl_w })
            if (weight) DS_TRY(rad_weight_row_order(b, weight, L.expert_order.data(), cfg.n_expert_all));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ one layer */
static int layer(RadBuilder* b, Model& m, Layer& L, int l) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t T = g.max_tok, D = c.n_embd, HD = g.n_head * c.head_dim, W = m.work;
    const int64_t hd = c.head_dim, mix = c.hc * (c.hc + 2);
    const auto grp = grp_layer(l);
    L.l = l;
    L.r = c.ratio[(size_t)l];
    L.src = c.is_src(l);
    L.idx = c.is_idx(l);
    auto w = [&](const char* fmt, uint32_t dt, std::initializer_list<int64_t> shape) {
        return wt(b, nm.f(fmt, l), dt, shape, grp);
    };

    /* ---- Engram, on the streams in front of the block */
    const int pi = c.ple_index(l);
    if (pi >= 0) {
        const int64_t H = c.ple_heads;
        /* The hash constants: GGUF metadata arrays (llama.cpp's converter computes them), or the
         * release's, which the core derives from its config.json and tokenizer as
         * inference/engram.py does at load (core/format/engram.h). One layout either way. */
        const char* tab = m.release ? "engram." : "deepseek41.ple.";
        /* The GGUF carries these three as flattened arrays (one row a bucket a layer); the
         * release lays one layer's values in the row at its own index, so the piece is one row
         * (the declared weight's own shape), not the ngram/heads of rows the GGUF packs. */
        const int mult0 = m.release ? (int)pi : (int)(pi * c.ngram);
        const int64_t multn = m.release ? 1 : c.ngram;
        const int head0 = m.release ? (int)pi : (int)(pi * H);
        const int64_t headn = m.release ? 1 : H;
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_mult", l),
                        { { nm.ckpt("%slayer_multipliers", tab), mult0, multn } }));
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_vsz", l),
                        { { nm.ckpt("%shead_vocab_sizes", tab), head0, headn } }));
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_off", l),
                        { { nm.ckpt("%shead_offsets", tab), head0, headn } }));
        L.e_mult = decl_w(b, nm.f("blk.%d.engram_mult", l), RAD_I64, { c.ngram },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        L.e_vsz = decl_w(b, nm.f("blk.%d.engram_vsz", l), RAD_I64, { H }, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp);
        L.e_off = decl_w(b, nm.f("blk.%d.engram_off", l), RAD_I64, { H }, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp);
        if (m.e2) {
            const char* kn = nm.f("blk.%d.engram_kv.weight", l);
            DS_TRY(map_copy(b, kn, ckpt_name(kn)));
            RadEncoding ke{};
            const char* ty = weight_enc(b, kn, &ke) ? ggml_type_of(ke) : nullptr;
            if (!ty || std::strcmp(ty, "q8_0") != 0) {
                fprintf(stderr, "radiance: deepseek41: RADIANCE_DS41_E2 splits engram_kv by rows bit for bit only "
                                "over q8_0 blocks; layer %d's is %s\n", l, ty ? ty : "no GGUF block type");
                return RAD_E_UNSUPPORTED;
            }
            L.e_kv = lw(b, m, kn, m.e2_hi - m.e2_lo, H * c.ple_dim, grp, RAD_SHARD_ROW, m.e2_lo, m.e2_hi, true);
        } else {
            L.e_kv = lw(b, m, nm.f("blk.%d.engram_kv.weight", l), (c.hc + 1) * D, H * c.ple_dim, grp);
            if (m.e_cols) {
                const int64_t lo = g.rank * m.e_cols;
                RadEncoding ekv_e{};
                const char* ekn = nm.f("blk.%d.engram_kv.weight", l);
                const bool ekv_ktqi = weight_enc(b, ekn, &ekv_e) && ktqi_encoding_is(&ekv_e);
                if (!ekv_ktqi || ((lo % 128) == 0 && (m.e_n % 128) == 0 && (((c.hc + 1) * D) % 128) == 0)) {
                    L.e_kv_rows = lw(b, m, nm.f("blk.%d.engram_kv_rows.weight", l), m.e_n,
                                     H * c.ple_dim, grp, RAD_SHARD_ROW, lo, lo + m.e_n, false,
                                     RAD_ACCESS_PER_TOKEN, ekn,
                                     ekv_ktqi ? (c.hc + 1) * D : 0);
                    if (!L.e_kv_rows) return RAD_E_INVAL;
                }
            }
        }
        if (m.release) {
            /* The release ships the gate as two factors, k_weight and q_weight, that the model only
             * multiplies (model.py Engram): one gain, as llama.cpp's converter folds it. */
            const char* gn = nm.f("blk.%d.engram_gate.weight", l);
            DS_TRY(map_mul(b, gn, nm.ckpt("layers.%d.engram.q_weight", l),
                           nm.ckpt("layers.%d.engram.k_weight", l)));
            L.e_gate = decl_w(b, gn, RAD_F32, { c.hc * D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        } else {
            L.e_gate = w("blk.%d.engram_gate.weight", RAD_F32, { c.hc * D });
        }
        if (!m.tok) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_CONV;
            d.dtype = RAD_I32;
            d.conv_width = c.ngram;
            d.n_head_kv = 1;
            d.head_dim = 1;
            m.tok = rad_decl_kv_group(b, nm.f("kv_engram_tokens"), &d);
            if (!m.tok) return RAD_E_INVAL;
        }
        DS_TRY(rad_bind_layer_kv(b, l, m.tok));
        const int ple_dom = m.ple_host.eblock_device() ? RAD_DOMAIN_DEVICE : RAD_DOMAIN_HOST;
        L.ids = decl_b(b, nm.f("blk.%d.engram_ids", l), RAD_I32, { T, H }, RAD_BUF_PERSIST,
                       ple_dom);
        L.e_ids = op(b, "ngram_ids",
                     { RAD_RANGE("M", 1, T), RAD_INT("heads", H), RAD_INT("ngram", c.ngram),
                       RAD_INT("eos", c.pad) },
                     { L.e_mult, L.e_vsz, L.e_off }, { m.ctok }, { L.ids });
        if (m.ple_host.active())
            L.e_emb = m.ple_host.declare_op(b, T * H, "bf16", 1.0, L.ids, m.emb);
        else if (m.ple_group > 0 && m.ple_tab)
            L.e_emb = op(b, "embed_lookup_planes",
                         { RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                           RAD_INT("n_vocab", c.ple_rows), RAD_INT("group", m.ple_group),
                           RAD_STR("dtype", "bf16") },
                         { m.ple_codes, m.ple_scale, m.ple_tab }, { L.ids }, { m.emb });
        else if (m.ple_group > 0)
            L.e_emb = op(b, "embed_lookup_planes",
                         { RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                           RAD_INT("n_vocab", c.ple_rows), RAD_INT("group", m.ple_group),
                           RAD_STR("dtype", "bf16") },
                         { m.ple_codes, m.ple_scale }, { L.ids }, { m.emb });
        else
            L.e_emb = op(b, "embed_lookup",
                         { RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                           RAD_INT("n_vocab", c.ple_rows), RAD_STR("dtype", "bf16") },
                         { m.ple_table }, { L.ids }, { m.emb });
        if (!L.e_emb) return RAD_E_INVAL;
        L.e_copy = op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", H * c.ple_dim), RAD_STR("from", "bf16"),
                        RAD_STR("to", "bf16") },
                      {}, { m.emb }, { m.embd });
        if (m.e_split) {
            L.e_copy_s = op(b, "cast",
                            { RAD_RANGE("M", 1, m.e_slice_max), RAD_INT("n", H * c.ple_dim),
                              RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                            {}, { m.emb }, { m.embd_s });
            /* Use RAD_RANGE("numel", ...) matching the trunk all-reduce bound (like L.e_gath below) so:
             * (1) sizing declare at smaller max_tok (256/1024) succeeds and enables activation arena lending,
             * (2) the gather shares the trunk all-reduce instance instead of allocating its own ~50 MiB pool. */
            L.e_gather = op(b, "all_gather",
                            { RAD_INT("world_size", g.world),
                              RAD_RANGE("numel", H * c.ple_dim, std::max(m.e_slice_max * H * c.ple_dim, T * D)),
                              RAD_STR("dtype", "bf16") },
                            {}, { m.embd_s }, { m.embd });
        }
        if (m.e2) {
            const int64_t rows = m.e2_hi - m.e2_lo;
            L.e_gemm = linear(b, m, T, L.e_kv, rows, H * c.ple_dim, m.embd, m.ekvp);
            /* The message's bound is the trunk all-reduce's wherever a share fits it, so the gather rides
             * that instance's scratch instead of sizing its own (libr4d: one instance per bound). */
            L.e_gath = op(b, "all_gather",
                          { RAD_INT("world_size", g.world), RAD_RANGE("numel", rows, T * std::max(rows, D)),
                            RAD_STR("dtype", "bf16"), RAD_INT("row", rows) },
                          {}, { m.ekvp }, { m.ekv });
            if (!L.e_gath) return RAD_E_INVAL;
        } else {
            L.e_gemm = linear(b, m, T, L.e_kv, (c.hc + 1) * D, H * c.ple_dim, m.embd, m.ekv);
            if (L.e_kv_rows) {
                L.e_gemm1 = linear(b, m, 1, L.e_kv_rows, m.e_n, H * c.ple_dim, m.embd, m.ekv_part);
                L.e_gath = op(b, "all_gather",
                              { RAD_INT("world_size", g.world), RAD_RANGE("numel", m.e_cols, m.e_cols),
                                RAD_STR("dtype", "bf16"), RAD_INT("row", m.e_cols) },
                              {}, { m.ekv_part }, { m.ekv });
                if (!L.e_gemm1 || !L.e_gath) return RAD_E_INVAL;
            }
        }
        if (!L.e_gemm) return RAD_E_INVAL;
        L.e_gate_op = op(b, "stream_gate_add",
                         { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                           RAD_F64("eps", c.eps), RAD_F64("gate_eps", 1e-6),
                           RAD_STR("dtype", "bf16") },
                         { L.e_gate }, { m.h0, m.ekv }, { m.h1 });
        /* The block reads the streams from h0: the gated streams go back there. */
        L.e_back = op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", c.hc * D), RAD_STR("from", "bf16"),
                        RAD_STR("to", "bf16") },
                      {}, { m.h1 }, { m.h0 });
    }

    /* ---- a DSpark target: the attention input's hc mean (model.py main_hiddens), after the Engram */
    if (m.dsp.on && !m.zero)   /* the context pass is an attention rank's */
        for (size_t j = 0; j < m.dsp.taps.size(); ++j)
            if (m.dsp.taps[j] == l) {
                L.tap_col = (int)j;
                L.tap = op(b, "mhc_contract",
                           { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                           {}, { m.h0 }, { m.dsp.src });
                if (!L.tap) return RAD_E_INVAL;
            }

    /* ---- the attention connection */
    L.hc_a_fn = w("blk.%d.hc_attn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_a_scale = w("blk.%d.hc_attn_scale.weight", RAD_F32, { 3 });
    L.hc_a_base = w("blk.%d.hc_attn_base.weight", RAD_F32, { mix });
    const std::vector<RadParam> mixp = { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                         RAD_INT("iterations", c.hc_iters), RAD_F64("eps", c.eps),
                                         RAD_F64("hc_eps", c.hc_eps), RAD_STR("dtype", "bf16") };
    const std::vector<RadParam> hcp = { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                        RAD_STR("dtype", "bf16") };
    L.mix_a = op(b, "mhc_mix", mixp, { L.hc_a_fn, L.hc_a_scale, L.hc_a_base }, { m.h0 },
                 { m.pre_a, m.post, m.comb });
    if (!m.zero) {
        L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
        /* The previous layer's post_f writes h0 straight into this collapse unless an Engram
         * block (above) rewrites h0 between them. */
        if (l > 0 && !L.e_ids)
            L.pcn_a = post_collapse_norm(b, m, T, L.attn_norm, m.act.x, m.h1, m.post, m.comb,
                                         m.h0, m.pre_f, m.xcol, m.xn);
        if (l > 0 && !L.e_ids && ar_pcn_world(m))
            L.ar_pcn_a = ar_post_collapse_norm(b, m, T, 0, L.attn_norm, m.act.x, m.h1, m.post,
                                               m.comb, m.h0, m.pre_f, m.xcol, m.xn);
        if (L.ar_pcn_a)
            L.ar_gpcn_a = ar_gather_post_collapse_norm(b, m, m.layers[(size_t)l - 1].moe, T, L.attn_norm,
                                                       m.h1, m.post, m.comb, m.h0, m.pre_f, m.xcol, m.xn);
        if (!L.pcn_a) L.cn_a = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn);
        if ((L.pcn_a || L.ar_pcn_a) && m.cv_on && HcProject::layer_active(m.cvec, l - 1) &&
            !(L.cv_cn = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn))) {
            fprintf(stderr, "radiance: deepseek41: no mhc_collapse_rmsnorm beside the fused "
                            "post -- this rank cannot serve the control vector\n");
            return RAD_E_UNSUPPORTED;
        }
    } else if (l > 0 && !L.e_ids && ar_pcn_world(m)) {
        /* The fused form is a collective: every rank launches that kernel or none does. So an
         * attention-zero rank declares it too (at any ar_pcn_world: TP3, TP4 with o_groups < 4,
         * or TP8 with o_groups < 8), with the attention norm's gain it otherwise never loads;
         * nothing on this rank reads the xn it writes, and its collapse stands in for col_a on
         * the steps that take it (col_a stays for the wider ones). */
        L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
        L.ar_pcn_a = ar_post_collapse_norm(b, m, T, 0, L.attn_norm, m.act.x, m.h1, m.post, m.comb,
                                           m.h0, m.pre_f, m.xcol, m.xn);
        if (L.ar_pcn_a)
            L.ar_gpcn_a = ar_gather_post_collapse_norm(b, m, m.layers[(size_t)l - 1].moe, T, L.attn_norm,
                                                       m.h1, m.post, m.comb, m.h0, m.pre_f, m.xcol, m.xn);
    }
    if (!L.cn_a && !L.pcn_a) L.col_a = op(b, "mhc_collapse", hcp, {}, { m.h0, m.pre_f }, { m.xcol });
    if (m.zero) {
        /* Attention-zero (Geom::attn_world): no heads on this rank. Its caches are declared and
         * bound as on an attention rank, the weightless stores that fix their block sizes declared
         * but never issued, then zeroed (rad_kv_group_zero); the block's output is a fill of zeros
         * the all-reduce adds. */
        if (!m.win && !(m.win = win_group(b, m))) return RAD_E_INVAL;
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16") },
                     {}, { m.kvn }, {});
        if (!m.win_bs && (m.win_bs = rad_kv_block_size(b, m.win)) < 1) return RAD_E_INVAL;
        DS_TRY(rad_bind_layer_kv(b, l, m.win));
        DS_TRY(rad_kv_group_zero(b, m.win));
        const int64_t r = L.r;
        if (L.src) {
            const int64_t rows = r > 1 ? W : T;
            PinRows pin(r > 1);
            if (r > 1) {
                if (!m.tail.count(r) && !(m.tail[r] = tail_group(b, m, r))) return RAD_E_INVAL;
                /* Per-sequence state is kept on every rank (only paged groups zero): this rank's
                 * copy of the ring is small and never written. */
                DS_TRY(rad_bind_layer_kv(b, l, m.tail[r]));
            }
            const int ikf = kv_fmt(m.idx_kvf, c.idim, r), lkf = kv_fmt(m.lat_kvf, hd, r);
            if (!m.index.count(r) && !(m.index[r] = full_group(b, m, "kv_index_r%lld", c.idim, r, ikf))) return RAD_E_INVAL;
            L.k_st = entry_store(b, rows, c.idim, r, m.ikn, m.page, kv_fmt_name(ikf));
            if (rad_kv_block_size(b, m.index[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.index[r]));
            DS_TRY(rad_kv_group_zero(b, m.index[r]));
            if (!m.comp.count(r) && !(m.comp[r] = full_group(b, m, "kv_compressed_r%lld", hd, r, lkf))) return RAD_E_INVAL;
            L.l_st = entry_store(b, rows, hd, r, m.lat, m.page, kv_fmt_name(lkf));
            if (rad_kv_block_size(b, m.comp[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.comp[r]));
            DS_TRY(rad_kv_group_zero(b, m.comp[r]));
        }
        L.attn_fill = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_STR("dtype", "bf16"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { m.attn_out });
    } else {
        if (!L.cn_a && !L.pcn_a) L.norm_a = rmsnorm(b, m, T, L.attn_norm, D, m.xcol, m.xn);

        /* ---- attention: the query, the window key */
        auto ktq_ptr = [&](rad_weight wh) -> const KtqDenseWeight* {
            const auto it = m.wktq.find(wh);
            return it != m.wktq.end() ? &it->second : nullptr;
        };
        auto check_ktq_group = [&](const char* gname, const std::vector<const KtqDenseWeight*>& ws) -> int {
            const KtqDenseWeight* first = nullptr;
            for (const KtqDenseWeight* kw : ws) {
                if (kw->is_ktqi && !rad::ktq::ktq_grid_cb(kw->codebook)) continue;
                if (!first) { first = kw; continue; }
                if (std::strcmp(first->act, kw->act) != 0) {
                    fprintf(stderr, "radiance: deepseek41_ktq: blk.%d %s: one activation mode a "
                                    "shared-input group, got '%s' and '%s'\n",
                            l, gname, first->act, kw->act);
                    return RAD_E_FORMAT;
                }
            }
            return RAD_OK;
        };
        const int64_t r = L.r;
        L.wq_a = lw(b, m, nm.f("blk.%d.attn_q_a.weight", l), c.q_lora, D, grp);
        L.q_norm = w("blk.%d.attn_q_a_norm.weight", RAD_F32, { c.q_lora });
        L.wq_b = lw(b, m, nm.f("blk.%d.attn_q_b.weight", l), HD, c.q_lora, grp, RAD_SHARD_ROW,
                    m.ar * HD, (m.ar + 1) * HD);
        L.wkv = lw(b, m, nm.f("blk.%d.attn_kv.weight", l), hd, D, grp);
        L.kv_norm = w("blk.%d.attn_kv_a_norm.weight", RAD_F32, { hd });
        if (L.src && r == 1)
            L.comp_w = lw(b, m, nm.f("blk.%d.attn_compressor_kv.weight", l), hd, D, grp);
        if (L.idx && r > 0) {
            L.iq_w = lw(b, m, nm.f("blk.%d.indexer.attn_q_b.weight", l), c.ih * c.idim, c.q_lora, grp);
            L.iproj = lw(b, m, nm.f("blk.%d.indexer.proj.weight", l), c.ih, D, grp);
        }
        std::vector<const KtqDenseWeight*> xn_ws;
        if (const auto* kw = ktq_ptr(L.comp_w)) xn_ws.push_back(kw);
        if (const auto* kw = ktq_ptr(L.wq_a)) xn_ws.push_back(kw);
        if (const auto* kw = ktq_ptr(L.wkv)) xn_ws.push_back(kw);
        if (const auto* kw = ktq_ptr(L.iproj)) xn_ws.push_back(kw);
        if (!xn_ws.empty()) {
            DS_TRY(check_ktq_group("attn_xn", xn_ws));
            DS_TRY(decl_ktq_aq_vec(L.xn_aq, b, T, D, "none", 0.0, 0.0, g.act_dtype, xn_ws,
                                   &m.aq_buf, m.xn, 0, 0, false));
            DS_TRY(decl_ktq_prep_vec(L.xn_prep, b, T, D, g.act_dtype, xn_ws, &m.prep_buf, m.xn,
                                     L.xn_aq.any() ? &L.xn_aq : nullptr, "none", 0.0, 0.0, 0, 0,
                                     false));
        }
        std::vector<const KtqDenseWeight*> qb_ws;
        if (const auto* kw = ktq_ptr(L.wq_b)) qb_ws.push_back(kw);
        if (const auto* kw = ktq_ptr(L.iq_w)) qb_ws.push_back(kw);
        if (!qb_ws.empty()) {
            DS_TRY(check_ktq_group("attn_qb", qb_ws));
            const bool prev_f16 = m.aq_buf.allow_f16_weights;
            m.aq_buf.allow_f16_weights = true;
            const int aq_rc = decl_ktq_aq_vec(L.qb_aq, b, T, c.q_lora, "rmsnorm", c.eps, 0.0,
                                              g.act_dtype, qb_ws, &m.aq_buf, m.qr, L.q_norm, m.qrn,
                                              true);
            m.aq_buf.allow_f16_weights = prev_f16;
            if (aq_rc != RAD_OK) return aq_rc;
            DS_TRY(decl_ktq_prep_vec(L.qb_prep, b, T, c.q_lora, g.act_dtype, qb_ws, &m.prep_buf,
                                     m.qr, L.qb_aq.any() ? &L.qb_aq : nullptr, "rmsnorm", c.eps, 0.0,
                                     L.q_norm, m.qrn, true));
        }
        L.q_a = linear(b, m, T, L.wq_a, c.q_lora, D, m.xn, m.qr, &L.xn_aq,
                       ktq_plane_of(xn_ws, ktq_ptr(L.wq_a)), &L.xn_prep);
        L.kv_g = linear(b, m, T, L.wkv, hd, D, m.xn, m.kv, &L.xn_aq,
                        ktq_plane_of(xn_ws, ktq_ptr(L.wkv)), &L.xn_prep);
        L.q_kv = linear_pair(b, m, T, L.wq_a, L.wkv, c.q_lora, hd, D, m.xn, m.qr, m.kv);
        if (L.idx && r > 0)
            L.i_w = linear(b, m, T, L.iproj, c.ih, D, m.xn, m.iw, &L.xn_aq,
                           ktq_plane_of(xn_ws, ktq_ptr(L.iproj)), &L.xn_prep);
        L.q_an = rmsnorm(b, m, T, L.q_norm, c.q_lora, m.qr, m.qrn);
        if (L.idx && r > 0)
            L.i_q = linear(b, m, T, L.iq_w, c.ih * c.idim, c.q_lora, m.qrn, m.iq, &L.qb_aq,
                           ktq_plane_of(qb_ws, ktq_ptr(L.iq_w)), &L.qb_prep);
        L.q_b = linear(b, m, T, L.wq_b, HD, c.q_lora, m.qrn, m.q, &L.qb_aq,
                       ktq_plane_of(qb_ws, ktq_ptr(L.wq_b)), &L.qb_prep);
        if (!L.qb_aq.any() && !L.qb_prep.op)
            L.qb_f = query_norm_pair(b, m, L, T, m.qr, m.qrn);
        const rad_buf cs = L.r > 0 ? m.cs_b : m.cs_a;
        L.q_rope = rope_rows(b, m, T, g.n_head, hd, 0, m.q, cs);
        if (!L.q_a || !L.q_b || !L.kv_g) return RAD_E_INVAL;
        L.kv_f = norm_rope_rt(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", m.kv, m.kvn, cs);
        if (!L.kv_f) {
            L.kv_n = rmsnorm(b, m, T, L.kv_norm, hd, m.kv, m.kvn);
            L.kv_rope = rope_rows(b, m, T, 1, hd, 0, m.kvn, cs);
            L.kv_q = roundtrip(b, T, hd, 32, "fp8_e4m3", "ue8m0", m.kvn);
        }
        if (!m.win && !(m.win = win_group(b, m))) return RAD_E_INVAL;
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16") },
                     {}, { m.kvn }, {});
        if (!m.win_bs) {
            m.win_bs = rad_kv_block_size(b, m.win);
            if (m.win_bs < 1) return RAD_E_INVAL;
        }
        /* Nothing reads m.kvn except kv_st on any layer (window-only or compressed), so fuse
         * norm + rope + roundtrip + kv_store on all 40 trunk layers at decode heights. */
        L.kv_fs = norm_rope_rt_store(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", m.win_bs, m.kv, cs);
        DS_TRY(rad_bind_layer_kv(b, l, m.win));

        /* ---- the compressor and the index keys, at a kv source */
        if (L.src) {
            const int64_t rows = r > 1 ? W : T;
            PinRows pin(r > 1);
            L.comp_norm = w("blk.%d.attn_compressor_norm.weight", RAD_F32, { hd });
            if (r > 1) {
                const char* cn = nm.f("blk.%d.attn_compressor_kvg.weight", l);
                DS_TRY(map_concat(b, cn, { ckpt_name(nm.f("blk.%d.attn_compressor_kv.weight", l)),
                                           ckpt_name(nm.f("blk.%d.attn_compressor_gate.weight", l)) }));
                /* Held as the container's bf16, not a widened f32 copy (half VRAM and HBM traffic). */
                L.comp_w = decl_w(b, cn, RAD_BF16, { 2 * hd, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                  grp);
                L.c_gemm = op(b, "gemm_nt_f32",
                              { RAD_RANGE("M", 1, T), RAD_INT("N", 2 * hd), RAD_INT("K", D),
                                RAD_STR("dtype", "bf16"), RAD_STR("w_dtype", "bf16") },
                              { L.comp_w }, { m.xn }, { m.kvs });
                if (!m.tail.count(r) && !(m.tail[r] = tail_group(b, m, r))) return RAD_E_INVAL;
                DS_TRY(rad_bind_layer_kv(b, l, m.tail[r]));
                L.c_work = op(b, "qsa_work",
                              { RAD_RANGE("M", 1, T), RAD_INT("n", 2 * hd), RAD_INT("ratio", r),
                                RAD_INT("ring", r + g.max_spec), RAD_INT("seqs", g.max_seqs),
                                RAD_INT("work", W), RAD_STR("dtype", "f32") },
                              {}, { m.kvs }, { m.stage, m.page, m.bpos, m.nc });
                L.c_pool = op(b, "softmax_pool",
                              { RAD_RANGE("M", m_lo(W), W), RAD_INT("n", hd), RAD_INT("ratio", r),
                                RAD_STR("dtype", "bf16") },
                              {}, { m.stage, m.page }, { m.pooled });
                L.c_norm = rmsnorm(b, m, W, L.comp_norm, hd, m.pooled, m.lat);
            } else {
                L.c_gemm = linear(b, m, T, L.comp_w, hd, D, m.xn, m.pooled, &L.xn_aq,
                                  ktq_plane_of(xn_ws, ktq_ptr(L.comp_w)), &L.xn_prep);
                if (!L.c_gemm) return RAD_E_INVAL;
                L.c_norm = rmsnorm(b, m, T, L.comp_norm, hd, m.pooled, m.lat);
            }
            /* The compressed rows' angles, at each entry's first-token position. */
            L.c_tab = op(b, "rope_table",
                         { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("rot", c.rope), RAD_F64("theta", c.comp_theta),
                           RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                           RAD_F64("yarn_factor", c.yarn_factor > 1.0 ? c.yarn_factor : 0.0),
                           RAD_F64("yarn_low", c.yarn_low), RAD_F64("yarn_high", c.yarn_high),
                           RAD_F64("yarn_magnitude", 1.0) },
                         {}, { m.bpos }, { m.cs_b });
            /* Index keys from the unrotated latent, then the latent itself rotated and quantised. */
            L.ik_w = lw(b, m, nm.f("blk.%d.indexer.attn_k.weight", l), c.idim, hd, grp);
            L.ik_norm = w("blk.%d.indexer.k_norm.weight", RAD_F32, { c.idim });
            t_pin_rows = false;
            L.k_gemm = linear(b, m, rows, L.ik_w, c.idim, hd, m.lat, m.ik);
            if (!L.k_gemm) return RAD_E_INVAL;
            t_pin_rows = r > 1;
            L.k_f = norm_rope_rt(b, m, rows, L.ik_norm, c.idim, 32, "fp4_e2m1", "ue8m0", m.ik, m.ikn,
                                 m.cs_b, m.bpos);
            if (!L.k_f) {
                L.k_norm = rmsnorm(b, m, rows, L.ik_norm, c.idim, m.ik, m.ikn);
                L.k_rope = rope_rows(b, m, rows, 1, c.idim, 0, m.ikn, m.cs_b, m.bpos);
                L.k_q = roundtrip(b, rows, c.idim, 32, "fp4_e2m1", "ue8m0", m.ikn);
            }
            const int ikf = kv_fmt(m.idx_kvf, c.idim, r), lkf = kv_fmt(m.lat_kvf, hd, r);
            if (!m.index.count(r) && !(m.index[r] = full_group(b, m, "kv_index_r%lld", c.idim, r, ikf))) return RAD_E_INVAL;
            L.k_st = entry_store(b, rows, c.idim, r, m.ikn, m.page, kv_fmt_name(ikf));
            if (rad_kv_block_size(b, m.index[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.index[r]));
            L.l_f = rope_rt(b, m, rows, 1, hd, 0, 16, "fp4_e2m1", "e4m3", m.lat, m.cs_b, m.bpos);
            if (!L.l_f) {
                L.l_rope = rope_rows(b, m, rows, 1, hd, 0, m.lat, m.cs_b, m.bpos);
                L.l_q = roundtrip(b, rows, hd, 16, "fp4_e2m1", "e4m3", m.lat);
            }
            if (!m.comp.count(r) && !(m.comp[r] = full_group(b, m, "kv_compressed_r%lld", hd, r, lkf))) return RAD_E_INVAL;
            L.l_st = entry_store(b, rows, hd, r, m.lat, m.page, kv_fmt_name(lkf));
            if (rad_kv_block_size(b, m.comp[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.comp[r]));
            if (r > 1)
                L.c_tail = op(b, "qsa_tail_store",
                              { RAD_RANGE("M", 1, T), RAD_INT("n", 2 * hd), RAD_INT("ratio", r),
                                RAD_INT("ring", r + g.max_spec), RAD_INT("seqs", g.max_seqs),
                                RAD_STR("dtype", "f32") },
                              {}, { m.kvs }, {});
        }

        /* ---- the indexer, at an index source */
        if (L.idx && r > 0) {
            if (!L.i_q || !L.i_w) return RAD_E_INVAL;
            L.i_f = rope_rt(b, m, T, c.ih, c.idim, 0, 32, "fp4_e2m1", "ue8m0", m.iq, m.cs_b);
            if (!L.i_f) {
                L.i_rope = rope_rows(b, m, T, c.ih, c.idim, 0, m.iq, m.cs_b);
                L.i_qq = roundtrip(b, T, c.ih * c.idim, 32, "fp4_e2m1", "ue8m0", m.iq);
            }
            const int64_t width = g.max_ctx / r + 1, IR = m.irows;
            /* One index_score a run of rows (index_runs()): run p scores step rows [p R, p R + R)
             * into the score plane's first R rows. */
            const char* ikf = kv_fmt_name(kv_fmt(m.idx_kvf, c.idim, r));
            for (int64_t p = 0; p < m.iparts; ++p) {
                std::vector<RadParam> ps = { RAD_RANGE("M", 1, IR), RAD_INT("heads", c.ih), RAD_INT("dim", c.idim),
                                             RAD_INT("ratio", r), RAD_INT("width", width),
                                             RAD_F64("wscale", 1.0 / std::sqrt((double)c.idim * (double)c.ih)),
                                             RAD_STR("dtype", "bf16"), RAD_INT("row_part", p) };
                if (ikf) ps.push_back(RAD_STR("key_format", ikf));
                const rad_op h = op(b, "index_score", ps, {}, { m.iq, m.iw }, { m.score });
                if (!h) return RAD_E_INVAL;
                L.i_runs.push_back(h);
            }
            L.i_score = L.i_runs[0];
            if (l == c.cand) {
                if (!m.keep) return RAD_E_INVAL;
                L.i_cand = op(b, "index_candidates",
                              { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                RAD_INT("block", c.cand_block), RAD_INT("topk_blocks", c.cand_blocks),
                                RAD_INT("ratio", r) },
                              {}, { m.score }, { m.keep });
                if (!L.i_cand) return RAD_E_INVAL;
            }
            const bool uses = c.cand >= 0 && c.cand < l;
            if (uses && (!m.keep || c.ratio[(size_t)c.cand] != r)) {
                fprintf(stderr, "radiance: deepseek41: layer %d reads the candidate layer's blocks at "
                                "another ratio (%lld) or there are none\n", l, (long long)r);
                return RAD_E_UNSUPPORTED;
            }
            std::vector<RadParam> tp = { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                         RAD_INT("topk", c.itopk), RAD_INT("ratio", r) };
            if (uses) tp.push_back(RAD_INT("block", c.cand_block));
            L.i_topk = op(b, "index_topk", tp, {},
                          uses ? std::initializer_list<rad_buf>{ m.score, m.keep }
                               : std::initializer_list<rad_buf>{ m.score },
                          { m.sel });
            if (!L.i_topk) return RAD_E_INVAL;
            if (m.idx_split) {
                if (L.i_cand) {
                    L.i_cand_s = op(b, "index_candidates",
                                    { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                      RAD_INT("block", c.cand_block),
                                      RAD_INT("topk_blocks", c.cand_blocks), RAD_INT("ratio", r) },
                                    {}, { m.score }, { m.keep_s });
                    if (!L.i_cand_s) return RAD_E_INVAL;
                }
                L.i_topk_s = op(b, "index_topk", tp, {},
                                uses ? std::initializer_list<rad_buf>{ m.score, m.keep }
                                     : std::initializer_list<rad_buf>{ m.score },
                                { m.sel_s });
                if (!L.i_topk_s) return RAD_E_INVAL;
                /* Declare i_keep_g after i_topk_s (matching step()'s issue order) so keep_s and
                 * sel_s have overlapping liveness intervals and the arena never aliases them. Use
                 * RAD_RANGE("numel", ...) so sizing declares shrink keep_s/sel_s and share the
                 * trunk collective instance. */
                const int64_t trunk_f32 = std::max<int64_t>(1, T * D / 2);
                if (L.i_cand) {
                    const int64_t k_lo = std::max<int64_t>(1, m.kwords);
                    const int64_t k_hi = std::max<int64_t>({ m.idx_slice_max * m.kwords, k_lo, trunk_f32 });
                    L.i_keep_g = op(b, "all_gather",
                                    { RAD_INT("world_size", g.world), RAD_RANGE("numel", k_lo, k_hi),
                                      RAD_STR("dtype", "f32") },
                                    {}, { m.keep_s }, { m.keep });
                    if (!L.i_keep_g) return RAD_E_INVAL;
                }
                const int64_t s_lo = std::max<int64_t>(1, c.itopk);
                const int64_t s_hi = std::max<int64_t>({ m.idx_slice_max * c.itopk, s_lo, trunk_f32 });
                L.i_sel_g = op(b, "all_gather",
                               { RAD_INT("world_size", g.world), RAD_RANGE("numel", s_lo, s_hi),
                                 RAD_STR("dtype", "f32") },
                               {}, { m.sel_s }, { m.sel });
                if (!L.i_sel_g) return RAD_E_INVAL;
            }
        }

        /* ---- the sparse attention and the output projection */
        L.sinks = wts(b, g, nm.f("blk.%d.attn_sinks.weight", l), RAD_F32, { g.n_head }, grp, RAD_SHARD_ROW,
                      m.ar * g.n_head, (m.ar + 1) * g.n_head);
        std::vector<RadParam> aps = { RAD_RANGE("M", 1, T), RAD_INT("heads", g.n_head), RAD_INT("dim", hd),
                                      RAD_INT("window", c.window), RAD_INT("ratio", r),
                                      RAD_INT("topk", r > 0 ? c.itopk : 0),
                                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)), RAD_STR("dtype", "bf16") };
        if (const char* lkf = r > 0 ? kv_fmt_name(kv_fmt(m.lat_kvf, hd, r)) : nullptr)
            aps.push_back(RAD_STR("latent_format", lkf));
        L.attn = op(b, "attn_sparse_sink", aps,
                    { L.sinks },
                    r > 0 ? std::initializer_list<rad_buf>{ m.q, m.sel }
                          : std::initializer_list<rad_buf>{ m.q },
                    { m.o });
        L.o_f = rope_rt(b, m, T, g.n_head, hd, 1, 32, "fp8_e4m3", "ue8m0", m.o, cs);
        if (!L.o_f) {
            L.o_rope = rope_rows(b, m, T, g.n_head, hd, 1, m.o, cs);
            L.o_q = roundtrip(b, T, HD, 32, "fp8_e4m3", "ue8m0", m.o);
        }
        L.attn_of = attn_rope_rt(b, m, T, aps, hd, 32, "fp8_e4m3", "ue8m0", L.sinks, m.q,
                                 r > 0 ? m.sel : 0, m.o, cs);
        /* This rank's output groups, each a block of the block-diagonal wo_a. gemm_nt_q requires a
         * dense output (r4d_quant_args.h), so multi-group IQR/IQ8R projections write a dense group
         * scratch and copy into the strided column slice of m.oa. */
        const int64_t gd = HD / m.gr;
        for (int j = 0; j < m.gr; ++j) {
            const int gi_ = (int)(m.ar * m.gr + j);
            const char* n = nm.f("blk.%d.attn_output_a.g%d.weight", l, gi_);
            DS_TRY(map_rows(b, n, { { ckpt_name(nm.f("blk.%d.attn_output_a.weight", l)), (int)(gi_ * c.o_rank),
                                            c.o_rank } }));
            L.wo_a.push_back(lw(b, m, n, c.o_rank, gd, grp, RAD_SHARD_NONE, 0, 0, true));
            if (!L.wo_a.back()) return RAD_E_INVAL;
            if (m.gr > 1 && m.wsc.count(L.wo_a.back())) {
                if (!m.oa_group &&
                    !(m.oa_group = decl_b(b, nm.f("attn_o_lora_group"), RAD_BF16, { T, c.o_rank })))
                    return RAD_E_INVAL;
                L.o_a.push_back(linear(b, m, T, L.wo_a.back(), c.o_rank, gd, m.o, m.oa_group));
                L.o_a_copy.push_back(op(b, "cast",
                                        { RAD_RANGE("M", 1, T), RAD_INT("n", c.o_rank),
                                          RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                                        {}, { m.oa_group }, { m.oa }));
                if (!L.o_a.back() || !L.o_a_copy.back()) return RAD_E_INVAL;
            } else {
                L.o_a.push_back(linear(b, m, T, L.wo_a.back(), c.o_rank, gd, m.o, m.oa));
                L.o_a_copy.push_back(0);
                if (!L.o_a.back()) return RAD_E_INVAL;
            }
        }
        const int64_t ok = m.gr * c.o_rank;
        L.wo_b = lw(b, m, nm.f("blk.%d.attn_output_b.weight", l), D, ok, grp, RAD_SHARD_COL,
                    m.ar * ok, (m.ar + 1) * ok);
        L.o_b = linear(b, m, T, L.wo_b, D, ok, m.oa, m.attn_out);
        if (!L.o_b) return RAD_E_INVAL;
    }
    /* The heads' partial outputs (zeros on an attention-zero rank) summed over every rank. */
    if (g.world > 1) {
        L.ar_attn = op(b, "all_reduce",
                       { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, T * D),
                         RAD_STR("dtype", "bf16"), RAD_INT("exact", g.wire_exact),
                         RAD_INT("min_bytes", g.wire_min_bytes) },
                       {}, { m.attn_out }, { m.attn_out });
        if (m.overlap) {
            L.ar_attn_ov = decl_all_reduce_overlap(b, g, m.attn_out, 1);
            if (!L.ar_attn_ov) return RAD_E_INVAL;
        }
    }
    if (m.cv_on)
        DS_TRY(L.cv_attn.declare(b, nm.f("blk.%d.cv_attn", l), g, l + 1, m.cvec, m.cv_on,
                                 m.attn_out, 1));
    L.post_a = op(b, "mhc_post", hcp, {}, { m.attn_out, m.h0, m.post, m.comb }, { m.h1 });

    /* ---- the ffn connection and the MoE */
    L.hc_f_fn = w("blk.%d.hc_ffn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_f_scale = w("blk.%d.hc_ffn_scale.weight", RAD_F32, { 3 });
    L.hc_f_base = w("blk.%d.hc_ffn_base.weight", RAD_F32, { mix });
    L.mix_f = op(b, "mhc_mix", mixp, { L.hc_f_fn, L.hc_f_scale, L.hc_f_base }, { m.h1 },
                 { m.pre_f, m.post, m.comb });
    L.ffn_norm = w("blk.%d.ffn_norm.weight", RAD_F32, { D });
    L.pcn_f = post_collapse_norm(b, m, T, L.ffn_norm, m.attn_out, m.h0, m.post, m.comb,
                                 m.h1, m.pre_a, m.xcol, m.act.x);
    /* The attention's all-reduce goes into it as the MoE's goes into ar_pcn_a: three ranks opted in
     * (ar_pcn_world), every rank declaring pcn_f and so this collective; eight under
     * RADIANCE_DS41_ATTN_PCN. Not at four ranks, whose program stays the stock one. */
    if (L.pcn_f && ((L.ar_attn && g.world == 3) || (g.world == 8 && attn_pcn_asked())))
        L.ar_pcn_f = ar_post_collapse_norm(b, m, T, 0, L.ffn_norm, m.attn_out, m.h0, m.post,
                                           m.comb, m.h1, m.pre_a, m.xcol, m.act.x);
    if (!L.pcn_f) L.cn_f = collapse_norm(b, m, T, L.ffn_norm, m.h1, m.pre_a, m.xcol, m.act.x);
    if (!L.pcn_f && !L.cn_f) {
        L.col_f = op(b, "mhc_collapse", hcp, {}, { m.h1, m.pre_a }, { m.xcol });
        L.norm_f = rmsnorm(b, m, T, L.ffn_norm, D, m.xcol, m.act.x);
    }
    MoeQ::Src s;
    s.norm = nullptr;
    moe_names(m, l, &s);
    s.cfg.n_expert_all = c.n_expert;
    s.cfg.n_expert = m.ne_rank;
    s.cfg.expert_base = m.ne_base;
    s.cfg.probed_expert = s.cfg.expert_base;
    s.cfg.top_k = c.top_k;
    s.cfg.n_ff_exp = c.n_ff;
    s.cfg.n_ff_shared = g.n_ff;
    s.cfg.n_ff_shared_all = c.n_ff;
    s.cfg.shared_lo = m.sh_lo;
    s.cfg.shared_hi = m.sh_hi;
    s.cfg.rows = T;
    s.cfg.norm_topk = c.norm_topk;
    s.cfg.sigmoid_router = 1;
    s.cfg.router_score = "sqrtsoftplus";
    s.cfg.route_scale = c.route_scale;
    s.cfg.swiglu_limit = c.swiglu_limit;
    s.cfg.swiglu_quant = 1;
    s.cfg.shared_ungated = 1;
    s.cfg.shared_one_external = m.shared_one != 0;
    s.cfg.router_fuse = ds41_opt_on("RADIANCE_DS41_ROUTER1") ? 1 : 0;
    s.cfg.router_fuse_rows = kRouter1Rows;
    s.cfg.calib = (m.calib_hi > m.calib_lo && l >= m.calib_lo && l < m.calib_hi) ? 1 : 0;
    MoeQ::Wire lmw = m.mw;
    DS_TRY(declare_experts(b, m, L, l, s, lmw, false));
    /* The coded routed gate_up fills the card on its own at decode, so the shared gate_up and
     * mix_f go under the router's projection instead (MoeQ::sh_router_rows). The fused collapse's
     * row cap is the decode bound here too. */
    if (const int64_t sf = sh_first_rows(); sf > 0) {
        L.moe.sh_down_first_lo = sf;
        L.moe.sh_down_first_hi = 64;
    }
    L.post_f = op(b, "mhc_post", hcp, {}, { m.act.x, m.h1, m.post, m.comb }, { m.h0 });
    /* GLP fold site: the streams post_f leaves, before the next layer's Engram and collapse
     * read them. direction.l steers the fold that takes layer l's FFN write. */
    if (m.cv_on && HcProject::layer_active(m.cvec, l)) {
        L.cv_dir = m.cvec->dir + (size_t)l * (size_t)D;
        L.cv_fold = op(b, "hc_project_mean",
                       { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                         RAD_F64("scale", (double)m.cvec->scales[(size_t)l]), RAD_STR("dtype", "bf16") },
                       {}, { m.h0, m.cv_on }, { m.h0 });
        if (!L.cv_fold) {
            fprintf(stderr, "radiance: deepseek41: hc_project_mean resolves to no kernel -- this "
                            "rank cannot serve the control vector\n");
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the DSpark drafter (Dsp) */
/* Whether this checkpoint and deployment get the drafter (m.dsp.on); an error only for a serve the
 * drafter cannot run as asked. The checkpoint states it by `nextn_predict_layers` (the stages ship as
 * blk.{n_layer}.. ) beside DeepSeek-V4.1-Flash-1017's `dspark.*` keys; the published UD GGUFs carry the
 * keys but no stages, and get no drafter. The official checkpoint's own stages (mtp.*, fp8 / MXFP4) reach a
 * GGUF trunk as one more split shard in these names, re-spelled value for value (BF16 linears, Q8_0
 * experts) by an external tool, so they arrive here as any GGUF weight does. Stages still stored as
 * Stages with block fp8 or MXFP4 non-MoE linear weights are refused by name (`lw()`), while MXFP4
 * MoE experts are allowed via `mxfp4a8`; `num-speculative-tokens: 0` serves without the drafter. */
static int dsp_config(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    auto& d = m.dsp;
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t ns = gi(meta, "nextn_predict_layers", 0), blk = gi(meta, "dspark.block_size", 0);
    if (blk <= 0) return RAD_OK;
    if (ns <= 0) {
        rad_note(b, "the checkpoint names a DSpark drafter (dspark.block_size %lld) but carries none of its "
                    "stages (no nextn_predict_layers): no drafter", (long long)blk);
        return RAD_OK;
    }
    if (!rad_ctx_draft_head(ctx)) return RAD_OK;   /* no speculation, or prompt lookup alone */
    if (ctx->max_spec < blk) {
        fprintf(stderr, "radiance: deepseek41: the DSpark drafter proposes a whole block of %lld tokens "
                        "(dspark.block_size, the length it was trained at) and this serve asks for %d; run "
                        "--num-speculative-tokens %lld (or auto)\n", (long long)blk, ctx->max_spec, (long long)blk);
        return RAD_E_UNSUPPORTED;
    }
    d.n_expert = gi(meta, "dspark.expert_count", c.n_expert);
    d.top_k = gi(meta, "dspark.expert_used_count", c.top_k);
    d.rank = gi(meta, "dspark.markov_rank", 0);
    d.noise = gi(meta, "dspark.noise_token_id", -1);
    d.cand = gi(meta, "dspark.markov_top_k", 16);
    if (const char* value = std::getenv("RADIANCE_DS41_DSPARK_CAND")) {
        char* end = nullptr;
        const long n = std::strtol(value, &end, 10);
        if (end == value || *end || n < 1 || n > 32 || (g.world > 1 && n % 2)) {
            rad_note(b, "RADIANCE_DS41_DSPARK_CAND must be 1..32, even on multiple ranks");
            return RAD_E_INVAL;
        }
        d.cand = n;
    }
    if (ctx->draft_coupling) {
        if (ctx->dspark_walk) {
            rad_note(b, "DSpark coupling requires the candidate walk. Disable dspark-walk.");
            return RAD_E_UNSUPPORTED;
        }
        if (const char* value = std::getenv("RADIANCE_DS41_COUPLE_QTEMP")) {
            char* end = nullptr;
            const double temp = std::strtod(value, &end);
            if (end == value || *end || !(temp >= 1e-6 && temp <= 1e6)) {
                rad_note(b, "RADIANCE_DS41_COUPLE_QTEMP must be a finite value in [1e-6, 1e6]");
                return RAD_E_INVAL;
            }
            d.q_temp = temp;
        }
    }
    d.taps = gl(meta, "dspark.target_layers");
    std::sort(d.taps.begin(), d.taps.end());
    bool ok = !d.taps.empty() && d.noise >= 0 && d.noise < c.n_vocab && d.rank > 0 && d.rank % 32 == 0 &&
              d.rank <= 512 && d.cand >= 1 && d.cand <= 32 && d.n_expert > 0 && d.top_k > 0 &&
              d.top_k <= d.n_expert;
    for (int64_t t : d.taps) ok = ok && t >= 0 && t < c.n_layer;
    if (!ok) {
        fprintf(stderr, "radiance: deepseek41: the dspark.* configuration does not describe a drafter this "
                        "plugin runs (target layers %zu, noise id %lld, markov rank %lld (a multiple of 32 up "
                        "to 512), candidates %lld (1..32), experts %lld top-%lld)\n",
                d.taps.size(), (long long)d.noise, (long long)d.rank, (long long)d.cand,
                (long long)d.n_expert, (long long)d.top_k);
        return RAD_E_UNSUPPORTED;
    }
    /* Experts are expert-parallel as in the trunk, an even count of whole experts a rank (the grouped GEMM
     * takes two parity tables), but not necessarily the same count: DeepSeek-V4.1-Flash-1017's 128 over
     * three ranks are 44 / 42 / 42 (the even floor of the share each, then two more to the first ranks
     * until all are placed). The router is replicated, so routing needs no agreement on the split. */
    {
        const int64_t per = (d.n_expert / g.world) & ~(int64_t)1;
        int64_t rem = d.n_expert - per * g.world, base = 0;
        for (int r = 0; r <= g.rank; ++r) {
            const int64_t n = per + (rem >= 2 ? 2 : 0);
            rem -= rem >= 2 ? 2 : 0;
            if (r == g.rank) {
                d.ne_rank = n;
                d.ne_base = base;
            }
            base += n;
        }
    }
    if (d.n_expert % 2 || d.ne_rank < 2) {
        fprintf(stderr, "radiance: deepseek41: the DSpark drafter's %lld experts do not split over %d ranks "
                        "(an even count of whole experts each); serving without it\n",
                (long long)d.n_expert, g.world);
        rad_note(b, "DSpark drafter NOT declared: %lld experts over %d ranks", (long long)d.n_expert, g.world);
        d.taps.clear();
        return RAD_OK;
    }
    if (d.ne_rank * g.world != d.n_expert)
        rad_note(b, "DSpark drafter experts split unevenly: rank %d holds %lld of %lld from %lld", g.rank,
                 (long long)d.ne_rank, (long long)d.n_expert, (long long)d.ne_base);
    d.block = blk;
    d.base = (int)c.n_layer;
    d.n_stage = (int)ns;
    d.Q = std::min<int64_t>(g.max_seqs * blk, g.max_tok);
    d.on = d.Q >= blk;
    return RAD_OK;
}

/* One stage's weights (blk.{base + s}.*, the trunk's suffixes) and its context-pass key ops. */
static int dsp_stage_weights(RadBuilder* b, Model& m, Layer& L, int s) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int l = m.dsp.base + s;
    const int64_t D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim, mix = c.hc * (c.hc + 2);
    const auto grp = grp_layer(l);
    L.l = l;
    L.r = 0;
    auto w = [&](const char* fmt, uint32_t dt, std::initializer_list<int64_t> shape) {
        return wt(b, nm.f(fmt, l), dt, shape, grp);
    };
    L.hc_a_fn = w("blk.%d.hc_attn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_a_scale = w("blk.%d.hc_attn_scale.weight", RAD_F32, { 3 });
    L.hc_a_base = w("blk.%d.hc_attn_base.weight", RAD_F32, { mix });
    L.hc_f_fn = w("blk.%d.hc_ffn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_f_scale = w("blk.%d.hc_ffn_scale.weight", RAD_F32, { 3 });
    L.hc_f_base = w("blk.%d.hc_ffn_base.weight", RAD_F32, { mix });
    L.ffn_norm = w("blk.%d.ffn_norm.weight", RAD_F32, { D });
    if (!L.hc_a_fn || !L.hc_a_scale || !L.hc_a_base || !L.hc_f_fn || !L.hc_f_scale || !L.hc_f_base || !L.ffn_norm)
        return RAD_E_INVAL;
    if (m.zero) return RAD_OK;
    L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
    L.wq_a = lw(b, m, nm.f("blk.%d.attn_q_a.weight", l), c.q_lora, D, grp);
    L.q_norm = w("blk.%d.attn_q_a_norm.weight", RAD_F32, { c.q_lora });
    L.wq_b = lw(b, m, nm.f("blk.%d.attn_q_b.weight", l), HD, c.q_lora, grp, RAD_SHARD_ROW, m.ar * HD,
                (m.ar + 1) * HD);
    L.wkv = lw(b, m, nm.f("blk.%d.attn_kv.weight", l), hd, D, grp);
    L.kv_norm = w("blk.%d.attn_kv_a_norm.weight", RAD_F32, { hd });
    L.sinks = wts(b, g, nm.f("blk.%d.attn_sinks.weight", l), RAD_F32, { g.n_head }, grp, RAD_SHARD_ROW,
                  m.ar * g.n_head, (m.ar + 1) * g.n_head);
    const int64_t gd = HD / m.gr;
    for (int j = 0; j < m.gr; ++j) {
        const int gi_ = (int)(m.ar * m.gr + j);
        const char* n = nm.f("blk.%d.attn_output_a.g%d.weight", l, gi_);
        DS_TRY(map_rows(b, n, { { ckpt_name(nm.f("blk.%d.attn_output_a.weight", l)), (int)(gi_ * c.o_rank), c.o_rank } }));
        L.wo_a.push_back(lw(b, m, n, c.o_rank, gd, grp, RAD_SHARD_NONE, 0, 0, true));
        if (!L.wo_a.back()) return RAD_E_INVAL;
    }
    const int64_t ok = m.gr * c.o_rank;
    L.wo_b = lw(b, m, nm.f("blk.%d.attn_output_b.weight", l), D, ok, grp, RAD_SHARD_COL, m.ar * ok,
                (m.ar + 1) * ok);
    return L.attn_norm && L.wq_a && L.q_norm && L.wq_b && L.wkv && L.kv_norm && L.sinks && L.wo_b ? RAD_OK
                                                                                                  : RAD_E_INVAL;
}

/* One stage's query-pass block: Layer::layer()'s window-only path over the drafter's rows, its
 * attention over the drafter's cache, with the same fused row/collective ops as the trunk. */
static int dsp_stage_ops(RadBuilder* b, Model& m, Layer& L, int s_idx) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    auto& d = m.dsp;
    const int l = L.l;
    const int64_t Q = d.Q, D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim;
    const std::vector<RadParam> mixp = { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                         RAD_INT("iterations", c.hc_iters), RAD_F64("eps", c.eps),
                                         RAD_F64("hc_eps", c.hc_eps), RAD_STR("dtype", "bf16") };
    const std::vector<RadParam> hcp = { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                        RAD_STR("dtype", "bf16") };
    L.mix_a = op(b, "mhc_mix", mixp, { L.hc_a_fn, L.hc_a_scale, L.hc_a_base }, { d.h0 }, { d.pre_a, d.post, d.comb });
    if (!m.zero) {
        if (s_idx > 0)
            L.pcn_a = post_collapse_norm(b, m, Q, L.attn_norm, d.act.x, d.h1, d.post, d.comb,
                                         d.h0, d.pre_f, d.x, d.xn);
        if (s_idx > 0 && ar_pcn_world(m))
            L.ar_pcn_a = ar_post_collapse_norm(b, m, Q, 0, L.attn_norm, d.act.x, d.h1, d.post,
                                               d.comb, d.h0, d.pre_f, d.x, d.xn);
        if (L.ar_pcn_a)
            L.ar_gpcn_a = ar_gather_post_collapse_norm(b, m, d.st[(size_t)s_idx - 1].moe, Q, L.attn_norm,
                                                       d.h1, d.post, d.comb, d.h0, d.pre_f, d.x, d.xn);
        if (!L.pcn_a) L.cn_a = collapse_norm(b, m, Q, L.attn_norm, d.h0, d.pre_f, d.x, d.xn);
    } else if (s_idx > 0 && ar_pcn_world(m)) {
        L.attn_norm = wt(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { D }, grp_layer(l));
        if (!L.attn_norm) return RAD_E_INVAL;
        L.ar_pcn_a = ar_post_collapse_norm(b, m, Q, 0, L.attn_norm, d.act.x, d.h1, d.post, d.comb,
                                           d.h0, d.pre_f, d.x, d.xn);
        if (L.ar_pcn_a)
            L.ar_gpcn_a = ar_gather_post_collapse_norm(b, m, d.st[(size_t)s_idx - 1].moe, Q, L.attn_norm,
                                                       d.h1, d.post, d.comb, d.h0, d.pre_f, d.x, d.xn);
    }
    if (!L.cn_a && !L.pcn_a) L.col_a = op(b, "mhc_collapse", hcp, {}, { d.h0, d.pre_f }, { d.x });
    if (m.zero) {
        L.attn_fill = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("dtype", "bf16"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { d.attn_out });
    } else {
        if (!L.cn_a && !L.pcn_a) L.norm_a = rmsnorm(b, m, Q, L.attn_norm, D, d.x, d.xn);
        auto ktq_ptr = [&](rad_weight wh) -> const KtqDenseWeight* {
            const auto it = m.wktq.find(wh);
            return it != m.wktq.end() ? &it->second : nullptr;
        };
        auto check_ktq_group = [&](const char* gname, const std::vector<const KtqDenseWeight*>& ws) -> int {
            const KtqDenseWeight* first = nullptr;
            for (const KtqDenseWeight* kw : ws) {
                if (kw->is_ktqi && !rad::ktq::ktq_grid_cb(kw->codebook)) continue;
                if (!first) { first = kw; continue; }
                if (std::strcmp(first->act, kw->act) != 0) {
                    fprintf(stderr, "radiance: deepseek41_ktq: blk.%d %s: one activation mode a "
                                    "shared-input group, got '%s' and '%s'\n",
                            l, gname, first->act, kw->act);
                    return RAD_E_FORMAT;
                }
            }
            return RAD_OK;
        };
        std::vector<const KtqDenseWeight*> xn_ws;
        if (const auto* kw = ktq_ptr(L.wq_a)) xn_ws.push_back(kw);
        if (const auto* kw = ktq_ptr(L.wkv)) xn_ws.push_back(kw);
        if (!xn_ws.empty()) {
            DS_TRY(check_ktq_group("dspark_xn", xn_ws));
            DS_TRY(decl_ktq_aq_vec(L.xn_aq, b, Q, D, "none", 0.0, 0.0, g.act_dtype, xn_ws,
                                   &m.aq_buf, d.xn, 0, 0, false));
            DS_TRY(decl_ktq_prep_vec(L.xn_prep, b, Q, D, g.act_dtype, xn_ws, &m.prep_buf, d.xn,
                                     L.xn_aq.any() ? &L.xn_aq : nullptr, "none", 0.0, 0.0, 0, 0,
                                     false));
        }
        std::vector<const KtqDenseWeight*> qb_ws;
        if (const auto* kw = ktq_ptr(L.wq_b)) qb_ws.push_back(kw);
        if (!qb_ws.empty()) {
            const bool prev_f16 = m.aq_buf.allow_f16_weights;
            m.aq_buf.allow_f16_weights = true;
            const int aq_rc = decl_ktq_aq_vec(L.qb_aq, b, Q, c.q_lora, "rmsnorm", c.eps, 0.0,
                                              g.act_dtype, qb_ws, &m.aq_buf, d.qr, L.q_norm, d.qrn,
                                              true);
            m.aq_buf.allow_f16_weights = prev_f16;
            if (aq_rc != RAD_OK) return aq_rc;
            DS_TRY(decl_ktq_prep_vec(L.qb_prep, b, Q, c.q_lora, g.act_dtype, qb_ws, &m.prep_buf,
                                     d.qr, L.qb_aq.any() ? &L.qb_aq : nullptr, "rmsnorm", c.eps, 0.0,
                                     L.q_norm, d.qrn, true));
        }
        L.q_a = linear(b, m, Q, L.wq_a, c.q_lora, D, d.xn, d.qr, &L.xn_aq,
                       ktq_plane_of(xn_ws, ktq_ptr(L.wq_a)), &L.xn_prep);
        L.kv_g = linear(b, m, Q, L.wkv, hd, D, d.xn, d.kv_, &L.xn_aq,
                        ktq_plane_of(xn_ws, ktq_ptr(L.wkv)), &L.xn_prep);
        L.q_kv = linear_pair(b, m, Q, L.wq_a, L.wkv, c.q_lora, hd, D, d.xn, d.qr, d.kv_);
        L.q_an = rmsnorm(b, m, Q, L.q_norm, c.q_lora, d.qr, d.qrn);
        L.q_b = linear(b, m, Q, L.wq_b, HD, c.q_lora, d.qrn, d.q, &L.qb_aq,
                       ktq_plane_of(qb_ws, ktq_ptr(L.wq_b)), &L.qb_prep);
        if (!L.qb_aq.any() && !L.qb_prep.op)
            L.qb_f = query_norm_pair(b, m, L, Q, d.qr, d.qrn);
        L.q_rope = rope_rows(b, m, Q, g.n_head, hd, 0, d.q, m.cs_a);
        L.kv_f = norm_rope_rt(b, m, Q, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.kv_, d.kvn, m.cs_a);
        if (!L.kv_f) {
            L.kv_n = rmsnorm(b, m, Q, L.kv_norm, hd, d.kv_, d.kvn);
            L.kv_rope = rope_rows(b, m, Q, 1, hd, 0, d.kvn, m.cs_a);
            L.kv_q = roundtrip(b, Q, hd, 32, "fp8_e4m3", "ue8m0", d.kvn);
        }
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, Q), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", d.kv_bs), RAD_STR("kv_dtype", "bf16") },
                     {}, { d.kvn }, {});
        L.kv_fs = norm_rope_rt_store(b, m, Q, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.kv_bs, d.kv_, m.cs_a);
        /* The window of `c.window` context keys before the anchor plus the block's own `block` keys,
         * for every row: each row is placed at its block's last position (apos). */
        L.attn = op(b, "attn_sparse_sink",
                    { RAD_RANGE("M", 1, Q), RAD_INT("heads", g.n_head), RAD_INT("dim", hd),
                      RAD_INT("window", c.window + d.block), RAD_INT("ratio", 0), RAD_INT("topk", 0),
                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)), RAD_STR("dtype", "bf16") },
                    { L.sinks }, { d.q, d.apos }, { d.o });
        L.o_f = rope_rt(b, m, Q, g.n_head, hd, 1, 32, "fp8_e4m3", "ue8m0", d.o, m.cs_a);
        if (!L.o_f) {
            L.o_rope = rope_rows(b, m, Q, g.n_head, hd, 1, d.o, m.cs_a);
            L.o_q = roundtrip(b, Q, HD, 32, "fp8_e4m3", "ue8m0", d.o);
        }
        const int64_t gd = HD / m.gr;
        for (int j = 0; j < m.gr; ++j) {
            if (m.gr > 1 && m.wsc.count(L.wo_a[(size_t)j])) {
                if (!d.oa_group &&
                    !(d.oa_group = decl_b(b, nm.f("dspark_attn_o_lora_group"), RAD_BF16, { Q, c.o_rank })))
                    return RAD_E_INVAL;
                L.o_a.push_back(linear(b, m, Q, L.wo_a[(size_t)j], c.o_rank, gd, d.o, d.oa_group));
                L.o_a_copy.push_back(op(b, "cast",
                                        { RAD_RANGE("M", 1, Q), RAD_INT("n", c.o_rank),
                                          RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                                        {}, { d.oa_group }, { d.oa }));
                if (!L.o_a.back() || !L.o_a_copy.back()) return RAD_E_INVAL;
            } else {
                L.o_a.push_back(linear(b, m, Q, L.wo_a[(size_t)j], c.o_rank, gd, d.o, d.oa));
                L.o_a_copy.push_back(0);
                if (!L.o_a.back()) return RAD_E_INVAL;
            }
        }
        L.o_b = linear(b, m, Q, L.wo_b, D, m.gr * c.o_rank, d.oa, d.attn_out);
        if ((!L.cn_a && !L.pcn_a && !L.norm_a) || !L.q_a || !L.q_an || !L.q_b || !L.q_rope || !L.kv_g ||
            (!L.kv_f && (!L.kv_n || !L.kv_rope)) || !L.kv_st || !L.attn || (!L.o_f && !L.o_rope) || !L.o_b)
            return RAD_E_INVAL;
    }
    if (g.world > 1)
        L.ar_attn = op(b, "all_reduce",
                       { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, Q * D), RAD_STR("dtype", "bf16"),
                         RAD_INT("exact", g.wire_exact), RAD_INT("min_bytes", g.wire_min_bytes) },
                       {}, { d.attn_out }, { d.attn_out });
    L.post_a = op(b, "mhc_post", hcp, {}, { d.attn_out, d.h0, d.post, d.comb }, { d.h1 });
    L.mix_f = op(b, "mhc_mix", mixp, { L.hc_f_fn, L.hc_f_scale, L.hc_f_base }, { d.h1 }, { d.pre_f, d.post, d.comb });
    L.pcn_f = post_collapse_norm(b, m, Q, L.ffn_norm, d.attn_out, d.h0, d.post, d.comb,
                                 d.h1, d.pre_a, d.x, d.act.x);
    if (L.pcn_f && ((L.ar_attn && g.world == 3) || (g.world == 8 && attn_pcn_asked())))
        L.ar_pcn_f = ar_post_collapse_norm(b, m, Q, 0, L.ffn_norm, d.attn_out, d.h0, d.post,
                                           d.comb, d.h1, d.pre_a, d.x, d.act.x);
    if (!L.pcn_f) L.cn_f = collapse_norm(b, m, Q, L.ffn_norm, d.h1, d.pre_a, d.x, d.act.x);
    if (!L.pcn_f && !L.cn_f) {
        L.col_f = op(b, "mhc_collapse", hcp, {}, { d.h1, d.pre_a }, { d.x });
        L.norm_f = rmsnorm(b, m, Q, L.ffn_norm, D, d.x, d.act.x);
    }
    MoeQ::Src s;
    s.norm = nullptr;
    moe_names(m, l, &s);
    s.cfg.n_expert_all = d.n_expert;
    s.cfg.n_expert = d.ne_rank;
    s.cfg.expert_base = d.ne_base;
    s.cfg.probed_expert = s.cfg.expert_base;
    s.cfg.top_k = d.top_k;
    s.cfg.n_ff_exp = c.n_ff;
    s.cfg.n_ff_shared = g.n_ff;
    s.cfg.n_ff_shared_all = c.n_ff;
    s.cfg.shared_lo = m.sh_lo;
    s.cfg.shared_hi = m.sh_hi;
    s.cfg.rows = Q;
    s.cfg.norm_topk = c.norm_topk;
    s.cfg.sigmoid_router = 1;
    s.cfg.router_score = "sqrtsoftplus";
    s.cfg.route_scale = c.route_scale;
    s.cfg.swiglu_limit = c.swiglu_limit;
    s.cfg.swiglu_quant = 1;
    s.cfg.shared_ungated = 1;
    s.cfg.shared_one_external = d.shared_one != 0;
    s.cfg.router_fuse = ds41_opt_on("RADIANCE_DS41_ROUTER1") ? 1 : 0;
    s.cfg.router_fuse_rows = kRouter1Rows;
    MoeQ::Wire dlw = d.mw;
    DS_TRY(declare_experts(b, m, L, l, s, dlw, true));
    L.post_f = op(b, "mhc_post", hcp, {}, { d.act.x, d.h1, d.post, d.comb }, { d.h0 });
    return L.mix_a && (L.cn_a || L.pcn_a || L.col_a) && L.post_a && L.mix_f &&
           (L.pcn_f || L.cn_f || (L.col_f && L.norm_f)) && L.post_f ? RAD_OK : RAD_E_INVAL;
}

/* Everything of the drafter past the trunk's head (declaration order is the buffer planner's
 * liveness: the drafter's passes run after the whole trunk step, as arch/llama_fp8 declares its own). */
/* The DSpark Markov walk over the whole vocabulary (stock libr4d dspark_walk_step):
 * form 0 reads each succ row per thread, form 1 stages 128-byte coalesced lines through LDS
 * (bit-identical, faster on gfx1201 for rank <= 256). Default to form 1 when rank <= 256;
 * RADIANCE_DS41_DSPARK_WALK_FORM=0|1 overrides. Returns -1 when dspark_walk is off. */
static int dsp_walk_form(const RadBuildCtx* ctx, int64_t rank) {
    if (!ctx->dspark_walk) return -1;
    if (const char* e = std::getenv("RADIANCE_DS41_DSPARK_WALK_FORM"); e && *e) {
        if (e[0] == '0' && !e[1]) return 0;
        if (e[0] == '1' && !e[1]) return rank <= 256 ? 1 : 0;
    }
    if (ctx->dspark_walk >= 2) return rank <= 256 ? 1 : 0;
    return rank <= 256 ? 1 : 0;
}

static int dsp_declare(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    auto& d = m.dsp;
    const int64_t T = g.max_tok, Q = d.Q, D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim;
    const int64_t R = d.cand;
    auto bf = [&](const char* n, std::initializer_list<int64_t> s) { return decl_b(b, nm.f("%s", n), RAD_BF16, s); };

    /* ---- buffers: the context pass (a trunk step's rows), the query pass (Q rows), the head */
    d.c = bf("dspark_main", { T, D });
    d.cn = bf("dspark_main_normed", { T, D });
    d.ckv = bf("dspark_ctx_kv", { T, hd });
    d.ckvn = bf("dspark_ctx_kv_normed", { T, hd });
    d.x = bf("dspark_collapsed", { Q, D });
    d.xn = bf("dspark_normed", { Q, D });
    d.h0 = bf("dspark_streams", { Q, c.hc * D });
    d.h1 = bf("dspark_streams_next", { Q, c.hc * D });
    d.pre_a = decl_b(b, nm.f("dspark_pre_attn"), RAD_F32, { Q, c.hc });
    d.pre_f = decl_b(b, nm.f("dspark_pre_ffn"), RAD_F32, { Q, c.hc });
    d.post = decl_b(b, nm.f("dspark_post"), RAD_F32, { Q, c.hc });
    d.comb = decl_b(b, nm.f("dspark_comb"), RAD_F32, { Q, c.hc * c.hc });
    d.qr = bf("dspark_q_lora", { Q, c.q_lora });
    d.qrn = bf("dspark_q_lora_normed", { Q, c.q_lora });
    d.q = bf("dspark_q", { Q, HD });
    d.kv_ = bf("dspark_kv", { Q, hd });
    d.kvn = bf("dspark_kv_normed", { Q, hd });
    d.o = bf("dspark_attn_o", { Q, HD });
    d.oa = bf("dspark_attn_o_lora", { Q, m.gr * c.o_rank });
    d.attn_out = bf("dspark_attn_out", { Q, D });
    d.poff = decl_b(b, nm.f("dspark_pos_offset"), RAD_I32, { Q, 1 });
    d.apos = decl_b(b, nm.f("dspark_attn_pos"), RAD_I32, { Q, 1 });
    d.act.x = bf("dspark_ffn_normed", { Q, D });
    d.act.group = RAD_SCALE_GROUP;
    d.act.q = decl_b(b, nm.f("dspark_ffn_normed_q"), RAD_F8E4M3, { Q, D });
    d.act.s = decl_b(b, nm.f("dspark_ffn_normed_s"), RAD_F32, { Q, D / RAD_SCALE_GROUP });
    auto& mw = d.mw;
    mw.x = d.x;
    mw.h = d.act;
    mw.logits = decl_b(b, nm.f("dspark_router_logits"), RAD_F32, { Q, d.n_expert });
    mw.ids = decl_b(b, nm.f("dspark_expert_ids"), RAD_I32, { Q, d.top_k });
    mw.ew = decl_b(b, nm.f("dspark_expert_weights"), RAD_F32, { Q, d.top_k });
    mw.eoff = decl_b(b, nm.f("dspark_expert_offsets"), RAD_I32, { d.n_expert + 1 });
    if (m.mw.ecnt_pitch > 0 && d.n_expert == c.n_expert) {   /* RADIANCE_DS41_RTAB: the stages' rows */
        mw.ecnt = m.mw.ecnt;
        mw.ecnt_pitch = m.mw.ecnt_pitch;
    } else {
        /* Persistent for the same reason as the trunk's (expert_counts above). */
        mw.ecnt = decl_b(b, nm.f("dspark_expert_counts"), RAD_I32, { d.n_expert }, RAD_BUF_PERSIST);
    }
    mw.sorted = decl_b(b, nm.f("dspark_expert_sorted"), RAD_I32, { Q * d.top_k });
    mw.egu = bf("dspark_expert_gate_up", { Q * d.top_k, 2 * c.n_ff });
    mw.eff.x = bf("dspark_expert_ff", { Q * d.top_k, c.n_ff });
    mw.eff.group = RAD_SCALE_GROUP;
    mw.eff.q = decl_b(b, nm.f("dspark_expert_ff_q"), RAD_F8E4M3, { Q * d.top_k, c.n_ff });
    mw.eff.s = decl_b(b, nm.f("dspark_expert_ff_s"), RAD_F32, { Q * d.top_k, c.n_ff / RAD_SCALE_GROUP });
    mw.edn = bf("dspark_expert_down", { Q * d.top_k, D });
    if (g.n_ff > 0) {
        mw.sgu = bf("dspark_shared_gate_up", { Q, 2 * g.n_ff });
        mw.sff.x = bf("dspark_shared_ff", { Q, g.n_ff });
    }
    mw.sout = bf("dspark_shared_out", { Q, D });
    mw.sgate = bf("dspark_shared_one", { Q, 1 });
    if (g.n_ff > 0 && (ds41_switch("RADIANCE_DS41_NOFILL") || (m.trim & kTrimOnes))) {
        d.shared_one = op(b, "fill",
                          { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "bf16"),
                            RAD_F64("value", 1.0) },
                          {}, {}, { mw.sgate });
        if (!d.shared_one) return RAD_E_INVAL;
    }
    d.fin = bf("dspark_final", { Q, D });
    d.rows = bf("dspark_head_in", { Q, D });
    d.logits = decl_b(b, nm.f("dspark_logits"), RAD_F32, { Q, g.n_vocab });
    d.cand_ = decl_b(b, nm.f("dspark_cand"), RAD_I32, { Q, R });
    d.unary = decl_b(b, nm.f("dspark_unary"), RAD_F32, { Q, R });
    if (g.world > 1) {
        d.pairs = decl_b(b, nm.f("dspark_pairs"), RAD_F32, { Q, R, 2 });
        d.gath = decl_b(b, nm.f("dspark_pairs_all"), RAD_F32, { Q, (int64_t)g.world * R, 2 });
    }
    /* The proposal buffer (RadDrafterDecl::proposal), `block` tokens a sequence. */
    d.tokens = decl_b(b, nm.f("dspark_tokens"), RAD_I32, { g.max_seqs, d.block });
    if (!d.c || !d.cn || !d.ckv || !d.ckvn || !d.x || !d.h0 || !d.logits || !d.tokens) return RAD_E_INVAL;

    /* ---- weights */
    d.st.resize((size_t)d.n_stage);
    for (int s = 0; s < d.n_stage; ++s) DS_TRY(dsp_stage_weights(b, m, d.st[(size_t)s], s));
    const int64_t nt = (int64_t)d.taps.size();
    /* The context pass runs on the attention ranks only (an attention-zero rank keeps no keys). */
    if (!m.zero) {
        d.fc = lw(b, m, nm.f("dspark.fc.weight"), D, nt * D, grp_model());
        d.main_norm = wt(b, nm.f("dspark.enc.output_norm.weight"), RAD_F32, { D }, grp_model());
        if (!d.fc || !d.main_norm) return RAD_E_INVAL;
    }
    d.norm = wt(b, nm.f("dspark.output_norm.weight"), RAD_F32, { D }, grp_model());
    /* The Markov head's tables, [vocab, rank] each and replicated: the walk gathers rows by global id. */
    d.mk1 = wt(b, nm.f("dspark.markov_w1.weight"), RAD_BF16, { c.n_vocab, d.rank }, grp_model(), RAD_ACCESS_VOCAB);
    d.mk2 = wt(b, nm.f("dspark.markov_w2.weight"), RAD_BF16, { c.n_vocab, d.rank }, grp_model(), RAD_ACCESS_VOCAB);
    if (!d.norm || !d.mk1 || !d.mk2) return RAD_E_INVAL;

    /* ---- the context pass, and the drafter's window cache: the context keys of every committed
     * position plus, past them, the block keys a query pass writes (the next context pass overwrites
     * them). Declared right before the first store, whose block_size fixes the group's. */
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_WINDOW;
    kd.dtype = RAD_BF16;
    kd.window = c.window + d.block + g.max_spec;
    kd.n_head_kv = 1;
    kd.head_dim = hd / 2;
    const std::vector<RadParam> stp = { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                                        RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16") };
    if (m.zero) {
        if (!(d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd))) return RAD_E_INVAL;
        d.sizing = op(b, "kv_store", stp, {}, { d.ckvn }, {});   /* fixes the block size; never issued */
        d.kv_bs = rad_kv_block_size(b, d.kv);
        if (d.kv_bs < 1) return RAD_E_INVAL;
    } else {
        d.c_tab = op(b, "rope_table",
                     { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta),
                       RAD_F64("scale", 1.0), RAD_STR("dtype", "f32") },
                     {}, {}, { m.cs_a });
        d.c_fc = linear(b, m, T, d.fc, D, nt * D, d.src, d.c);
        d.c_norm = rmsnorm(b, m, T, d.main_norm, D, d.c, d.cn);
        std::vector<const KtqDenseWeight*> ctx_ws;
        for (const auto& L : d.st) {
            const auto it = m.wktq.find(L.wkv);
            if (it != m.wktq.end()) ctx_ws.push_back(&it->second);
        }
        if (ctx_ws.size() == d.st.size() && !ctx_ws.empty() && ctx_ws.size() <= KTQI_AQ_MAX_PLANES) {
            const KtqDenseWeight* first = nullptr;
            for (const KtqDenseWeight* kw : ctx_ws) {
                if (kw->is_ktqi && !rad::ktq::ktq_grid_cb(kw->codebook)) continue;
                if (!first) { first = kw; continue; }
                if (std::strcmp(first->act, kw->act) != 0) {
                    fprintf(stderr, "radiance: deepseek41_ktq: dspark.enc.output_norm: one "
                                    "activation mode a shared-input group, got '%s' and '%s'\n",
                            first->act, kw->act);
                    return RAD_E_FORMAT;
                }
            }
            const bool prev_f16 = m.aq_buf.allow_f16_weights;
            m.aq_buf.allow_f16_weights = true;
            const int aq_rc = decl_ktq_aq_vec(d.ctx_aq, b, T, D, "rmsnorm", c.eps, 0.0,
                                              g.act_dtype, ctx_ws, &m.aq_buf, d.c, d.main_norm,
                                              d.cn, true);
            m.aq_buf.allow_f16_weights = prev_f16;
            if (aq_rc != RAD_OK) return aq_rc;
            DS_TRY(decl_ktq_prep_vec(d.ctx_prep, b, T, D, g.act_dtype, ctx_ws, &m.prep_buf, d.c,
                                     d.ctx_aq.any() ? &d.ctx_aq : nullptr, "rmsnorm", c.eps, 0.0,
                                     d.main_norm, d.cn, true));
        }
        const bool use_ctx_ktq = ctx_ws.size() == d.st.size() && ctx_ws.size() <= KTQI_AQ_MAX_PLANES;
        for (size_t s_i = 0; s_i < d.st.size(); ++s_i) {
            auto& L = d.st[s_i];
            const KtqDenseWeight* kw = use_ctx_ktq ? ctx_ws[s_i] : nullptr;
            L.d_kv = linear(b, m, T, L.wkv, hd, D, d.cn, d.ckv,
                            use_ctx_ktq ? &d.ctx_aq : nullptr,
                            use_ctx_ktq ? ktq_plane_of(ctx_ws, kw) : 0,
                            use_ctx_ktq ? &d.ctx_prep : nullptr);
            L.d_kv_f = norm_rope_rt(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.ckv, d.ckvn, m.cs_a);
            if (!L.d_kv_f) {
                L.d_kvn = rmsnorm(b, m, T, L.kv_norm, hd, d.ckv, d.ckvn);
                L.d_kvrope = rope_rows(b, m, T, 1, hd, 0, d.ckvn, m.cs_a);
                L.d_kvq = roundtrip(b, T, hd, 32, "fp8_e4m3", "ue8m0", d.ckvn);
            }
            if (!d.kv && !(d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd))) return RAD_E_INVAL;
            L.d_kvst = op(b, "kv_store", stp, {}, { d.ckvn }, {});
            if (!d.kv_bs) {
                d.kv_bs = rad_kv_block_size(b, d.kv);
                if (d.kv_bs < 1) return RAD_E_INVAL;
            }
            L.d_kv_fs = norm_rope_rt_store(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0",
                                           d.kv_bs, d.ckv, m.cs_a);
            if (!L.d_kv || (!L.d_kv_f && (!L.d_kvn || !L.d_kvrope)) || !L.d_kvst) return RAD_E_INVAL;
        }
        if (!d.c_tab || !d.c_fc || !d.c_norm) return RAD_E_INVAL;
    }
    if (d.kv_bs < 1) return RAD_E_INVAL;
    for (const auto& L : d.st) DS_TRY(rad_bind_layer_kv(b, L.l, d.kv));
    if (m.zero) DS_TRY(rad_kv_group_zero(b, d.kv));

    /* ---- the query pass: [anchor, noise ...] embedded by the trunk's table into hc copies */
    const auto tt = m.wty.find(m.token);
    if (tt != m.wty.end())
        d.embed = op(b, "embed_lookup_ggml",
                     { RAD_RANGE("M", 1, Q), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("type", tt->second), RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { d.x });
    else
        d.embed = op(b, "embed_lookup",
                     { RAD_RANGE("M", 1, Q), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { d.x });
    if (g.world > 1)
        d.embed_ar = op(b, "all_reduce",
                        { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, Q * D), RAD_STR("dtype", "bf16"),
                          RAD_INT("exact", 1) },
                        {}, { d.x }, { d.x });
    d.expand = op(b, "cast", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                  {}, { d.x }, { d.h0 });
    d.pre0 = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", c.hc), RAD_STR("dtype", "f32"), RAD_F64("value", 0.0) },
                {}, {}, { d.pre_f });
    d.pre1 = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "f32"), RAD_F64("value", 1.0) },
                {}, {}, { d.pre_f });
    if (!m.zero) {
        d.q_tab = op(b, "rope_table",
                     { RAD_RANGE("M", 1, Q), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                       RAD_STR("dtype", "f32") },
                     {}, {}, { m.cs_a });
    }
    /* apos = position + (block - 1 - row % block): each row at its block's last position. */
    d.poff_op = op(b, "iota", { RAD_RANGE("M", 1, Q), RAD_INT("start", d.block - 1), RAD_INT("step", -1),
                                RAD_INT("period", d.block) },
                   {}, {}, { d.poff });
    d.apos_op = op(b, "add", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "i32") }, {}, { d.poff },
                   { d.apos });
    if (!d.embed || !d.expand || !d.pre0 || !d.pre1 || (!m.zero && !d.q_tab) || !d.poff_op || !d.apos_op)
        return RAD_E_INVAL;
    for (int s = 0; s < d.n_stage; ++s) DS_TRY(dsp_stage_ops(b, m, d.st[(size_t)s], s));
    for (size_t i = 0; i + 1 < d.st.size(); ++i) d.st[i].moe.xp_next = &d.st[i + 1].moe;
    for (size_t i = 0; i + 1 < d.st.size(); ++i) {
        if (!d.st[i + 1].ar_pcn_a) continue;
        d.st[i].moe.ar_out = true;
        d.st[i].moe.ar_out_take = kArOutWideNormKtq;
        if (d.st[i + 1].ar_gpcn_a)
            d.st[i].moe.gather_norm_rows = std::min<int64_t>(Q, ar_wide_norm_max_rows_ktq(m.g));
    }

    /* ---- the head: the last stage's ffn gates collapse the streams, its norm, the trunk's lm_head */
    d.pcn_fin = post_collapse_norm(b, m, Q, d.norm, d.act.x, d.h1, d.post, d.comb,
                                   d.h0, d.pre_f, d.x, d.fin);
    if (d.pcn_fin && !d.st.empty() && ar_pcn_world(m)) {
        d.ar_pcn_fin = ar_post_collapse_norm(b, m, Q, 0, d.norm, d.act.x, d.h1, d.post, d.comb,
                                             d.h0, d.pre_f, d.x, d.fin);
        if (d.ar_pcn_fin) {
            d.ar_gpcn_fin = ar_gather_post_collapse_norm(b, m, d.st.back().moe, Q, d.norm, d.h1,
                                                         d.post, d.comb, d.h0, d.pre_f, d.x, d.fin);
            d.st.back().moe.ar_out = true;
            d.st.back().moe.ar_out_take = kArOutWideNormKtq;
            if (d.ar_gpcn_fin)
                d.st.back().moe.gather_norm_rows = std::min<int64_t>(Q, ar_wide_norm_max_rows_ktq(m.g));
        }
    }
    if (!d.pcn_fin) d.cn_fin = collapse_norm(b, m, Q, d.norm, d.h0, d.pre_f, d.x, d.fin);
    if (!d.pcn_fin && !d.cn_fin) {
        d.contract = op(b, "mhc_collapse",
                        { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                        {}, { d.h0, d.pre_f }, { d.x });
        d.fnorm = rmsnorm(b, m, Q, d.norm, D, d.x, d.fin);
    }
    d.gather = op(b, "gather_rows", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("dtype", "bf16") }, {},
                  { d.fin }, { d.rows });
    DS_TRY(declare_head(b, m, Q, d.rows, d.logits, "dspark_head_bf16", "dspark_head_pad",
                        "dspark_head_span", g.n_vocab, true, &d.head_st));
    d.head_qa = d.head_st.qa;
    d.head = d.head_st.op;
    d.head_cast = d.head_st.cast;
    d.head_bf = d.head_st.bf;
    /* The candidates: this rank's top-R of its vocabulary shard, merged to the global top-R across
     * ranks (ties to the lower id, as an unsharded top-R). */
    if (g.world > 1) {
        d.topk = op(b, "row_topk", { RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab), RAD_INT("R", R),
                                     RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "f32") },
                    {}, { d.logits }, { d.cand_, d.unary, d.pairs });
        d.pgather = op(b, "all_gather", { RAD_INT("world_size", g.world), RAD_INT("numel", Q * R * 2),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", R * 2) },
                       {}, { d.pairs }, { d.gath });
        d.merge = op(b, "row_topk_merge", { RAD_RANGE("M", 1, Q), RAD_INT("R", R), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", "f32") },
                     {}, { d.gath }, { d.cand_, d.unary });
        if (!d.pgather || !d.merge) return RAD_E_INVAL;
    } else {
        d.topk = op(b, "row_topk", { RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab), RAD_INT("R", R), RAD_STR("dtype", "f32") },
                    {}, { d.logits }, { d.cand_, d.unary });
    }
    /* The Markov walk: logits[i] + W2 . W1[prev(i)], prev(0) the anchor, greedily (dflash_select with no
     * hidden projection is exactly that bigram over the candidates). */
    d.select = op(b, "dflash_select",
                  { RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", d.block), RAD_INT("top_k", R),
                    RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block),
                    RAD_STR("dtype", "bf16") },
                  { d.mk1, d.mk2 }, { d.cand_, d.unary }, { d.tokens });
    if ((!d.pcn_fin && !d.cn_fin && (!d.contract || !d.fnorm)) || !d.gather || !d.head || !d.topk || !d.select)
        return RAD_E_INVAL;
    if (ctx->draft_coupling) {
        if (d.block > RAD_MTP_COUPLE_MAX_ROUNDS || R > RAD_DFLASH_COUPLE_MAX_K ||
            d.rank > RAD_DFLASH_COUPLE_MAX_R || d.rank % RAD_DFLASH_EDGE_PARTS ||
            !rad_op_declared(b, "dflash_couple_propose"))
            return RAD_E_UNSUPPORTED;
        d.draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                         { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
        d.state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                         { d.block, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS }, RAD_BUF_PERSIST);
        if (!d.draws || !d.state) return RAD_E_INVAL;
        d.propose = op(b, "dflash_couple_propose",
                       { RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", d.block), RAD_INT("top_k", R),
                         RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block),
                         RAD_INT("max_rounds", d.block), RAD_F64("q_temp", d.q_temp) },
                       { d.mk1, d.mk2 }, { d.cand_, d.unary, d.draws, d.tokens }, { d.tokens, d.state });
        if (!d.propose || !rad_op_resolved(b, d.propose)) return RAD_E_UNSUPPORTED;
        rad_note(b, "DSpark coupled walk over %lld candidates, draft temperature %g. "
                    "Sampling preserves the target distribution but can change fixed-seed tokens.",
                 (long long)R, d.q_temp);
    }
    /* The full-vocabulary walk beside it, under dspark-walk (dsp_walk_form). Every
     * rank scores its own vocabulary shard (the head's logits are vocab-sharded) and the ranks agree on each
     * step's token through one all_gather of a u64 key (in a 16-byte slot) a sequence: the score's ordered bits
     * and the id's complement, ties to the lower id, so every rank derives the same token from the same gathered
     * bytes. A step costs a shard scan and a gather; the last merge writes the last token. One rank: the
     * reference op dflash_markov_greedy_f32 over the whole vocabulary. Declared after the top-K walk, so the
     * planner keeps the logits live to the last step. Where no loaded kernel serves it, nothing is issued and
     * the top-K walk runs. */
    if (const int wform = dsp_walk_form(ctx, d.rank); wform >= 0) {
        d.wseqs = Q / d.block;
        d.wform = wform;
        const int64_t KR = ds41walk::plane_rows(d.block, d.wseqs);
        bool wok = d.wseqs >= 1;
        if (wok && g.world > 1 && !rad_op_declared(b, "dspark_walk_step")) {
            wok = false;   /* no loaded kernel plugin declares it (libr4d does) */
        } else if (wok && g.world > 1) {
            /* 16-byte key slots (ds41_walk_geom.h): the card's all-gather moves whole 16-byte words a row. */
            d.wkeys = decl_b(b, nm.f("dspark_walk_keys"), RAD_F32, { KR, ds41walk::keys_cols() });
            d.wgath = decl_b(b, nm.f("dspark_walk_keys_all"), RAD_F32, { KR, ds41walk::gath_cols(g.world) });
            d.wfill = op(b, "fill", { RAD_RANGE("M", 1, KR), RAD_INT("n", ds41walk::keys_cols()), RAD_STR("dtype", "f32"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { d.wkeys });
            d.wag = op(b, "all_gather", { RAD_INT("world_size", g.world), RAD_INT("numel", ds41walk::gather_numel(d.wseqs)),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", ds41walk::gather_row()) },
                       {}, { d.wkeys }, { d.wgath });
            for (int64_t l = 0; l <= d.block; ++l) {
                const rad_op w = fused(b, "dspark_walk_step",
                                       { RAD_RANGE("M", 1, d.wseqs), RAD_INT("step", l), RAD_INT("steps", d.block),
                                         RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("N", g.n_vocab),
                                         RAD_INT("vocab_off", g.vocab_off), RAD_INT("world", g.world),
                                         RAD_INT("anchor_stride", d.block), RAD_STR("dtype", "f32"),
                                         RAD_INT("form", wform) },
                                       { d.mk1, d.mk2 }, { d.logits, d.wgath, d.wkeys }, { d.wkeys, d.tokens });
                wok = wok && w != 0;   /* declared optionally, and a kernel serves it on this device */
                d.wstep.push_back(w);
            }
            wok = wok && d.wkeys && d.wgath && d.wfill && d.wag && rad_op_resolved(b, d.wfill) &&
                  rad_op_resolved(b, d.wag);
        } else if (wok) {
            const int64_t tiles = (c.n_vocab + 63) / 64;
            d.wts = decl_b(b, nm.f("dspark_walk_tile_scores"), RAD_F32, { d.wseqs, tiles });
            d.wtt = decl_b(b, nm.f("dspark_walk_tile_tokens"), RAD_I32, { d.wseqs, tiles });
            d.wmarkov = fused(b, "dflash_markov_greedy_f32",
                              { RAD_RANGE("M", 1, d.wseqs), RAD_INT("steps", d.block), RAD_INT("rank", d.rank),
                                RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block), RAD_STR("dtype", "bf16") },
                              { d.mk1, d.mk2 }, { d.logits }, { d.wts, d.wtt, d.tokens });
            wok = d.wts && d.wtt && d.wmarkov != 0;
        }
        if (wok) {
            rad_note(b, "DSpark: the full-vocabulary Markov walk (%s, form %d), %lld sequences a pass",
                     d.wfill ? "a dspark_walk_step a step on the rank's shard + an all_gather of the keys"
                             : "dflash_markov_greedy_f32", wform, (long long)d.wseqs);
            if (ctx->rank == 0)
                fprintf(stderr, "radiance: deepseek41: DSpark: the full-vocabulary Markov walk (%s over %d "
                                "rank(s), form %d, %lld sequences a pass; dspark-walk)\n",
                        d.wfill ? "dspark_walk_step a step + all_gather" : "dflash_markov_greedy_f32", g.world, wform,
                        (long long)d.wseqs);
        } else {
            /* Anything declared stays unissued: the top-K walk runs. */
            d.wfill = d.wag = d.wmarkov = 0;
            d.wstep.clear();
            rad_note(b, "DSpark full-vocabulary walk not declared: no kernel serves %s; the top-%lld walk only",
                     g.world > 1 ? "dspark_walk_step" : "dflash_markov_greedy_f32", (long long)R);
            if (ctx->rank == 0)
                fprintf(stderr, "radiance: deepseek41: dspark-walk is on but no loaded kernel serves %s: "
                                "the walk stays the head's top %lld\n",
                        g.world > 1 ? "dspark_walk_step" : "dflash_markov_greedy_f32", (long long)R);
        }
    }

    RadDrafterDecl drf{};
    drf.name = "dspark";
    drf.kind = RAD_DRAFT_BLOCK;
    drf.depth = (int)d.block;
    drf.block = d.block;
    drf.proposal = d.tokens;
    drf.proposal_pitch = d.block;
    /* The query block's first row reads back `window` keys before itself. */
    drf.window = c.window + 1;
    drf.mask_token = (int32_t)d.noise;
    DS_TRY(rad_declare_drafter(b, &drf));
    rad_note(b, "DSpark drafter: %d stages at absolute layers %d..%d (window-only V4 blocks, %lld experts top-%lld), "
                "taps before %zu trunk layer(s), one pass over [anchor, noise %lld x %lld] proposes %lld tokens; "
                "attention over %lld context keys + the block's own; Markov rank %lld walked over the head's top %lld; "
                "the confidence head is not applied",
             d.n_stage, d.base, d.base + d.n_stage - 1, (long long)d.n_expert, (long long)d.top_k, d.taps.size(),
             (long long)d.noise, (long long)(d.block - 1), (long long)d.block, (long long)c.window,
             (long long)d.rank, (long long)R);
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS)
        return RAD_E_INVAL;
    /* fp8: the compressed latent and index-key entries as block-scaled E4M3 (rad_kv_fp8.h). Each
     * holds quant_roundtrip's values (e2m1 codes x an E4M3 scale a 16; x a power of two a 32), which
     * E4M3 codes and a scale byte a block hold exactly, so the attention reads the bf16 cache's
     * bits. The window, the compressor's tail, the Engram and the drafter stay as they are. */
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_F8E4M3) {
        fprintf(stderr, "radiance: deepseek41: --kv-cache-dtype %s; its caches hold bf16, or with "
                        "fp8 the compressed latent and index keys as exact E4M3 entries\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    /* A sizing declare (shape_probe) runs after the real one and leaves it in place; see
     * probe_model. */
    const int bslot = rad_build_slot(ctx);
    if (bslot < 0 || bslot >= MAX_SLOTS) return RAD_E_INVAL;
    const Model* real = ctx->shape_probe ? models[bslot].get() : nullptr;
    if (ctx->shape_probe && !real) return RAD_E_STATE;
    auto& slot = ctx->shape_probe ? probe_model : models[bslot];
    slot = std::make_unique<Model>();
    struct ProbeReset {
        std::unique_ptr<Model>* ptr = nullptr;
        ~ProbeReset() {
            if (ptr) ptr->reset();
        }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    auto& m = *slot;
    if (ctx->kv_dtype == RAD_F8E4M3) {
        m.lat_kvf = RAD_KVF_E4M3_E4M3_16;
        m.idx_kvf = RAD_KVF_E4M3_UE8M0_32;
    }
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    KtqActScope ktq_scope(meta, "deepseek41_ktq");
    DS_TRY(read_cfg(m.c, meta));
    m.trim = step_trims;
    m.release = is_release(meta);
    m.vl = ctx->max_enc_patches > 0;
    m.n_stage = (int)gi(meta, "nextn_predict_layers", 0);
    naming = &m;
    struct NamingReset {
        ~NamingReset() { naming = nullptr; }
    } naming_reset{};
    DS_TRY(geometry(m, ctx));
    DS_TRY(e2_rows(m));
    DS_TRY(dsp_config(b, m, meta, ctx));
    const auto& c = m.c;
    auto& g = m.g;
    int64_t rmin = 0;
    for (int l = 0; l < c.n_layer; ++l)
        if (c.ratio[(size_t)l] > 0 && (rmin == 0 || c.ratio[(size_t)l] < rmin)) rmin = c.ratio[(size_t)l];
    m.work = g.max_tok + g.max_seqs;
    /* What a sizing declare keeps at the real declare's height, because the step issues it there
     * whatever the step's rows (every other activation is addressed by the step's own rows, T):
     * - the compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows after
     *   them: comp_pooled, comp_latent, index_k ...), issued at m.work at a tailed source;
     * - the DSpark drafter's query-pass planes, Q rows (block rows a drafting sequence), and the
     *   walk's planes sized from Q. A query pass runs at the level that holds its rows, and the core
     *   lends nothing below max_seqs * (1 + depth) rows, so these are the real ones at every level
     *   anyway; kept explicit so a level never declares them shorter. The context pass's rows
     *   (dspark_src, dspark_main, dspark_ctx_kv) are the trunk step's rows and follow T like the
     *   trunk's: the trunk step writes dspark_src and its context pass reads it at the same level. */
    if (real) {
        m.work = real->work;
        if (m.dsp.on && real->dsp.on) m.dsp.Q = real->dsp.Q;
    }
    m.cmax = g.max_ctx / std::max<int64_t>(rmin, 1) + 1;
    index_runs(m, real);
    m.overlap = real ? real->overlap : overlap_on(g, m.aw, m.zero);
    const int64_t T = g.max_tok, D = c.n_embd;
    const int64_t v0 = g.vocab_off, v1 = g.vocab_off + g.n_vocab;
    bool head_is_ktqi = false;
    int head_r16 = 0;
    m.head_vocab = g.n_vocab;
    m.head_rows = g.n_vocab;
    m.head_col_off = 0;
    m.head_padded = false;
    {
        const char* hn = nm.f("output.weight");
        DS_TRY(map_copy(b, hn, ckpt_name(hn)));
        RadEncoding he{};
        if (weight_enc(b, hn, &he) && ktqi_encoding_is(&he)) {
            int em = 0, ecb = 0, st = 0;
            int64_t er = 0, ec = 0;
            if (ktqi_encoding_read_r16(&he, &em, &ecb, &st, &er, &ec, &head_r16) != RAD_OK)
                return RAD_E_FORMAT;
            head_is_ktqi = true;
            if (head_r16 && g.world > 1) {
                m.head_vocab = g.n_vocab_all;
                m.head_rows = g.n_vocab_all;
            } else if (g.world > 1 && (v0 % 128 || v1 % 128)) {
                const int64_t span_lo = (v0 / 128) * 128;
                const int64_t span_hi = ((v1 + 127) / 128) * 128;
                if (span_hi <= g.n_vocab_all) {
                    m.head_rows = span_hi - span_lo;
                    m.head_col_off = v0 - span_lo;
                    m.head_padded = true;
                }
            }
        }
    }
    const char* ple_opt = (meta && meta->options && meta->n_options > 0)
                              ? rad_param_gets(meta->options, meta->n_options, "engram-placement", "auto")
                              : "auto";
    if (!ple_opt || std::strcmp(ple_opt, "auto") == 0) ple_opt = rad::ktq::eblock_placement_env();
    if (std::strcmp(ple_opt, "disk") != 0 && std::strcmp(ple_opt, "ram") != 0 &&
        std::strcmp(ple_opt, "vram") != 0) {
        fprintf(stderr, "radiance: deepseek41: engram-placement '%s' is none of auto, disk, ram, or vram\n",
                ple_opt);
        return RAD_E_INVAL;
    }
    const char* ple_site = std::strcmp(ple_opt, "ram") == 0 ? "ram"
                         : std::strcmp(ple_opt, "vram") == 0 ? "vram"
                                                             : "disk";
    m.ple_te = RadEncoding{};
    m.ple_te_known = false;
    m.ple_host = KtqHostTable{};
    if (!c.ple.empty()) {
        const char* tn = nm.f("per_layer_token_embd.weight");
        if (m.release) {
            for (size_t i = 0; i < c.ple.size(); i += 8) {
                std::vector<const char*> parts;
                for (size_t k = i; k < c.ple.size() && k < i + 8; ++k)
                    parts.push_back(nm.ckpt("layers.%lld.engram.embed.weight", (long long)c.ple[k]));
                RadNameMap mp = map_base(tn, RAD_MAP_CONCAT);
                for (const char* p : parts) mp.src[mp.n_src++] = p;
                DS_TRY(rad_decl_name_map(b, &mp));
            }
        } else {
            DS_TRY(map_copy(b, tn, tn));
        }
        m.ple_te_known = weight_enc(b, tn, &m.ple_te);
        if (m.ple_te_known && KtqHostTable::probe(m.ple_te, c.ple_rows, c.ple_dim, &m.ple_host)) {
            if (m.ple_host.is_eblock()) m.ple_host.eblock_site = ple_site;
        }
    }
    DS_TRY(buffers(b, m));
    m.cvec = ctx->cvec;
    m.cv_on = HcProject::declare_mask(b, nm.f("projection_on"), g, m.cvec);
    if (m.cv_on && m.dsp.on) {
        fprintf(stderr, "radiance: deepseek41: a GLP control vector is not served beside the DSpark "
                        "drafter, whose stages it does not fold; set num-speculative-tokens: 0\n");
        return RAD_E_UNSUPPORTED;
    }
    {
        const int64_t aq_rows = std::max<int64_t>(T, m.dsp.on ? m.dsp.Q : 0);
        const int64_t f16_rows = std::min<int64_t>(aq_rows, std::max<int64_t>(1, ktq_aq_f16_max_rows()));
        const int ctx_planes = (m.dsp.on && m.dsp.n_stage <= KTQI_AQ_MAX_PLANES) ? m.dsp.n_stage : 0;
        const std::initializer_list<std::pair<int64_t, int>> aq_sites = {
            { D, std::max(4, ctx_planes) }, { c.q_lora, 2 }
        };
        m.aq_buf = KtqAqBuf{
            nm.f("ktq_aq"), aq_rows, ktq_aq_row_width(aq_sites), 0,
            nm.f("ktq_aq_xb"), KTQI_AQ_XB_ISSUE_ROWS, ktq_aq_xb_row_width(aq_sites), 0,
            nm.f("ktq_aq_f16"), f16_rows, ktq_aq_f16_row_width(aq_sites), 0
        };
        m.prep_buf = KtqNtPrepBuf{
            nm.f("ktq_nt_prep"), aq_rows, ktq_nt_prep_row_width(aq_sites), 0, 0
        };
    }
    if (m.overlap) {
        DS_TRY(rad_buf_concurrent(b, m.attn_out));
        DS_TRY(rad_buf_concurrent(b, m.act.x));
    }
    /* The drafter's source rows, one hc-mean row a target layer, written by the trunk step. */
    if (m.dsp.on && !m.zero &&
        !(m.dsp.src = decl_b(b, nm.f("dspark_src"), RAD_BF16, { g.max_tok, (int64_t)m.dsp.taps.size() * c.n_embd })))
        return RAD_E_INVAL;

    /* The vocabulary is split over the ranks (shard_extent): the lookup gives zeros outside this
     * rank's rows and an all-reduce completes it; the head's logits stay sharded for the sampler. */
    m.token = lw(b, m, nm.f("token_embd.weight"), g.n_vocab, D, grp_model(), RAD_SHARD_ROW, v0, v1,
                 false, RAD_ACCESS_VOCAB);
    if (head_is_ktqi && head_r16 && g.world > 1) {
        m.head = lw(b, m, nm.f("output.weight"), g.n_vocab_all, D, grp_model(), RAD_SHARD_NONE, 0, 0,
                    true, RAD_ACCESS_VOCAB);
    } else if (m.head_padded) {
        const int64_t span_lo = v0 - m.head_col_off;
        m.head = lw(b, m, nm.f("output.weight"), m.head_rows, D, grp_model(), RAD_SHARD_ROW, span_lo,
                    span_lo + m.head_rows, true, RAD_ACCESS_VOCAB, nullptr, g.n_vocab_all);
    } else {
        m.head = lw(b, m, nm.f("output.weight"), g.n_vocab, D, grp_model(), RAD_SHARD_ROW, v0, v1,
                    true, RAD_ACCESS_VOCAB);
    }
    if (!m.token || !m.head) return RAD_E_INVAL;
    if (const auto hk = m.wktq.find(m.head); hk != m.wktq.end()) m.head_ktq = hk->second;
    if (m.wsc.count(m.token) || m.wktq.count(m.token)) {
        fprintf(stderr, "radiance: deepseek41: token_embd.weight uses an IQR/int8/ktqi encoding; "
                        "embeddings require bf16 or GGUF blocks\n");
        return RAD_E_DTYPE;
    }
    m.final_gain = wt(b, nm.f("output_norm.weight"), RAD_F32, { D }, grp_model());
    /* A GGUF's table in llama.cpp's blocks is gathered from them (embed_lookup_ggml). */
    const auto tt = m.wty.find(m.token);
    if (tt != m.wty.end())
        m.embed = op(b, "embed_lookup_ggml",
                     { RAD_RANGE("M", 1, T), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("type", tt->second), RAD_STR("dtype", "bf16"),
                       RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { m.xcol });
    else
        m.embed = op(b, "embed_lookup",
                     { RAD_RANGE("M", 1, T), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { m.xcol });
    /* The encoder's rows overwrite the lookup before its reduction, so the all-reduce counts
     * each image row once (rank 0 holds them, the others zeros). */
    if (ctx->max_enc_patches > 0) RAD_ARCH_TRY(m.mrows.declare(b, T, D, m.xcol));
    if (g.world > 1)
        m.embed_ar = op(b, "all_reduce",
                        { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, T * D),
                          RAD_STR("dtype", "bf16"), RAD_INT("exact", 1) },
                        {}, { m.xcol }, { m.xcol });
    m.expand = op(b, "cast",
                  { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_STR("from", "bf16"),
                    RAD_STR("to", "bf16") },
                  {}, { m.xcol }, { m.h0 });
    /* Layer 0's attention collapses with one-hot gates: stream 0. */
    m.pre0 = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", c.hc), RAD_STR("dtype", "f32"),
                             RAD_F64("value", 0.0) },
                {}, {}, { m.pre_f });
    m.pre1 = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", 1), RAD_STR("dtype", "f32"),
                             RAD_F64("value", 1.0) },
                {}, {}, { m.pre_f });
    if (!m.zero) {
        m.rope_a = op(b, "rope_table",
                      { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta),
                        RAD_F64("scale", 1.0), RAD_STR("dtype", "f32") },
                      {}, {}, { m.cs_a });
        m.rope_b_step = op(b, "rope_table",
                           { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.comp_theta),
                             RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                             RAD_F64("yarn_factor", c.yarn_factor > 1.0 ? c.yarn_factor : 0.0),
                             RAD_F64("yarn_low", c.yarn_low), RAD_F64("yarn_high", c.yarn_high),
                             RAD_F64("yarn_magnitude", 1.0) },
                           {}, {}, { m.cs_b });
    }
    if (!c.ple.empty()) {
        m.tmap = wt(b, "deepseek41.engram.token_map", RAD_I32, { c.n_vocab }, grp_model());
        const char* tn = nm.f("per_layer_token_embd.weight");
        if (m.ple_host.active()) {
            if (m.ple_host.is_eblock() &&
                std::strcmp(m.ple_host.eblock_site, rad::ktq::eblock_placement_env()) != 0) {
                const bool ram_pin = std::strcmp(m.ple_host.eblock_site, "ram") == 0;
                const int acc_bulk = ram_pin ? RAD_ACCESS_PER_REQUEST : RAD_ACCESS_VOCAB;
                const int acc_hdr = ram_pin ? RAD_ACCESS_PER_REQUEST : RAD_ACCESS_PER_TOKEN;
                m.ple_host.w0 = decl_view(b, tn, nullptr, "codes", m.ple_host.codes_dtype,
                                          { m.ple_host.rows, m.ple_host.width }, acc_bulk,
                                          RAD_SHARD_NONE, grp_model());
                m.ple_host.w1 = decl_view(b, nm.f("per_layer_token_embd.header"), tn, "header", RAD_U8,
                                          { 1, KTQ_EBLOCK_HEADER_BYTES }, acc_hdr, RAD_SHARD_NONE,
                                          grp_model());
                m.ple_host.w2 = decl_view(b, nm.f("per_layer_token_embd.exc"), tn, "exc", RAD_U8,
                                          { m.ple_host.exc_cap, m.ple_host.width + 4 }, acc_bulk,
                                          RAD_SHARD_NONE, grp_model());
                if (!m.ple_host.w0 || !m.ple_host.w1 || !m.ple_host.w2) return RAD_E_INVAL;
            } else {
                const char* want_site = m.ple_host.eblock_site;
                DS_TRY(m.ple_host.declare_weights(b, nm, tn, "per_layer_token_embd",
                                                  c.ple_rows, c.ple_dim, m.ple_te, true));
                if (m.ple_host.is_eblock()) m.ple_host.eblock_site = want_site;
            }
        } else if (!m.ple_te_known || (rad_enc_is(&m.ple_te, "plain") && m.ple_te.n_planes == 1)) {
            m.ple_table = decl_w(b, tn, RAD_BF16, { c.ple_rows, c.ple_dim }, RAD_ACCESS_VOCAB,
                                 RAD_SHARD_NONE, grp_model());
            if (!m.ple_table) return RAD_E_INVAL;
        } else {
            const RadEncPlane* cp = rad_enc_plane(&m.ple_te, "codes");
            const RadEncPlane* sp = rad_enc_plane(&m.ple_te, "scale");
            const RadEncPlane* tp = rad_enc_plane(&m.ple_te, "table");
            const int64_t G = sp ? sp->block[1] : 0;
            if (!rad_enc_is(&m.ple_te, "affine") || m.ple_te.transform[0] || !cp || !sp ||
                cp->block[0] != 1 || cp->block[1] != 1 || sp->block[0] != 1 || G <= 0 ||
                c.ple_dim % G || m.ple_te.n_planes != 2 + (tp ? 1 : 0)) {
                char en[256];
                rad_enc_format(&m.ple_te, en, sizeof en);
                fprintf(stderr, "radiance: deepseek41: the Engram table is %s; it is read as bf16 or "
                                "as codes with one scale per group of a row and an optional "
                                "codebook\n", en);
                return RAD_E_DTYPE;
            }
            m.ple_group = G;
            m.ple_codes = decl_view(b, tn, nullptr, "codes", cp->dtype, { c.ple_rows, c.ple_dim },
                                    RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            m.ple_scale = decl_view(b, nm.f("per_layer_token_embd.scale"), tn, "scale", sp->dtype,
                                    { c.ple_rows, c.ple_dim / G }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                                    grp_model());
            if (tp)
                m.ple_tab = decl_view(b, nm.f("per_layer_token_embd.table"), tn, "table", tp->dtype,
                                      { tp->extent[0], tp->extent[1] }, RAD_ACCESS_PER_TOKEN,
                                      RAD_SHARD_NONE, grp_model());
            if (!m.ple_codes || !m.ple_scale || (tp && !m.ple_tab)) return RAD_E_INVAL;
        }
        m.tok_map = op(b, "token_map", { RAD_RANGE("M", 1, T), RAD_INT("n_vocab", c.n_vocab) },
                       { m.tmap }, {}, { m.ctok });
    }
    m.layers.resize((size_t)c.n_layer);
    if (ctx->calib_dir && ctx->calib_dir[0]) {
        m.calib_lo = ctx->calib_layer_lo;
        m.calib_hi = ctx->calib_layer_hi > ctx->calib_layer_lo ? ctx->calib_layer_hi : (int)c.n_layer;
    } else if (const char* env_cd = rad::arch::calib_dir(); env_cd && *env_cd) {
        const char* env_lo = std::getenv("RADIANCE_CALIB_LAYER_LO");
        const char* env_hi = std::getenv("RADIANCE_CALIB_LAYER_HI");
        m.calib_lo = env_lo ? std::atoi(env_lo) : 0;
        m.calib_hi = env_hi ? std::atoi(env_hi) : (int)c.n_layer;
    }
    for (int l = 0; l < c.n_layer; ++l) DS_TRY(layer(b, m, m.layers[(size_t)l], l));
    for (size_t i = 0; i + 1 < m.layers.size(); ++i)
        m.layers[i].moe.xp_next = &m.layers[i + 1].moe;
    /* A layer whose next consumer declared the fused form can hand it the sum. The MoE block
     * skips its own all-reduce exactly where the issue takes the fused form (ar_wide_norm_takes),
     * so a prefill still reduces on its own and the plain post_collapse_norm runs. */
    for (size_t i = 0; i + 1 < m.layers.size(); ++i) {
        if (!m.layers[i + 1].ar_pcn_a) continue;
        m.layers[i].moe.ar_out = true;
        m.layers[i].moe.ar_out_take = kArOutWideNormKtq;
        if (m.layers[i + 1].ar_gpcn_a)
            m.layers[i].moe.gather_norm_rows = std::min<int64_t>(T, ar_wide_norm_max_rows_ktq(m.g));
    }
    m.pcn_fin = post_collapse_norm(b, m, T, m.final_gain, m.act.x, m.h1, m.post, m.comb,
                                   m.h0, m.pre_f, m.xcol, m.final_hidden);
    if (m.pcn_fin && !m.layers.empty() && ar_pcn_world(m)) {
        m.ar_pcn_fin = ar_post_collapse_norm(b, m, T, 0, m.final_gain, m.act.x, m.h1, m.post,
                                             m.comb, m.h0, m.pre_f, m.xcol, m.final_hidden);
        if (m.ar_pcn_fin) {
            m.ar_gpcn_fin = ar_gather_post_collapse_norm(b, m, m.layers.back().moe, T, m.final_gain,
                                                         m.h1, m.post, m.comb, m.h0, m.pre_f,
                                                         m.xcol, m.final_hidden);
            m.layers.back().moe.ar_out = true;
            m.layers.back().moe.ar_out_take = kArOutWideNormKtq;
            if (m.ar_gpcn_fin)
                m.layers.back().moe.gather_norm_rows =
                    std::min<int64_t>(T, ar_wide_norm_max_rows_ktq(m.g));
        }
    }
    const bool fin_redo = m.cv_on && HcProject::layer_active(m.cvec, c.n_layer - 1);
    if (!m.pcn_fin || fin_redo)
        m.cn_fin = collapse_norm(b, m, T, m.final_gain, m.h0, m.pre_f, m.xcol, m.final_hidden);
    if ((!m.pcn_fin || fin_redo) && !m.cn_fin) {
        m.contract = op(b, "mhc_collapse",
                        { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                        {}, { m.h0, m.pre_f }, { m.xcol });
        m.fnorm = rmsnorm(b, m, T, m.final_gain, D, m.xcol, m.final_hidden);
    }
    m.gather = op(b, "gather_rows",
                  { RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", D), RAD_STR("dtype", "bf16") },
                  {}, { m.final_hidden }, { m.logit_input });
    DS_TRY(declare_head(b, m, g.max_logit_rows, m.logit_input, m.logits, "head_bf16", "head_pad",
                        "head_span", m.head_vocab, false, &m.head_st));
    m.head_qa = m.head_st.qa;
    m.head_op = m.head_st.op;
    m.head_cast = m.head_st.cast;
    m.head_bf = m.head_st.bf;
    /* The drafter after everything the trunk step issues (llama_fp8's rule: declaration order is
     * liveness, and its passes run behind the step). */
    if (m.dsp.on) DS_TRY(dsp_declare(b, m, ctx));
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        int64_t pf_kb = 16384; /* 16 MiB default into L2/Infinity Cache beside TP decode collectives */
        if (const char* pfe = std::getenv("RADIANCE_KTQ_PREFETCH_KB")) {
            char* end = nullptr;
            const long v = std::strtol(pfe, &end, 10);
            if (end != pfe && *end == '\0' && v >= 0 && v <= 65536) pf_kb = (int64_t)v;
        }
        const int64_t pf_cap = pf_kb << 10;
        const char* pde = std::getenv("KTQI_PLAIN_DEC");
        const int pmode = (pde && *pde) ? std::atoi(pde) : 0;
        const char* pfc = std::getenv("RADIANCE_KTQ_PREFETCH_CUB");
        const char* pfk = std::getenv("RADIANCE_KTQ_PREFETCH_KTQ");
        const char* pfm = std::getenv("RADIANCE_KTQ_PREFETCH_MAD");
        const bool force_ktq = pfk && (std::strcmp(pfk, "1") == 0 || std::strcmp(pfk, "on") == 0);
        const bool plain_cub = pf_cap > 0 &&
                               (pmode > 0 || force_ktq ||
                                (pfc && (std::strcmp(pfc, "1") == 0 || std::strcmp(pfc, "on") == 0)));
        const bool plain_mad = pf_cap > 0 &&
                               (pmode >= 2 || force_ktq ||
                                (pfm && (std::strcmp(pfm, "1") == 0 || std::strcmp(pfm, "on") == 0)));
        auto pf_dense_weight = [&](rad_weight w, int64_t rows, int64_t cols, rad_weight* out_w,
                                   int64_t* out_bytes) -> bool {
            if (!w || pf_cap <= 0 || rows <= 0 || cols <= 0) return false;
            if (const auto it = m.wktq.find(w); it != m.wktq.end()) {
                const KtqDenseWeight& kw = it->second;
                if (kw.is_ktqi) {
                    const bool allow = (kw.codebook == KTQI_CB_CUB) ? plain_cub : plain_mad;
                    if (!allow) return false;
                }
                *out_w = kw.pf_weight();
                *out_bytes = kw.pf_bytes(pf_cap);
                return *out_w != 0 && *out_bytes >= 16;
            }
            *out_w = w;
            int64_t num = rows * cols;
            if (m.wsc.count(w)) {
                const char* dt = m.wdt.at(w);
                num = (std::strcmp(dt, "i8a8") == 0 || std::strcmp(dt, "i8a8h") == 0) ? num : (num / 2);
            } else if (m.wty.count(w)) {
                const char* ty = m.wty.at(w);
                num = std::strncmp(ty, "q8", 2) == 0 ? num : (num / 2);
            } else {
                num *= 2;
            }
            *out_bytes = std::min<int64_t>(pf_cap, num);
            return *out_bytes >= 16;
        };
        if (pf_cap > 0) {
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& lay = m.layers[(size_t)l];
                if (lay.moe.c.n_ff_shared > 0) {
                    if (lay.moe.sh_gu_ktq) {
                        const bool allow =
                            (lay.moe.wt_sh_gu.codebook == KTQI_CB_CUB) ? plain_cub : plain_mad;
                        const int64_t nb = lay.moe.wt_sh_gu.pf_bytes(pf_cap);
                        if (allow && lay.moe.wt_sh_gu.pf_weight() && nb >= 16) {
                            lay.pf_attn_w = lay.moe.wt_sh_gu.pf_weight();
                            lay.op_pf_attn = decl_prefetch(b, lay.pf_attn_w, nb);
                        }
                    } else if (lay.moe.sh_gate_up.w) {
                        const int64_t half_bpe = lay.moe.sh_gate_up.bf16 ? 4 : (lay.moe.sh_gate_up.w4 ? 1 : 2);
                        const int64_t nb =
                            std::min<int64_t>(pf_cap, (lay.moe.sh_gate_up.N * lay.moe.sh_gate_up.K * half_bpe) / 2);
                        if (nb >= 16) {
                            lay.pf_attn_w = lay.moe.sh_gate_up.w;
                            lay.op_pf_attn = decl_prefetch(b, lay.pf_attn_w, nb);
                        }
                    }
                } else if (lay.moe.w_router) {
                    const int64_t nb = std::min<int64_t>(pf_cap, c.n_expert * D * 2);
                    if (nb >= 16) {
                        lay.pf_attn_w = lay.moe.w_router;
                        lay.op_pf_attn = decl_prefetch(b, lay.pf_attn_w, nb);
                    }
                }
                if (l + 1 < c.n_layer) {
                    const Layer& nx = m.layers[(size_t)l + 1];
                    if (!m.zero && nx.wq_a) {
                        int64_t nb = 0;
                        if (pf_dense_weight(nx.wq_a, c.q_lora, D, &lay.pf_next_w, &nb))
                            lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, nb);
                    }
                } else if (m.head) {
                    int64_t nb = 0;
                    if (pf_dense_weight(m.head, m.head_rows, D, &lay.pf_next_w, &nb))
                        lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, nb);
                } else if (m.head_ktq.is_ktqi) {
                    const bool allow = (m.head_ktq.codebook == KTQI_CB_CUB) ? plain_cub : plain_mad;
                    const int64_t nb = m.head_ktq.pf_bytes(pf_cap);
                    if (allow && m.head_ktq.pf_weight() && nb >= 16) {
                        lay.pf_next_w = m.head_ktq.pf_weight();
                        lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, nb);
                    }
                }
            }
        }
    }
    plan_query_pairs(m);
    /* The vision tower last: its blocks are separate movement units after trunk and DSpark stages. */
    DS_TRY(m.vis.declare(b, meta, ctx, nm, c.n_embd,
                         (int)c.n_layer + (m.dsp.on ? m.dsp.n_stage : 0)));
    rad_note(b, "DeepSeek-V4.1: %lld layers, hc %lld, window %lld, %zu kv sources, %zu index "
                "sources, %lld experts top-%lld, Engram at %zu layers",
             (long long)c.n_layer, (long long)c.hc, (long long)c.window, c.kv_src.size(),
             c.idx_src.size(), (long long)c.n_expert, (long long)c.top_k, c.ple.size());
    if (m.lat_kvf)
        rad_note(b, "KV cache fp8: the compressed latent (E4M3, an E4M3 scale a 16) and the index keys "
                    "(E4M3, a power-of-two scale a 32) as exact entries; the window and the compressor's "
                    "tail stay bf16 / f32");
    if (g.world > 1 && m.ne_rank * g.world != c.n_expert)
        rad_note(b, "routed experts split unevenly (expert-split): rank %d holds %lld of %lld a layer, from %lld",
                 g.rank, (long long)m.ne_rank, (long long)c.n_expert, (long long)m.ne_base);
    if (m.etp_layers > 0)
        rad_note(b, "routed KTQ experts sliced by width at %d layers (RADIANCE_DS41_ETP): rank %d computes columns "
                    "[%lld, %lld) [%lld, %lld) [%lld, %lld) [%lld, %lld) of the experts numbered 0, 1, 2 and 3 mod 4, "
                    "of %lld; every token reads every rank's slices, so serve it with --placement all_vram",
                 m.etp_layers, g.rank, (long long)m.etp_lo[0], (long long)m.etp_hi[0], (long long)m.etp_lo[1],
                 (long long)m.etp_hi[1], (long long)m.etp_lo[2], (long long)m.etp_hi[2], (long long)m.etp_lo[3],
                 (long long)m.etp_hi[3], (long long)c.n_ff);
    if (m.e2)
        rad_note(b, "engram_kv split by rows over %d ranks at %zu Engram layers (RADIANCE_DS41_E2): rank %d computes rows "
                    "[%lld, %lld) of %lld, an all_gather joins them",
                 g.world, c.ple.size(), g.rank, (long long)m.e2_lo, (long long)m.e2_hi,
                 (long long)((c.hc + 1) * c.n_embd));
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
/* The drafter's context pass (draft_pass < 0): the trunk step's rows, in order. */
static void dsp_context(RadCtx* x, Model& m, const RadBatch* batch) {
    const auto& d = m.dsp;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, hd = m.c.head_dim;
    if (T <= 0 || m.zero) return;   /* an attention-zero rank keeps no keys (its cache is zeroed) */
    const auto* kb = kv_batch(batch, d.kv);
    if (!kb || !kb->slot_mapping) {
        rad_step_fail(x, "deepseek41: the DSpark cache has no slots on a context pass");
        return;
    }
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    RAD_ISSUE_N(x, d.c_tab, T, pos, brows(m.cs_a, g.max_ctx));
    lin_issue(x, m, d.c_fc, T, brows(d.src, T), d.fc, brows(d.c, T));
    if (!d.ctx_aq.issue(x, T) && !d.ctx_prep.issue(x, T))
        RAD_ISSUE_N(x, d.c_norm, T, brows(d.c, T), RAD_W(d.main_norm), brows(d.cn, T));
    for (const auto& L : d.st) {
        lin_issue(x, m, L.d_kv, T, brows(d.cn, T), L.wkv, brows(d.ckv, T), L.reuse_context);
        if (L.d_kv_fs && T <= kK1Rows) {
            RAD_ISSUE_N(x, L.d_kv_fs, T, brows(d.ckv, T), RAD_W(L.kv_norm), brows(m.cs_a, g.max_ctx),
                        pos, praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
        } else {
            if (L.d_kv_f)
                RAD_ISSUE_N(x, L.d_kv_f, T, brows(d.ckv, T), RAD_W(L.kv_norm), brows(d.ckvn, T),
                            brows(m.cs_a, g.max_ctx), pos);
            else {
                RAD_ISSUE_N(x, L.d_kvn, T, brows(d.ckv, T), RAD_W(L.kv_norm), brows(d.ckvn, T));
                RAD_ISSUE_N(x, L.d_kvrope, T, brows(d.ckvn, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.d_kvq) RAD_ISSUE_N(x, L.d_kvq, T, brows(d.ckvn, T));
            }
            RAD_ISSUE_N(x, L.d_kvst, T, bcol(d.ckvn, 0, hd / 2, T), bcol(d.ckvn, hd / 2, hd / 2, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
        }
    }
}

/* The DSpark stage's ffn mix, issued by MoeQ::Beside behind routed gate_up (mirrors trunk mix_f_beside). */
struct DspMixBeside {
    const Layer* L;
    const Dsp*   d;
    int64_t      T;
};
static void dsp_mix_f_beside(RadCtx* x, void* a) {
    const DspMixBeside& p = *(const DspMixBeside*)a;
    const Layer& L = *p.L;
    const Dsp& d = *p.d;
    RAD_ISSUE_N(x, L.mix_f, p.T, brows(d.h1, p.T), RAD_W(L.hc_f_fn), RAD_W(L.hc_f_scale),
                RAD_W(L.hc_f_base), brows(d.pre_f, p.T), brows(d.post, p.T), brows(d.comb, p.T));
}

/* The drafter's query pass (draft_pass > 0): `block` rows a drafting sequence, the anchor first. */
static void dsp_query(RadCtx* x, Model& m, const RadBatch* batch) {
    const auto& d = m.dsp;
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, D = c.n_embd;
    const int64_t HD = g.n_head * c.head_dim, hd = c.head_dim;
    if (T <= 0 || S <= 0) return;
    if (T != S * d.block || T > d.Q) {
        rad_step_fail(x, "deepseek41: a DSpark query pass staged at a block this drafter has no ops for");
        return;
    }
    if (d.propose && (batch->n_out != T || !batch->seq_ids)) {
        rad_step_fail(x, "deepseek41: coupled DSpark needs a whole block and a sequence ID per drafting row");
        return;
    }
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const auto* kb = kv_batch(batch, d.kv);
    if (!m.zero && (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused)) {
        rad_step_fail(x, "deepseek41: the DSpark cache has no block table on a query pass");
        return;
    }

    RAD_ISSUE_N(x, d.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(d.x, T));
    if (d.embed_ar) RAD_ISSUE_N(x, d.embed_ar, T * D, brows(d.x, T), RAD_NONE);
    for (int64_t i = 0; i < c.hc; ++i) RAD_ISSUE_N(x, d.expand, T, brows(d.x, T), bcol(d.h0, i * D, D, T));
    RAD_ISSUE_N(x, d.pre0, T, brows(d.pre_f, T));
    RAD_ISSUE_N(x, d.pre1, T, bcol(d.pre_f, 0, 1, T));
    if (!m.zero) RAD_ISSUE_N(x, d.q_tab, T, pos, brows(m.cs_a, g.max_ctx));
    RAD_ISSUE_N(x, d.poff_op, T, brows(d.poff, T));
    RAD_ISSUE_N(x, d.apos_op, T, pos, brows(d.poff, T), brows(d.apos, T));
    if (d.shared_one && !std::all_of(d.st.begin(), d.st.end(), [&](const Layer& L) {
            return L.moe.selection_fills_gate(T, nullptr);
        }))
        RAD_ISSUE_N(x, d.shared_one, T, brows(d.mw.sgate, T));

    for (size_t s_idx = 0; s_idx < d.st.size(); ++s_idx) {
        const auto& L = d.st[s_idx];
        const bool late = !m.zero;
        const auto mix_a = [&] {
            RAD_ISSUE_N(x, L.mix_a, T, brows(d.h0, T), RAD_W(L.hc_a_fn), RAD_W(L.hc_a_scale),
                        RAD_W(L.hc_a_base), brows(d.pre_a, T), brows(d.post, T), brows(d.comb, T));
        };
        if (L.cn_a)
            RAD_ISSUE_N(x, L.cn_a, T, brows(d.h0, T), brows(d.pre_f, T),
                        brows(d.x, T), RAD_W(L.attn_norm), brows(d.xn, T));
        else if (L.col_a && !(m.zero && L.ar_pcn_a && ar_wide_norm_takes_ktq(m.g, T)))
            RAD_ISSUE_N(x, L.col_a, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T));
        if (!late) mix_a();
        if (m.zero) {
            RAD_ISSUE_N(x, L.attn_fill, T, brows(d.attn_out, T));
        } else {
            if (L.norm_a) RAD_ISSUE_N(x, L.norm_a, T, brows(d.x, T), RAD_W(L.attn_norm), brows(d.xn, T));
            if (!L.xn_aq.issue(x, T)) L.xn_prep.issue(x, T);
            if (L.q_kv && T <= kGqRows) {
                RAD_ISSUE_N(x, L.q_kv, T, brows(d.xn, T), RAD_W(L.wq_a), RAD_W(L.wkv),
                            brows(d.qr, T), brows(d.kv_, T));
            } else {
                lin_issue(x, m, L.q_a, T, brows(d.xn, T), L.wq_a, brows(d.qr, T));
                lin_issue(x, m, L.kv_g, T, brows(d.xn, T), L.wkv, brows(d.kv_, T), L.reuse_kv);
            }
            const bool kv_fs = L.kv_fs && T <= kK1Rows;
            issue_query_norm(x, m, L, T, d.qr, d.qrn);
            if (!kv_fs && !L.kv_f) RAD_ISSUE_N(x, L.kv_n, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(d.kvn, T));
            lin_issue(x, m, L.q_b, T, brows(d.qrn, T), L.wq_b, brows(d.q, T), L.qb_f != 0);
            if (kv_fs) {
                RAD_ISSUE_N(x, L.kv_fs, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(m.cs_a, g.max_ctx),
                            pos, praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
            } else if (L.kv_f) {
                RAD_ISSUE_N(x, L.kv_f, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(d.kvn, T),
                            brows(m.cs_a, g.max_ctx), pos);
            } else {
                RAD_ISSUE_N(x, L.kv_rope, T, brows(d.kvn, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.kv_q) RAD_ISSUE_N(x, L.kv_q, T, brows(d.kvn, T));
            }
            RAD_ISSUE_N(x, L.q_rope, T, brows(d.q, T), brows(m.cs_a, g.max_ctx), pos);
            if (!kv_fs)
                RAD_ISSUE_N(x, L.kv_st, T, bcol(d.kvn, 0, hd / 2, T), bcol(d.kvn, hd / 2, hd / 2, T),
                            praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
            RAD_ISSUE_N(x, L.attn, T, brows(d.q, T), kv_cache(d.kv, L.l),
                        praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch), praw(kb->seqused, RAD_I32, S),
                        RAD_NONE, RAD_NONE, RAD_NONE, brows(d.apos, T), cu, RAD_W(L.sinks), brows(d.o, T));
            if (L.o_f)
                RAD_ISSUE_N(x, L.o_f, T, brows(d.o, T), brows(m.cs_a, g.max_ctx), pos);
            else {
                RAD_ISSUE_N(x, L.o_rope, T, brows(d.o, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.o_q) RAD_ISSUE_N(x, L.o_q, T, brows(d.o, T));
            }
            const int64_t gd = HD / m.gr;
            for (int j = 0; j < m.gr; ++j) {
                if (L.o_a_copy[(size_t)j]) {
                    lin_issue(x, m, L.o_a[(size_t)j], T, bcol(d.o, j * gd, gd, T), L.wo_a[(size_t)j],
                              brows(d.oa_group, T));
                    RAD_ISSUE_N(x, L.o_a_copy[(size_t)j], T, brows(d.oa_group, T),
                                bcol(d.oa, j * c.o_rank, c.o_rank, T));
                } else {
                    lin_issue(x, m, L.o_a[(size_t)j], T, bcol(d.o, j * gd, gd, T), L.wo_a[(size_t)j],
                              bcol(d.oa, j * c.o_rank, c.o_rank, T));
                }
            }
            if (late) mix_a();
            lin_issue(x, m, L.o_b, T, brows(d.oa, T), L.wo_b, brows(d.attn_out, T));
        }
        if (L.ar_pcn_f && ar_wide_norm_takes_ktq(m.g, T)) {
            RAD_ISSUE_N(x, L.ar_pcn_f, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T),
                        RAD_W(L.ffn_norm), brows(d.act.x, T));
        } else {
            if (L.ar_attn) RAD_ISSUE_N(x, L.ar_attn, T * D, brows(d.attn_out, T), RAD_NONE);
            if (L.pcn_f) {
                RAD_ISSUE_N(x, L.pcn_f, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                            brows(d.comb, T), brows(d.h1, T), brows(d.pre_a, T),
                            brows(d.x, T), RAD_W(L.ffn_norm), brows(d.act.x, T));
            } else {
                RAD_ISSUE_N(x, L.post_a, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                            brows(d.comb, T), brows(d.h1, T));
                if (L.cn_f)
                    RAD_ISSUE_N(x, L.cn_f, T, brows(d.h1, T), brows(d.pre_a, T),
                                brows(d.x, T), RAD_W(L.ffn_norm), brows(d.act.x, T));
                else {
                    RAD_ISSUE_N(x, L.col_f, T, brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T));
                    RAD_ISSUE_N(x, L.norm_f, T, brows(d.x, T), RAD_W(L.ffn_norm), brows(d.act.x, T));
                }
            }
        }
        if (L.norm_fq) RAD_ISSUE_N(x, L.norm_fq, T, brows(d.act.x, T), brows(d.act.q, T), brows(d.act.s, T));
        DspMixBeside dmb{ &L, &d, T };
        MoeQ::Beside dbs;
        dbs.fn = dsp_mix_f_beside;
        dbs.arg = &dmb;
        L.moe.step(x, batch, dbs);
        const Layer* nx = s_idx + 1 < d.st.size() ? &d.st[s_idx + 1] : nullptr;
        const MoeQ::Wire& mw = L.moe.w;
        if (nx && nx->ar_gpcn_a && L.moe.gather_norm_takes(T)) {
            const int64_t k = L.moe.c.top_k;
            RAD_ISSUE_N(x, nx->ar_gpcn_a, T, brows(mw.edn, T * k), brows(mw.ew, T), brows(mw.sorted, T * k),
                        L.moe.gfold ? brows(mw.sout, T) : RAD_NONE, L.moe.gfold ? brows(mw.sgate, T) : RAD_NONE,
                        brows(d.act.x, T), brows(d.h1, T), brows(d.post, T), brows(d.comb, T), brows(d.h0, T),
                        brows(d.pre_f, T), brows(d.x, T), RAD_W(nx->attn_norm), brows(d.xn, T));
        } else if (nx && nx->ar_pcn_a && ar_wide_norm_takes_ktq(m.g, T)) {
            RAD_ISSUE_N(x, nx->ar_pcn_a, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(nx->attn_norm), brows(d.xn, T));
        } else if (nx && nx->pcn_a) {
            RAD_ISSUE_N(x, nx->pcn_a, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T),
                        brows(d.x, T), RAD_W(nx->attn_norm), brows(d.xn, T));
        } else if (!nx && d.ar_gpcn_fin && L.moe.gather_norm_takes(T)) {
            const int64_t k = L.moe.c.top_k;
            RAD_ISSUE_N(x, d.ar_gpcn_fin, T, brows(mw.edn, T * k), brows(mw.ew, T), brows(mw.sorted, T * k),
                        L.moe.gfold ? brows(mw.sout, T) : RAD_NONE, L.moe.gfold ? brows(mw.sgate, T) : RAD_NONE,
                        brows(d.act.x, T), brows(d.h1, T), brows(d.post, T), brows(d.comb, T), brows(d.h0, T),
                        brows(d.pre_f, T), brows(d.x, T), RAD_W(d.norm), brows(d.fin, T));
        } else if (!nx && d.ar_pcn_fin && ar_wide_norm_takes_ktq(m.g, T)) {
            RAD_ISSUE_N(x, d.ar_pcn_fin, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(d.norm), brows(d.fin, T));
        } else if (!nx && d.pcn_fin) {
            RAD_ISSUE_N(x, d.pcn_fin, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T),
                        brows(d.x, T), RAD_W(d.norm), brows(d.fin, T));
        } else {
            RAD_ISSUE_N(x, L.post_f, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T), brows(d.comb, T),
                        brows(d.h0, T));
        }
    }

    if (d.pcn_fin) {
    } else if (d.cn_fin) {
        RAD_ISSUE_N(x, d.cn_fin, T, brows(d.h0, T), brows(d.pre_f, T),
                    brows(d.x, T), RAD_W(d.norm), brows(d.fin, T));
    } else {
        RAD_ISSUE_N(x, d.contract, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T));
        RAD_ISSUE_N(x, d.fnorm, T, brows(d.x, T), RAD_W(d.norm), brows(d.fin, T));
    }
    const int64_t N = batch->n_out;
    if (N <= 0) return;
    RAD_ISSUE_N(x, d.gather, N, brows(d.fin, T), praw(batch->out_ids, RAD_I32, N), brows(d.rows, N));
    issue_head(x, m, d.head_st, N, d.rows, d.logits);
    /* The full-vocabulary walk when declared (dspark-walk) and the pass is whole blocks
     * of at most wseqs sequences; otherwise the top-K walk below. */
    if ((!d.wstep.empty() || d.wmarkov) && N == S * d.block && S <= d.wseqs) {
        const RadOperand anchor = praw(batch->token_ids, RAD_I32, T);
        if (d.wmarkov) {
            RAD_ISSUE_N(x, d.wmarkov, S, brows(d.logits, N), anchor, RAD_W(d.mk1), RAD_W(d.mk2), brows(d.wts, S),
                        brows(d.wtt, S), brows(d.tokens, S));
            return;
        }
        const int64_t WS = d.wseqs, KC = ds41walk::keys_cols(), GW = ds41walk::gath_cols(g.world);
        const int64_t KR = ds41walk::plane_rows(d.block, WS);
        RAD_ISSUE_N(x, d.wfill, KR, brows(d.wkeys, KR));
        for (int64_t l = 0; l < d.block; ++l) {
            const int64_t r0 = ds41walk::step_row(l, WS);
            RAD_ISSUE_N(x, d.wstep[(size_t)l], S, brows(d.logits, N), anchor,
                        l ? brow_slice(d.wgath, ds41walk::step_row(l - 1, WS), S, GW) : RAD_NONE, RAD_W(d.mk1),
                        RAD_W(d.mk2), brow_slice(d.wkeys, r0, S, KC), brows(d.tokens, S));
            RAD_ISSUE(x, d.wag, brow_slice(d.wkeys, r0, S, KC), brow_slice(d.wgath, r0, S, GW));
        }
        RAD_ISSUE_N(x, d.wstep[(size_t)d.block], S, brows(d.logits, N), anchor,
                    brow_slice(d.wgath, ds41walk::step_row(d.block - 1, WS), S, GW), RAD_W(d.mk1), RAD_W(d.mk2),
                    RAD_NONE, brows(d.tokens, S));
        return;
    }
    if (d.merge) {
        RAD_ISSUE_N(x, d.topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N), brows(d.pairs, N));
        RAD_ISSUE(x, d.pgather, brows(d.pairs, N), brows(d.gath, N));
        RAD_ISSUE_N(x, d.merge, N, brows(d.gath, N), brows(d.cand_, N), brows(d.unary, N));
    } else {
        RAD_ISSUE_N(x, d.topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N), RAD_NONE);
    }
    RAD_ISSUE_N(x, d.select, S, brows(d.cand_, N), brows(d.unary, N), RAD_NONE, praw(batch->token_ids, RAD_I32, T),
                RAD_W(d.mk1), RAD_W(d.mk2), brows(d.tokens, S));
    if (d.propose)
        RAD_ISSUE_N(x, d.propose, S, brows(d.cand_, N), brows(d.unary, N), RAD_NONE,
                    praw(batch->token_ids, RAD_I32, T), RAD_W(d.mk1), RAD_W(d.mk2),
                    praw(batch->seq_ids, RAD_I32, S), brows(d.draws, S), brows(d.tokens, S), RAD_B(d.state));
}

/* The ffn connection's mix, issued by the MoE block behind its routed gate_up (MoeQ::Beside). */
struct MixBeside {
    const Layer* L;
    const Model* m;
    int64_t T;
    int64_t r0 = 0;
};
static void mix_f_beside(RadCtx* x, void* a) {
    const MixBeside& p = *(const MixBeside*)a;
    const Layer& L = *p.L;
    const Model& m = *p.m;
    const int64_t rn = p.T, r0 = p.r0;
    const int64_t D = m.c.n_embd, hc = m.c.hc;
    if (r0 == 0) {
        RAD_ISSUE_N(x, L.mix_f, rn, brows(m.h1, rn), RAD_W(L.hc_f_fn), RAD_W(L.hc_f_scale),
                    RAD_W(L.hc_f_base), brows(m.pre_f, rn), brows(m.post, rn), brows(m.comb, rn));
    } else {
        RAD_ISSUE_N(x, L.mix_f, rn, brow_slice(m.h1, r0, rn, hc * D), RAD_W(L.hc_f_fn),
                    RAD_W(L.hc_f_scale), RAD_W(L.hc_f_base), brow_slice(m.pre_f, r0, rn, hc),
                    brow_slice(m.post, r0, rn, hc), brow_slice(m.comb, r0, rn, hc * hc));
    }
}

static void step(RadCtx* x, const RadBatch* batch) {
    if (!x || !batch) return;
    const int rank = rad_rank(x);
    const int slot = rad_slot(x);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS || !models[slot]) {
        rad_step_fail(x, "deepseek41: rank or slot out of range or not declared");
        return;
    }
    auto& m = *models[slot];
    /* A drafter pass: the sign gives the kind (rad_runtime.h); zero is a trunk step. */
    if (batch->draft_pass != 0) {
        if (!m.dsp.on) {
            rad_step_fail(x, "deepseek41: a drafter pass and no DSpark drafter is declared (the checkpoint "
                             "carries none, or declare ran at max_spec 0)");
            return;
        }
        if (batch->draft_pass > 0) dsp_query(x, m, batch);
        else dsp_context(x, m, batch);
        return;
    }
    /* An encoder pass: one image's patches through the tower, no text tokens and no KV. */
    if (batch->enc_n_patch > 0) {
        if (!m.vis.on) {
            rad_step_fail(x, "deepseek41: an encoder pass and no vision tower is declared (the "
                             "container carries no vision_config, or declare ran at max_enc_patches 0)");
            return;
        }
        m.vis.step(x, batch);
        return;
    }
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, D = c.n_embd;
    const int64_t HD = g.n_head * c.head_dim, hd = c.head_dim;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const auto* wb = kv_batch(batch, m.win);
    if (!wb || !wb->block_table || !wb->slot_mapping) {
        rad_step_fail(x, "deepseek41: the window group has no block table");
        return;
    }
    const RadOperand wbt = praw2(wb->block_table, RAD_I32, S, wb->block_table_pitch);
    /* The window group's table is rebased at the sequence's first held block; its seqused counts
     * from there, and attn_sparse_sink recovers the base from it (docs/OPS.md). */
    const RadOperand wused = praw(wb->seqused, RAD_I32, S);
    const bool steer = m.cv_on && (batch->control_vector & 1);
    bool fin_redo = false;

    RAD_ISSUE_N(x, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.xcol, T));
    m.mrows.step(x, batch, m.xcol, T);
    if (m.embed_ar) RAD_ISSUE_N(x, m.embed_ar, T * D, brows(m.xcol, T), RAD_NONE);
    for (int64_t i = 0; i < c.hc; ++i)
        RAD_ISSUE_N(x, m.expand, T, brows(m.xcol, T), bcol(m.h0, i * D, D, T));
    RAD_ISSUE_N(x, m.pre0, T, brows(m.pre_f, T));
    RAD_ISSUE_N(x, m.pre1, T, bcol(m.pre_f, 0, 1, T));
    if (!m.zero) {
        RAD_ISSUE_N(x, m.rope_a, T, pos, brows(m.cs_a, g.max_ctx));
        RAD_ISSUE_N(x, m.rope_b_step, T, pos, brows(m.cs_b, g.max_ctx));
    }
    if (m.tok_map)
        RAD_ISSUE_N(x, m.tok_map, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tmap),
                    brows(m.ctok, T));

    /* The Engram's row ids are a function of the batch's tokens alone (token_map, each Engram
     * layer's token history), never of an activation, so every Engram layer's ngram_ids is issued
     * here, before the first block, each into its own host buffer (rad_block_ple.h's ids() does
     * the same). A host-site gather (the table on the disk or RAM tier) joins on the last device
     * op that touched the host arena: these few ops, or the previous Engram layer's copy of its
     * rows. It then reads its rows while the device runs the blocks the host has already issued;
     * ngram_ids issued at its own layer (or device-domain rows) would make the device drain before
     * every gather and idle through it. */
    for (auto& L : m.layers) {
        if (!L.e_ids) continue;
        const int l = L.l;
        const auto* tk = kv_batch(batch, m.tok);
        const int32_t* tk_idx = tk ? tk->state_index : nullptr;
        int64_t Dn = 0, DT = 0;
        batch_split(batch, &Dn, &DT);
        const int64_t P = S - Dn;
        if (Dn > 0)
            RAD_ISSUE_N(x, L.e_ids, DT, brows(m.ctok, DT), kv_cache(m.tok, l),
                        praw(batch->cu_seqlens, RAD_I32, Dn + 1), RAD_W(L.e_mult),
                        RAD_W(L.e_vsz), RAD_W(L.e_off), praw(tk_idx, RAD_I32, Dn),
                        praw(batch->ctx_lens, RAD_I32, Dn),
                        praw(batch->num_accepted, RAD_I32, Dn), brows(L.ids, DT), RAD_NONE);
        if (P > 0) {
            const int64_t ck = batch->ckpt_cut;
            if (P == 1 && Dn == 0 && ck > 0 && ck < T && batch->ckpt_cu) {
                for (int64_t p = 0; p < 2; ++p) {
                    const int64_t r0 = p == 0 ? 0 : ck, n = p == 0 ? ck : T - ck;
                    RAD_ISSUE_N(x, L.e_ids, n, brows(m.ctok, T), kv_cache(m.tok, l),
                                praw(batch->ckpt_cu + p, RAD_I32, 2), RAD_W(L.e_mult),
                                RAD_W(L.e_vsz), RAD_W(L.e_off), praw(tk_idx, RAD_I32, 1),
                                praw(p == 0 ? batch->ctx_lens : batch->positions + r0, RAD_I32, 1),
                                RAD_NONE, brows(L.ids, T), RAD_NONE);
                    if (p == 0) rad_ckpt_snap(x, m.tok, l);
                }
            } else {
                RAD_ISSUE_N(x, L.e_ids, T, brows(m.ctok, T), kv_cache(m.tok, l),
                            praw(batch->cu_seqlens + Dn, RAD_I32, P + 1), RAD_W(L.e_mult),
                            RAD_W(L.e_vsz), RAD_W(L.e_off),
                            praw(tk_idx ? tk_idx + Dn : nullptr, RAD_I32, P),
                            praw(batch->ctx_lens + Dn, RAD_I32, P), RAD_NONE, brows(L.ids, T),
                            RAD_NONE);
            }
        }
    }

    if (m.shared_one && !std::all_of(m.layers.begin(), m.layers.end(), [&](const Layer& L) {
            return L.moe.selection_fills_gate(T, batch->vl_mask);
        }))
        RAD_ISSUE_N(x, m.shared_one, T, brows(m.mw.sgate, T));

    const bool ov = m.overlap && !m.zero && T >= 1024 && !batch->vl_mask &&
                    !batch->control_vector && m.qops.empty() && m.wktq.empty();
    const int64_t a0 = 0, an = ov ? ((T / 2) / 256) * 256 : 0, b0 = an, bn = T - an;
    const int64_t HN = c.hc * D;
    bool lanes_ok = true;
    bool ar_pending = false;
    const Layer* prev_L = nullptr;
    auto reduce_lane1 = [&](auto&& issue) {
        lanes_ok = lanes_ok && rad_lane_join(x, 0, 1) == RAD_OK && rad_lane(x, 1) == RAD_OK;
        issue();
        lanes_ok = rad_lane(x, 0) == RAD_OK && lanes_ok;
    };
    auto join_lane1 = [&] { lanes_ok = rad_lane_join(x, 1, 0) == RAD_OK && lanes_ok; };
    auto close_slice = [&](const Layer& pl, const Layer* nx, int64_t r0, int64_t rn) {
        const auto xc_s = brow_slice(m.xcol, r0, rn, D);
        if (nx && nx->pcn_a)
            RAD_ISSUE_N(x, nx->pcn_a, rn, brow_slice(m.act.x, r0, rn, D),
                        brow_slice(m.h1, r0, rn, HN), brow_slice(m.post, r0, rn, c.hc),
                        brow_slice(m.comb, r0, rn, c.hc * c.hc), brow_slice(m.h0, r0, rn, HN),
                        brow_slice(m.pre_f, r0, rn, c.hc), xc_s,
                        RAD_W(nx->attn_norm), brow_slice(m.xn, r0, rn, D));
        else if (!nx && m.pcn_fin)
            RAD_ISSUE_N(x, m.pcn_fin, rn, brow_slice(m.act.x, r0, rn, D),
                        brow_slice(m.h1, r0, rn, HN), brow_slice(m.post, r0, rn, c.hc),
                        brow_slice(m.comb, r0, rn, c.hc * c.hc), brow_slice(m.h0, r0, rn, HN),
                        brow_slice(m.pre_f, r0, rn, c.hc), xc_s,
                        RAD_W(m.final_gain), brow_slice(m.final_hidden, r0, rn, D));
        else
            RAD_ISSUE_N(x, pl.post_f, rn, brow_slice(m.act.x, r0, rn, D),
                        brow_slice(m.h1, r0, rn, HN), brow_slice(m.post, r0, rn, c.hc),
                        brow_slice(m.comb, r0, rn, c.hc * c.hc), brow_slice(m.h0, r0, rn, HN));
    };
    auto prep_slice = [&](const Layer& nl, int64_t r0, int64_t rn, bool do_mix) {
        const bool ctail_n = nl.src && nl.r > 1;
        const rad_buf cs_n = nl.r > 0 ? m.cs_b : m.cs_a;
        const RadOperand pos_s = praw(batch->positions + r0, RAD_I32, rn);
        if (do_mix)
            RAD_ISSUE_N(x, nl.mix_a, rn, brow_slice(m.h0, r0, rn, HN), RAD_W(nl.hc_a_fn),
                        RAD_W(nl.hc_a_scale), RAD_W(nl.hc_a_base),
                        brow_slice(m.pre_a, r0, rn, c.hc), brow_slice(m.post, r0, rn, c.hc),
                        brow_slice(m.comb, r0, rn, c.hc * c.hc));
        if (nl.src)
            RAD_ISSUE_N(x, nl.c_gemm, rn, brow_slice(m.xn, r0, rn, D), RAD_W(nl.comp_w),
                        brow_slice(ctail_n ? m.kvs : m.pooled, r0, rn, ctail_n ? 2 * hd : hd));
        lin_issue(x, m, nl.q_a, rn, brow_slice(m.xn, r0, rn, D), nl.wq_a,
                  brow_slice(m.qr, r0, rn, c.q_lora));
        lin_issue(x, m, nl.kv_g, rn, brow_slice(m.xn, r0, rn, D), nl.wkv,
                  brow_slice(m.kv, r0, rn, hd));
        if (nl.i_score)
            lin_issue(x, m, nl.i_w, rn, brow_slice(m.xn, r0, rn, D), nl.iproj,
                      brow_slice(m.iw, r0, rn, c.ih));
        RAD_ISSUE_N(x, nl.q_an, rn, brow_slice(m.qr, r0, rn, c.q_lora), RAD_W(nl.q_norm),
                    brow_slice(m.qrn, r0, rn, c.q_lora));
        if (nl.kv_f)
            RAD_ISSUE_N(x, nl.kv_f, rn, brow_slice(m.kv, r0, rn, hd), RAD_W(nl.kv_norm),
                        brow_slice(m.kvn, r0, rn, hd), brows(cs_n, g.max_ctx), pos_s);
        else {
            RAD_ISSUE_N(x, nl.kv_n, rn, brow_slice(m.kv, r0, rn, hd), RAD_W(nl.kv_norm),
                        brow_slice(m.kvn, r0, rn, hd));
            RAD_ISSUE_N(x, nl.kv_rope, rn, brow_slice(m.kvn, r0, rn, hd), brows(cs_n, g.max_ctx),
                        pos_s);
            if (nl.kv_q) RAD_ISSUE_N(x, nl.kv_q, rn, brow_slice(m.kvn, r0, rn, hd));
        }
        if (nl.i_score) {
            lin_issue(x, m, nl.i_q, rn, brow_slice(m.qrn, r0, rn, c.q_lora), nl.iq_w,
                      brow_slice(m.iq, r0, rn, c.ih * c.idim));
            if (!nl.src) {
                if (nl.i_f)
                    RAD_ISSUE_N(x, nl.i_f, rn, brow_slice(m.iq, r0, rn, c.ih * c.idim),
                                brows(m.cs_b, g.max_ctx), pos_s);
                else {
                    RAD_ISSUE_N(x, nl.i_rope, rn, brow_slice(m.iq, r0, rn, c.ih * c.idim),
                                brows(m.cs_b, g.max_ctx), pos_s);
                    if (nl.i_qq)
                        RAD_ISSUE_N(x, nl.i_qq, rn, brow_slice(m.iq, r0, rn, c.ih * c.idim));
                }
            }
        }
        lin_issue(x, m, nl.q_b, rn, brow_slice(m.qrn, r0, rn, c.q_lora), nl.wq_b,
                  brow_slice(m.q, r0, rn, HD));
        RAD_ISSUE_N(x, nl.q_rope, rn, brow_slice(m.q, r0, rn, HD), brows(cs_n, g.max_ctx), pos_s);
    };

    for (auto& L : m.layers) {
        bool prep_done = false;
        bool mix_a_a_done = false;
        if (ar_pending) {
            if (!L.e_ids && !L.tap && L.pcn_a) {
                /* Hide prev layer's slice-B MoE all-reduce behind this layer's slice-A pcn_a,
                 * mix_a(A), and row-independent attention projections + rotary + roundtrips.
                 * mix_a(B) stays in o_proj_slice(B) so it hides behind AR_attn(A). */
                close_slice(*prev_L, &L, a0, an);
                prep_slice(L, a0, an, /*do_mix=*/true);
                join_lane1();
                ar_pending = false;
                close_slice(*prev_L, &L, b0, bn);
                prep_slice(L, b0, bn, /*do_mix=*/false);
                prep_done = true;
                mix_a_a_done = true;
            } else {
                close_slice(*prev_L, &L, a0, an);
                join_lane1();
                ar_pending = false;
                close_slice(*prev_L, &L, b0, bn);
            }
        }
        const int l = L.l;
        const int64_t r = L.r;
        if (L.e_ids) {
            const int64_t H = c.ple_heads;
            const int64_t slice = m.e_split ? (T + g.world - 1) / g.world : 0;
            /* In prefill, shard the host-side NVMe/RAM gather and H2D copy across ranks and
             * all-gather the bf16 rows: cuts madvise mmap_lock contention, CPU dequant and H2D
             * traffic by world_size while leaving every token's bytes bit-identical. */
            if (L.e_gather && T >= g.world * 8 && slice <= m.e_slice_max &&
                slice * g.world <= m.e_rows_pad) {
                const int64_t r0 = (int64_t)g.rank * slice;
                const int64_t rows = r0 < T ? std::min(slice, T - r0) : 0;
                if (rows > 0) {
                    if (m.ple_host.active())
                        m.ple_host.issue(x, L.e_emb, rows * H, brow_slice(L.ids, r0, rows, H),
                                         brows(m.emb, rows));
                    else if (m.ple_group > 0)
                        RAD_ISSUE_N(x, L.e_emb, rows * H, brow_slice(L.ids, r0, rows, H),
                                    RAD_W(m.ple_codes), RAD_W(m.ple_scale),
                                    m.ple_tab ? RAD_W(m.ple_tab) : RAD_NONE, brows(m.emb, rows));
                    else
                        RAD_ISSUE_N(x, L.e_emb, rows * H, brow_slice(L.ids, r0, rows, H),
                                    RAD_W(m.ple_table), brows(m.emb, rows));
                    RAD_ISSUE_N(x, L.e_copy_s, rows, brows(m.emb, rows), brows(m.embd_s, rows));
                }
                RAD_ISSUE_N(x, L.e_gather, slice * H * c.ple_dim, brows(m.embd_s, slice), brows(m.embd, slice * g.world));
            } else {
                /* T rows of operands; the gather's band is T * H, one table row per head per token,
                 * read through the ids and rows as flat (rad_block_ple.h does the same). */
                if (m.ple_host.active())
                    m.ple_host.issue(x, L.e_emb, T * H, brows(L.ids, T), brows(m.emb, T));
                else if (m.ple_group > 0)
                    RAD_ISSUE_N(x, L.e_emb, T * H, brows(L.ids, T), RAD_W(m.ple_codes),
                                RAD_W(m.ple_scale), m.ple_tab ? RAD_W(m.ple_tab) : RAD_NONE,
                                brows(m.emb, T));
                else
                    RAD_ISSUE_N(x, L.e_emb, T * H, brows(L.ids, T), RAD_W(m.ple_table),
                                brows(m.emb, T));
                RAD_ISSUE_N(x, L.e_copy, T, brows(m.emb, T), brows(m.embd, T));
            }
            if (L.e_gath && m.e2) {
                lin_issue(x, m, L.e_gemm, T, brows(m.embd, T), L.e_kv, brows(m.ekvp, T));
                RAD_ISSUE_N(x, L.e_gath, T * (m.e2_hi - m.e2_lo), brows(m.ekvp, T), brows(m.ekv, T));
            } else if (L.e_gath && T == 1) {
                lin_issue(x, m, L.e_gemm1, 1, brows(m.embd, 1), L.e_kv_rows,
                          m.e_n < m.e_cols ? bcol(m.ekv_part, 0, m.e_n, 1) : brows(m.ekv_part, 1));
                RAD_ISSUE_N(x, L.e_gath, m.e_cols, brows(m.ekv_part, 1), brows(m.ekv, 1));
            } else {
                lin_issue(x, m, L.e_gemm, T, brows(m.embd, T), L.e_kv,
                          m.e_cols ? bcol(m.ekv, 0, (c.hc + 1) * D, T) : brows(m.ekv, T));
            }
            /* Image-span rows shut the Engram gate (model.py: engram_mask = ~image_mask). */
            if (batch->vl_mask)
                RAD_ISSUE_N(x, L.e_gate_op, T, brows(m.h0, T), bcol(m.ekv, 0, c.hc * D, T),
                            bcol(m.ekv, c.hc * D, D, T), RAD_W(L.e_gate), brows(m.h1, T),
                            praw(batch->vl_mask, RAD_I32, T));
            else
                RAD_ISSUE_N(x, L.e_gate_op, T, brows(m.h0, T), bcol(m.ekv, 0, c.hc * D, T),
                            bcol(m.ekv, c.hc * D, D, T), RAD_W(L.e_gate), brows(m.h1, T));
            RAD_ISSUE_N(x, L.e_back, T, brows(m.h1, T), brows(m.h0, T));
        }
        if (L.tap) RAD_ISSUE_N(x, L.tap, T, brows(m.h0, T), bcol(m.dsp.src, L.tap_col * D, D, T));
        /* Issue order of the connections' mixes (Ctx::haz_mark: a recorded pass leaves a dispatch
         * unordered when it touches nothing in flight). Each connection's collapse reads the gates
         * the previous connection's mix wrote, never what its own mix writes, and nothing reads a
         * mix's output before the next mhc_post. So, same kernels on the same operands:
         * - the collapse goes first. Where it is its own op (no fused mhc_post before it: the
         *   first layer, after an Engram block, the attention-zero rank) the mix's second launch,
         *   ordered anyway, is then the barrier the norm needs;
         * - on an attention rank the attention mix goes between the output projection's groups
         *   and attn_output_b, where its launches overlap those GEMVs instead of running nearly
         *   alone at the layer's start; on the attention-zero rank it follows the collapse. */
        const bool late = !m.zero;
        const auto mix_a = [&] {
            RAD_ISSUE_N(x, L.mix_a, T, brows(m.h0, T), RAD_W(L.hc_a_fn), RAD_W(L.hc_a_scale),
                        RAD_W(L.hc_a_base), brows(m.pre_a, T), brows(m.post, T), brows(m.comb, T));
        };
        const auto col_a = [&] {
            if (L.cn_a)
                RAD_ISSUE_N(x, L.cn_a, T, brows(m.h0, T), brows(m.pre_f, T),
                            brows(m.xcol, T), RAD_W(L.attn_norm), brows(m.xn, T));
            /* 0 under pcn_a: issued for the previous post_f. The attention-zero rank's fused
             * form (three ranks, opted in) has collapsed already on the steps that took it. */
            else if (L.col_a && !(m.zero && L.ar_pcn_a && ar_wide_norm_takes_ktq(m.g, T)))
                RAD_ISSUE_N(x, L.col_a, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T));
        };
        col_a();
        if (!late) mix_a();
        if (m.zero) {
            RAD_ISSUE_N(x, L.attn_fill, T, brows(m.attn_out, T));
        } else {
            if (L.norm_a)
                RAD_ISSUE_N(x, L.norm_a, T, brows(m.xcol, T), RAD_W(L.attn_norm), brows(m.xn, T));
            if (!prep_done && !L.xn_aq.issue(x, T)) L.xn_prep.issue(x, T);
            const rad_buf cs = r > 0 ? m.cs_b : m.cs_a;
            /* The compressor (at a kv source) and the indexer (at an index source) read xn and qrn
             * as the query and key chains do, and their only order with them is the compressed
             * angles: c_tab rewrites cs_b after the query and the window key read it, and at a
             * source the index query's rope reads it after. Each of their ops goes between the
             * query/key pairs at the first point its inputs are issued, so a recorded pass overlaps
             * three or four chains instead of running the compressor and the indexer alone after
             * the window key. Same kernels on the same operands. */
            const bool ctail = L.src && r > 1;
            int64_t rows = T, tpitch = 1;
            RadOperand page = RAD_NONE, bpos = pos;
            const auto* cb = L.src ? kv_batch(batch, m.comp[r]) : nullptr;
            const auto* tb = ctail ? kv_batch(batch, m.tail[r]) : nullptr;
            if (L.src) {
                const auto* ib = kv_batch(batch, m.index[r]);
                if (!cb || !ib || !cb->block_table || !ib->block_table) {
                    rad_step_fail(x, "deepseek41: a compressed group has no block table");
                    return;
                }
                page = praw(cb->slot_mapping, RAD_I32, T);
                if (ctail) {
                    if (!tb || !tb->state_index) {
                        rad_step_fail(x, "deepseek41: the compressor tail has no state slots");
                        return;
                    }
                    tpitch = tb->state_index_pitch > 0 ? tb->state_index_pitch : 1;
                    rows = std::min<int64_t>(m.work, (T + r - 1) / r + S);   /* the most work items */
                    page = brows(m.page, rows);
                    bpos = brows(m.bpos, rows);
                }
            }
            /* The query and key chains share only xn. Issued alternately, each op's predecessor
             * is in the other chain, so a recorded pass can leave it unordered behind it (the
             * tape's hazard check) and the two chains' dispatches overlap; one after the other,
             * every op but kv_g waits for the one before. Same kernels on the same operands. */
            const auto q_a = [&] { lin_issue(x, m, L.q_a, T, brows(m.xn, T), L.wq_a, brows(m.qr, T), L.reuse_qa); };
            const auto q_an = [&] { issue_query_norm(x, m, L, T, m.qr, m.qrn); };
            const auto q_b = [&] { lin_issue(x, m, L.q_b, T, brows(m.qrn, T), L.wq_b, brows(m.q, T), L.qb_f || L.reuse_qb); };
            const auto q_rope = [&] { RAD_ISSUE_N(x, L.q_rope, T, brows(m.q, T), brows(cs, g.max_ctx), pos); };
            const auto kv_g = [&] { lin_issue(x, m, L.kv_g, T, brows(m.xn, T), L.wkv, brows(m.kv, T), L.reuse_kv); };
            const auto q_kv = [&] {
                if (L.q_kv && T <= kGqRows) {
                    RAD_ISSUE_N(x, L.q_kv, T, brows(m.xn, T), RAD_W(L.wq_a), RAD_W(L.wkv), brows(m.qr, T),
                                brows(m.kv, T));
                } else {
                    q_a();
                    kv_g();
                }
            };
            /* The window key's norm, rope and round trip: one op (kv_f) where declared, else
             * kv_n here and kv_rope / kv_q at the next two points. With kv_fs taken, that op
             * stores it as well, at the first point, and the others issue nothing. */
            const bool kv_fs = L.kv_fs && T <= kK1Rows;
            const auto kv_n = [&] {
                if (kv_fs)
                    RAD_ISSUE_N(x, L.kv_fs, T, brows(m.kv, T), RAD_W(L.kv_norm), brows(cs, g.max_ctx), pos,
                                praw(wb->slot_mapping, RAD_I32, T), kv_cache(m.win, l));
                else if (L.kv_f)
                    RAD_ISSUE_N(x, L.kv_f, T, brows(m.kv, T), RAD_W(L.kv_norm), brows(m.kvn, T),
                                brows(cs, g.max_ctx), pos);
                else
                    RAD_ISSUE_N(x, L.kv_n, T, brows(m.kv, T), RAD_W(L.kv_norm), brows(m.kvn, T));
            };
            const auto kv_rope = [&] {
                if (!kv_fs && !L.kv_f) RAD_ISSUE_N(x, L.kv_rope, T, brows(m.kvn, T), brows(cs, g.max_ctx), pos);
            };
            const auto kv_q = [&] {
                if (!kv_fs && L.kv_q) RAD_ISSUE_N(x, L.kv_q, T, brows(m.kvn, T));
            };
            const auto kv_st = [&] {
                if (!kv_fs)
                    RAD_ISSUE_N(x, L.kv_st, T, bcol(m.kvn, 0, hd / 2, T), bcol(m.kvn, hd / 2, hd / 2, T),
                                praw(wb->slot_mapping, RAD_I32, T), kv_cache(m.win, l));
            };
            const auto c_gemm = [&] {
                if (!L.src) return;
                if (ctail)
                    RAD_ISSUE_N(x, L.c_gemm, T, brows(m.xn, T), RAD_W(L.comp_w), brows(m.kvs, T));
                else
                    lin_issue(x, m, L.c_gemm, T, brows(m.xn, T), L.comp_w, brows(m.pooled, T));
            };
            const auto c_work = [&] {
                if (ctail)
                    RAD_ISSUE_N(x, L.c_work, T, brows(m.kvs, T), pos, cu, kv_cache(m.tail[r], l),
                                praw2(tb->state_index, RAD_I32, S, tpitch),
                                praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch), RAD_NONE,
                                brows(m.stage, rows * r), brows(m.page, rows), brows(m.bpos, rows),
                                brows(m.nc, S));
            };
            const auto c_pool = [&] {
                if (ctail)
                    RAD_ISSUE_N(x, L.c_pool, rows, brows(m.stage, rows * r), brows(m.pooled, rows),
                                brows(m.page, rows));
            };
            const auto c_norm = [&] {
                if (L.src)
                    RAD_ISSUE_N(x, L.c_norm, rows, brows(m.pooled, rows), RAD_W(L.comp_norm),
                                brows(m.lat, rows));
            };
            const auto c_tab = [&] {
                if (L.src) RAD_ISSUE_N(x, L.c_tab, rows, bpos, brows(m.cs_b, g.max_ctx));
            };
            const auto k_gemm = [&] {
                if (L.src) lin_issue(x, m, L.k_gemm, rows, brows(m.lat, rows), L.ik_w, brows(m.ik, rows));
            };
            /* The index key's norm, rope and round trip (k_f where declared); the latent's rope and
             * round trip (l_f where declared); the index query's (i_f where declared). Each part
             * function issues the fused op at the chain's first point and nothing at the others. */
            const auto k_norm = [&] {
                if (!L.src) return;
                if (L.k_f)
                    RAD_ISSUE_N(x, L.k_f, rows, brows(m.ik, rows), RAD_W(L.ik_norm), brows(m.ikn, rows),
                                brows(m.cs_b, g.max_ctx), bpos);
                else
                    RAD_ISSUE_N(x, L.k_norm, rows, brows(m.ik, rows), RAD_W(L.ik_norm), brows(m.ikn, rows));
            };
            const auto k_rope = [&] {
                if (L.src && !L.k_f) RAD_ISSUE_N(x, L.k_rope, rows, brows(m.ikn, rows), brows(m.cs_b, g.max_ctx), bpos);
            };
            const auto k_q = [&] {
                if (L.src && L.k_q) RAD_ISSUE_N(x, L.k_q, rows, brows(m.ikn, rows));
            };
            const auto k_st = [&] {
                if (L.src) RAD_ISSUE_N(x, L.k_st, rows, brows(m.ikn, rows), page, kv_cache(m.index[r], l));
            };
            const auto l_rope = [&] {
                if (!L.src) return;
                if (L.l_f)
                    RAD_ISSUE_N(x, L.l_f, rows, brows(m.lat, rows), brows(m.cs_b, g.max_ctx), bpos);
                else
                    RAD_ISSUE_N(x, L.l_rope, rows, brows(m.lat, rows), brows(m.cs_b, g.max_ctx), bpos);
            };
            const auto l_q = [&] {
                if (L.src && L.l_q) RAD_ISSUE_N(x, L.l_q, rows, brows(m.lat, rows));
            };
            const auto l_st = [&] {
                if (L.src) RAD_ISSUE_N(x, L.l_st, rows, brows(m.lat, rows), page, kv_cache(m.comp[r], l));
            };
            const auto c_tail = [&] {
                if (!ctail || !L.c_tail) return;
                const int64_t ck = batch->ckpt_cut;
                if (S == 1 && ck > 0 && ck < T && batch->ckpt_cu) {
                    for (int64_t p = 0; p < 2; ++p) {
                        const int64_t n = p == 0 ? ck : T - ck;
                        RAD_ISSUE_N(x, L.c_tail, n, brows(m.kvs, T), pos,
                                    praw(batch->ckpt_cu + p, RAD_I32, 2), kv_cache(m.tail[r], l),
                                    praw2(tb->state_index, RAD_I32, 1, tpitch));
                        if (p == 0) rad_ckpt_snap(x, m.tail[r], l);
                    }
                } else {
                    RAD_ISSUE_N(x, L.c_tail, T, brows(m.kvs, T), pos, cu, kv_cache(m.tail[r], l),
                                praw2(tb->state_index, RAD_I32, S, tpitch));
                }
            };
            const auto i_q = [&] {
                if (L.i_score) lin_issue(x, m, L.i_q, T, brows(m.qrn, T), L.iq_w, brows(m.iq, T));
            };
            const auto i_rope = [&] {
                if (!L.i_score) return;
                if (L.i_f)
                    RAD_ISSUE_N(x, L.i_f, T, brows(m.iq, T), brows(m.cs_b, g.max_ctx), pos);
                else
                    RAD_ISSUE_N(x, L.i_rope, T, brows(m.iq, T), brows(m.cs_b, g.max_ctx), pos);
            };
            const auto i_qq = [&] {
                if (L.i_score && L.i_qq) RAD_ISSUE_N(x, L.i_qq, T, brows(m.iq, T));
            };
            const auto i_w = [&] {
                if (L.i_score) lin_issue(x, m, L.i_w, T, brows(m.xn, T), L.iproj, brows(m.iw, T));
            };
            const auto i_score = [&] {   /* the scores, the candidates and the selection */
                if (!L.i_score) return;
                const int src = c.src_of[(size_t)l];
                const auto* ib = kv_batch(batch, m.index[r]);
                const int64_t live = std::min<int64_t>(
                    g.max_ctx / r + 1, ((int64_t)batch->max_ctx_len + batch->max_q_len) / r + 1);
                const int64_t kw = keep_words(live, c.cand_block);
                const bool uses = c.cand >= 0 && c.cand < l;
                /* Query-shard prefill scoring across ranks when each sub-run stays above the WMMA
                 * row threshold (48, r4d_ds41_sparse_fast.hip kWmRows), keeping every row's scores,
                 * candidate mask and top-k selection bit-identical to the unsharded run. */
                if (L.i_sel_g && T >= g.world * 64 && !batch->control_vector) {
                    const int64_t per_rank = (T + g.world - 1) / g.world;
                    const int64_t k = (per_rank + m.irows - 1) / m.irows;
                    const int64_t np = g.world * k;
                    const int64_t Rs = (T + np - 1) / np;
                    const int64_t slice = k * Rs;
                    if (Rs > 48 && Rs <= m.irows && np <= m.iparts && slice <= m.idx_slice_max &&
                        slice * g.world <= m.idx_rows_pad) {
                        for (int64_t j = 0; j < k; ++j) {
                            const int64_t p = (int64_t)g.rank * k + j;
                            const int64_t r0 = p * Rs;
                            const int64_t rows = r0 < T ? std::min(Rs, T - r0) : 0;
                            RAD_ISSUE_N(x, L.i_runs[(size_t)p], Rs, brows(m.iq, T), brows(m.iw, T),
                                        kv_cache(m.index[r], src),
                                        praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                        pos, cu, bcol(m.score, 0, live, Rs));
                            if (rows > 0) {
                                const RadOperand prow = praw(batch->positions + r0, RAD_I32, rows);
                                if (L.i_cand_s)
                                    RAD_ISSUE_N(x, L.i_cand_s, rows, bcol(m.score, 0, live, rows),
                                                prow, bcol_at(m.keep_s, j * Rs, m.kwords, 0, kw, rows));
                                RAD_ISSUE_N(x, L.i_topk_s, rows, bcol(m.score, 0, live, rows),
                                            uses ? bcol_at(m.keep, r0, m.kwords, 0, kw, rows)
                                                 : RAD_NONE,
                                            prow, brow_slice(m.sel_s, j * Rs, rows, c.itopk));
                            }
                        }
                        if (L.i_keep_g)
                            RAD_ISSUE_N(x, L.i_keep_g, slice * m.kwords, brows(m.keep_s, slice),
                                        brows(m.keep, slice * g.world));
                        RAD_ISSUE_N(x, L.i_sel_g, slice * c.itopk, brows(m.sel_s, slice),
                                    brows(m.sel, slice * g.world));
                        return;
                    }
                }
                /* Run by run (index_runs()): score R rows into the plane, then select from them
                 * before the next run overwrites it. Rows are independent, so each row's score,
                 * candidates and selection are the whole step's. */
                const int64_t n = (T + m.irows - 1) / m.irows, R = (T + n - 1) / n;
                for (int64_t p = 0; p * R < T; ++p) {
                    const int64_t r0 = p * R, rows = std::min(R, T - r0);
                    const RadOperand prow = praw(batch->positions + r0, RAD_I32, rows);
                    RAD_ISSUE_N(x, L.i_runs[(size_t)p], R, brows(m.iq, T), brows(m.iw, T),
                                kv_cache(m.index[r], src),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch), pos, cu,
                                bcol(m.score, 0, live, R));
                    if (L.i_cand)
                        RAD_ISSUE_N(x, L.i_cand, rows, bcol(m.score, 0, live, rows), prow,
                                    bcol_at(m.keep, r0, m.kwords, 0, kw, rows));
                    RAD_ISSUE_N(x, L.i_topk, rows, bcol(m.score, 0, live, rows),
                                uses ? bcol_at(m.keep, r0, m.kwords, 0, kw, rows) : RAD_NONE, prow,
                                brow_slice(m.sel, r0, rows, c.itopk));
                }
            };

            if (!prep_done) {
                /* The fused window-key op (kv_f) is one workgroup that outlasts q_an several times
                 * over. Beside q_an it would hold up q_b, which is ordered behind q_an and so waits for
                 * every dispatch in flight; issued after q_b it joins q_b's dispatches and runs under
                 * that GEMV instead. The unfused key norm stays beside q_an, which it does not outlast. */
                c_gemm();
                q_kv();
                i_w(); c_work();
                q_an();
                if (!L.kv_f) kv_n();
                i_q(); c_pool();
                q_b();
                if (L.kv_f) kv_n();
                kv_rope();
                if (!L.src) i_rope();   /* at a source it reads the angles c_tab rewrites */
                c_tail(); c_norm();
                q_rope(); kv_q();
                if (!L.src) i_qq();
            } else {
                c_work(); c_pool();
                c_tail(); c_norm();
            }
            k_gemm(); c_tab();
            kv_st();
            k_norm();
            if (L.src) i_rope();
            l_rope(); k_rope();
            if (L.src) i_qq();
            l_q(); k_q(); l_st(); k_st(); i_score();

            if (r > 0 && L.attn_of && T <= kK1Rows) {
                const int src = c.src_of[(size_t)l];
                const auto* cb = kv_batch(batch, m.comp[r]);
                RAD_ISSUE_N(x, L.attn_of, T, brows(m.q, T), kv_cache(m.win, l), wbt, wused,
                            kv_cache(m.comp[r], src),
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch), brows(m.sel, T),
                            pos, cu, RAD_W(L.sinks), brows(m.o, T), brows(cs, g.max_ctx));
            } else if (r > 0) {
                const int src = c.src_of[(size_t)l];
                const auto* cb = kv_batch(batch, m.comp[r]);
                RAD_ISSUE_N(x, L.attn, T, brows(m.q, T), kv_cache(m.win, l), wbt, wused,
                            kv_cache(m.comp[r], src),
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch), brows(m.sel, T),
                            pos, cu, RAD_W(L.sinks), brows(m.o, T));
            } else if (L.attn_of && T <= kK1Rows) {   /* attn, then o_f's rotation and round trip */
                RAD_ISSUE_N(x, L.attn_of, T, brows(m.q, T), kv_cache(m.win, l), wbt, wused, RAD_NONE,
                            RAD_NONE, RAD_NONE, pos, cu, RAD_W(L.sinks), brows(m.o, T),
                            brows(cs, g.max_ctx));
            } else {
                RAD_ISSUE_N(x, L.attn, T, brows(m.q, T), kv_cache(m.win, l), wbt, wused, RAD_NONE,
                            RAD_NONE, RAD_NONE, pos, cu, RAD_W(L.sinks), brows(m.o, T));
            }
            if (!ov) {
                if (L.attn_of && T <= kK1Rows) {
                } else if (L.o_f) {
                    RAD_ISSUE_N(x, L.o_f, T, brows(m.o, T), brows(cs, g.max_ctx), pos);
                } else {
                    RAD_ISSUE_N(x, L.o_rope, T, brows(m.o, T), brows(cs, g.max_ctx), pos);
                    if (L.o_q) RAD_ISSUE_N(x, L.o_q, T, brows(m.o, T));
                }
                const int64_t gd = HD / m.gr;
                for (int j = 0; j < m.gr; ++j) {
                    if (L.o_a_copy[(size_t)j]) {
                        lin_issue(x, m, L.o_a[(size_t)j], T, bcol(m.o, j * gd, gd, T), L.wo_a[(size_t)j],
                                  brows(m.oa_group, T));
                        RAD_ISSUE_N(x, L.o_a_copy[(size_t)j], T, brows(m.oa_group, T),
                                    bcol(m.oa, j * c.o_rank, c.o_rank, T));
                    } else {
                        lin_issue(x, m, L.o_a[(size_t)j], T, bcol(m.o, j * gd, gd, T), L.wo_a[(size_t)j],
                                  bcol(m.oa, j * c.o_rank, c.o_rank, T));
                    }
                }
                if (late) mix_a();
                lin_issue(x, m, L.o_b, T, brows(m.oa, T), L.wo_b, brows(m.attn_out, T));
            }
        }
        if (ov) {
            const int64_t gd = HD / m.gr, ok = m.gr * c.o_rank;
            const rad_buf cs_o = r > 0 ? m.cs_b : m.cs_a;
            auto o_proj_slice = [&](int64_t r0, int64_t rn) {
                const RadOperand pos_s = praw(batch->positions + r0, RAD_I32, rn);
                if (L.o_f) {
                    RAD_ISSUE_N(x, L.o_f, rn, brow_slice(m.o, r0, rn, HD),
                                brows(cs_o, g.max_ctx), pos_s);
                } else {
                    RAD_ISSUE_N(x, L.o_rope, rn, brow_slice(m.o, r0, rn, HD),
                                brows(cs_o, g.max_ctx), pos_s);
                    if (L.o_q) RAD_ISSUE_N(x, L.o_q, rn, brow_slice(m.o, r0, rn, HD));
                }
                for (int j = 0; j < m.gr; ++j) {
                    if (L.o_a_copy[(size_t)j]) {
                        lin_issue(x, m, L.o_a[(size_t)j], rn, bcol_at(m.o, r0, HD, j * gd, gd, rn),
                                  L.wo_a[(size_t)j], brows(m.oa_group, rn));
                        RAD_ISSUE_N(x, L.o_a_copy[(size_t)j], rn, brows(m.oa_group, rn),
                                    bcol_at(m.oa, r0, ok, j * c.o_rank, c.o_rank, rn));
                    } else {
                        lin_issue(x, m, L.o_a[(size_t)j], rn, bcol_at(m.o, r0, HD, j * gd, gd, rn),
                                  L.wo_a[(size_t)j],
                                  bcol_at(m.oa, r0, ok, j * c.o_rank, c.o_rank, rn));
                    }
                }
                if (!(r0 == 0 && mix_a_a_done))
                    RAD_ISSUE_N(x, L.mix_a, rn, brow_slice(m.h0, r0, rn, HN), RAD_W(L.hc_a_fn),
                                RAD_W(L.hc_a_scale), RAD_W(L.hc_a_base),
                                brow_slice(m.pre_a, r0, rn, c.hc), brow_slice(m.post, r0, rn, c.hc),
                                brow_slice(m.comb, r0, rn, c.hc * c.hc));
                lin_issue(x, m, L.o_b, rn, brow_slice(m.oa, r0, rn, ok), L.wo_b,
                          brow_slice(m.attn_out, r0, rn, D));
            };
            auto ffn_slice = [&](int64_t r0, int64_t rn) {
                if (L.pcn_f)
                    RAD_ISSUE_N(x, L.pcn_f, rn, brow_slice(m.attn_out, r0, rn, D),
                                brow_slice(m.h0, r0, rn, HN), brow_slice(m.post, r0, rn, c.hc),
                                brow_slice(m.comb, r0, rn, c.hc * c.hc),
                                brow_slice(m.h1, r0, rn, HN), brow_slice(m.pre_a, r0, rn, c.hc),
                                brow_slice(m.xcol, r0, rn, D),
                                RAD_W(L.ffn_norm), brow_slice(m.act.x, r0, rn, D));
                else {
                    RAD_ISSUE_N(x, L.post_a, rn, brow_slice(m.attn_out, r0, rn, D),
                                brow_slice(m.h0, r0, rn, HN), brow_slice(m.post, r0, rn, c.hc),
                                brow_slice(m.comb, r0, rn, c.hc * c.hc),
                                brow_slice(m.h1, r0, rn, HN));
                    if (L.cn_f)
                        RAD_ISSUE_N(x, L.cn_f, rn, brow_slice(m.h1, r0, rn, HN),
                                    brow_slice(m.pre_a, r0, rn, c.hc),
                                    brow_slice(m.xcol, r0, rn, D),
                                    RAD_W(L.ffn_norm), brow_slice(m.act.x, r0, rn, D));
                    else {
                        RAD_ISSUE_N(x, L.col_f, rn, brow_slice(m.h1, r0, rn, HN),
                                    brow_slice(m.pre_a, r0, rn, c.hc),
                                    brow_slice(m.xcol, r0, rn, D));
                        RAD_ISSUE_N(x, L.norm_f, rn, brow_slice(m.xcol, r0, rn, D),
                                    RAD_W(L.ffn_norm), brow_slice(m.act.x, r0, rn, D));
                    }
                }
                if (L.norm_fq)
                    RAD_ISSUE_N(x, L.norm_fq, rn, brow_slice(m.act.x, r0, rn, D),
                                brow_slice(m.act.q, r0, rn, D),
                                brow_slice(m.act.s, r0, rn, D / RAD_SCALE_GROUP));
                if (r0 == 0) {
                    MixBeside mb{ &L, &m, rn, r0 };
                    MoeQ::Beside bs{ mix_f_beside, &mb };
                    L.moe.pass(x, T, r0, rn, false, &bs);
                } else {
                    /* MoeQ::pass invokes Beside only at r0 == 0; issue slice B's mix_f directly
                     * after pcn_f(B) has consumed attention's post/comb and written h1[B]. */
                    RAD_ISSUE_N(x, L.mix_f, rn, brow_slice(m.h1, r0, rn, HN), RAD_W(L.hc_f_fn),
                                RAD_W(L.hc_f_scale), RAD_W(L.hc_f_base),
                                brow_slice(m.pre_f, r0, rn, c.hc),
                                brow_slice(m.post, r0, rn, c.hc),
                                brow_slice(m.comb, r0, rn, c.hc * c.hc));
                    L.moe.pass(x, T, r0, rn, false, nullptr);
                }
            };
            o_proj_slice(a0, an);
            reduce_lane1([&] {
                RAD_ISSUE_N(x, L.ar_attn_ov ? L.ar_attn_ov : L.ar_attn, an * D,
                            brow_slice(m.attn_out, a0, an, D), RAD_NONE);
            });
            o_proj_slice(b0, bn);
            join_lane1();                                      /* AR_attn(A) */
            reduce_lane1([&] {
                RAD_ISSUE_N(x, L.ar_attn_ov ? L.ar_attn_ov : L.ar_attn, bn * D,
                            brow_slice(m.attn_out, b0, bn, D), RAD_NONE);
            });
            ffn_slice(a0, an);
            join_lane1();                                      /* AR_attn(B) */
            reduce_lane1([&] { L.moe.issue_ar(x, a0, an, true); });
            ffn_slice(b0, bn);
            join_lane1();                                      /* AR_moe(A) */
            reduce_lane1([&] { L.moe.issue_ar(x, b0, bn, true); });
            L.moe.route_report(x);
            ar_pending = true;
            prev_L = &L;
            continue;
        }
        const int64_t pf_h =
            (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= 32) ? 1 : INT64_MAX;
        const bool cv_w = steer && L.cv_attn.op;
        if (L.ar_pcn_f && ar_wide_norm_takes_ktq(m.g, T) && !cv_w) {   /* ar_attn, post_a, col_f and norm_f in one */
            prefetch_beside(x, L.op_pf_attn, L.pf_attn_w, pf_h);
            RAD_ISSUE_N(x, L.ar_pcn_f, T, brows(m.attn_out, T), brows(m.h0, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h1, T), brows(m.pre_a, T), brows(m.xcol, T),
                        RAD_W(L.ffn_norm), brows(m.act.x, T));
        } else {
            if (L.ar_attn) {
                prefetch_beside(x, L.op_pf_attn, L.pf_attn_w, pf_h);
                RAD_ISSUE_N(x, L.ar_attn, T * D, brows(m.attn_out, T), RAD_NONE);
            }
            if (cv_w) L.cv_attn.step(x, batch, 0, T);
            if (L.pcn_f)   /* post_a, col_f and norm_f in one */
                RAD_ISSUE_N(x, L.pcn_f, T, brows(m.attn_out, T), brows(m.h0, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h1, T), brows(m.pre_a, T),
                            brows(m.xcol, T), RAD_W(L.ffn_norm), brows(m.act.x, T));
            else
                RAD_ISSUE_N(x, L.post_a, T, brows(m.attn_out, T), brows(m.h0, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h1, T));
        }

        /* The ffn connection's mix is likewise needed first by the next mhc_post, so the MoE block
         * issues it (MoeQ::Beside) behind its routed and shared gate_up, where a recorded pass
         * overlaps it with those GEMMs instead of with the collapse and the norm (or, under the
         * fused post, with nothing). It reads h1 and writes what post_a (fused or not) has read. */
        const auto col_f = [&] {
            if (L.pcn_f) {
            } else if (L.cn_f) {
                RAD_ISSUE_N(x, L.cn_f, T, brows(m.h1, T), brows(m.pre_a, T),
                            brows(m.xcol, T), RAD_W(L.ffn_norm), brows(m.act.x, T));
            } else {
                RAD_ISSUE_N(x, L.col_f, T, brows(m.h1, T), brows(m.pre_a, T), brows(m.xcol, T));
                RAD_ISSUE_N(x, L.norm_f, T, brows(m.xcol, T), RAD_W(L.ffn_norm), brows(m.act.x, T));
            }
        };
        col_f();
        if (L.norm_fq)
            RAD_ISSUE_N(x, L.norm_fq, T, brows(m.act.x, T), brows(m.act.q, T), brows(m.act.s, T));
        MixBeside mb{ &L, &m, T };
        MoeQ::Beside bs;
        bs.fn = mix_f_beside;
        bs.arg = &mb;
        bs.op_pf = L.op_pf_next;
        bs.pf_w = L.pf_next_w;
        bs.pf_h = pf_h;
        L.moe.step(x, batch, bs);
        /* post_f, or post_f with the next collapse + norm (the next layer's pcn_a, or pcn_fin). */
        const Layer* nx = L.l + 1 < c.n_layer ? &m.layers[(size_t)L.l + 1] : nullptr;
        /* The fused form only where the MoE block skipped its all-reduce: both ask
         * ar_wide_norm_takes of this T. Elsewhere the plain op runs on the block's reduced sum. The
         * gather form where the block also left its gather to it (MoeQ::gather_norm_takes). */
        const MoeQ::Wire& mw = L.moe.w;
        if (nx && nx->ar_gpcn_a && L.moe.gather_norm_takes(T)) {
            prefetch_beside(x, L.op_pf_next, L.pf_next_w, pf_h);
            const int64_t k = L.moe.c.top_k;
            RAD_ISSUE_N(x, nx->ar_gpcn_a, T, brows(mw.edn, T * k), brows(mw.ew, T), brows(mw.sorted, T * k),
                        L.moe.gfold ? brows(mw.sout, T) : RAD_NONE, L.moe.gfold ? brows(mw.sgate, T) : RAD_NONE,
                        brows(m.act.x, T), brows(m.h1, T), brows(m.post, T), brows(m.comb, T), brows(m.h0, T),
                        brows(m.pre_f, T), brows(m.xcol, T), RAD_W(nx->attn_norm), brows(m.xn, T));
        } else if (nx && nx->ar_pcn_a && ar_wide_norm_takes_ktq(m.g, T)) {
            prefetch_beside(x, L.op_pf_next, L.pf_next_w, pf_h);
            RAD_ISSUE_N(x, nx->ar_pcn_a, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                        RAD_W(nx->attn_norm), brows(m.xn, T));
        } else if (nx && nx->pcn_a)
            RAD_ISSUE_N(x, nx->pcn_a, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T),
                        brows(m.xcol, T),
                        RAD_W(nx->attn_norm), brows(m.xn, T));
        else if (!nx && m.ar_gpcn_fin && L.moe.gather_norm_takes(T)) {
            prefetch_beside(x, L.op_pf_next, L.pf_next_w, pf_h);
            const int64_t k = L.moe.c.top_k;
            RAD_ISSUE_N(x, m.ar_gpcn_fin, T, brows(mw.edn, T * k), brows(mw.ew, T), brows(mw.sorted, T * k),
                        L.moe.gfold ? brows(mw.sout, T) : RAD_NONE, L.moe.gfold ? brows(mw.sgate, T) : RAD_NONE,
                        brows(m.act.x, T), brows(m.h1, T), brows(m.post, T), brows(m.comb, T), brows(m.h0, T),
                        brows(m.pre_f, T), brows(m.xcol, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
        } else if (!nx && m.ar_pcn_fin && ar_wide_norm_takes_ktq(m.g, T)) {
            prefetch_beside(x, L.op_pf_next, L.pf_next_w, pf_h);
            RAD_ISSUE_N(x, m.ar_pcn_fin, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                        RAD_W(m.final_gain), brows(m.final_hidden, T));
        } else if (!nx && m.pcn_fin)
            RAD_ISSUE_N(x, m.pcn_fin, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T),
                        brows(m.xcol, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
        else
            RAD_ISSUE_N(x, L.post_f, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h0, T));
        /* GLP fold site, then collapse + norm again where a fused post already read the streams. */
        if (steer && L.cv_fold) {
            RAD_ISSUE_N(x, L.cv_fold, T, brows(m.h0, T), praw(L.cv_dir, RAD_F32, D),
                        praw((const int32_t*)rad_buf_ptr(x, m.cv_on), RAD_I32, T));
            if (!nx) {
                fin_redo = (m.pcn_fin != 0) ||
                           (m.ar_gpcn_fin && L.moe.gather_norm_takes(T)) ||
                           (m.ar_pcn_fin && ar_wide_norm_takes_ktq(m.g, T));
            } else if (nx->cv_cn) {
                RAD_ISSUE_N(x, nx->cv_cn, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                            RAD_W(nx->attn_norm), brows(m.xn, T));
            } else if (m.zero && ((nx->ar_gpcn_a && L.moe.gather_norm_takes(T)) ||
                                  (nx->ar_pcn_a && ar_wide_norm_takes_ktq(m.g, T)))) {
                RAD_ISSUE_N(x, nx->col_a, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T));
            }
        }
    }
    if (ar_pending) {
        close_slice(*prev_L, nullptr, a0, an);
        join_lane1();
        close_slice(*prev_L, nullptr, b0, bn);
    }
    if (!lanes_ok)
        rad_step_fail(x, "deepseek41: prefill overlap could not order lane 1 against lane 0");
    if (m.pcn_fin && !fin_redo) {
    } else if (m.cn_fin) {
        RAD_ISSUE_N(x, m.cn_fin, T, brows(m.h0, T), brows(m.pre_f, T),
                    brows(m.xcol, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    } else {
        RAD_ISSUE_N(x, m.contract, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T));
        RAD_ISSUE_N(x, m.fnorm, T, brows(m.xcol, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    }
    if (batch->n_out > 0) {
        RAD_ISSUE_N(x, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.logit_input, batch->n_out));
        issue_head(x, m, m.head_st, batch->n_out, m.logit_input, m.logits);
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* --kv-cache-dtype fp8: the compressed latent and index keys as exact E4M3 entries (declare) */
    out->kv_fp8_ok = 1;
    /* A DSpark drafter proposes the block it was trained at, every row predicting (block = depth). */
    const int64_t ns = gi(meta, "nextn_predict_layers", 0), blk = gi(meta, "dspark.block_size", 0);
    if (ns > 0 && blk > 0) {
        out->draft_depth = (int)blk;
        out->draft_depth_fixed = 1;
    }
    /* The tower downsamples 3x3 patches into one row, so a media pass stages whole rows: the
     * engine and rad-convert trim --mm-max-patches to a multiple of merge*merge (9). */
    const int64_t vd = rad_meta_geti(meta, "vision_config.downsample_ratio", 0);
    if (vd > 1 && vd <= 8) out->enc_merge = (int)(vd * vd);
    /* declare() honours shape_probe (probe_model): the core sizes the activation arena again at
     * smaller steps and lends the rest to the expert slab while steps are that small. */
    out->shape_probe_ok = 1;
    /* Chained launches: the decode step's kernels have chained forms. libr4d chains the rows only
     * this plugin issues, and the ones it shares with other plugins at RADIANCE_DS41_CHAIN=1
     * (rad_kernel_chain). */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* Chat history checkpoints split Engram token history and compressor tail rings around
     * RadBatch::ckpt_cut using rad_ckpt_snap(). */
    out->ckpt_snap_ok = 1;
    /* A control vector in GLP's form for this model, at its fold site with the companion writer:
     * the fold and the writer read RadBuildCtx::cvec (declare). */
    out->control_vector_ok = 1;
    out->control_vector_glp = "dsv41";
    return RAD_OK;
}

/* DSML tool calls with typed argument tags, which the template analysis cannot state. */
static const RadChatFormat* chat_format(const RadModelMeta*) { return rad::arch::deepseek41_chat_format(); }
}  // namespace deepseek41

#ifndef RAD_ARCH_NO_EXPORTS
static const char* const kDeepseek41OptPlaceVals[] = { "auto", "disk", "ram", "vram" };

static const RadOptionSpec kDeepseek41Options[] = {
    { "engram-placement", RAD_OPT_ENUM, "auto", kDeepseek41OptPlaceVals, 4,
      "packed Engram table (ktq_eblock): container mmap (disk), pinned RAM (ram), or VRAM (vram); "
      "auto follows RADIANCE_KTQ_EBLOCK_PLACEMENT, default disk" },
};

extern "C" int rad_plugin_option_count(void) {
    return (int)(sizeof kDeepseek41Options / sizeof kDeepseek41Options[0]);
}

extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    const int n = (int)(sizeof kDeepseek41Options / sizeof kDeepseek41Options[0]);
    return (i >= 0 && i < n) ? &kDeepseek41Options[i] : nullptr;
}

RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    deepseek41,
    "deepseek41_ktq",
    "0.1.0",
    "DeepSeek-V4.1-Flash KTQ: 4-class _mod4 ETP, native mxfp4a8 DSpark, Engram, vision",
    {"deepseek41", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"deepseek41", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(deepseek41)
RAD_ARCH_CHAT_FORMAT(deepseek41)
RAD_ARCH_MULTI_INSTANCE()
#endif
