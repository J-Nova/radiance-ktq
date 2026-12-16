// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42 and contributors
//
// nemotron35_embed_ktq.cpp -- Nemotron-3.5-Embed / Nemotron-3.5-Rerank (mistral3) KTQ plugin.
//
// Derived from StillDeadcode/radiance (arch/nemotron35_embed/nemotron35_embed.cpp) for Plugin
// ABI 50:
//   - Serves both Nemotron-3.5-Embed (Mistral3Model, /v1/embeddings) and Nemotron-3.5-Rerank
//     (Mistral3ForSequenceClassification, /v1/rerank) at 1B and 8B scale (TP1, no KV cache).
//   - Quantizes the 34-layer Ministral3 text trunk projections (attn_q, attn_k, attn_v, attn_o,
//     stacked ffn_gate_up, and ffn_down) with KTQ (ktqi, codebook mad) and optional a8g128 AQ
//     prefill acceleration, while preserving exact Ministral3 BF16 RMSNorm rounding.
//   - Keeps token_embd (supports embedding-placement: ram), layer norms, score head, and the
//     full 24-layer Pixtral vision tower (pixtral.h) in BF16.
#include <arch/rad_arch.h>
#include "ktq_dense_op.h"
#include "pixtral.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nemotron35_embed_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct Layer {
    rad_weight norm = 0, ff_norm = 0;
    KtqDenseWeight wt_q{}, wt_k{}, wt_v{}, wt_o{}, wt_gate_up{}, wt_down{};
    KtqAq aq_qkv{}, aq_o{}, aq_gu{}, aq_down{};
    KtqI8In i8_qkv{}, i8_o{}, i8_gu{}, i8_down{};
    rad_op in_norm = 0, in_gain = 0;
    rad_op op_q = 0, op_pack_q = 0, op_k = 0, op_pack_k = 0, op_v = 0;
    rad_op rope = 0, qscale = 0, attn = 0, op_o = 0, add_attn = 0;
    rad_op pre_ff = 0, ff_gain = 0, op_gate_up = 0, act = 0, gate_mul = 0, op_down = 0, add_ff = 0;
};

struct Model {
    bool rerank = false;
    Geom g{};
    Names nm{""}, source{""};
    KtqAqBuf aq_buf{};
    rad_buf x = 0, h = 0, q = 0, k = 0, v = 0, qkv = 0, attn = 0, o = 0, gu = 0, ff = 0;
    rad_buf mean = 0, pooled = 0;
    rad_weight tok = 0, norm = 0, score = 0;
    rad_op embed = 0, inject = 0;
    rad_op final_norm = 0, final_gain = 0, pool = 0, cast = 0, head = 0;
    std::vector<Layer> layers;
    Pixtral vision;
};

/* One per engine instance in the process, by slot (rad_builder.h, rad_build_slot). */
static Model g_model[RAD_MAX_SLOTS];

/* JSON booleans reach plugins as 0/1, while out-of-tree callers may use their JSON spelling. */
static bool false_value(const char* s) {
    return s && (!std::strcmp(s, "0") || !std::strcmp(s, "false"));
}

static int read_rope(Geom& g, const RadModelMeta* meta) {
    constexpr const char* pre = "text_config.rope_parameters.";
    auto val = [&](const char* key, const char* fallback = nullptr) {
        return rad_meta_gets(meta, (std::string(pre) + key).c_str(), fallback);
    };
    const char* type = val("rope_type", val("type"));
    if (!type || std::strcmp(type, "yarn")) return RAD_E_UNSUPPORTED;
    const double factor = rad_meta_getf(meta, "text_config.rope_parameters.factor", 0);
    const double num = rad_meta_getf(meta, "text_config.rope_parameters.mscale", NAN);
    const double den = rad_meta_getf(meta, "text_config.rope_parameters.mscale_all_dim", NAN);
    if (!(factor >= 1) || !std::isfinite(factor) || !std::isfinite(num) || !std::isfinite(den) ||
        num < 0 || den < 0)
        return RAD_E_INVAL;
    auto magnitude = [&](double m) { return factor > 1 ? 1 + 0.1 * m * std::log(factor) : 1; };
    const double mag = num && den ? magnitude(num) / magnitude(den) : magnitude(1);
    if (!(mag > 0) || !std::isfinite(mag)) return RAD_E_INVAL;

    std::vector<const char*> keys, vals;
    for (int i = 0; i < meta->n_kv; ++i) {
        const char* k = meta->kv_key[i];
        if (!std::strcmp(k, "text_config.rope_parameters.mscale") ||
            !std::strcmp(k, "text_config.rope_parameters.mscale_all_dim"))
            continue;
        keys.push_back(k);
        vals.push_back(meta->kv_val[i]);
    }
    char mag_text[48];
    std::snprintf(mag_text, sizeof mag_text, "%.17g", mag);
    const std::string derived = mag_text;
    if (!val("attention_factor")) {
        keys.push_back("text_config.rope_parameters.attention_factor");
        vals.push_back(derived.c_str());
    }
    RadModelMeta view = *meta;
    view.n_kv = (int)keys.size();
    view.kv_key = keys.data();
    view.kv_val = vals.data();
    return yarn_from(g, &view, "", g.head_dim);
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->max_seqs <= 0 || ctx->rank < 0 ||
        rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    if (ctx->rank != 0 || ctx->world_size > 1 || ctx->is_draft || ctx->max_spec > 0) {
        std::fprintf(stderr,
                     "radiance: nemotron35_embed_ktq serves TP1 retrieval without drafting\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_audio_frames > 0) {
        std::fprintf(stderr, "radiance: nemotron35_embed_ktq does not serve audio\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_ctx <= 0 || ctx->max_ctx > 32768) {
        std::fprintf(stderr,
                     "radiance: nemotron35_embed_ktq: max context is 32768 tokens; set "
                     "--max-model-len 32768 or lower\n");
        return RAD_E_INVAL;
    }
    const char* mq = meta->quant ? meta->quant : "";
    if (std::strcmp(rad_meta_gets(meta, "model_type", ""), "mistral3") ||
        std::strcmp(rad_meta_gets(meta, "text_config.model_type", ""), "ministral3") ||
        !false_value(rad_meta_gets(meta, "is_causal", nullptr)) ||
        !false_value(rad_meta_gets(meta, "text_config.is_causal", nullptr)) ||
        std::strcmp(rad_meta_gets(meta, "text_config.hidden_act", ""), "silu") ||
        (mq[0] != '\0' && std::strcmp(mq, "ktq") != 0 && std::strcmp(mq, "exl3") != 0))
        return RAD_E_UNSUPPORTED;
    const char* window = rad_meta_gets(meta, "text_config.sliding_window", nullptr);
    if (window && std::strcmp(window, "null") && std::strcmp(window, "0")) return RAD_E_UNSUPPORTED;
    const double beta =
        rad_meta_getf(meta, "text_config.rope_parameters.llama_4_scaling_beta", NAN);
    const int64_t original =
        rad_meta_geti(meta, "text_config.rope_parameters.original_max_position_embeddings", 0);
    if (!std::isfinite(beta) || beta < 0 || original <= 0) return RAD_E_INVAL;

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[rad_build_slot(ctx)];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };
    m.rerank =
        !std::strcmp(rad_meta_gets(meta, "architectures", ""), "Mistral3ForSequenceClassification");
    const char* architecture = rad_meta_gets(meta, "architectures", "");
    if (*architecture && !m.rerank && std::strcmp(architecture, "Mistral3Model"))
        return RAD_E_UNSUPPORTED;
    if (m.rerank && (std::strcmp(rad_meta_gets(meta, "pooling", ""), "avg") ||
                     std::strcmp(rad_meta_gets(meta, "text_config.pooling", ""), "avg")))
        return RAD_E_UNSUPPORTED;

    KtqActScope act_scope(meta, "nemotron35_embed_ktq");
    m.nm = Names(ctx->scope);
    m.source = Names(m.rerank ? "model" : "");
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    Names& nm = m.nm;
    Names& source = m.source;
    if (g.n_head_kv <= 0 || g.n_head % g.n_head_kv || g.head_dim % 2) return RAD_E_INVAL;
    RAD_ARCH_TRY(read_rope(g, meta));

    const KtqKernelOpts kopt = ktq_kernel_opts_build(
        b, "nemotron35_embed_ktq", (int)g.n_layer,
        {"blk.%d.attn_q.weight", "blk.%d.attn_k.weight", "blk.%d.attn_v.weight",
         "blk.%d.attn_o.weight", "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight"},
        [&](const char* pat, int l) { return nm.f(pat, l); },
        !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopt_scope(&kopt);

    const int64_t T = g.max_tok, E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), F = g.n_ff;
    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, E});
    m.h = decl_b(b, nm.f("h"), RAD_BF16, {T, E});
    m.q = decl_b(b, nm.f("q"), RAD_BF16, {T, Q});
    m.k = decl_b(b, nm.f("k"), RAD_BF16, {T, K});
    m.v = decl_b(b, nm.f("v"), RAD_BF16, {T, K});
    m.qkv = decl_b(b, nm.f("qkv"), RAD_BF16, {T, Q + 2 * K});
    m.attn = decl_b(b, nm.f("attn"), RAD_BF16, {T, Q});
    m.o = decl_b(b, nm.f("o"), RAD_BF16, {T, E});
    m.gu = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * F});
    m.ff = decl_b(b, nm.f("ff"), RAD_BF16, {T, F});
    m.mean = decl_b(b, nm.f("mean"), RAD_BF16, {g.max_seqs, E});
    m.pooled = decl_b(b, nm.f("pooled"), RAD_F32, {g.max_seqs, m.rerank ? 1 : E}, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(rad_declare_pooled(b, m.pooled));

    m.aq_buf.name = nm.f("ktq_aq");
    m.aq_buf.rows = T;
    m.aq_buf.width = ktq_aq_row_width({{E, 3}, {Q, 1}, {F, 1}});
    m.aq_buf.name_xb = nm.f("ktq_aq_xb");
    m.aq_buf.rows_xb = std::min<int64_t>(T, KTQI_AQ_XB_MAX_ROWS);
    m.aq_buf.width_xb = ktq_aq_xb_row_width({{E, 3}, {Q, 1}, {F, 1}});

    auto bf16_weight = [&](const char* dest, const char* src, std::initializer_list<int64_t> shape,
                           RadWeightGroup group) {
        if (map_copy(b, dest, src) < 0) return rad_weight(0);
        return decl_w(b, dest, RAD_BF16, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
    };
    auto rms = [&] {
        /* Ministral rounds the weightless norm before multiplying by the BF16 gain. */
        return RAD_OP(b, "rmsnorm_p",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_F64("eps", g.eps),
                                 RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS);
    };
    auto gain = [&](rad_weight w) {
        return RAD_OP(b, "mul_weight",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w));
    };
    auto add = [&] {
        return RAD_OP(b, "add",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS);
    };

    RAD_ARCH_TRY(
        map_copy(b, nm.f("token_embd.weight"), source.f("language_model.embed_tokens.weight")));
    m.tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, E}, RAD_ACCESS_VOCAB,
                   RAD_SHARD_NONE, grp_model());
    m.norm = bf16_weight(nm.f("output_norm.weight"), source.f("language_model.norm.weight"), {E},
                         grp_model());
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(m.tok)),
                 {}, {m.x});

    int64_t n_ktq = 0, n_aq_sites = 0;
    const int64_t gu_parts[2] = {F, F};
    m.layers.resize((size_t)g.n_layer);
    for (int64_t i = 0; i < g.n_layer; ++i) {
        Layer& l = m.layers[(size_t)i];
        const auto group = grp_layer((int)i);
        const auto n = (long long)i;

        l.norm = bf16_weight(
            nm.f("blk.%lld.attn_norm.weight", n),
            source.f("language_model.layers.%lld.input_layernorm.weight", n), {E}, group);
        l.ff_norm = bf16_weight(
            nm.f("blk.%lld.ffn_norm.weight", n),
            source.f("language_model.layers.%lld.post_attention_layernorm.weight", n), {E}, group);

        const char* wq = nm.f("blk.%lld.attn_q.weight", n);
        const char* wk = nm.f("blk.%lld.attn_k.weight", n);
        const char* wv = nm.f("blk.%lld.attn_v.weight", n);
        const char* wo = nm.f("blk.%lld.attn_o.weight", n);
        const char* wgu = nm.f("blk.%lld.ffn_gate_up.weight", n);
        const char* wdn = nm.f("blk.%lld.ffn_down.weight", n);

        RAD_ARCH_TRY(
            map_copy(b, wq, source.f("language_model.layers.%lld.self_attn.q_proj.weight", n)));
        RAD_ARCH_TRY(
            map_copy(b, wk, source.f("language_model.layers.%lld.self_attn.k_proj.weight", n)));
        RAD_ARCH_TRY(
            map_copy(b, wv, source.f("language_model.layers.%lld.self_attn.v_proj.weight", n)));
        RAD_ARCH_TRY(
            map_copy(b, wo, source.f("language_model.layers.%lld.self_attn.o_proj.weight", n)));
        RAD_ARCH_TRY(map_concat(
            b, wgu,
            {source.f("language_model.layers.%lld.mlp.gate_proj.weight", n),
             source.f("language_model.layers.%lld.mlp.up_proj.weight", n)},
            0));
        RAD_ARCH_TRY(
            map_copy(b, wdn, source.f("language_model.layers.%lld.mlp.down_proj.weight", n)));

        RAD_ARCH_TRY(decl_ktq_weight(b, wq, Q, E, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_q, 1));
        RAD_ARCH_TRY(decl_ktq_weight(b, wk, K, E, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_k, 1));
        RAD_ARCH_TRY(decl_ktq_weight(b, wv, K, E, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_v, 1));
        RAD_ARCH_TRY(ktq_act_same("attn_qkv", (int)i, {&l.wt_q, &l.wt_k, &l.wt_v}));
        RAD_ARCH_TRY(decl_ktq_weight(b, wo, E, Q, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_o, 1));
        RAD_ARCH_TRY(
            decl_ktq_weight(b, wgu, 2 * F, E, RAD_SHARD_NONE, group, 2, gu_parts, &l.wt_gate_up, 1));
        RAD_ARCH_TRY(
            decl_ktq_weight(b, wdn, E, F, RAD_SHARD_NONE, group, 0, nullptr, &l.wt_down, 1));

        for (const KtqDenseWeight* w :
             {&l.wt_q, &l.wt_k, &l.wt_v, &l.wt_o, &l.wt_gate_up, &l.wt_down}) {
            if (w->is_ktq) ++n_ktq;
        }

        l.in_norm = rw(b, rms(), {m.x}, {m.h});
        l.in_gain = rw(b, gain(l.norm), {m.h}, {m.h});

        RAD_ARCH_TRY(l.aq_qkv.declare(b, T, E, "none", 0.0, 0.0, RAD_BF16,
                                      {&l.wt_q, &l.wt_k, &l.wt_v}, &m.aq_buf, m.h, 0, 0, 0));
        if (l.aq_qkv.op) ++n_aq_sites;
        RAD_ARCH_TRY(l.i8_qkv.declare(b, nm.f("blk.%lld.attn_in", n), T, E, m.h,
                                      {&l.wt_q, &l.wt_k, &l.wt_v}));
        l.op_q = decl_ktq_proj(b, T, Q, E, "bf16", l.wt_q, m.h, m.q, &l.aq_qkv, 0);
        l.op_pack_q = rw(b,
                         RAD_OP(b, "cast",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q),
                                           RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                RAD_NOWEIGHTS),
                         {m.q}, {m.qkv});
        l.op_k = decl_ktq_proj(b, T, K, E, "bf16", l.wt_k, m.h, m.k, &l.aq_qkv, 1);
        l.op_pack_k = rw(b,
                         RAD_OP(b, "cast",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", K),
                                           RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                RAD_NOWEIGHTS),
                         {m.k}, {m.qkv});
        l.op_v = decl_ktq_proj(b, T, K, E, "bf16", l.wt_v, m.h, m.v, &l.aq_qkv, 2);

        l.rope = rw(
            b,
            decl_rotary(b, g, "ministral_rope",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                   RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                   RAD_F64("theta", g.theta), RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
            {m.qkv}, {m.qkv});
        l.qscale = rw(
            b,
            RAD_OP(b, "position_scale",
                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q), RAD_INT("original", original),
                              RAD_F64("beta", beta), RAD_STR("dtype", "bf16")),
                   RAD_NOWEIGHTS),
            {m.qkv}, {m.qkv});
        l.attn = rw(b,
                    RAD_OP(b, "embed_attn",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                      RAD_INT("gqa", g.gqa()), RAD_INT("causal", 0),
                                      RAD_INT("max_seqlen", std::min(T, g.max_ctx)),
                                      RAD_STR("dtype", "bf16"),
                                      RAD_F64("scale", 1.0 / std::sqrt((double)g.head_dim))),
                           RAD_NOWEIGHTS),
                    {m.qkv, m.v}, {m.attn});

        RAD_ARCH_TRY(l.aq_o.declare(b, T, Q, "none", 0.0, 0.0, RAD_BF16, {&l.wt_o}, &m.aq_buf,
                                    m.attn, 0, 0, 0));
        if (l.aq_o.op) ++n_aq_sites;
        RAD_ARCH_TRY(l.i8_o.declare(b, nm.f("blk.%lld.attn_out_in", n), T, Q, m.attn, {&l.wt_o}));
        l.op_o = decl_ktq_proj(b, T, E, Q, "bf16", l.wt_o, m.attn, m.o, &l.aq_o, 0);
        l.add_attn = rw(b, add(), {m.x, m.o}, {m.x});

        l.pre_ff = rw(b, rms(), {m.x}, {m.h});
        l.ff_gain = rw(b, gain(l.ff_norm), {m.h}, {m.h});

        RAD_ARCH_TRY(l.aq_gu.declare(b, T, E, "none", 0.0, 0.0, RAD_BF16, {&l.wt_gate_up},
                                     &m.aq_buf, m.h, 0, 0, 0));
        if (l.aq_gu.op) ++n_aq_sites;
        RAD_ARCH_TRY(l.i8_gu.declare(b, nm.f("blk.%lld.ffn_in", n), T, E, m.h, {&l.wt_gate_up}));
        l.op_gate_up = decl_ktq_proj(b, T, 2 * F, E, "bf16", l.wt_gate_up, m.h, m.gu, &l.aq_gu, 0);

        l.act =
            rw(b,
               RAD_OP(b, "silu",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", F), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS),
               {m.gu}, {m.gu});
        l.gate_mul =
            rw(b,
               RAD_OP(b, "mul",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", F), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS),
               {m.gu}, {m.ff});
        RAD_ARCH_TRY(l.aq_down.declare(b, T, F, "silu_mul", 0.0, 0.0, RAD_BF16, {&l.wt_down},
                                       &m.aq_buf, m.gu, 0, 0, 0));
        if (l.aq_down.op) ++n_aq_sites;
        RAD_ARCH_TRY(l.i8_down.declare(b, nm.f("blk.%lld.ffn_down_in", n), T, F, m.ff,
                                       {&l.wt_down}));
        l.op_down = decl_ktq_proj(b, T, E, F, "bf16", l.wt_down, m.ff, m.o, &l.aq_down, 0);
        l.add_ff = rw(b, add(), {m.x, m.o}, {m.x});

        if (!l.norm || !l.ff_norm || !l.op_q || !l.op_k || !l.op_v || !l.op_o || !l.op_gate_up ||
            !l.op_down)
            return RAD_E_INVAL;
    }

    m.final_norm = rw(b, rms(), {m.x}, {m.h});
    m.final_gain = rw(b, gain(m.norm), {m.h}, {m.h});
    m.pool = rw(b,
                RAD_OP(b, m.rerank ? "seg_mean_bf16_sum" : "seg_mean",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                {m.h}, {m.mean});
    if (m.rerank) {
        m.score = bf16_weight(nm.f("score.weight"), nm.ckpt("language_model.score.weight"), {1, E},
                              grp_model());
        m.head = rw(b,
                    RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n_vocab", 1),
                                      RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(m.score)),
                    {m.mean}, {m.pooled});
    } else {
        m.cast = cast_op(b, g.max_seqs, E, "bf16", "f32", m.mean, m.pooled);
    }

    /* Non-linear trunk weights must remain BF16. */
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    auto bf16_only = [&](const char* name) -> int {
        RadEncoding enc{};
        const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
        if (rc == RAD_E_NOTFOUND) return RAD_OK;
        if (rc < 0) return rc;
        if (rad_enc_equal(&enc, &plain)) return RAD_OK;
        std::fprintf(stderr, "radiance: nemotron35_embed_ktq requires BF16 weight '%s'\n", name);
        return RAD_E_UNSUPPORTED;
    };
    RAD_ARCH_TRY(bf16_only(nm.f("token_embd.weight")));
    RAD_ARCH_TRY(bf16_only(nm.f("output_norm.weight")));
    if (m.rerank) RAD_ARCH_TRY(bf16_only(nm.f("score.weight")));
    for (int64_t i = 0; i < g.n_layer; ++i) {
        RAD_ARCH_TRY(bf16_only(nm.f("blk.%lld.attn_norm.weight", (long long)i)));
        RAD_ARCH_TRY(bf16_only(nm.f("blk.%lld.ffn_norm.weight", (long long)i)));
    }

    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, source, E, (int)g.n_layer));
    if (m.vision.on) {
        m.inject =
            rw(b,
               RAD_OP(b, "scatter_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS),
               {m.x}, {m.x});
    }

    if (m.rerank) {
        rad_note(b,
                 "Nemotron-3.5-Rerank (nemotron35_embed_ktq): TP1, %lld layers, %lld KTQ linears, "
                 "%lld AQ sites, Pixtral encoder %s",
                 (long long)g.n_layer, (long long)n_ktq, (long long)n_aq_sites,
                 m.vision.on ? "on" : "off");
    } else {
        rad_note(b,
                 "Nemotron-3.5-Embed (nemotron35_embed_ktq): TP1, %lld layers, mean-pooled to "
                 "%lld, %lld KTQ linears, %lld AQ sites, Pixtral encoder %s",
                 (long long)g.n_layer, (long long)E, (long long)n_ktq, (long long)n_aq_sites,
                 m.vision.on ? "on" : "off");
    }
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Whole-sequence bidirectional retrieval has no decode arena lending (matches upstream
     * nemotron35_embed.cpp; KtqAq also changes op count at tiny sizing-probe max_tok). */
    out->shape_probe_ok = 0;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    if (!std::strcmp(rad_meta_gets(meta, "vision_config.model_type", ""), "pixtral")) {
        if (rad_meta_geti(meta, "spatial_merge_size", 0) != 2) return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const Geom& g = m.g;
    if (batch->enc) {
        m.vision.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok, S = batch->n_seq, Q = g.q_dim(), K = g.kv_dim();
    if (batch->phase != RAD_PHASE_PREFILL || T <= 0 || T > g.max_tok || S <= 0 || S > g.max_seqs ||
        batch->max_q_len > g.max_ctx || !batch->token_ids || !batch->positions ||
        !batch->cu_seqlens) {
        rad_step_fail(c,
                      "nemotron35_embed_ktq: expected whole text inputs within declared bounds");
        return;
    }
    if (batch->n_mm_rows < 0 || batch->n_mm_rows > T ||
        (batch->n_mm_rows && (!m.inject || !batch->mm_rows || !batch->mm_embd))) {
        rad_step_fail(
            c, "nemotron35_embed_ktq: image rows require a declared Pixtral encoder and row data");
        return;
    }
    const auto pos = praw(batch->positions, RAD_I32, T),
               cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    if (batch->n_mm_rows) {
        RAD_ISSUE_N(c, m.inject, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.x, T));
    }
    for (const Layer& l : m.layers) {
        RAD_ISSUE_N(c, l.in_norm, T, brows(m.x, T), brows(m.h, T));
        RAD_ISSUE_N(c, l.in_gain, T, brows(m.h, T), RAD_W(l.norm), brows(m.h, T));

        const KtqAq* aq_qkv = l.aq_qkv.issue(c, T);
        l.i8_qkv.issue(c, T);
        issue_ktq_proj(c, l.op_q, T, l.wt_q, m.h, m.q, aq_qkv);
        RAD_ISSUE_N(c, l.op_pack_q, T, brows(m.q, T), bcol(m.qkv, 0, Q, T));
        issue_ktq_proj(c, l.op_k, T, l.wt_k, m.h, m.k, aq_qkv);
        RAD_ISSUE_N(c, l.op_pack_k, T, brows(m.k, T), bcol(m.qkv, Q, K, T));
        issue_ktq_proj(c, l.op_v, T, l.wt_v, m.h, m.v, aq_qkv);

        RAD_ISSUE_N(c, l.rope, T, brows(m.qkv, T), pos);
        RAD_ISSUE_N(c, l.qscale, T, bcol(m.qkv, 0, Q, T), pos);
        RAD_ISSUE_N(c, l.attn, T, bcol(m.qkv, 0, Q, T), bcol(m.qkv, Q, K, T), brows(m.v, T), cu,
                    brows(m.attn, T));

        const KtqAq* aq_o = l.aq_o.issue(c, T);
        l.i8_o.issue(c, T);
        issue_ktq_proj(c, l.op_o, T, l.wt_o, m.attn, m.o, aq_o);
        RAD_ISSUE_N(c, l.add_attn, T, brows(m.x, T), brows(m.o, T), brows(m.x, T));

        RAD_ISSUE_N(c, l.pre_ff, T, brows(m.x, T), brows(m.h, T));
        RAD_ISSUE_N(c, l.ff_gain, T, brows(m.h, T), RAD_W(l.ff_norm), brows(m.h, T));

        const KtqAq* aq_gu = l.aq_gu.issue(c, T);
        l.i8_gu.issue(c, T);
        issue_ktq_proj(c, l.op_gate_up, T, l.wt_gate_up, m.h, m.gu, aq_gu);

        const KtqAq* aq_dn = l.aq_down.issue(c, T);
        if (!aq_dn) {
            RAD_ISSUE_N(c, l.act, T, bcol(m.gu, 0, g.n_ff, T), bcol(m.gu, 0, g.n_ff, T));
            RAD_ISSUE_N(c, l.gate_mul, T, bcol(m.gu, 0, g.n_ff, T), bcol(m.gu, g.n_ff, g.n_ff, T),
                        brows(m.ff, T));
        }
        l.i8_down.issue(c, T);
        issue_ktq_proj(c, l.op_down, T, l.wt_down, m.ff, m.o, aq_dn);
        RAD_ISSUE_N(c, l.add_ff, T, brows(m.x, T), brows(m.o, T), brows(m.x, T));
    }

    RAD_ISSUE_N(c, m.final_norm, T, brows(m.x, T), brows(m.h, T));
    RAD_ISSUE_N(c, m.final_gain, T, brows(m.h, T), RAD_W(m.norm), brows(m.h, T));
    RAD_ISSUE_N(c, m.pool, T, brows(m.h, T), cu, brows(m.mean, S));
    if (m.rerank)
        RAD_ISSUE_N(c, m.head, S, brows(m.mean, S), RAD_W(m.score), brows(m.pooled, S));
    else
        RAD_ISSUE_N(c, m.cast, S, brows(m.mean, S), brows(m.pooled, S));
}

}  // namespace nemotron35_embed_ktq

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    nemotron35_embed_ktq,
    "nemotron35_embed_ktq",
    "0.1.0",
    "Nemotron-3.5-Embed/Rerank (mistral3): bidirectional KTQ text/image retrieval, TP1",
    {"mistral3", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"mistral3", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(nemotron35_embed_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
