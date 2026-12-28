// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
//
// nemotron35_decision_ktq.cpp -- Nemotron-3.5-Decision-8B (ministral3) KTQ plugin.
//
// Serves Nemotron-3.5-Decision-8B (NemotronForDecision, model_type=ministral3,
// is_causal=false) out of tree on stock Radiance (TP1, zero KV cache):
//   - Shares the 34-layer bidirectional Ministral-3 KTQ backbone (rad_block_ministral3_ktq.h)
//     with nemotron35_embed_ktq.
//   - Gathers requested readout rows (the trailing <SPECIAL_100> token at id 100, or
//     full-sequence rows under --kld) into b_hout and projects through lm_head (output.weight,
//     BF16 or ktqi) to F32 logits (rad_declare_logits).
//   - Rejects decode and chunked-prefill steps to preserve bidirectional attention.
#include "rad_block_ministral3_ktq.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace nemotron35_decision_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct Model : Ministral3TrunkKTQ {
    KtqDenseWeight wt_head{};
    rad_buf b_hout = 0, b_logits = 0;
    rad_op op_gather = 0, op_logits = 0;
};

/* One per engine instance in the process, by slot (rad_builder.h, rad_build_slot). */
static Model g_model[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int bslot = ctx ? rad_build_slot(ctx) : -1;
    if (!b || !meta || !ctx || ctx->max_seqs <= 0 || ctx->rank < 0 ||
        (!ctx->shape_probe && (bslot < 0 || bslot >= RAD_MAX_SLOTS)))
        return RAD_E_INVAL;
    if (ctx->rank != 0 || ctx->world_size > 1 || ctx->is_draft || ctx->max_spec > 0) {
        std::fprintf(stderr,
                     "radiance: nemotron35_decision_ktq serves TP1 decision passes without drafting\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_audio_frames > 0 || ctx->max_enc_patches > 0) {
        std::fprintf(stderr, "radiance: nemotron35_decision_ktq is text-only\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_ctx <= 0 || ctx->max_ctx > 32768) {
        std::fprintf(stderr,
                     "radiance: nemotron35_decision_ktq: max context is 32768 tokens; "
                     "set --max-model-len 32768 or lower\n");
        return RAD_E_INVAL;
    }

    const char* mq = meta->quant ? meta->quant : "";
    const char* architecture = rad_meta_gets(meta, "architectures", "");
    if (std::strcmp(rad_meta_gets(meta, "model_type", ""), "ministral3") ||
        !ministral3_false_value(rad_meta_gets(meta, "is_causal", nullptr)) ||
        std::strcmp(rad_meta_gets(meta, "hidden_act", ""), "silu") ||
        (*architecture && std::strcmp(architecture, "NemotronForDecision")) ||
        (mq[0] != '\0' && std::strcmp(mq, "ktq") != 0 && std::strcmp(mq, "exl3") != 0))
        return RAD_E_UNSUPPORTED;

    const char* window = rad_meta_gets(meta, "sliding_window", nullptr);
    if (window && std::strcmp(window, "null") && std::strcmp(window, "0")) return RAD_E_UNSUPPORTED;
    const double beta = rad_meta_getf(meta, "rope_parameters.llama_4_scaling_beta", NAN);
    const int64_t original =
        rad_meta_geti(meta, "rope_parameters.original_max_position_embeddings", 0);
    if (!std::isfinite(beta) || beta < 0 || original <= 0) return RAD_E_INVAL;

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[bslot];
    m = Model{};
    struct ProbeReset {
        Model* pm;
        ~ProbeReset() { if (pm) *pm = Model{}; }
    } probe_reset{ ctx->shape_probe ? &probe_model : nullptr };

    KtqActScope act_scope(meta, "nemotron35_decision_ktq");
    Ministral3TrunkKTQ::Config tcfg{};
    tcfg.plugin_name = "nemotron35_decision_ktq";
    tcfg.source_scope = "";
    tcfg.ckpt_prefix = "model.";
    tcfg.rope_prefix = "rope_parameters.";
    tcfg.beta = beta;
    tcfg.original = original;

    int64_t n_ktq = 0, n_aq_sites = 0;
    RAD_ARCH_TRY(m.declare_trunk(b, meta, ctx, tcfg, &n_ktq, &n_aq_sites));

    const Geom& g = m.g;
    Names& nm = m.nm;
    const int64_t E = g.n_embd;

    /* Keep output.weight in nemotron35_decision_ktq's KtqKernelOptsScope after declare_trunk() returns. */
    const KtqKernelOpts kopt = ktq_kernel_opts_build(
        b, meta, "nemotron35_decision_ktq", (int)g.n_layer,
        {"blk.%d.attn_q.weight", "blk.%d.attn_k.weight", "blk.%d.attn_v.weight",
         "blk.%d.attn_o.weight", "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight"},
        [&](const char* pat, int l) { return nm.f(pat, l); },
        /*note=*/false);
    KtqKernelOptsScope kopt_scope(&kopt);

    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, E, RAD_SHARD_NONE,
                                 grp_model(), 0, nullptr, &m.wt_head, 1));
    if (m.wt_head.is_i8) {
        std::fprintf(stderr,
                     "radiance: nemotron35_decision_ktq: 'output.weight' is an int8 weight; "
                     "the decision head must be bf16 or ktqi\n");
        return RAD_E_FORMAT;
    }

    m.b_hout = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, E});
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    if (!m.b_hout || !m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    m.op_gather = rw(b,
                     RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                     {m.h}, {m.b_hout});
    if (m.wt_head.is_ktq) {
        m.op_logits =
            decl_ktq_proj(b, g.max_logit_rows, g.n_vocab, E, "bf16", m.wt_head, m.b_hout, m.b_logits);
    } else {
        m.op_logits = rw(b,
                         RAD_OP(b, "logits_gemm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                           RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                           RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(m.wt_head.w_bf16)),
                         {m.b_hout}, {m.b_logits});
    }
    if (!m.op_gather || !m.op_logits) return RAD_E_INVAL;

    rad_note(b,
             "Nemotron-3.5-Decision (nemotron35_decision_ktq): TP1, %lld layers, %lld KTQ "
             "linears, %lld AQ sites, %s head (zero KV cache, whole-sequence prefill)",
             (long long)g.n_layer, (long long)n_ktq, (long long)n_aq_sites,
             m.wt_head.is_ktq ? "ktqi" : "bf16");
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Whole-sequence bidirectional forward pass has no decode arena lending and KtqAq changes op
     * count at tiny sizing-probe max_tok (matching nemotron35_embed_ktq). */
    out->shape_probe_ok = 0;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, O = batch->n_out;
    if (batch->phase != RAD_PHASE_PREFILL || T <= 0 || T > g.max_tok || S <= 0 || S > g.max_seqs ||
        batch->max_q_len > g.max_ctx || O < 0 || O > g.max_logit_rows || !batch->token_ids ||
        !batch->positions || !batch->cu_seqlens) {
        rad_step_fail(c,
                      "nemotron35_decision_ktq: bidirectional decision requires whole-sequence "
                      "prefill passes within declared bounds (use max_tokens=1, "
                      "no-prefix-cache: true, max-num-batched-tokens >= prompt length)");
        return;
    }
    if (O > 0 && !batch->out_ids) {
        rad_step_fail(c, "nemotron35_decision_ktq: out_ids required when n_out > 0");
        return;
    }
    /* batch->cu_seqlens and batch->positions are GPU device pointers (rad_runtime.h);
     * check only host-readable fields: max_ctx_len == 0 (all sequences start at pos 0)
     * and host mirror positions_h[0] == 0 when supplied. */
    if (batch->max_ctx_len != 0 || (batch->positions_h && batch->positions_h[0] != 0)) {
        rad_step_fail(c,
                      "nemotron35_decision_ktq: every sequence must start at position 0 "
                      "(set no-prefix-cache: true and max-num-batched-tokens >= prompt length)");
        return;
    }

    const auto pos = praw(batch->positions, RAD_I32, T),
               cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    m.step_layers(c, T, pos, cu);
    if (O > 0) {
        RAD_ISSUE_N(c, m.op_gather, O, brows(m.h, T), praw(batch->out_ids, RAD_I32, O),
                    brows(m.b_hout, O));
        issue_ktq_proj(c, m.op_logits, O, m.wt_head, m.b_hout, m.b_logits);
    }
}

inline int option_count() { return ministral3_option_count(); }
inline const RadOptionSpec* option_at(int i) { return ministral3_option_at(i); }

}  // namespace nemotron35_decision_ktq

#ifndef RAD_ARCH_NO_EXPORTS
extern "C" int rad_plugin_option_count(void) { return nemotron35_decision_ktq::option_count(); }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return nemotron35_decision_ktq::option_at(i);
}
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    nemotron35_decision_ktq,
    "nemotron35_decision_ktq",
    "0.1.0",
    "Nemotron-3.5-Decision-8B (ministral3): bidirectional KTQ single-pass decision logits, TP1",
    {"ministral3", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"ministral3", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(nemotron35_decision_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
