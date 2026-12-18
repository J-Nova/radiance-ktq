// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
/* ricursive_ktq_test.cpp -- host unit test for ricursive_ktq (RicursiveForCausalLM + DFlash2). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct V3Spec {
    int m = 64, cb = KTQI_CB_MAD, stacked = 0, r16 = 0;
    int64_t rows = 0, cols = 0;
    int i8 = 0;
};

static std::unordered_map<std::string, V3Spec> V3_MAP;
static int FORCE_TOK_KTQI = 0;

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    if (source) {
        auto it = V3_MAP.find(source);
        if (it != V3_MAP.end()) {
            const V3Spec& w = it->second;
            if (shape) {
                shape[0] = w.rows;
                shape[1] = w.cols;
            }
            if (rank) *rank = 2;
            if (w.i8) {
                rad_enc_clear(out);
                rad_enc_copy_str(out->scheme, "affine");
                rad_enc_copy_str(out->transform, "fwht128");
                rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
                rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
                return RAD_OK;
            }
            return w.r16 ? ktqi_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : ktqi_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
        if (FORCE_TOK_KTQI && !std::strcmp(source, "token_embd.weight")) {
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 512, 256, out);
            if (shape) { shape[0] = 512; shape[1] = 256; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../ricursive_ktq.cpp"
#undef rad_weight_encoding

namespace {

struct MetaBuild {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};

    MetaBuild& set(const std::string& k, const std::string& v) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) {
                vals[i] = v;
                return *this;
            }
        }
        keys.push_back(k);
        vals.push_back(v);
        return *this;
    }

    RadModelMeta* build(int64_t n_layers = 5, int64_t n_embd = 256, int64_t n_head = 20,
                        int64_t n_head_kv = 2, int64_t n_ff = 512, int64_t n_vocab = 512) {
        m = RadModelMeta{};
        m.arch_id = "ricursive";
        m.name = "Ripple-65B-Preview-Test";
        m.quant = "ktq";
        m.n_layers = n_layers;
        m.n_embd = n_embd;
        m.n_head = n_head;
        m.n_head_kv = n_head_kv;
        m.head_dim = 128;
        m.n_ff = n_ff;
        m.n_vocab = n_vocab;
        m.n_ctx_train = 8192;
        m.rms_eps = 1e-6f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;

        std::string lt;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (l) lt += " ";
            lt += ((l % 5) == 4) ? "full_attention" : "sliding_attention";
        }
        set("hidden_act", "silu");
        set("attention_bias", "0");
        set("mlp_bias", "0");
        set("tie_word_embeddings", "0");
        set("embed_scale", "16.0");
        set("ffn_clamp_threshold", "20.0");
        set("sliding_window", "1024");
        set("layer_types", lt);
        set("use_valres", "1");
        set("use_gated_attention", "1");
        set("gate_full_precision", "1");

        kp.resize(keys.size());
        vp.resize(vals.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            kp[i] = keys[i].c_str();
            vp[i] = vals[i].c_str();
        }
        m.n_kv = (int)kp.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }

    RadModelMeta* refresh() {
        kp.resize(keys.size());
        vp.resize(vals.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            kp[i] = keys[i].c_str();
            vp[i] = vals[i].c_str();
        }
        m.n_kv = (int)kp.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

RadBuildCtx make_ctx(int rank, int world, int64_t max_tok, int max_spec = 0,
                     uint32_t kv_dt = RAD_BF16) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 4;
    c.max_ctx = 4096;
    c.max_spec = max_spec;
    c.kv_dtype = kv_dt;
    return c;
}

void reg_ktq_trunk(MetaBuild& mb, int64_t n_layers, int64_t E, int64_t qd, int64_t kvd,
                    int64_t ff, int64_t vocab, bool a8 = true, bool r16_head = false) {
    V3_MAP.clear();
    auto add = [&](const char* pat, int l, int64_t r, int64_t c, int stk) {
        char buf[96];
        std::snprintf(buf, sizeof buf, pat, l);
        V3_MAP[buf] = V3Spec{ 64, KTQI_CB_MAD, stk, 0, r, c };
        if (a8) mb.set(std::string("ktq.act.") + buf, "a8g128");
    };
    for (int l = 0; l < (int)n_layers; ++l) {
        add("blk.%d.attn_q.weight", l, qd, E, 0);
        add("blk.%d.attn_k.weight", l, kvd, E, 0);
        add("blk.%d.attn_v.weight", l, kvd, E, 0);
        add("blk.%d.attn_gate.weight", l, qd, E, 0);
        add("blk.%d.attn_output.weight", l, E, qd, 0);
        add("blk.%d.ffn_gate_up.weight", l, 2 * ff, E, 1);
        add("blk.%d.ffn_down.weight", l, E, ff, 0);
    }
    V3_MAP["output.weight"] = V3Spec{ 64, KTQI_CB_MAD, 0, r16_head ? 1 : 0, vocab, E };
    mb.refresh();
}

const RecParam* param_of(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return &p;
    return nullptr;
}

int count_op(const RadBuilder& b, const char* name) {
    int n = 0;
    for (const auto& o : b.ops)
        if (o.op == name && o.resolved) ++n;
    return n;
}

void add_dflash2_meta(MetaBuild& mb, int64_t n_vocab, const char* taps = "1 3") {
    mb.set("draft.architectures", "DFlash2DraftModel")
      .set("draft.num_hidden_layers", "5")
      .set("draft.head_dim", "128")
      .set("draft.num_attention_heads", "20")
      .set("draft.num_key_value_heads", "2")
      .set("draft.intermediate_size", "512")
      .set("draft.rms_norm_eps", "1e-06")
      .set("draft.rope_theta", "10000.0")
      .set("draft.vocab_size", std::to_string(n_vocab))
      .set("draft.is_causal", "0")
      .set("draft.sliding_window", "4096")
      .set("draft.use_sliding_window", "1")
      .set("draft.layer_types",
           "sliding_attention sliding_attention sliding_attention sliding_attention full_attention")
      .set("draft.no_rope_layers", "4")
      .set("draft.dflash_config.block_size", "16")
      .set("draft.dflash_config.conv_kernel_size", "4")
      .set("draft.dflash_config.conv_group_size", "16")
      .set("draft.dflash_config.mask_token_id", "100278")
      .set("draft.dflash_config.selector_rank", "64")
      .set("draft.dflash_config.selector_top_k", "32")
      .set("draft.dflash_config.target_layer_ids", taps);
    mb.refresh();
}

void test_bf16_declare_and_step() {
    std::printf("[TEST] bf16 declare and step (valres, 4:1 SWA/NoPE, g_proj, swiglu_clamped)...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;
    MetaBuild mb;
    RadModelMeta* m = mb.build(5, 256, 20, 2, 512, 512);
    {
        const RadChatFormat* cf = ricursive_ktq::chat_format(m);
        assert(cf != nullptr && cf->struct_size == sizeof(RadChatFormat));
        assert(cf->name && std::strcmp(cf->name, "ricursive") == 0);
        assert(cf->reasoning_open && std::strcmp(cf->reasoning_open, "<think>\n") == 0);
        assert(cf->reasoning_close && std::strcmp(cf->reasoning_close, "</think>\n") == 0);
        assert(cf->reasoning_in_prompt == RAD_CHAT_THINK_FROM_PROMPT);

        RadArchProbe pr{};
        assert(ricursive_ktq::probe(m, &pr) == RAD_OK);
        assert(pr.shape_probe_ok == 1 && pr.chain_pays == RAD_CHAIN_ALWAYS);
    }

    for (uint32_t kv_dt : { RAD_BF16, RAD_I8 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, kv_dt);
        assert(ricursive_ktq::declare(&b, m, &ctx) == RAD_OK);

        assert(b.kv_groups.size() == 2);
        assert(b.kv_groups[0].d.kind == RAD_KV_WINDOW && b.kv_groups[0].d.window == 1024);
        assert(b.kv_groups[1].d.kind == RAD_KV_FULL && b.kv_groups[1].d.window == 0);
        assert(b.kv_groups[0].d.dtype == kv_dt && b.kv_groups[1].d.dtype == kv_dt);
        assert(b.binds.size() == 5);
        for (int l = 0; l < 4; ++l) assert(b.binds[(size_t)l].first == l && b.binds[(size_t)l].second == 1);
        assert(b.binds[4].first == 4 && b.binds[4].second == 2);

        int n_embed = 0, n_valres = 0, n_rope = 0, n_swa = 0, n_full = 0, n_clamp = 0, n_actmul = 0;
        for (const auto& o : b.ops) {
            if (o.op == "embed_lookup") {
                ++n_embed;
                const RecParam* mult = param_of(o, "mult");
                assert(mult && std::fabs(mult->dval - 16.0) < 1e-9);
            } else if (o.op == "valres_lerp") {
                ++n_valres;
                const RecParam* hd = param_of(o, "hidden");
                const RecParam* dt = param_of(o, "dtype");
                assert(hd && hd->ival == 256 && dt && dt->sval == "bf16");
                assert(o.reads.size() == 2 && o.writes.size() == 1);
            } else if (o.op == "rope") {
                ++n_rope;
            } else if (o.op == "attn_paged") {
                const RecParam* win = param_of(o, "window");
                const RecParam* gqa = param_of(o, "gqa");
                const RecParam* kdt = param_of(o, "kv_dtype");
                assert(gqa && gqa->ival == 10);
                assert(kdt && kdt->sval == (kv_dt == RAD_I8 ? "i8" : "bf16"));
                if (win && win->ival == 1024) ++n_swa;
                else if (win && win->ival == 0) ++n_full;
            } else if (o.op == "swiglu_clamped") {
                ++n_clamp;
                const RecParam* lim = param_of(o, "limit");
                assert(lim && std::fabs(lim->dval - 20.0) < 1e-9);
            } else if (o.op == "act_mul") {
                ++n_actmul;
                const RecParam* act = param_of(o, "act");
                const RecParam* mp  = param_of(o, "M");
                const RecParam* np  = param_of(o, "n");
                assert(act && act->sval == "sigmoid");
                assert(mp && mp->ival == 1 && mp->ihi == 256);
                assert(np && np->ival == 20 * 128);
            }
        }
        assert(n_embed == 1 && n_valres == 5 && n_rope == 8 && n_swa == 4 && n_full == 1 &&
               n_clamp == 5 && n_actmul == 5);

        const auto dec = rad_fake::kit(b, { 1, 1 }, {});
        const auto pre = rad_fake::kit(b, {}, { 32, 32 });
        const auto mix = rad_fake::kit(b, { 1 }, { 16 });
        for (const auto* k : { dec.get(), pre.get(), mix.get() }) {
            const auto v = rad_fake::run_passes(b, ricursive_ktq::step, { k });
            CHECK_PASSES(b, v);
            int am_n = 0;
            for (const auto& is : v[0]->issues) {
                const auto* o = b.op_of(is.op);
                if (o && o->op == "act_mul") {
                    assert(is.n == k->b.n_tok);
                    ++am_n;
                }
            }
            assert(am_n == 5);
        }
    }

    /* Fallback sigmoid + mul when act_mul is refused. */
    {
        RadBuilder bf{};
        bf.refuse.insert("act_mul");
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&bf, m, &ctx) == RAD_OK);
        assert(count_op(bf, "act_mul") == 0);
        const auto dec = rad_fake::kit(bf, { 1 }, {});
        const auto v = rad_fake::run_passes(bf, ricursive_ktq::step, { dec.get() });
        CHECK_PASSES(bf, v);
        int n_sig = 0, n_mul = 0;
        for (const auto& is : v[0]->issues) {
            const auto* o = bf.op_of(is.op);
            if (o && o->op == "sigmoid") ++n_sig;
            if (o && o->op == "mul") ++n_mul;
        }
        assert(n_sig == 5 && n_mul == 5);
    }
}

void test_ktq_v3_aq_and_fuse() {
    std::printf("[TEST] KTQ AQ (3-plane aq_in + h_buf, sigmoid_mul aq_o, swiglu_clamped aq_down, int8_verify)...\n");
    FORCE_TOK_KTQI = 0;
    MetaBuild mb;
    mb.build(5, 256, 20, 2, 512, 512);
    reg_ktq_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, /*r16_head=*/false);

    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 1024);
    assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

    int aq_rmsnorm = 0, aq_rmsnorm_res = 0, aq_sigmul = 0, aq_clamp = 0, aq_silumul = 0;
    int dense_total = 0, dense_i8v = 0;
    for (const auto& o : b.ops) {
        if (o.op == "ktqi_dense" && o.resolved) {
            ++dense_total;
            const RecParam* iv = param_of(o, "int8_verify");
            assert(iv != nullptr);
            if (iv->ival == 1) ++dense_i8v;
        }
        if (o.op != "ktqi_actq" || !o.resolved) continue;
        const RecParam* pre = param_of(o, "pre");
        const RecParam* pls = param_of(o, "planes");
        const RecParam* frm = param_of(o, "form");
        const RecParam* res = param_of(o, "res");
        if (frm && frm->sval == "xb") continue;
        assert(pre && pls);
        if (pre->sval == "rmsnorm") {
            const bool is_res = (res && res->ival == 1);
            if (is_res) ++aq_rmsnorm_res;
            else ++aq_rmsnorm;
            if (pls->ival == 3) {
                /* 3-plane attn aq_in must also write normed (b_h) for valres_lerp. */
                assert(o.writes.size() == (is_res ? 3u : 2u));
                assert(b.bufs[o.writes[1] - 1].name == "normed");
                if (is_res) assert(b.bufs[o.writes[2] - 1].name == "residual");
            } else {
                assert(pls->ival == 2); /* stacked gate_up MLP */
                assert(o.writes.size() == (is_res ? 2u : 1u));
            }
        } else if (pre->sval == "sigmoid_mul") {
            ++aq_sigmul;
            assert(pls->ival == 1);
        } else if (pre->sval == "swiglu_clamped") {
            ++aq_clamp;
            assert(pls->ival == 1);
            const RecParam* lim = param_of(o, "limit");
            assert(lim && std::fabs(lim->dval - 20.0) < 1e-9);
        } else if (pre->sval == "silu_mul") {
            ++aq_silumul;
        }
    }
    assert(dense_total > 0 && dense_i8v == dense_total);
    assert(aq_rmsnorm == 10 && aq_rmsnorm_res == 10 && aq_sigmul == 5 &&
           aq_clamp == 5 && aq_silumul == 0);

    /* Ensure wt_v does NOT take an AQ operand (reads valres_in). */
    int v_with_valres = 0;
    for (const auto& o : b.ops) {
        if (o.op == "ktqi_dense" && !o.reads.empty()) {
            if (b.bufs[o.reads[0] - 1].name == "valres_in") {
                assert(o.reads.size() == 1);
                ++v_with_valres;
            }
        }
    }
    assert(v_with_valres == 5);

    auto check_counts = [&](const RadBuilder& rb, const RadCtx& c, int want_aq, int want_clamp) {
        int issued_aq = 0, issued_clamp = 0;
        for (const auto& is : c.issues) {
            const auto* o = rb.op_of(is.op);
            if (o && o->op == "ktqi_actq") ++issued_aq;
            if (o && o->op == "swiglu_clamped") ++issued_clamp;
        }
        assert(issued_aq == want_aq && issued_clamp == want_clamp);
    };

    /* T=1 (xb decode), T=8 (f16 band, no AQ), T=32/64/128 (int8_verify AQ), T=512 (prefill AQ). */
    const auto dec1 = rad_fake::kit(b, { 1 }, {});
    const auto v8   = rad_fake::kit(b, {}, { 8 });
    const auto p32  = rad_fake::kit(b, {}, { 32 });
    const auto p64  = rad_fake::kit(b, {}, { 64 });
    const auto p128 = rad_fake::kit(b, {}, { 128 });
    const auto p512 = rad_fake::kit(b, {}, { 512 });
    const auto v = rad_fake::run_passes(b, ricursive_ktq::step,
                                        { dec1.get(), v8.get(), p32.get(), p64.get(), p128.get(), p512.get() });
    CHECK_PASSES(b, v);
    check_counts(b, *v[0], 20, 0); /* T=1 xb */
    check_counts(b, *v[1],  0, 5); /* T=8 f16 fallback */
    check_counts(b, *v[2], 20, 0); /* T=32 int8_verify */
    check_counts(b, *v[3], 20, 0); /* T=64 int8_verify */
    check_counts(b, *v[4], 20, 0); /* T=128 int8_verify */
    check_counts(b, *v[5], 20, 0); /* T=512 prefill */

    /* High-rate (> 5.1 bpw, m=96 = 6.0 bpw): int8_verify stays off at T=32/64/128, AQ on at T=512. */
    {
        for (auto& kv : V3_MAP) kv.second.m = 96;
        RadBuilder bhi{};
        assert(ricursive_ktq::declare(&bhi, mb.refresh(), &ctx) == RAD_OK);
        for (const auto& o : bhi.ops) {
            if (o.op == "ktqi_dense" && o.resolved) {
                const RecParam* iv = param_of(o, "int8_verify");
                assert(iv && iv->ival == 0);
            }
        }
        const auto h32  = rad_fake::kit(bhi, {}, { 32 });
        const auto h128 = rad_fake::kit(bhi, {}, { 128 });
        const auto h512 = rad_fake::kit(bhi, {}, { 512 });
        const auto vh = rad_fake::run_passes(bhi, ricursive_ktq::step,
                                             { h32.get(), h128.get(), h512.get() });
        CHECK_PASSES(bhi, vh);
        check_counts(bhi, *vh[0],  0, 5);
        check_counts(bhi, *vh[1],  0, 5);
        check_counts(bhi, *vh[2], 20, 0);
        for (auto& kv : V3_MAP) kv.second.m = 64;
    }

    /* Refusing ktqi_actq cleanly falls back to standalone swiglu_clamped at T=512. */
    {
        RadBuilder bref{};
        bref.refuse.insert("ktqi_actq");
        assert(ricursive_ktq::declare(&bref, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(bref, "ktqi_actq") == 0);
        const auto r512 = rad_fake::kit(bref, {}, { 512 });
        const auto vr = rad_fake::run_passes(bref, ricursive_ktq::step, { r512.get() });
        CHECK_PASSES(bref, vr);
        check_counts(bref, *vr[0], 0, 5);
    }
}

void test_tp1_tp2_tp4_sharding() {
    std::printf("[TEST] TP1 / TP2 / TP4 sharding (trunk + DFlash2)...\n");
    FORCE_TOK_KTQI = 0;
    const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    add_dflash2_meta(mb, vocab, "1 3");
    mb.set("draft.num_attention_heads", "80")
      .set("draft.num_key_value_heads", "8")
      .set("draft.intermediate_size", "1024");
    reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx ctx = make_ctx(rank, world, 128, 15);
            assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

            int n_ar = 0;
            for (const auto& o : b.ops)
                if (o.op == "all_reduce" && o.resolved) ++n_ar;
            /* world>1 declared ops: 1 embed_ar + 2*5 trunk per-layer AR + 1 dflash embed_ar + 1 shared dflash AR = 13. */
            if (world == 1) assert(n_ar == 0);
            else            assert(n_ar == 13);

            /* ktqi_rerank must be wired for TP1, TP2, and TP4 when dflash.rerank_head is absent. */
            assert(count_op(b, KTQI_OP_RERANK) == 1);
            assert(count_op(b, "logit_rerank") == 0);
            const RecOp* rr = nullptr;
            for (const auto& o : b.ops)
                if (o.op == KTQI_OP_RERANK && o.resolved) rr = &o;
            assert(rr != nullptr);
            assert(param_of(*rr, "N") && param_of(*rr, "N")->ival == vocab / world);
            assert(param_of(*rr, "K") && param_of(*rr, "K")->ival == E);
            assert(param_of(*rr, "R") && param_of(*rr, "R")->ival == 32);
            const RecParam* voff = param_of(*rr, "vocab_off");
            if (world == 1) assert(voff == nullptr);
            else            assert(voff != nullptr && voff->ival == (int64_t)rank * (vocab / world));
            assert(rr->w.size() == 3);
            assert(b.weights[rr->w[0] - 1].name == "output.weight.record");
            assert(b.weights[rr->w[1] - 1].name == "output.weight.suh");
            assert(b.weights[rr->w[2] - 1].name == "output.weight.svh");
            assert(rr->reads.size() == 2);
            assert(b.bufs[rr->reads[0] - 1].name == "df_selh");
            assert(b.bufs[rr->reads[1] - 1].name == "df_cand");
            if (world == 1) {
                assert(rr->writes.size() == 2);
                assert(b.bufs[rr->writes[0] - 1].name == "df_cand");
                assert(b.bufs[rr->writes[1] - 1].name == "df_unary");
                assert(count_op(b, "all_gather") == 0 && count_op(b, "row_topk_merge") == 0);
            } else {
                assert(rr->writes.size() == 3);
                assert(b.bufs[rr->writes[0] - 1].name == "df_cand");
                assert(b.bufs[rr->writes[1] - 1].name == "df_unary");
                assert(b.bufs[rr->writes[2] - 1].name == "df_dpair");
                assert(count_op(b, "all_gather") == 1 && count_op(b, "row_topk_merge") == 1);
            }

            bool found_q = false, found_k = false, found_gu = false;
            for (const auto& w : b.weights) {
                if (w.name == "blk.0.attn_q.weight.record") {
                    found_q = true;
                    assert(w.d.shape[0] == (n_head * 128 / world) / 16);
                }
                if (w.name == "blk.0.attn_k.weight.record") {
                    found_k = true;
                    assert(w.d.shape[0] == (n_kv * 128 / world) / 16);
                }
                if (w.name == "blk.0.ffn_gate_up.weight.record") {
                    found_gu = true;
                    assert(w.d.shape[0] == (2 * ff / world) / 16);
                }
            }
            assert(found_q && found_k && found_gu);

            const auto ver = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx = rad_fake::context_pass(b, *ver);
            const auto qp = rad_fake::query_pass(b, 2, 16, 15);
            const auto v = rad_fake::run_passes(b, ricursive_ktq::step,
                                                { ver.get(), cx.get(), qp.get() }, rank, world);
            CHECK_PASSES(b, v);
            auto count_issued_op = [&](const std::unique_ptr<RadCtx>& r, const char* name) {
                int k = 0;
                for (const auto& is : r->issues) {
                    const auto* o = b.op_of(is.op);
                    if (o && o->op == name) ++k;
                }
                return k;
            };
            if (world == 1) {
                assert(count_issued_op(v[0], "all_reduce") == 0 &&
                       count_issued_op(v[0], "ar_rmsnorm") == 0 &&
                       count_issued_op(v[2], "all_reduce") == 0);
                assert(count_issued_op(v[2], KTQI_OP_RERANK) == 1);
            } else if (world == 2) {
                /* TP2 exact wire folds all 10 trunk attn/mlp all_reduce + post_norm pairs into ar_rmsnorm,
                 * leaving 1 embed all_reduce on trunk and 11 all_reduce on DFlash2 query pass. */
                assert(count_issued_op(v[0], "all_reduce") == 1 &&
                       count_issued_op(v[0], "ar_rmsnorm") == 10 &&
                       count_issued_op(v[2], "all_reduce") == 11);
                assert(count_issued_op(v[2], KTQI_OP_RERANK) == 1);
                assert(count_issued_op(v[2], "all_gather") == 1);
                assert(count_issued_op(v[2], "row_topk_merge") == 1);
            } else {
                assert(count_issued_op(v[0], "all_reduce") == 11 &&
                       count_issued_op(v[0], "ar_rmsnorm") == 0 &&
                       count_issued_op(v[2], "all_reduce") == 11);
                assert(count_issued_op(v[2], KTQI_OP_RERANK) == 1);
                assert(count_issued_op(v[2], "all_gather") == 1);
                assert(count_issued_op(v[2], "row_topk_merge") == 1);
            }
        }
    }
}

void test_dflash2_ricursive() {
    std::printf("[TEST] DFlash2 Ricursive (escale=1.0, taps defer=false, 4+1 SWA/NoPE, split kv_draft, vocab_real)...\n");
    FORCE_TOK_KTQI = 0;
    MetaBuild mb;
    mb.build(5, 256, 20, 2, 512, 512);
    mb.set("embed_scale", "71.55417527999327");
    add_dflash2_meta(mb, 512, "1 3");
    reg_ktq_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

    {
        RadArchProbe pr{};
        assert(ricursive_ktq::probe(mb.refresh(), &pr) == RAD_OK);
        assert(pr.shape_probe_ok == 1 && pr.chain_pays == RAD_CHAIN_ALWAYS);
        assert(pr.draft_depth == 15 && pr.draft_depth_fixed == 1);

        mb.set("draft.dflash_config.block_size", "1");
        assert(ricursive_ktq::probe(mb.refresh(), &pr) == RAD_E_FORMAT);
        mb.set("draft.dflash_config.block_size", "16");
        mb.refresh();
    }

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const RadEncoding i8r = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    RadBuilder b{};
    b.encs = {
        { "dflash.rerank_head", i8r },
        { "dflash.draft_head", rad_enc_plain(RAD_BF16) },
        { "dflash.", mx },
    };
    RadBuildCtx ctx = make_ctx(0, 1, 512, 15);
    assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

    assert(b.drafter.kind == RAD_DRAFT_BLOCK);
    assert(b.drafter.depth == 15 && b.drafter.block == 16 && b.drafter.window == 16384);
    assert(b.drafter.mask_token == 100278 && b.drafter_short == 4);

    /* Split drafter KV groups: kv_draft_win (window=4096, layers 5..8) + kv_draft_full (window=16384, layer 9). */
    assert(b.kv_groups.size() == 4);
    assert(b.kv_groups[2].name == "kv_draft_win" && b.kv_groups[2].d.kind == RAD_KV_WINDOW &&
           b.kv_groups[2].d.window == 4096);
    assert(b.kv_groups[3].name == "kv_draft_full" && b.kv_groups[3].d.kind == RAD_KV_WINDOW &&
           b.kv_groups[3].d.window == 16384);
    int draft_win_binds = 0, draft_full_binds = 0;
    for (const auto& [lay, grp] : b.binds) {
        if (grp == 3) { assert(lay >= 5 && lay <= 8); ++draft_win_binds; }
        else if (grp == 4) { assert(lay == 9); ++draft_full_binds; }
    }
    assert(draft_win_binds == 4 && draft_full_binds == 1);

    /* Verify trunk embed_lookup has mult=71.554..., while drafter embed_lookup has NO mult (escale=1.0). */
    std::vector<const RecOp*> embeds;
    int df_conv_ok = 0, df_attn_swa = 0, df_attn_full = 0, df_rerank = 0;
    for (const auto& o : b.ops) {
        if (o.op == "embed_lookup") embeds.push_back(&o);
        if (o.op == "dflash_conv") {
            const RecParam* taps = param_of(o, "taps");
            const RecParam* grp = param_of(o, "group_size");
            assert(taps && taps->ival == 4 && grp && grp->ival == 16);
            ++df_conv_ok;
        }
        if (o.op == "attn_paged") {
            const RecParam* win = param_of(o, "window");
            const RecParam* csl = param_of(o, "causal");
            if (csl && csl->ival == 0 && win) {
                if (win->ival == 4096) ++df_attn_swa;
                else if (win->ival == 16384) ++df_attn_full;
            }
        }
        if (o.op == "logit_rerank") ++df_rerank;
    }
    assert(embeds.size() == 2);
    assert(param_of(*embeds[0], "mult") != nullptr &&
           std::fabs(param_of(*embeds[0], "mult")->dval - 71.55417527999327) < 1e-6);
    assert(param_of(*embeds[1], "mult") == nullptr);
    assert(df_conv_ok == 20); /* 5 layers * 2 convs * (full + short) */
    assert(df_attn_swa == 1 && df_attn_full == 1 && df_rerank == 1);

    /* Verify trunk verify + context + query + short-block query passes. */
    const auto ver = rad_fake::kit(b, std::vector<int>(2, 16), {});
    const auto cx = rad_fake::context_pass(b, *ver);
    const auto qp = rad_fake::query_pass(b, 2, 16, 15);
    const auto qp_lo = rad_fake::query_pass(b, 2, 4, 3);
    const auto v = rad_fake::run_passes(b, ricursive_ktq::step,
                                        { ver.get(), cx.get(), qp.get(), qp_lo.get() });
    CHECK_PASSES(b, v);

    /* On verify pass: tapped layers (1, 3) issue add before cast tap; context and query fuse into
     * 4 RoPE + 1 NoPE qkv_norm_rope_kv_store launches each (0 standalone rope). */
    int cast_taps = 0;
    for (size_t i = 0; i < v[0]->issues.size(); ++i) {
        const auto* o = b.op_of(v[0]->issues[i].op);
        if (o && o->op == "cast" && !o->writes.empty() &&
            b.bufs[o->writes[0] - 1].name == "dflash_src") {
            ++cast_taps;
            assert(i > 0);
            const auto* prev = b.op_of(v[0]->issues[i - 1].op);
            assert(prev && prev->op == "add");
        }
    }
    assert(cast_taps == 2);

    int cx_qkr_rope = 0, cx_qkr_nope = 0, q_qkr_rope = 0, q_qkr_nope = 0;
    for (const auto& is : v[1]->issues) {
        const auto* o = b.op_of(is.op);
        if (o && o->op == "qkv_norm_rope_kv_store") {
            const RecParam* rd = param_of(*o, "rotary_dim");
            if (rd && rd->ival == 0) ++cx_qkr_nope;
            else ++cx_qkr_rope;
        }
        assert(!o || o->op != "rope");
    }
    for (const auto& is : v[2]->issues) {
        const auto* o = b.op_of(is.op);
        if (o && o->op == "qkv_norm_rope_kv_store") {
            const RecParam* rd = param_of(*o, "rotary_dim");
            if (rd && rd->ival == 0) ++q_qkr_nope;
            else ++q_qkr_rope;
        }
        assert(!o || o->op != "rope");
    }
    assert(cx_qkr_rope == 4 && cx_qkr_nope == 1 && q_qkr_rope == 4 && q_qkr_nope == 1); /* layers 0..3 RoPE, layer 4 NoPE */

    /* Also verify ktqi_rerank fallback when dflash.rerank_head is absent at TP1, and run passes. */
    {
        RadBuilder brr{};
        brr.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        assert(ricursive_ktq::declare(&brr, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(brr, KTQI_OP_RERANK) == 1);
        const auto ver_rr = rad_fake::kit(brr, std::vector<int>(2, 16), {});
        const auto cx_rr = rad_fake::context_pass(brr, *ver_rr);
        const auto qp_rr = rad_fake::query_pass(brr, 2, 16, 15);
        const auto v_rr = rad_fake::run_passes(brr, ricursive_ktq::step,
                                               { ver_rr.get(), cx_rr.get(), qp_rr.get() });
        CHECK_PASSES(brr, v_rr);
    }

    /* Verify ktqi_rerank TP2/TP4 precedence, R16 replicated guard, rerank_off, and refuse fallback. */
    {
        const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
        MetaBuild mrr;
        mrr.build(n_layers, E, n_head, n_kv, ff, vocab);
        add_dflash2_meta(mrr, vocab, "1 3");
        mrr.set("draft.num_attention_heads", "80")
           .set("draft.num_key_value_heads", "8")
           .set("draft.intermediate_size", "1024");
        reg_ktq_trunk(mrr, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true,
                       /*r16_head=*/false);

        /* 1. dflash.rerank_head takes precedence over KTQI_OP_RERANK at TP2 and TP4. */
        for (int world : { 2, 4 }) {
            RadBuilder b{};
            b.encs = {
                { "dflash.rerank_head", i8r },
                { "dflash.draft_head", rad_enc_plain(RAD_BF16) },
                { "dflash.", mx },
            };
            RadBuildCtx c = make_ctx(world - 1, world, 128, 15);
            assert(ricursive_ktq::declare(&b, mrr.refresh(), &c) == RAD_OK);
            assert(count_op(b, "logit_rerank") == 1);
            assert(count_op(b, KTQI_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_ktq::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() },
                                                 world - 1, world);
            CHECK_PASSES(b, vp);
        }

        /* 2. rerank_off test pin disables KTQI_OP_RERANK at TP2. */
        {
            rad::ktq::ktq_test_pins().rerank_off = true;
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx c = make_ctx(1, 2, 128, 15);
            const int rc = ricursive_ktq::declare(&b, mrr.refresh(), &c);
            rad::ktq::ktq_test_pins().rerank_off = false;
            assert(rc == RAD_OK);
            assert(count_op(b, KTQI_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_ktq::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() }, 1, 2);
            CHECK_PASSES(b, vp);
        }

        /* 3. Refusing KTQI_OP_RERANK falls back cleanly at TP4. */
        {
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            b.refuse.insert(KTQI_OP_RERANK);
            RadBuildCtx c = make_ctx(3, 4, 128, 15);
            assert(ricursive_ktq::declare(&b, mrr.refresh(), &c) == RAD_OK);
            assert(count_op(b, KTQI_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_ktq::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() }, 3, 4);
            CHECK_PASSES(b, vp);
        }

        /* 4. Replicated R16 output.weight wires KTQI_OP_RERANK at TP2/TP4 with N=n_vocab_all, vocab_off=0. */
        {
            reg_ktq_trunk(mrr, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true,
                           /*r16_head=*/true);
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx c = make_ctx(1, 2, 128, 15);
            assert(ricursive_ktq::declare(&b, mrr.refresh(), &c) == RAD_OK);
            assert(count_op(b, KTQI_OP_RERANK) == 1);
            bool saw_rr = false;
            for (const auto& o : b.ops) {
                if (o.op != KTQI_OP_RERANK) continue;
                saw_rr = true;
                const RecParam* pn = param_of(o, "N");
                const RecParam* po = param_of(o, "vocab_off");
                assert(pn && pn->ival == vocab && po && po->ival == 0);
            }
            assert(saw_rr);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_ktq::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() }, 1, 2);
            CHECK_PASSES(b, vp);
        }
    }

    /* Verify training_context = 0 keeps kv_draft_full as RAD_KV_FULL (window = 0). */
    {
        MetaBuild m0;
        m0.build(5, 256, 20, 2, 512, 512);
        add_dflash2_meta(m0, 512, "1 3");
        m0.set("draft.dflash_config.training_context", "0");
        reg_ktq_trunk(m0, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);
        RadBuilder b0{};
        b0.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx c0 = make_ctx(0, 1, 512, 15);
        assert(ricursive_ktq::declare(&b0, m0.refresh(), &c0) == RAD_OK);
        assert(b0.kv_groups.size() == 4);
        assert(b0.kv_groups[3].name == "kv_draft_full" && b0.kv_groups[3].d.kind == RAD_KV_FULL &&
               b0.kv_groups[3].d.window == 0);
        assert(b0.drafter.window == 0);
    }

    /* Verify vocab_real masking (op_dpad fill with -1e30) at TP1 and TP2, plus pad_token_id guard. */
    {
        MetaBuild mv;
        mv.build(5, 256, 20, 2, 512, 1024);
        add_dflash2_meta(mv, 1024, "1 3");
        mv.set("pad_token_id", "900")
          .set("draft.dflash_config.mask_token_id", "960");
        reg_ktq_trunk(mv, 5, 256, 20 * 128, 2 * 128, 512, 1024, /*a8=*/true, false);

        /* TP1: masks padded columns [960..1024) -> n=64. */
        {
            RadBuilder bv{};
            bv.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cv = make_ctx(0, 1, 512, 15);
            assert(ricursive_ktq::declare(&bv, mv.refresh(), &cv) == RAD_OK);
            assert(bv.drafter.mask_token == 960);
            int n_fill = 0;
            for (const auto& o : bv.ops) {
                if (o.op == "fill") {
                    const RecParam* pn = param_of(o, "n");
                    const RecParam* pv = param_of(o, "value");
                    assert(pn && pn->ival == 64 && pv && pv->dval < -1e29);
                    ++n_fill;
                }
            }
            assert(n_fill == 1);
            const auto ver_v = rad_fake::kit(bv, std::vector<int>(2, 16), {});
            const auto cx_v = rad_fake::context_pass(bv, *ver_v);
            const auto qp_v = rad_fake::query_pass(bv, 2, 16, 15);
            const auto vv = rad_fake::run_passes(bv, ricursive_ktq::step,
                                                 { ver_v.get(), cx_v.get(), qp_v.get() });
            CHECK_PASSES(bv, vv);
        }

        /* TP2: rank 0 [0..512) has no fill, rank 1 [512..1024) fills [960..1024) -> n=64. */
        for (int rank = 0; rank < 2; ++rank) {
            RadBuilder bv{};
            bv.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cv = make_ctx(rank, 2, 512, 15);
            assert(ricursive_ktq::declare(&bv, mv.refresh(), &cv) == RAD_OK);
            assert(count_op(bv, "fill") == (rank == 1 ? 1 : 0));
        }

        /* pad_token_id >= mask_token_id guard: do not infer vocab_real from mask_token_id. */
        {
            mv.set("pad_token_id", "960");
            RadBuilder bv{};
            bv.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cv = make_ctx(0, 1, 512, 15);
            assert(ricursive_ktq::declare(&bv, mv.refresh(), &cv) == RAD_OK);
            assert(count_op(bv, "fill") == 0);
        }

        /* Explicit unpadded_vocab_size overrides pad_token_id guard. */
        {
            mv.set("unpadded_vocab_size", "960");
            RadBuilder bv{};
            bv.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cv = make_ctx(0, 1, 512, 15);
            assert(ricursive_ktq::declare(&bv, mv.refresh(), &cv) == RAD_OK);
            assert(count_op(bv, "fill") == 1);
        }
    }
}

void test_dflash2_metadata_refusals() {
    std::printf("[TEST] DFlash2 metadata refusals (conv, power-of-two block_size, strict IDs)...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    auto make_base = [&](MetaBuild& mb, int64_t n_layers = 5) {
        mb.build(n_layers, 256, 20, 2, 512, 512);
        add_dflash2_meta(mb, 512, "1 3");
        reg_ktq_trunk(mb, n_layers, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);
    };
    auto decl_with = [&](MetaBuild& mb, int max_spec = 15) {
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 512, max_spec);
        return ricursive_ktq::declare(&b, mb.refresh(), &ctx);
    };

    /* Baseline passes, and max_spec override with power-of-two trained block_size passes. */
    {
        MetaBuild mb;
        make_base(mb);
        assert(decl_with(mb, 15) == RAD_OK);
        assert(decl_with(mb, 7) == RAD_OK);

        mb.set("draft.dflash_config.block_size", "null");
        RadArchProbe pr{};
        assert(ricursive_ktq::probe(mb.refresh(), &pr) == RAD_OK);
        assert(pr.draft_depth == 15);
        assert(decl_with(mb, 15) == RAD_OK);
    }

    /* conv_kernel_size != 4 refused (never silently falls back to libref / taps=2). */
    for (const char* bad_cks : { "2", "0", "-1", "bad" }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.conv_kernel_size", bad_cks);
        const int rc = decl_with(mb);
        assert(rc != RAD_OK);
    }

    /* conv_group_size == 0, != 16, or non-numeric refused (never creates NG=0 buffers). */
    for (const char* bad_cgs : { "0", "8", "-16", "bad" }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.conv_group_size", bad_cgs);
        const int rc = decl_with(mb);
        assert(rc != RAD_OK);
    }

    /* Non-power-of-two / invalid block_size refused in BOTH probe() and declare() even with max_spec=15. */
    for (const char* bad_bs : { "3", "1", "0", "-4", "bad" }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.block_size", bad_bs);
        RadArchProbe pr{};
        assert(ricursive_ktq::probe(mb.refresh(), &pr) == RAD_E_FORMAT);
        assert(decl_with(mb, 15) == RAD_E_FORMAT);
    }

    /* Strict target_layer_ids: out-of-range, non-numeric, negative, float, duplicate, overflow, empty. */
    for (const char* bad_tids : { "1 99", "1 bad", "-1", "1.5", "1 1", "   " }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.target_layer_ids", bad_tids);
        assert(decl_with(mb) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        make_base(mb, /*n_layers=*/10);
        mb.set("draft.dflash_config.target_layer_ids", "0 1 2 3 4 5 6 7 8");
        assert(decl_with(mb) == RAD_E_INVAL);
    }

    /* Strict no_rope_layers: out-of-range, non-numeric, negative, float, duplicate, whitespace; empty optional ok. */
    for (const char* bad_nrl : { "4 99", "bad", "-1", "1.5", "0 0", "   " }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.no_rope_layers", bad_nrl);
        assert(decl_with(mb) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.no_rope_layers", "");
        assert(decl_with(mb) == RAD_OK);
    }
}

void test_refusals_and_variants() {
    std::printf("[TEST] Refusals and variant configurations...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;

    {
        MetaBuild mb;
        mb.build();
        mb.set("gate_full_precision", "0");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("hidden_act", "gelu");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("attention_bias", "1");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("mlp_bias", "1");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("tie_word_embeddings", "1");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.build(5, 192, 20, 2, 512, 512);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, m, &ctx) == RAD_E_SHAPE);
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.build();
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 3, 128);
        assert(ricursive_ktq::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        FORCE_TOK_KTQI = 1;
        MetaBuild mb;
        RadModelMeta* m = mb.build();
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_ktq::declare(&b, m, &ctx) == RAD_E_DTYPE);
        FORCE_TOK_KTQI = 0;
    }

    /* Variant: use_valres=0, ffn_clamp_threshold=0, omitted embed_scale -> 4-plane aq_in + silu_mul. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        mb.set("use_valres", "0").set("ffn_clamp_threshold", "0").set("embed_scale", "null");
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 512);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(b, "valres_lerp") == 0);
        assert(count_op(b, "swiglu_clamped") == 0);
        assert(count_op(b, "silu_mul") == 5);

        int aq4 = 0, aq4_res = 0, aq_silu = 0;
        for (const auto& o : b.ops) {
            if (o.op == "embed_lookup") assert(param_of(o, "mult") == nullptr);
            if (o.op == "ktqi_actq" && o.resolved) {
                const RecParam* frm = param_of(o, "form");
                if (frm && frm->sval == "xb") continue;
                const RecParam* res = param_of(o, "res");
                const RecParam* pre = param_of(o, "pre");
                const RecParam* pls = param_of(o, "planes");
                if (pre && pre->sval == "rmsnorm" && pls && pls->ival == 4) {
                    if (res && res->ival == 1) ++aq4_res;
                    else ++aq4;
                }
                if (pre && pre->sval == "silu_mul" && pls && pls->ival == 1) ++aq_silu;
            }
        }
        assert(aq4 == 5 && aq4_res == 5 && aq_silu == 5);
        const auto p512 = rad_fake::kit(b, {}, { 512 });
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step, { p512.get() });
        CHECK_PASSES(b, v);
    }
}

void test_multi_instance_isolation() {
    std::printf("[TEST] Multi-instance slot isolation and shape_probe...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;
    MetaBuild mb0, mb1;
    RadModelMeta* m0 = mb0.build(5, 256, 20, 2, 512, 512);
    mb1.build(5, 512, 20, 2, 1024, 512);
    mb1.set("embed_scale", "22.627416997969522");
    RadModelMeta* m1 = mb1.refresh();

    RadBuilder b0{}, b1{}, bp{};
    RadBuildCtx c0 = make_ctx(0, 1, 128);
    RadBuildCtx c1 = make_ctx(0, 1, 128);
    c1.slot_base = 1;
    RadBuildCtx cp = make_ctx(0, 1, 128);
    cp.shape_probe = 1;
    cp.scope = "probe";

    assert(ricursive_ktq::declare(&b0, m0, &c0) == RAD_OK);
    assert(ricursive_ktq::declare(&b1, m1, &c1) == RAD_OK);
    assert(ricursive_ktq::declare(&bp, m1, &cp) == RAD_OK);
    assert(ricursive_ktq::g_models[0]->g.n_embd == 256);
    assert(ricursive_ktq::g_models[1]->g.n_embd == 512);
    assert(ricursive_ktq::g_probe_model == nullptr);

    auto dc0 = rad_fake::kit(b0, { 1 }, {});
    auto dc1 = rad_fake::kit(b1, { 1 }, {});
    RadCtx r0{};
    r0.b = &b0; r0.rank = 0; r0.world = 1; r0.slot_base = 0; r0.batch = &dc0->b;
    RadCtx r1{};
    r1.b = &b1; r1.rank = 0; r1.world = 1; r1.slot_base = 1; r1.batch = &dc1->b;
    ricursive_ktq::step(&r0, &dc0->b);
    ricursive_ktq::step(&r1, &dc1->b);
    assert(r0.step_fail.empty() && r1.step_fail.empty());
    assert(report_lint(lint_step(b0, { &r0 })) == 0);
    assert(report_lint(lint_step(b1, { &r1 })) == 0);

    bool has_scoped_res = false;
    for (const auto& bf : bp.bufs)
        if (bf.name == "probe.residual") has_scoped_res = true;
    assert(has_scoped_res);
}

void test_control_vector() {
    std::printf("[TEST] Control vector (probe.control_vector_ok + HcProject declare/step)...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;
    MetaBuild mb;
    RadModelMeta* m = mb.build(5, 256, 20, 2, 512, 512);

    RadArchProbe pr{};
    assert(ricursive_ktq::probe(m, &pr) == RAD_OK);
    assert(pr.control_vector_ok == 1);

    const int64_t n_layers = 5;
    const int64_t n_embd = 256;
    std::vector<float> dirs((size_t)(n_layers * n_embd), 0.125f);
    std::vector<float> scales((size_t)n_layers, 0.0f);
    scales[1] = 1.0f;
    scales[3] = -0.5f;

    RadControlVector cv{};
    cv.dir = dirs.data();
    cv.scales = scales.data();
    cv.n_layers = n_layers;
    cv.n_embd = n_embd;

    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 64);
    ctx.cvec = &cv;
    assert(ricursive_ktq::declare(&b, m, &ctx) == RAD_OK);

    bool has_mask = false;
    int n_hc_proj = 0;
    for (const auto& bf : b.bufs) {
        if (bf.name == "projection_on") has_mask = true;
    }
    for (const auto& op : b.ops) {
        if (op.op == "hc_project") ++n_hc_proj;
    }
    assert(has_mask);
    assert(n_hc_proj == 2);

    auto dc = rad_fake::kit(b, { 1 }, {});
    dc->b.control_vector = 1;
    RadCtx rc{};
    rc.b = &b; rc.rank = 0; rc.world = 1; rc.slot_base = 0; rc.batch = &dc->b;
    ricursive_ktq::step(&rc, &dc->b);
    assert(rc.step_fail.empty());
    assert(report_lint(lint_step(b, { &rc })) == 0);
    int issued_proj = 0;
    for (const auto& call : rc.issues) {
        if (b.ops[(size_t)call.op - 1].op == "hc_project") ++issued_proj;
    }
    assert(issued_proj == 2);

    auto dc2 = rad_fake::kit(b, { 1 }, {});
    dc2->b.control_vector = 0;
    RadCtx rc2{};
    rc2.b = &b; rc2.rank = 0; rc2.world = 1; rc2.slot_base = 0; rc2.batch = &dc2->b;
    ricursive_ktq::step(&rc2, &dc2->b);
    assert(rc2.step_fail.empty());
    assert(report_lint(lint_step(b, { &rc2 })) == 0);
    int issued_proj_off = 0;
    for (const auto& call : rc2.issues) {
        if (b.ops[(size_t)call.op - 1].op == "hc_project") ++issued_proj_off;
    }
    assert(issued_proj_off == 0);
}

void test_prefetch_beside_and_off() {
    std::printf("[TEST] prefetch_beside (TP2 trunk + DFlash2, lane 1 vs ChainOn(1), weight_prefetch_off)...\n");
    FORCE_TOK_KTQI = 0;
    const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    add_dflash2_meta(mb, vocab, "1 3");
    mb.set("draft.num_attention_heads", "80")
      .set("draft.num_key_value_heads", "8")
      .set("draft.intermediate_size", "1024")
      .set("draft.dflash_config.block_size", "8");
    reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    auto count_issued_op = [](const RadBuilder& b, const RadCtx& c, const char* name) {
        int n = 0;
        for (const auto& is : c.issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == name) ++n;
        }
        return n;
    };

    /* 1. All-KTQ trunk on TP2 skips temporal prefetch on nontemporal KTQ w_codes (0 trunk
     * prefetches; DFlash2's own FP8/BF16 prefetches remain). With a BF16 output.weight on a KTQ
     * trunk, only layer 4's output.weight prefetch (512 * 512 * 2 = 524288 B) is declared. */
    {
        RadBuilder b_ktq{};
        b_ktq.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 256, 7);
        ctx.max_seqs = 8;
        assert(ricursive_ktq::declare(&b_ktq, mb.refresh(), &ctx) == RAD_OK);
        const auto k_dec = rad_fake::kit(b_ktq, { 8, 8 }, {});
        const auto cx = rad_fake::context_pass(b_ktq, *k_dec);
        const auto qp = rad_fake::query_pass(b_ktq, 1, 8, 7);
        const auto vk = rad_fake::run_passes(b_ktq, ricursive_ktq::step,
                                             { k_dec.get(), cx.get(), qp.get() }, 0, 2);
        CHECK_PASSES(b_ktq, vk);
        assert(count_issued_op(b_ktq, *vk[0], "prefetch") == 0);
        assert(count_issued_op(b_ktq, *vk[2], "prefetch") > 0);

        V3_MAP.erase("output.weight");
        RadBuilder b_bfhead{};
        RadBuildCtx ctx_no_df = make_ctx(0, 2, 256, 0);
        assert(ricursive_ktq::declare(&b_bfhead, mb.refresh(), &ctx_no_df) == RAD_OK);
        assert(count_op(b_bfhead, "prefetch") == 1);
        for (const auto& o : b_bfhead.ops) {
            if (o.op != "prefetch" || !o.resolved || o.w.empty()) continue;
            assert(b_bfhead.weights[o.w[0] - 1].name == "output.weight");
            const RecParam* bp = param_of(o, "bytes");
            assert(bp && bp->ival == 524288);
        }
    }

    /* 2. BF16 trunk on TP2 with prefetch enabled: 2*5 = 10 trunk prefetches (last layer prefetches
     * output.weight) + DFlash2 prefetches. */
    {
        V3_MAP.clear();
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 256, 7);
        ctx.max_seqs = 8;
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        const int n_pf = count_op(b, "prefetch");
        assert(n_pf > 10);
        int pf_gu = 0, pf_q = 0, pf_head = 0;
        for (const auto& o : b.ops) {
            if (o.op != "prefetch" || !o.resolved || o.w.empty()) continue;
            const std::string& wn = b.weights[o.w[0] - 1].name;
            const RecParam* bp = param_of(o, "bytes");
            assert(bp && bp->ival > 0 && bp->ival <= ricursive_ktq::kPrefetchBytes);
            if (wn.rfind("blk.", 0) == 0 && wn.find("ffn_gate_up.weight") != std::string::npos) {
                ++pf_gu;
                /* TP2 BF16: rows=2*(1024/2)=1024, cols=512 -> 1024 * 512 * 2 = 1048576 B. */
                assert(bp->ival == 1048576);
            } else if (wn.rfind("blk.", 0) == 0 && wn.find("attn_q.weight") != std::string::npos) {
                ++pf_q;
                /* TP2 BF16: rows=40*128=5120, cols=512 -> 5120 * 512 * 2 = 5242880 B. */
                assert(bp->ival == 5242880);
            } else if (wn == "output.weight") {
                ++pf_head;
                /* TP2 BF16: rows=512, cols=512 -> 512 * 512 * 2 = 524288 B. */
                assert(bp->ival == 524288);
            }
        }
        assert(pf_gu == 5 && pf_q == 4 && pf_head == 1);

        /* Decode verify (2 * 8 = 16 <= 32) issues 10 trunk prefetches on lane 1 with joins when ChainOn(0),
         * and DFlash2 query pass at T = 8 (1 * 8 <= 16) issues DFlash2 prefetches too. */
        const auto k_dec = rad_fake::kit(b, { 8, 8 }, {});
        const auto cx = rad_fake::context_pass(b, *k_dec);
        const auto qp = rad_fake::query_pass(b, 1, 8, 7);
        const auto v0 = rad_fake::run_passes(b, ricursive_ktq::step,
                                             { k_dec.get(), cx.get(), qp.get() }, 0, 2);
        CHECK_PASSES(b, v0);
        assert(count_issued_op(b, *v0[0], "prefetch") == 10);
        int lane1_pf = 0;
        for (const auto& is : v0[0]->issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == "prefetch" && is.lane == 1) ++lane1_pf;
        }
        assert(lane1_pf == 10 && !v0[0]->joins.empty());
        assert(count_issued_op(b, *v0[2], "prefetch") > 0);

        /* ChainOn(1) issues prefetches on lane 0 with no lane joins. */
        {
            ChainOn ch(1);
            const auto v1 = rad_fake::run_passes(b, ricursive_ktq::step, { k_dec.get() }, 0, 2);
            CHECK_PASSES(b, v1);
            assert(count_issued_op(b, *v1[0], "prefetch") == 10);
            int lane0_pf = 0;
            for (const auto& is : v1[0]->issues) {
                const auto* o = b.op_of(is.op);
                if (o && o->op == "prefetch" && is.lane == 0) ++lane0_pf;
            }
            assert(lane0_pf == 10 && v1[0]->joins.empty());
        }

        /* Prefill (T = 64) and large decode (T = 48 > 32) issue 0 prefetches. */
        const auto k_pf = rad_fake::kit(b, {}, { 64 });
        const auto vp = rad_fake::run_passes(b, ricursive_ktq::step, { k_pf.get() }, 0, 2);
        CHECK_PASSES(b, vp);
        assert(count_issued_op(b, *vp[0], "prefetch") == 0);

        const auto k_big_dec = rad_fake::kit(b, std::vector<int>(6, 8), {});
        const auto vbd = rad_fake::run_passes(b, ricursive_ktq::step, { k_big_dec.get() }, 0, 2);
        CHECK_PASSES(b, vbd);
        assert(count_issued_op(b, *vbd[0], "prefetch") == 0);
    }

    /* weight_prefetch_off = 1 declares 0 prefetches across trunk and DFlash2. */
    {
        RadBuilder boff{};
        boff.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 256, 7);
        ctx.weight_prefetch_off = 1;
        assert(ricursive_ktq::declare(&boff, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(boff, "prefetch") == 0);
    }

    /* TP1 declares 0 prefetches across trunk and DFlash2. */
    {
        RadBuilder btp1{};
        btp1.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 256, 7);
        assert(ricursive_ktq::declare(&btp1, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(btp1, "prefetch") == 0);
    }

    /* Large BF16 trunk weights (> 12 MiB) cap prefetch bytes at kPrefetchBytes, while small
     * weights clamp to their exact codes_bytes (no past-end read). */
    {
        MetaBuild ml;
        ml.build(5, 5120, 80, 8, 16384, 1024);
        V3_MAP.clear();
        RadBuilder bl{};
        RadBuildCtx ctx = make_ctx(0, 2, 64, 0);
        assert(ricursive_ktq::declare(&bl, ml.refresh(), &ctx) == RAD_OK);
        int capped = 0, clamped = 0;
        for (const auto& o : bl.ops) {
            if (o.op != "prefetch" || !o.resolved || o.w.empty()) continue;
            const std::string& wn = bl.weights[o.w[0] - 1].name;
            const RecParam* bp = param_of(o, "bytes");
            assert(bp != nullptr);
            if (wn.find("ffn_gate_up.weight") != std::string::npos ||
                wn.find("attn_q.weight") != std::string::npos) {
                assert(bp->ival == ricursive_ktq::kPrefetchBytes);
                ++capped;
            } else if (wn == "output.weight") {
                /* TP2 BF16: rows=512, cols=5120 -> 512 * 5120 * 2 = 5242880 B < 12 MiB. */
                assert(bp->ival == 5242880);
                ++clamped;
            }
        }
        assert(capped == 9 && clamped == 1);
    }
}

void test_dflash2_draft_coupling() {
    std::printf("[TEST] DFlash2 --draft-coupling on (couple buffers, q_temp=0.6, refusals, step lint)...\n");
    FORCE_TOK_KTQI = 0;
    const int64_t n_layers = 5, E = 256, n_head = 20, n_kv = 2, ff = 512, vocab = 512;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    add_dflash2_meta(mb, vocab, "1 3");
    mb.set("draft.dflash_config.block_size", "8");
    reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);

    /* Coupled DFlash2 at max_spec = 7 (even when draft_tree = 1 is also requested): disables tree, declares
     * mtp_couple_draws + mtp_couple_state (RAD_BUF_PERSIST) and dflash_couple_propose (q_temp = 0.6). */
    {
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 512, 7);
        ctx.draft_coupling = 1;
        ctx.draft_tree = 1;
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        assert(b.drafter.kind == RAD_DRAFT_BLOCK && b.drafter.depth == 7 && b.drafter.block == 8);
        assert(b.drafter_parents == 0);
        assert(count_op(b, "dflash_tree") == 0);
        assert(count_op(b, "dflash_select") == 2); /* full block + short block */
        assert(count_op(b, "dflash_couple_propose") == 2);

        const RecBuf* draws = rad_fake::find_b(b, "mtp_couple_draws");
        const RecBuf* state = rad_fake::find_b(b, "mtp_couple_state");
        assert(draws && draws->d.kind == RAD_BUF_PERSIST && draws->d.dtype == RAD_U32 &&
               draws->d.shape[0] == ctx.max_seqs &&
               draws->d.shape[1] == (int64_t)RAD_MTP_COUPLE_DRAW_WORDS);
        assert(state && state->d.kind == RAD_BUF_PERSIST && state->d.dtype == RAD_U32 &&
               state->d.shape[0] == 7 && state->d.shape[1] == ctx.max_seqs &&
               state->d.shape[2] == (int64_t)RAD_MTP_COUPLE_STATE_WORDS);

        for (const auto& o : b.ops) {
            if (o.op != "dflash_couple_propose") continue;
            const RecParam* qt = param_of(o, "q_temp");
            const RecParam* mr = param_of(o, "max_rounds");
            assert(qt && std::fabs(qt->dval - 0.6) < 1e-9);
            assert(mr && mr->ival == 7);
        }

        const auto ver = rad_fake::kit(b, std::vector<int>(2, 8), {});
        const auto cx = rad_fake::context_pass(b, *ver);
        const auto qp = rad_fake::query_pass(b, 2, 8, 7);
        const auto qp_lo = rad_fake::query_pass(b, 2, 4, 3);
        int32_t sids[2] = { 0, 1 };
        qp->b.seq_ids = sids;
        qp_lo->b.seq_ids = sids;
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step,
                                            { ver.get(), cx.get(), qp.get(), qp_lo.get() });
        CHECK_PASSES(b, v);
        auto count_issued = [&](const std::unique_ptr<RadCtx>& r, const char* name) {
            int k = 0;
            for (const auto& is : r->issues) {
                const auto* o = b.op_of(is.op);
                if (o && o->op == name) ++k;
            }
            return k;
        };
        assert(count_issued(v[2], "dflash_couple_propose") == 1);
        assert(count_issued(v[3], "dflash_couple_propose") == 1);
    }

    /* Refusals: max_spec > 15, sel_topk > 32, bad sel_rank, undeclared dflash_couple_propose.
     * Radiance v2.6.0 raised RAD_MTP_COUPLE_MAX_ROUNDS to 15, so depth 15 now succeeds. */
    auto try_couple = [&](MetaBuild& m_in, int max_spec, bool undecl_couple) {
        RadBuilder br{};
        br.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        if (undecl_couple) br.undeclared.insert("dflash_couple_propose");
        RadBuildCtx ctx = make_ctx(0, 1, 512, max_spec);
        ctx.draft_coupling = 1;
        return rad_fake::stderr_of_rc([&] {
            return ricursive_ktq::declare(&br, m_in.refresh(), &ctx);
        });
    };

    assert(try_couple(mb, 15, false) == RAD_OK);
    {
        MetaBuild bad_bs = mb;
        bad_bs.set("draft.dflash_config.block_size", "32");
        assert(try_couple(bad_bs, 31, false) == RAD_E_UNSUPPORTED);
    }
    assert(try_couple(mb, 7, true) == RAD_E_UNSUPPORTED);

    {
        MetaBuild bad_k = mb;
        bad_k.set("draft.dflash_config.selector_top_k", "64");
        assert(try_couple(bad_k, 7, false) == RAD_E_UNSUPPORTED);
    }
    {
        MetaBuild bad_r1 = mb;
        bad_r1.set("draft.dflash_config.selector_rank", "12");
        assert(try_couple(bad_r1, 7, false) == RAD_E_UNSUPPORTED);
    }
    {
        MetaBuild bad_r2 = mb;
        bad_r2.set("draft.dflash_config.selector_rank", "1024");
        assert(try_couple(bad_r2, 7, false) == RAD_E_UNSUPPORTED);
    }
}

void test_m8_hardening_and_edge_cases() {
    std::printf("[TEST] M8 hardening (selector_top_k>32, max_tok<block, short-block sr, "
                "shape_probe TP2/4, coupling TP2/4, ungated attn, single-pool drafter)...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const RadEncoding i8r = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);

    /* 1. selector_top_k > 32 and selector_rank > 512 refused even with rerank active & coupling off. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        add_dflash2_meta(mb, 512, "1 3");
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        MetaBuild bk = mb;
        bk.set("draft.dflash_config.selector_top_k", "64");
        for (bool with_rerank : { false, true }) {
            RadBuilder br{};
            if (with_rerank) {
                br.encs = { { "dflash.rerank_head", i8r },
                            { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            } else {
                br.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            }
            RadBuildCtx cx = make_ctx(0, 1, 512, 15);
            assert(rad_fake::stderr_of_rc([&] {
                return ricursive_ktq::declare(&br, bk.refresh(), &cx);
            }) == RAD_E_UNSUPPORTED);
        }

        MetaBuild brk = mb;
        brk.set("draft.dflash_config.selector_rank", "1024");
        RadBuilder br{};
        br.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx cx = make_ctx(0, 1, 512, 15);
        assert(rad_fake::stderr_of_rc([&] {
            return ricursive_ktq::declare(&br, brk.refresh(), &cx);
        }) == RAD_E_UNSUPPORTED);
    }

    /* 2. max_tok < block rejected; short-block sr sizes df_selh to max(full, short) = 21 > 15. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        add_dflash2_meta(mb, 512, "1 3");
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        {
            RadBuilder b_small{};
            b_small.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx c_small = make_ctx(0, 1, 8, 15);
            assert(rad_fake::stderr_of_rc([&] {
                return ricursive_ktq::declare(&b_small, mb.refresh(), &c_small);
            }) == RAD_E_INVAL);
        }
        {
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx ctx = make_ctx(0, 1, 28, 15);
            ctx.max_seqs = 7;
            assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
            const RecBuf* selh = rad_fake::find_b(b, "df_selh");
            assert(selh != nullptr && selh->d.shape[0] == 21);

            const auto qp_lo = rad_fake::query_pass(b, 7, 4, 3);
            const auto v = rad_fake::run_passes(b, ricursive_ktq::step, { qp_lo.get() });
            CHECK_PASSES(b, v);
        }
    }

    /* 3. shape_probe = 1 and --draft-coupling on with DFlash2 at TP2 and TP4 (S < srows). */
    {
        const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
        MetaBuild mb;
        mb.build(n_layers, E, n_head, n_kv, ff, vocab);
        add_dflash2_meta(mb, vocab, "1 3");
        mb.set("draft.num_attention_heads", "80")
          .set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "1024")
          .set("draft.dflash_config.block_size", "8");
        reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

        for (int world : { 2, 4 }) {
            /* shape_probe = 1 */
            RadBuilder bp{};
            bp.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cp = make_ctx(world - 1, world, 128, 7);
            cp.shape_probe = 1;
            cp.scope = "probe";
            assert(ricursive_ktq::declare(&bp, mb.refresh(), &cp) == RAD_OK);
            assert(ricursive_ktq::g_probe_model == nullptr);
            const RecOp* dg = nullptr;
            for (const auto& o : bp.ops)
                if (o.op == "all_gather" && param_of(o, "dtype") && param_of(o, "dtype")->sval == "f32")
                    dg = &o;
            assert(dg != nullptr);
            const RecParam* np = param_of(*dg, "numel");
            /* Shared rad::ktq::Dflash2 delegates to rad_draft_head.h declare_gather_merge
             * (RAD_INT numel = srows * top_w * 2 = 28 * 32 * 2). */
            assert(np != nullptr && np->kind == RAD_P_INT && np->ival == 28 * 32 * 2);

            /* --draft-coupling on at TP2/TP4 */
            RadBuilder bc{};
            bc.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cc = make_ctx(world - 1, world, 128, 7);
            cc.draft_coupling = 1;
            assert(ricursive_ktq::declare(&bc, mb.refresh(), &cc) == RAD_OK);
            assert(count_op(bc, KTQI_OP_RERANK) == 1);
            assert(count_op(bc, "all_gather") == 1);
            assert(count_op(bc, "row_topk_merge") == 1);
            assert(count_op(bc, "dflash_couple_propose") == 2);

            const auto ver = rad_fake::kit(bc, { 8 }, {});
            const auto cx = rad_fake::context_pass(bc, *ver);
            const auto qp = rad_fake::query_pass(bc, 1, 8, 7); /* S = 7 < srows = 28 */
            int32_t sids[1] = { 0 };
            qp->b.seq_ids = sids;
            const auto v = rad_fake::run_passes(bc, ricursive_ktq::step,
                                                { ver.get(), cx.get(), qp.get() },
                                                world - 1, world);
            CHECK_PASSES(bc, v);
        }
    }

    /* 4. use_gated_attention = false (valres=1 -> 2-plane aq_in; no sigmoid/act_mul/aq_o). */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        mb.set("use_gated_attention", "0").set("gate_full_precision", "0");
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 512);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(b, "sigmoid") == 0);
        assert(count_op(b, "act_mul") == 0);
        assert(count_op(b, "mul") == 0);
        assert(rad_fake::find_b(b, "attn_g") == nullptr);
        assert(rad_fake::find_b(b, "attn_sig") == nullptr);
        int aq2_attn = 0, aq_sigmul = 0;
        for (const auto& o : b.ops) {
            if (o.op != "ktqi_actq" || !o.resolved) continue;
            const RecParam* frm = param_of(o, "form");
            const RecParam* pre = param_of(o, "pre");
            const RecParam* pls = param_of(o, "planes");
            if (frm && frm->sval == "xb") continue;
            if (pre && pre->sval == "sigmoid_mul") ++aq_sigmul;
            if (pre && pre->sval == "rmsnorm" && pls && pls->ival == 2 && o.writes.size() >= 2 &&
                b.bufs[o.writes[1] - 1].name == "normed")
                ++aq2_attn;
        }
        assert(aq_sigmul == 0 && aq2_attn == 10);
        const auto dec = rad_fake::kit(b, { 1 }, {});
        const auto p512 = rad_fake::kit(b, {}, { 512 });
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step, { dec.get(), p512.get() });
        CHECK_PASSES(b, v);
    }

    /* 5. Single-pool drafter fallback and split drf_window = max(swa, full). */
    {
        /* All full_attention layers -> single kv_draft group with training_context window. */
        MetaBuild m_full;
        m_full.build(5, 256, 20, 2, 512, 512);
        add_dflash2_meta(m_full, 512, "1 3");
        m_full.set("draft.layer_types",
                   "full_attention full_attention full_attention full_attention full_attention")
              .set("draft.dflash_config.training_context", "8192");
        reg_ktq_trunk(m_full, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);
        {
            RadBuilder bf{};
            bf.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cf = make_ctx(0, 1, 512, 15);
            assert(ricursive_ktq::declare(&bf, m_full.refresh(), &cf) == RAD_OK);
            assert(bf.kv_groups.size() == 3);
            assert(bf.kv_groups[2].name == "kv_draft" && bf.kv_groups[2].d.kind == RAD_KV_WINDOW &&
                   bf.kv_groups[2].d.window == 8192);
            assert(bf.drafter.window == 8192);
            const auto ver = rad_fake::kit(bf, std::vector<int>(2, 16), {});
            const auto cx = rad_fake::context_pass(bf, *ver);
            const auto qp = rad_fake::query_pass(bf, 2, 16, 15);
            const auto v = rad_fake::run_passes(bf, ricursive_ktq::step,
                                                { ver.get(), cx.get(), qp.get() });
            CHECK_PASSES(bf, v);
        }

        /* Split pool with training_context (2048) < sliding_window (4096) -> drf_window == 4096. */
        MetaBuild m_split;
        m_split.build(5, 256, 20, 2, 512, 512);
        add_dflash2_meta(m_split, 512, "1 3");
        m_split.set("draft.dflash_config.training_context", "2048");
        reg_ktq_trunk(m_split, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);
        {
            RadBuilder bs{};
            bs.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cs = make_ctx(0, 1, 512, 15);
            assert(ricursive_ktq::declare(&bs, m_split.refresh(), &cs) == RAD_OK);
            assert(bs.kv_groups.size() == 4);
            assert(bs.drafter.window == 4096);
        }
    }
}

void test_trunk_and_dflash2_fusions_and_fallbacks() {
    std::printf("[TEST] trunk & DFlash2 fusions (qkv_norm_rope_kv_store, TP2 ar_rmsnorm, cnorm_q, IQR gated fold)...\n");
    FORCE_TOK_KTQI = 0;
    const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    add_dflash2_meta(mb, vocab, "1 3");
    mb.set("draft.num_attention_heads", "80")
      .set("draft.num_key_value_heads", "8")
      .set("draft.intermediate_size", "1024");
    reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

    auto count_issued = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);

    /* 1. TP2 exact wire + MXFP4 DFlash2: verify all fusions fire and ar_rmsnorm has distinct msg/out. */
    {
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        /* Verify ar_rmsnorm reads ar_out and writes distinct normed (no __restrict__ aliasing). */
        int n_arn_decl = 0, n_qkr_trunk_nope = 0, n_qkr_ctx_nope = 0;
        for (const auto& o : b.ops) {
            if (o.op == "ar_rmsnorm" && o.resolved) {
                ++n_arn_decl;
                assert(o.reads.size() == 1 && o.writes.size() == 2);
                assert(b.bufs[o.reads[0] - 1].name == "ar_out");
                assert(b.bufs[o.writes[0] - 1].name == "ar_out");
                assert(b.bufs[o.writes[1] - 1].name == "normed");
            }
            if (o.op == "qkv_norm_rope_kv_store" && o.resolved) {
                const RecParam* rd = param_of(o, "rotary_dim");
                const RecParam* nh = param_of(o, "n_head");
                if (rd && rd->ival == 0) {
                    if (nh && nh->ival == 0) ++n_qkr_ctx_nope;
                    else ++n_qkr_trunk_nope;
                }
            }
        }
        assert(n_arn_decl == 10);
        assert(n_qkr_trunk_nope == 2); /* 1 trunk full layer + 1 DFlash2 query full layer */
        assert(n_qkr_ctx_nope == 1);   /* 1 DFlash2 context full layer */

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp  = rad_fake::query_pass(b, 1, 16, 15);
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp.get() }, 0, 2);
        CHECK_PASSES(b, v);

        /* Trunk: 5 fused qkv_norm_rope_kv_store (0 rope, 0 kv_store), 10 ar_rmsnorm (1 embed all_reduce). */
        assert(count_issued(b, *v[0], "qkv_norm_rope_kv_store") == 5);
        assert(count_issued(b, *v[0], "rope") == 0);
        assert(count_issued(b, *v[0], "kv_store") == 0);
        assert(count_issued(b, *v[0], "ar_rmsnorm") == 10);
        assert(count_issued(b, *v[0], "all_reduce") == 1);

        /* DFlash2 context: 1 fused rmsnorm_quant_fp8 (0 rmsnorm on df_c), 5 qkv_norm_rope_kv_store (0 rope, 0 kv_store). */
        assert(count_issued(b, *v[1], "rmsnorm_quant_fp8") == 1);
        assert(count_issued(b, *v[1], "rmsnorm") == 0);
        assert(count_issued(b, *v[1], "qkv_norm_rope_kv_store") == 5);
        assert(count_issued(b, *v[1], "rope") == 0);
        assert(count_issued(b, *v[1], "kv_store") == 0);

        /* DFlash2 query: 5 fused qkv_norm_rope_kv_store (0 rope, 0 kv_store), plus MXFP4
         * gated_quant_fp8 (5), dflash_conv_quant_fp8 (10), and dflash_conv_add_rmsnorm (10). */
        assert(count_issued(b, *v[2], "qkv_norm_rope_kv_store") == 5);
        assert(count_issued(b, *v[2], "rope") == 0);
        assert(count_issued(b, *v[2], "kv_store") == 0);
        assert(count_issued(b, *v[2], "gated_quant_fp8") == 5);
        assert(count_issued(b, *v[2], "silu_mul") == 0);
        assert(count_issued(b, *v[2], "dflash_conv_quant_fp8") == 10);
        assert(count_issued(b, *v[2], "dflash_conv_add_rmsnorm") == 10);
        assert(count_issued(b, *v[2], "dflash_conv") == 0);
        assert(count_issued(b, *v[2], "quant_act_fp8") == 5); /* op_qat only */

        /* Shape probe invariance at TP2 with smaller max_tok: identical op sequence. */
        RadBuilder bp{};
        bp.encs = b.encs;
        RadBuildCtx c_probe = ctx;
        c_probe.max_tok = 64;
        c_probe.shape_probe = 1;
        assert(ricursive_ktq::declare(&bp, mb.refresh(), &c_probe) == RAD_OK);
        assert(bp.ops.size() == b.ops.size());
        for (size_t i = 0; i < b.ops.size(); ++i) assert(bp.ops[i].op == b.ops[i].op);
    }

    /* 2. TP2 lossy wire: small T uses ar_rmsnorm, large T >= min_bytes falls back to all_reduce + rmsnorm. */
    {
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 2, 256, 15, RAD_I8);
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 8192; /* E=512 bf16 -> 1024 B/row: T=1 exact, T=16 (16384 B) lossy */
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        const auto dec1  = rad_fake::kit(b, { 1 }, {});
        const auto ver16 = rad_fake::kit(b, { 16 }, {});
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step, { dec1.get(), ver16.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, *v[0], "ar_rmsnorm") == 10 && count_issued(b, *v[0], "all_reduce") == 1);
        assert(count_issued(b, *v[1], "ar_rmsnorm") == 0  && count_issued(b, *v[1], "all_reduce") == 11);
    }

    /* 3. Refusal fallbacks: refusing qkv_norm_rope_kv_store, ar_rmsnorm, rmsnorm_quant_fp8,
     *    gated_quant_fp8, dflash_conv_quant_fp8, and dflash_conv_add_rmsnorm restores unfused ops. */
    {
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        b.refuse.insert("qkv_norm_rope_kv_store");
        b.refuse.insert("ar_rmsnorm");
        b.refuse.insert("rmsnorm_quant_fp8");
        b.refuse.insert("gated_quant_fp8");
        b.refuse.insert("dflash_conv_quant_fp8");
        b.refuse.insert("dflash_conv_add_rmsnorm");
        RadBuildCtx ctx = make_ctx(0, 2, 256, 15, RAD_BF16);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp  = rad_fake::query_pass(b, 1, 16, 15);
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, *v[0], "qkv_norm_rope_kv_store") == 0);
        assert(count_issued(b, *v[0], "rope") == 8 && count_issued(b, *v[0], "kv_store") == 5);
        assert(count_issued(b, *v[0], "ar_rmsnorm") == 0 && count_issued(b, *v[0], "all_reduce") == 11);
        assert(count_issued(b, *v[1], "rmsnorm_quant_fp8") == 0 && count_issued(b, *v[1], "quant_act_fp8") == 2);
        assert(count_issued(b, *v[1], "rope") == 4 && count_issued(b, *v[1], "kv_store") == 5);
        assert(count_issued(b, *v[2], "qkv_norm_rope_kv_store") == 0);
        assert(count_issued(b, *v[2], "rope") == 8 && count_issued(b, *v[2], "kv_store") == 5);
        assert(count_issued(b, *v[2], "gated_quant_fp8") == 0 && count_issued(b, *v[2], "silu_mul") == 5);
        assert(count_issued(b, *v[2], "dflash_conv_quant_fp8") == 0);
        assert(count_issued(b, *v[2], "dflash_conv_add_rmsnorm") == 0);
        assert(count_issued(b, *v[2], "dflash_conv") == 20);
        assert(count_issued(b, *v[2], "quant_act_fp8") == 20);
    }

    /* 4. Rotated IQR DFlash2: rmsnorm_had_quant_i8g context fold, decl_gated_fold_iqr query fold,
     *    scoped shape_probe invariance (catching double-scope prefix bugs), T > 16 unfused fallback,
     *    and refusal fallbacks for gemm_nt_q_gated and rmsnorm_had_quant_i8g. */
    {
        RadEncoding iqr_enc = rad_enc_affine(RAD_U4, RAD_BF16, 1, 128);
        rad_enc_copy_str(iqr_enc.transform, "fwht128");
        rad_enc_add_plane(&iqr_enc, "zero", RAD_U8, 1, 128);

        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", iqr_enc } };
        RadBuildCtx ctx = make_ctx(0, 1, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp1 = rad_fake::query_pass(b, 1, 16, 15);
        const auto qp2 = rad_fake::query_pass(b, 2, 16, 15); /* T = 32 > gated_rows (16) */
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp1.get(), qp2.get() }, 0, 1);
        CHECK_PASSES(b, v);
        assert(count_issued(b, *v[1], "rmsnorm_had_quant_i8g") == 1);
        assert(count_issued(b, *v[2], "gemm_nt_q_gated") == 5);
        assert(count_issued(b, *v[2], "silu_mul") == 0);
        assert(count_issued(b, *v[2], "dflash_conv_had_quant_i8g") == 10);
        assert(count_issued(b, *v[2], "dflash_conv_add_rmsnorm") == 10);
        assert(count_issued(b, *v[3], "gemm_nt_q_gated") == 0);
        assert(count_issued(b, *v[3], "gated_had_quant_i8g") == 5);
        assert(count_issued(b, *v[3], "silu_mul") == 0);

        /* Unscoped shape_probe invariance on IQR weights (real engine arena sizing path). */
        {
            RadBuilder bp{};
            bp.encs = b.encs;
            RadBuildCtx c_probe = ctx;
            c_probe.max_tok = 64;
            c_probe.shape_probe = 1;
            assert(ricursive_ktq::declare(&bp, mb.refresh(), &c_probe) == RAD_OK);
            assert(bp.ops.size() == b.ops.size());
            for (size_t i = 0; i < b.ops.size(); ++i) assert(bp.ops[i].op == b.ops[i].op);
        }

        /* Non-empty scope on IQR weights: keys require the exact scoped name DenseQ::declare
         * maps ("probe.probe.dflash."), so a single-prefix lookup would miss gemm_nt_q_gated. */
        {
            const auto saved_v3 = V3_MAP;
            for (const auto& kv : saved_v3) V3_MAP["probe." + kv.first] = kv.second;
            RadBuilder bs{};
            bs.encs = {
                { "probe.dflash.draft_head", rad_enc_plain(RAD_BF16) },
                { "probe.dflash.fc.weight",  iqr_enc },
                { "probe.probe.dflash.",     iqr_enc },
            };
            RadBuildCtx c_scoped = ctx;
            c_scoped.scope = "probe";
            assert(ricursive_ktq::declare(&bs, mb.refresh(), &c_scoped) == RAD_OK);
            V3_MAP = saved_v3;
            int n_gug = 0;
            for (const auto& o : bs.ops)
                if (o.op == "gemm_nt_q_gated" && o.resolved) ++n_gug;
            assert(n_gug == 5);
        }

        /* Refusing gemm_nt_q_gated, gated_had_quant_i8g, and rmsnorm_had_quant_i8g restores unfused IQR ops. */
        RadBuilder br{};
        br.encs = b.encs;
        br.refuse.insert("gemm_nt_q_gated");
        br.refuse.insert("gated_had_quant_i8g");
        br.refuse.insert("rmsnorm_had_quant_i8g");
        br.refuse.insert("dflash_conv_had_quant_i8g");
        br.refuse.insert("dflash_conv_add_rmsnorm");
        assert(ricursive_ktq::declare(&br, mb.refresh(), &ctx) == RAD_OK);
        const auto vr  = rad_fake::kit(br, { 16 }, {});
        const auto cxr = rad_fake::context_pass(br, *vr);
        const auto qpr = rad_fake::query_pass(br, 1, 16, 15);
        const auto rv  = rad_fake::run_passes(br, ricursive_ktq::step,
                                              { vr.get(), cxr.get(), qpr.get() }, 0, 1);
        CHECK_PASSES(br, rv);
        assert(count_issued(br, *rv[1], "rmsnorm_had_quant_i8g") == 0);
        assert(count_issued(br, *rv[1], "had_quant_act_i8g") == 2);
        assert(count_issued(br, *rv[2], "gemm_nt_q_gated") == 0);
        assert(count_issued(br, *rv[2], "silu_mul") == 5);
    }

    /* 5. KTQ_FUSE_* off-gates: each fusion bit disables its corresponding trunk + DFlash2 fold. */
    {
        RadEncoding iqr_enc = rad_enc_affine(RAD_U4, RAD_BF16, 1, 128);
        rad_enc_copy_str(iqr_enc.transform, "fwht128");
        rad_enc_add_plane(&iqr_enc, "zero", RAD_U8, 1, 128);

        rad::ktq::ktq_test_pins().fuse_off =
            rad::ktq::KTQ_FUSE_QK | rad::ktq::KTQ_FUSE_ADDNORM | rad::ktq::KTQ_FUSE_GATE;
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", iqr_enc } };
        RadBuildCtx ctx = make_ctx(0, 2, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        rad::ktq::ktq_test_pins().fuse_off = 0;

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp  = rad_fake::query_pass(b, 1, 16, 15);
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp.get() }, 0, 2);
        CHECK_PASSES(b, v);
        assert(count_issued(b, *v[0], "qkv_norm_rope_kv_store") == 0);
        assert(count_issued(b, *v[0], "ar_rmsnorm") == 0);
        assert(count_issued(b, *v[0], "all_reduce") == 11);
        assert(count_issued(b, *v[1], "rmsnorm_had_quant_i8g") == 0);
        assert(count_issued(b, *v[1], "qkv_norm_rope_kv_store") == 0);
        assert(count_issued(b, *v[2], "qkv_norm_rope_kv_store") == 0);
        assert(count_issued(b, *v[2], "gemm_nt_q_gated") == 0);
        assert(count_issued(b, *v[2], "dflash_conv_add_rmsnorm") == 0);
        assert(count_issued(b, *v[2], "gated_had_quant_i8g") == 5);
    }
}

void test_r063_dflash2_consolidation_and_fusions() {
    std::printf("[TEST] r0.6.3 DFlash2 consolidation (BF16 rerank, RADIANCE_DF2_REPL, "
                "gemm_nt_q_multi, dflash_conv fusions)...\n");

    auto count_issued = [](const RadBuilder& b, const RadCtx& c, const char* op) {
        int n = 0;
        for (const auto& is : c.issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == op) ++n;
        }
        return n;
    };

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 1. Pure BF16 trunk + DFlash2 reuses trunk BF16 output.weight for logit_rerank (TP1 & TP2). */
    for (int world : { 1, 2 }) {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        V3_MAP.clear();

        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, world, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(b, "logit_rerank") == 1);
        assert(count_op(b, KTQI_OP_RERANK) == 0);
        assert(ricursive_ktq::g_models[0]->df.w_lm == ricursive_ktq::g_models[0]->wt_head.w_bf16);

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp  = rad_fake::query_pass(b, 1, 16, 15);
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp.get() }, 0, world);
        CHECK_PASSES(b, v);
        assert(count_issued(b, *v[2], "logit_rerank") == 1);
        assert(count_issued(b, *v[2], "dflash_conv_add_rmsnorm") == 10);
    }

    /* 2. RADIANCE_DF2_REPL=1 replicates drafter layers and split KV pools on TP2 (0 layer ARs). */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);

        setenv("RADIANCE_DF2_REPL", "1", 1);
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(1, 2, 256, 15, RAD_I8);
        const int rc = ricursive_ktq::declare(&b, mb.refresh(), &ctx);
        unsetenv("RADIANCE_DF2_REPL");
        assert(rc == RAD_OK);
        assert(ricursive_ktq::g_models[1]->df.cfg.repl_layers);
        assert(ricursive_ktq::g_models[1]->df.op_ar == 0);
        assert(b.kv_groups.size() == 4);
        assert(b.kv_groups[2].replicated && b.kv_groups[3].replicated);

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp  = rad_fake::query_pass(b, 1, 16, 15);
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp.get() }, 1, 2);
        CHECK_PASSES(b, v);
        /* Only op_embed_ar runs on the query pass (1 all_reduce instead of 11). */
        assert(count_issued(b, *v[2], "all_reduce") == 1);
    }

    /* 3. Plain rotated i8a8h DFlash2 enables gemm_nt_q_multi for M <= 16. */
    {
        RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(i8h.transform, "fwht128");

        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);

        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", i8h } };
        RadBuildCtx ctx = make_ctx(0, 1, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        const auto ver = rad_fake::kit(b, { 16 }, {});
        const auto cx  = rad_fake::context_pass(b, *ver);
        const auto qp  = rad_fake::query_pass(b, 1, 16, 15);
        const auto v   = rad_fake::run_passes(b, ricursive_ktq::step,
                                              { ver.get(), cx.get(), qp.get() }, 0, 1);
        CHECK_PASSES(b, v);
        assert(count_issued(b, *v[1], "gemm_nt_q_multi") == 5);
        assert(count_issued(b, *v[2], "gemm_nt_q_multi") == 5);
        assert(count_issued(b, *v[2], "dflash_conv_had_quant_i8g") == 10);
        assert(count_issued(b, *v[2], "dflash_conv_add_rmsnorm") == 10);
    }
}

void test_r063_audit_edge_cases() {
    std::printf("[TEST] r0.6.3 edge cases (draft_head_off, draft_tree, shape_probe<block, "
                "hybrid_layer_pattern, vocab_real, KV dtypes, max_out_rows, step guards)...\n");

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    auto find_buf = [](const RadBuilder& b, const char* name) -> const RecBuf* {
        for (const auto& buf : b.bufs)
            if (buf.name == name) return &buf;
        return nullptr;
    };

    /* 1. ctx.draft_head_off = 1 (--spec-ngram fallback): no DFlash2 tap or drafter declared. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);

        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 256, 15, RAD_I8);
        ctx.draft_head_off = 1;
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        assert(b.drafter_name.empty());
        assert(count_op(b, "dflash_conv") == 0);
        assert(!find_buf(b, "dflash_src"));
        assert(!ricursive_ktq::g_models[0]->have_df);
        assert(ricursive_ktq::g_models[0]->n_taps == 0);

        const auto dec = rad_fake::kit(b, { 1 }, {});
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step, { dec.get() }, 0, 1);
        CHECK_PASSES(b, v);
    }

    /* 2. ctx.draft_tree = 1 on DFlash2 returns RAD_E_UNSUPPORTED instead of being ignored. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);

        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 256, 15, RAD_I8);
        ctx.draft_tree = 1;
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_UNSUPPORTED);
    }

    /* 3. shape_probe with max_tok < dc.block succeeds with invariant op graph; real declare fails. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);

        RadBuilder bref{};
        bref.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx cref = make_ctx(0, 1, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&bref, mb.refresh(), &cref) == RAD_OK);

        RadBuilder bsmall{};
        bsmall.encs = bref.encs;
        RadBuildCtx csmall = make_ctx(0, 1, 8, 15, RAD_I8);
        assert(ricursive_ktq::declare(&bsmall, mb.refresh(), &csmall) == RAD_E_INVAL);

        RadBuilder bprobe{};
        bprobe.encs = bref.encs;
        RadBuildCtx cprobe = make_ctx(0, 1, 8, 15, RAD_I8);
        cprobe.shape_probe = 1;
        assert(ricursive_ktq::declare(&bprobe, mb.refresh(), &cprobe) == RAD_OK);
        assert(bprobe.ops.size() == bref.ops.size());
        for (size_t i = 0; i < bref.ops.size(); ++i)
            assert(bprobe.ops[i].op == bref.ops[i].op);
    }

    /* 4. hybrid_layer_pattern fallback (1=SWA, 0=full) and invalid entry/length refusal. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        mb.set("layer_types", "");
        mb.set("hybrid_layer_pattern", "[0, 1, 0, 1, 1]");
        V3_MAP.clear();

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 64, 0, RAD_BF16);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        assert(b.kv_groups.size() == 2);
        /* layers 0 and 2 are full (group 2), layers 1, 3, 4 are SWA (group 1). */
        assert(b.binds[0].second == 2 && b.binds[1].second == 1 && b.binds[2].second == 2 &&
               b.binds[3].second == 1 && b.binds[4].second == 1);

        mb.set("hybrid_layer_pattern", "1 1 2 1 0");
        RadBuilder bad1{};
        assert(ricursive_ktq::declare(&bad1, mb.refresh(), &ctx) == RAD_E_INVAL);

        mb.set("hybrid_layer_pattern", "1 1 0");
        RadBuilder bad2{};
        assert(ricursive_ktq::declare(&bad2, mb.refresh(), &ctx) == RAD_E_INVAL);
    }

    /* 5. vocab_real explicit bounds validation and eos/bos special-token inference guard. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        add_dflash2_meta(mb, 512);
        mb.set("draft.dflash_config.mask_token_id", "400");
        mb.set("pad_token_id", "10");
        mb.set("bos_token_id", "11");
        mb.set("eos_token_id", "[12, 450]");
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);

        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        /* eos_token_id 450 >= mask_token 400 -> do not mask 400..511. */
        assert(ricursive_ktq::g_models[0]->df.cfg.vocab_real == 0);

        /* Explicit out-of-range unpadded_vocab_size fails with RAD_E_INVAL. */
        mb.set("unpadded_vocab_size", "600");
        RadBuilder bbad{};
        bbad.encs = b.encs;
        assert(ricursive_ktq::declare(&bbad, mb.refresh(), &ctx) == RAD_E_INVAL);

        mb.set("unpadded_vocab_size", "480");
        RadBuilder bok{};
        bok.encs = b.encs;
        assert(ricursive_ktq::declare(&bok, mb.refresh(), &ctx) == RAD_OK);
        assert(ricursive_ktq::g_models[0]->df.cfg.vocab_real == 480);
    }

    /* 6. max_out_rows > 0, RAD_I4R / RAD_I6R refusal, RAD_F8E4M3 non-fused KV path,
     *    and TP4 world > draft.num_key_value_heads refusal. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 4, 512, 512);
        V3_MAP.clear();

        /* max_out_rows > 0 caps b_hout / b_logits rows. */
        RadBuilder bm{};
        RadBuildCtx cm = make_ctx(0, 1, 256, 0, RAD_BF16);
        cm.max_out_rows = 32;
        assert(ricursive_ktq::declare(&bm, mb.refresh(), &cm) == RAD_OK);
        const RecBuf* hout = find_buf(bm, "logit_input");
        const RecBuf* logits = find_buf(bm, "logits");
        assert(hout && hout->d.shape[0] == 32);
        assert(logits && logits->d.shape[0] == 32);

        /* RAD_I4R and RAD_I6R KV dtypes are refused. */
        for (uint32_t bad_kv : { (uint32_t)RAD_I4R, (uint32_t)RAD_I6R }) {
            RadBuilder bkv{};
            RadBuildCtx ckv = make_ctx(0, 1, 128, 0, bad_kv);
            assert(ricursive_ktq::declare(&bkv, mb.refresh(), &ckv) == RAD_E_UNSUPPORTED);
        }

        /* RAD_F8E4M3 KV dtype uses non-fused rope + kv_store path. */
        RadBuilder bf8{};
        RadBuildCtx cf8 = make_ctx(0, 1, 128, 0, RAD_F8E4M3);
        assert(ricursive_ktq::declare(&bf8, mb.refresh(), &cf8) == RAD_OK);
        assert(count_op(bf8, "qkv_norm_rope_kv_store") == 0);
        assert(count_op(bf8, "kv_store") == 5);
        assert(bf8.kv_groups[0].d.dtype == RAD_F8E4M3);

        /* TP4 with draft.num_key_value_heads = 2 replicates KV heads (kv_repl = 2);
         * non-dividing draft.num_key_value_heads = 3 is refused. */
        add_dflash2_meta(mb, 512);
        mb.set("draft.num_key_value_heads", "2");
        reg_ktq_trunk(mb, 5, 256, 20 * 128, 4 * 128, 512, 512);
        RadBuilder btp4{};
        btp4.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctp4 = make_ctx(0, 4, 256, 15, RAD_I8);
        assert(ricursive_ktq::declare(&btp4, mb.refresh(), &ctp4) == RAD_OK);
        assert(ricursive_ktq::g_models[0]->df.g.n_head_kv == 1 &&
               ricursive_ktq::g_models[0]->df.g.n_head_kv_all == 2);

        mb.set("draft.num_key_value_heads", "3");
        RadBuilder btp4_bad{};
        btp4_bad.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        assert(ricursive_ktq::declare(&btp4_bad, mb.refresh(), &ctp4) != RAD_OK);
    }

    /* 7. step() invalid slot/rank and draft_pass != 0 without drafter guards. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        V3_MAP.clear();
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 64, 0, RAD_BF16);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        RadBatch batch{};
        batch.n_tok = 1;
        batch.draft_pass = 1;
        RadCtx c{};
        c.b = &b;
        c.rank = 0;
        c.world = 1;
        c.slot_base = 0;
        ricursive_ktq::step(&c, &batch);
        assert(!c.step_fail.empty());

        RadCtx cbad{};
        cbad.b = &b;
        cbad.rank = 0;
        cbad.world = 1;
        cbad.slot_base = 99;
        batch.draft_pass = 0;
        ricursive_ktq::step(&cbad, &batch);
        assert(!cbad.step_fail.empty());
    }
}

void test_pp2xtp2_pipeline_stages() {
    std::printf("[TEST] PP2xTP2 pipeline stages (80L 0/2+1/2, DFlash2 packed taps, local valres, "
                "defer_mlp boundary, kDraft=8 note, shape_probe)...\n");
    V3_MAP.clear();
    FORCE_TOK_KTQI = 0;

    struct EnvGuard {
        std::string key;
        bool had = false;
        std::string old;
        explicit EnvGuard(const char* k) : key(k) {
            if (const char* v = std::getenv(k)) {
                had = true;
                old = v;
            }
        }
        ~EnvGuard() {
            if (had) ::setenv(key.c_str(), old.c_str(), 1);
            else ::unsetenv(key.c_str());
        }
        void set(const char* v) { ::setenv(key.c_str(), v, 1); }
        void unset() { ::unsetenv(key.c_str()); }
    };

    EnvGuard g_optin("RADIANCE_KTQ_PP2XTP2");
    EnvGuard g_stage("RADIANCE_PIPE_STAGE");
    EnvGuard g_shm("RADIANCE_PIPE_SHM");
    EnvGuard g_sync("RADIANCE_PIPE_SYNC");
    EnvGuard g_ring("RADIANCE_PIPE_RING");

    const std::string shm_80 = radtest::tmp_path("ricursive_pp80.bin");
    ::unlink(shm_80.c_str());
    g_shm.set(shm_80.c_str());
    g_sync.set("1");
    g_ring.set("4");
    g_optin.unset();

    auto count_issued_op = [](const RadBuilder& b, const RadCtx& c, const char* name) {
        int n = 0;
        for (const auto& is : c.issues) {
            const auto* o = b.op_of(is.op);
            if (o && o->op == name) ++n;
        }
        return n;
    };

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);

    /* 0. Opt-in gate: RADIANCE_PIPE_STAGE without RADIANCE_KTQ_PP2XTP2=1 returns RAD_E_UNSUPPORTED. */
    {
        const int64_t n_layers = 4, E = 256, n_head = 20, n_kv = 2, ff = 512, vocab = 512;
        MetaBuild mb;
        mb.build(n_layers, E, n_head, n_kv, ff, vocab);
        reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);
        g_stage.set("0/2");
        RadBuilder b_ref{};
        RadBuildCtx c_ref = make_ctx(0, 2, 128, 0);
        assert(ricursive_ktq::declare(&b_ref, mb.refresh(), &c_ref) == RAD_E_UNSUPPORTED);
    }
    g_optin.set("1");
#if !KTQ_ENABLE_PP2XTP2
    {
        const int64_t n_layers = 4, E = 256, n_head = 20, n_kv = 2, ff = 512, vocab = 512;
        MetaBuild mb;
        mb.build(n_layers, E, n_head, n_kv, ff, vocab);
        reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);
        g_stage.set("0/2");
        RadBuilder b_off{};
        RadBuildCtx c_off = make_ctx(0, 2, 128, 0);
        assert(ricursive_ktq::declare(&b_off, mb.refresh(), &c_off) == RAD_E_UNSUPPORTED);
    }
    ::unlink(shm_80.c_str());
    return;
#endif

    /* 1. 80-layer Ripple-65B PP2xTP2 (0/2 + 1/2) with DFlash2 taps [1, 20, 39, 58, 77] and max_spec=7. */
    {
        const int64_t n_layers = 80, E = 256, n_head = 20, n_kv = 2, ff = 512, vocab = 512;
        MetaBuild mb;
        mb.build(n_layers, E, n_head, n_kv, ff, vocab);
        add_dflash2_meta(mb, vocab, "1 20 39 58 77");
        mb.set("draft.dflash_config.block_size", "8");
        reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

        /* Stage 0 (0/2, TP2, slots 0..1) */
        g_stage.set("0/2");
        RadBuilder b0_r0{}, b0_r1{};
        RadBuildCtx c0_r0 = make_ctx(0, 2, 128, 7);
        RadBuildCtx c0_r1 = make_ctx(1, 2, 128, 7);
        assert(ricursive_ktq::declare(&b0_r0, mb.refresh(), &c0_r0) == RAD_OK);
        assert(ricursive_ktq::declare(&b0_r1, mb.refresh(), &c0_r1) == RAD_OK);

        const auto& m0 = *ricursive_ktq::g_models[0];
        assert(m0.pipe.pipe_active() && m0.pipe.stage == 0 && m0.pipe.stages == 2);
        assert(m0.pipe.layer_lo == 0 && m0.pipe.layer_hi == 40);
        assert(m0.pipe.is_first_stage() && !m0.pipe.is_last_stage());
        assert(m0.pipe_relay != nullptr);
        assert(m0.n_stage0_taps == 3);
        assert(m0.pipe_pack.total_cols() == 4 * E);
        assert(m0.pipe_pack.row_bytes() == 4 * E * 2);
        assert(!m0.have_df && b0_r0.drafter.kind == 0);
        for (int l = 0; l < 80; ++l) assert(m0.layers[(size_t)l].owned == (l < 40));
        assert(m0.layers[39].mlp.pf_w == 0 && m0.layers[39].mlp.op_pf == 0);
        assert(b0_r0.binds.size() == 40);
        for (const auto& kv : b0_r0.binds) assert(kv.first >= 0 && kv.first < 40);
        assert(rad_fake::find_w(b0_r0, "blk.39.attn_q.weight.record") != nullptr);
        assert(rad_fake::find_w(b0_r0, "blk.40.attn_q.weight.record") == nullptr);
        assert(rad_fake::find_w(b0_r0, "output_norm.weight") == nullptr);
        assert(rad_fake::find_w(b0_r0, "output.weight.record") == nullptr);
        assert(rad_fake::find_b(b0_r0, "logit_input") == nullptr);
        assert(rad_fake::find_b(b0_r0, "dflash_src") == nullptr);
        assert(b0_r0.logits != 0 && rad_fake::find_b(b0_r0, "logits") != nullptr);
        const RecBuf* pp0 = rad_fake::find_b(b0_r0, "pipe_pack");
        assert(pp0 != nullptr && pp0->d.rank == 2 && pp0->d.shape[0] == 128 &&
               pp0->d.shape[1] == 4 * E);
        assert(count_op(b0_r0, "prefetch") == 0); /* all-KTQ Stage 0 skips nontemporal KTQ prefetch */
        assert(count_op(b0_r0, "gather_rows") == 0);
        assert(count_op(b0_r0, "logits_gemm") == 0);
        for (const auto& note : b0_r0.notes)
            assert(note.find("PipeTokens::kDraft") == std::string::npos);

        /* Stage 1 (1/2, TP2, slots 2..3 via slot_base=2) */
        g_stage.set("1/2");
        RadBuilder b1_r0{}, b1_r1{};
        b1_r0.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        b1_r1.encs = b1_r0.encs;
        RadBuildCtx c1_r0 = make_ctx(0, 2, 128, 7);
        RadBuildCtx c1_r1 = make_ctx(1, 2, 128, 7);
        c1_r0.slot_base = 2;
        c1_r1.slot_base = 2;
        assert(ricursive_ktq::declare(&b1_r0, mb.refresh(), &c1_r0) == RAD_OK);
        assert(ricursive_ktq::declare(&b1_r1, mb.refresh(), &c1_r1) == RAD_OK);

        const auto& m1 = *ricursive_ktq::g_models[2];
        assert(m1.pipe.pipe_active() && m1.pipe.stage == 1 && m1.pipe.stages == 2);
        assert(m1.pipe.layer_lo == 40 && m1.pipe.layer_hi == 80);
        assert(!m1.pipe.is_first_stage() && m1.pipe.is_last_stage());
        assert(m1.pipe_relay != nullptr);
        assert(m1.n_stage0_taps == 3);
        assert(m1.pipe_pack.total_cols() == 4 * E);
        assert(m1.pipe_pack.row_bytes() == 4 * E * 2);
        assert(m1.have_df && b1_r0.drafter.kind == RAD_DRAFT_BLOCK);
        assert(m1.op_embed != 0 && m1.op_embed_ar != 0 && m1.op_vr_seed != 0);
        for (int l = 0; l < 80; ++l) assert(m1.layers[(size_t)l].owned == (l >= 40));
        assert(m1.layers[79].mlp.pf_w == 0 && m1.layers[79].mlp.op_pf == 0);
        assert(b1_r0.binds.size() == 45);
        assert(rad_fake::find_w(b1_r0, "token_embd.weight") != nullptr);
        assert(rad_fake::find_w(b1_r0, "blk.39.attn_q.weight.record") == nullptr);
        assert(rad_fake::find_w(b1_r0, "blk.40.attn_q.weight.record") != nullptr);
        assert(rad_fake::find_w(b1_r0, "blk.79.attn_q.weight.record") != nullptr);
        assert(rad_fake::find_w(b1_r0, "output_norm.weight") != nullptr);
        assert(rad_fake::find_w(b1_r0, "output.weight.record") != nullptr);
        assert(rad_fake::find_b(b1_r0, "logit_input") != nullptr);
        const RecBuf* df1 = rad_fake::find_b(b1_r0, "dflash_src");
        const RecBuf* pp1 = rad_fake::find_b(b1_r0, "pipe_pack");
        assert(df1 != nullptr && df1->d.shape[1] == 5 * E);
        assert(pp1 != nullptr && pp1->d.shape[1] == 4 * E);
        for (const auto& note : b1_r0.notes)
            assert(note.find("PipeTokens::kDraft") == std::string::npos);

        /* Run Stage 0 (TP2 rank 0 & 1) -> Stage 1 (TP2 rank 0 & 1) verify + DFlash2 passes. */
        const auto ver0 = rad_fake::kit(b0_r0, { 8 }, {});
        const auto v0_r0 = rad_fake::run_passes(b0_r0, ricursive_ktq::step, { ver0.get() }, 0, 2);
        {
            RadCtx r1{};
            r1.b = &b0_r1; r1.rank = 1; r1.world = 2; r1.slot_base = 0; r1.batch = &ver0->b;
            ricursive_ktq::step(&r1, &ver0->b);
            assert(r1.step_fail.empty());
            assert(report_lint(lint_step(b0_r1, { &r1 })) == 0);
        }
        CHECK_PASSES(b0_r0, v0_r0);
        assert(m0.pipe_relay->pieces == 1ULL);
        assert(ricursive_ktq::g_models[1]->pipe_relay->pieces == 1ULL);

        /* Check Stage 0 issues: embed + embed_ar + vr_seed, 3 tap casts + 1 pack cast into pipe_pack,
         * add before layer 39 tap cast (defer_mlp=false), and 0 gather_rows. */
        assert(count_issued_op(b0_r0, *v0_r0[0], "embed_lookup") == 1);
        assert(count_issued_op(b0_r0, *v0_r0[0], "gather_rows") == 0);
        int s0_pack_casts = 0, s0_tap_casts = 0;
        size_t last_tap_idx = 0;
        for (size_t i = 0; i < v0_r0[0]->issues.size(); ++i) {
            const RecIssue& is = v0_r0[0]->issues[i];
            const auto* o = b0_r0.op_of(is.op);
            if (!o || o->op != "cast" || is.opd.size() < 2) continue;
            if (is.opd[1].kind == RAD_OPK_BUF && is.opd[1].handle == m0.b_pipe_pack) {
                if (is.opd[1].offset == 0) ++s0_pack_casts;
                else {
                    assert(is.opd[1].offset == E || is.opd[1].offset == 2 * E ||
                           is.opd[1].offset == 3 * E);
                    ++s0_tap_casts;
                    last_tap_idx = i;
                }
            }
        }
        assert(s0_tap_casts == 3 && s0_pack_casts == 1);
        assert(last_tap_idx > 0 && b0_r0.op_of(v0_r0[0]->issues[last_tap_idx - 1].op)->op == "add");

        /* Run Stage 1 (rank 0 & 1) consuming the relay piece from Stage 0. */
        const auto ver1 = rad_fake::kit(b1_r0, { 8 }, {});
        const auto cx1 = rad_fake::context_pass(b1_r0, *ver1);
        const auto qp1 = rad_fake::query_pass(b1_r0, 1, 8, 7);
        auto run_s1_rank = [&](RadBuilder& bld, int rank) {
            std::vector<std::unique_ptr<RadCtx>> res;
            for (const auto* k : { ver1.get(), cx1.get(), qp1.get() }) {
                res.push_back(std::make_unique<RadCtx>());
                RadCtx& c = *res.back();
                c.b = &bld;
                c.batch = &k->b;
                c.rank = rank;
                c.world = 2;
                c.slot_base = 2;
                ricursive_ktq::step(&c, &k->b);
            }
            CHECK_PASSES(bld, res);
            return res;
        };
        const auto v1_r0 = run_s1_rank(b1_r0, 0);
        const auto v1_r1 = run_s1_rank(b1_r1, 1);
        (void)v1_r1;

        /* Verify local valres seeding ran BEFORE pipe_consume overwrote b_pipe_pack / b_x. */
        assert(v1_r0[0]->copies.size() == 1);
        assert(v1_r0[0]->copies[0].second == m1.b_pipe_pack);
        assert(v1_r0[0]->copies[0].first == 3); /* 0: embed_lookup, 1: all_reduce, 2: cast(valres_seed) */
        assert(b1_r0.op_of(v1_r0[0]->issues[0].op)->op == "embed_lookup");
        assert(b1_r0.op_of(v1_r0[0]->issues[1].op)->op == "all_reduce");
        assert(b1_r0.op_of(v1_r0[0]->issues[2].op)->op == "cast");
        assert(v1_r0[0]->issues[2].opd[1].handle == m1.b_vr_seed);
        /* Next 4 issues: unpack x (col 0 -> residual) + 3 Stage-0 taps (cols 1..3*E -> dfsrc cols 0..2*E). */
        assert(b1_r0.op_of(v1_r0[0]->issues[3].op)->op == "cast");
        assert(v1_r0[0]->issues[3].opd[0].handle == m1.b_pipe_pack &&
               v1_r0[0]->issues[3].opd[0].offset == 0);
        assert(v1_r0[0]->issues[3].opd[1].handle == m1.b_x);
        for (int t = 0; t < 3; ++t) {
            const RecIssue& ti = v1_r0[0]->issues[(size_t)(4 + t)];
            assert(b1_r0.op_of(ti.op)->op == "cast");
            assert(ti.opd[0].handle == m1.b_pipe_pack && ti.opd[0].offset == (int64_t)(1 + t) * E);
            assert(ti.opd[1].handle == m1.b_dfsrc && ti.opd[1].offset == (int64_t)t * E);
        }
        /* Layer 40 starts with pend=false: at T=8 issue 7 must be rmsnorm (not add_rmsnorm or add). */
        {
            const RecOp* first_l40 = b1_r0.op_of(v1_r0[0]->issues[7].op);
            assert(first_l40 && first_l40->op == "rmsnorm");
        }
        assert(count_issued_op(b1_r0, *v1_r0[0], "gather_rows") == 1);
        assert(count_issued_op(b1_r0, *v1_r0[0], "ktqi_dense") > 0);
    }

    /* 2. Defer-add boundary on untapped layer_hi - 1, and non-DFlash2 Stage 1 (use_valres=1 vs 0). */
    for (int use_vr : { 1, 0 }) {
        const std::string shm_6 = radtest::tmp_path("ricursive_pp6.bin");
        ::unlink(shm_6.c_str());
        g_shm.set(shm_6.c_str());

        MetaBuild mb;
        mb.build(6, 256, 20, 2, 512, 512);
        mb.set("use_valres", use_vr ? "1" : "0");
        reg_ktq_trunk(mb, 6, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        g_stage.set("0/2");
        RadBuilder b0{};
        RadBuildCtx c0 = make_ctx(0, 1, 64, 0);
        assert(ricursive_ktq::declare(&b0, mb.refresh(), &c0) == RAD_OK);
        const auto& m0 = *ricursive_ktq::g_models[0];
        assert(m0.n_stage0_taps == 0 && m0.b_pipe_pack == 0);

        g_stage.set("1/2");
        RadBuilder b1{};
        RadBuildCtx c1 = make_ctx(0, 1, 64, 0);
        c1.slot_base = 1;
        assert(ricursive_ktq::declare(&b1, mb.refresh(), &c1) == RAD_OK);
        const auto& m1 = *ricursive_ktq::g_models[1];
        if (use_vr) {
            assert(rad_fake::find_w(b1, "token_embd.weight") != nullptr);
            assert(m1.op_embed != 0 && m1.op_vr_seed != 0);
        } else {
            assert(rad_fake::find_w(b1, "token_embd.weight") == nullptr);
            assert(m1.op_embed == 0 && m1.op_vr_seed == 0);
        }

        const auto k0 = rad_fake::kit(b0, { 4 }, {});
        const auto v0 = rad_fake::run_passes(b0, ricursive_ktq::step, { k0.get() }, 0, 1);
        CHECK_PASSES(b0, v0);
        /* Stage 0 last owned layer (layer 2) is untapped, yet MUST flush add into residual before relay. */
        assert(!v0[0]->issues.empty());
        assert(b0.op_of(v0[0]->issues.back().op)->op == "add");

        const auto k1 = rad_fake::kit(b1, { 4 }, {});
        RadCtx rc1{};
        rc1.b = &b1; rc1.batch = &k1->b; rc1.rank = 0; rc1.world = 1; rc1.slot_base = 1;
        ricursive_ktq::step(&rc1, &k1->b);
        assert(rc1.step_fail.empty());
        assert(report_lint(lint_step(b1, { &rc1 })) == 0);
        assert(rc1.copies.size() == 1 && rc1.copies[0].second == m1.b_x);
        if (use_vr) {
            assert(rc1.copies[0].first == 2); /* embed_lookup + cast(valres_seed) before pipe_consume */
        } else {
            assert(rc1.copies[0].first == 0); /* pipe_consume directly before layer 3 */
        }
        /* First op of Stage 1 layer 3 at T=4 must be rmsnorm (pend starts false, not add_rmsnorm). */
        const size_t first_l3_idx = rc1.copies[0].first;
        const RecOp* first_l3 = b1.op_of(rc1.issues[first_l3_idx].op);
        assert(first_l3 && first_l3->op == "rmsnorm");

        ricursive_ktq::g_models[0].reset();
        ricursive_ktq::g_models[1].reset();
        ::unlink(shm_6.c_str());
    }

    /* 3. kDraft=8 note (max_spec > 8), range syntax note, shape_probe guard, and PP error refusals. */
    {
        const std::string shm_unused = radtest::tmp_path("ricursive_unused.bin");
        ::unlink(shm_unused.c_str());
        g_shm.set(shm_unused.c_str());

        MetaBuild mb;
        mb.build(80, 256, 20, 2, 512, 512);
        add_dflash2_meta(mb, 512, "1 20 39 58 77");
        reg_ktq_trunk(mb, 80, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        /* max_spec = 31 > 16 (power-of-two block_size = 32) emits PipeTokens::kDraft = 16 note on
         * both Stage 0 and Stage 1; shape_probe = 1 never creates shm file and preserves graph_hash. */
        for (const char* st : { "0/2", "1/2" }) {
            g_stage.set(st);
            RadBuilder bp{};
            bp.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx cp = make_ctx(0, 2, 128, 31);
            cp.shape_probe = 1;
            assert(ricursive_ktq::declare(&bp, mb.refresh(), &cp) == RAD_OK);
            assert(::access(shm_unused.c_str(), F_OK) != 0);
            bool saw_kd = false;
            for (const auto& note : bp.notes) {
                if (note.find("PipeTokens::kDraft = 16") != std::string::npos) saw_kd = true;
            }
            assert(saw_kd);

            RadBuilder bl{};
            bl.encs = bp.encs;
            RadBuildCtx cl = make_ctx(0, 2, 128, 31);
            assert(ricursive_ktq::declare(&bl, mb.refresh(), &cl) == RAD_OK);
            assert(bp.ops.size() == bl.ops.size());
            for (size_t i = 0; i < bp.ops.size(); ++i) {
                assert(bp.ops[i].op == bl.ops[i].op);
                assert(bp.ops[i].resolved == bl.ops[i].resolved);
                assert(bp.ops[i].reads == bl.ops[i].reads);
                assert(bp.ops[i].writes == bl.ops[i].writes);
            }
            assert(bp.bufs.size() == bl.bufs.size());
            for (size_t i = 0; i < bp.bufs.size(); ++i) {
                assert(bp.bufs[i].name == bl.bufs[i].name);
                assert(bp.bufs[i].d.dtype == bl.bufs[i].d.dtype);
                assert(bp.bufs[i].d.rank == bl.bufs[i].d.rank);
                for (uint32_t d = 0; d < bp.bufs[i].d.rank; ++d)
                    assert(bp.bufs[i].d.shape[d] == bl.bufs[i].d.shape[d]);
            }
            assert(bp.weights.size() == bl.weights.size());
            for (size_t i = 0; i < bp.weights.size(); ++i) {
                assert(bp.weights[i].name == bl.weights[i].name);
                assert(bp.weights[i].d.dtype == bl.weights[i].d.dtype);
            }
            assert(bp.kv_groups.size() == bl.kv_groups.size());
            assert(bp.binds == bl.binds);
            assert(bp.logits == bl.logits);
            assert(bp.drafter.kind == bl.drafter.kind);
            ricursive_ktq::g_models[0].reset();
            ::unlink(shm_unused.c_str());
        }

        /* Range syntax emits rad_note. */
        {
            g_stage.set("0:40");
            RadBuilder br{};
            RadBuildCtx cr = make_ctx(0, 2, 128, 7);
            cr.shape_probe = 1;
            assert(ricursive_ktq::declare(&br, mb.refresh(), &cr) == RAD_OK);
            bool saw_rng = false;
            for (const auto& note : br.notes) {
                if (note.find("range syntax") != std::string::npos) saw_rng = true;
            }
            assert(saw_rng);
        }

        /* World > 2, S > 2, and malformed env return expected error codes cleanly. */
        {
            g_stage.set("0/2");
            RadBuilder b4{};
            RadBuildCtx c4 = make_ctx(0, 4, 128, 7);
            c4.shape_probe = 1;
            assert(rad_fake::stderr_of_rc([&] {
                return ricursive_ktq::declare(&b4, mb.refresh(), &c4);
            }) == RAD_E_UNSUPPORTED);
        }
        {
            g_stage.set("0/3");
            RadBuilder b3{};
            RadBuildCtx c3 = make_ctx(0, 2, 128, 7);
            c3.shape_probe = 1;
            assert(rad_fake::stderr_of_rc([&] {
                return ricursive_ktq::declare(&b3, mb.refresh(), &c3);
            }) == RAD_E_UNSUPPORTED);
        }
        {
            g_stage.set("bad");
            RadBuilder bi{};
            RadBuildCtx ci = make_ctx(0, 2, 128, 7);
            ci.shape_probe = 1;
            assert(rad_fake::stderr_of_rc([&] {
                return ricursive_ktq::declare(&bi, mb.refresh(), &ci);
            }) == RAD_E_INVAL);
        }
        ::unlink(shm_unused.c_str());
    }

    for (auto& sl : ricursive_ktq::g_models) sl.reset();
    ::unlink(shm_80.c_str());
}

void test_r16_head_proj_span() {
    std::printf("[TEST] Replicated R16 output.weight decl_ktq_proj_span + all_gather (TP2/TP4)...\n");
    FORCE_TOK_KTQI = 0;
    const int64_t n_layers = 4, E = 512, n_head = 40, n_kv = 4, ff = 1024, vocab = 1024;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true,
                  /*r16_head=*/true);

    for (int world : { 2, 4 }) {
        const int rank = world - 1;
        const int64_t Vr = vocab / world;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, world, 128, 7);
        ctx.max_seqs = 4; /* max_logit_rows = 32 > KTQI_SPAN_MAX_ROWS (16) */
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        const RecBuf* bspan = rad_fake::find_b(b, "logits_span");
        assert(bspan != nullptr && bspan->d.shape[0] == KTQI_SPAN_MAX_ROWS &&
               bspan->d.shape[1] == Vr);
        assert(count_op(b, "all_gather") == 1);

        /* Verify n_out <= 16 (decode T=2 and verify T=16) issues op_logits_span + all_gather,
         * while n_out = 24 (> 16) falls back to whole-vocab op_logits. */
        const auto k_dec = rad_fake::kit(b, { 1, 1 }, {});
        const auto k_ver16 = rad_fake::kit(b, { 8, 8 }, {});
        const auto k_ver24 = rad_fake::kit(b, { 8, 8, 8 }, {});
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step,
                                            { k_dec.get(), k_ver16.get(), k_ver24.get() },
                                            rank, world);
        CHECK_PASSES(b, v);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "all_gather") == 1);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "all_gather") == 1);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[2]), "all_gather") == 0);
    }

    /* Refusing all_gather cleanly disables head_span_rows and uses whole-vocab op_logits. */
    {
        RadBuilder bref{};
        bref.refuse.insert("all_gather");
        RadBuildCtx ctx = make_ctx(0, 2, 128, 7);
        assert(ricursive_ktq::declare(&bref, mb.refresh(), &ctx) == RAD_OK);
        const auto k_dec = rad_fake::kit(bref, { 1, 1 }, {});
        const auto v = rad_fake::run_passes(bref, ricursive_ktq::step, { k_dec.get() }, 0, 2);
        CHECK_PASSES(bref, v);
        assert(rad_fake::count_issued(rad_fake::issued_ops(bref, *v[0]), "all_gather") == 0);
    }
}

void test_int8_records() {
    std::printf("[TEST] Per-tensor stock int8 (i8a8h) records beside ktqi weights (TP1/TP2 + refusals)...\n");
    FORCE_TOK_KTQI = 0;
    const int64_t n_layers = 4, E = 512, n_head = 16, n_kv = 4, ff = 1024, vocab = 1024;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    reg_ktq_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, /*r16_head=*/false);

    /* Layer 0 (no valres): Q/K/V/gate + O + gate_up + down all rotated int8.
     * Layer 1 (valres on): V alone rotated int8 (separate residual input), O + down rotated int8. */
    const char* i8_names[] = {
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
        "blk.0.attn_gate.weight", "blk.0.attn_output.weight",
        "blk.0.ffn_gate_up.weight", "blk.0.ffn_down.weight",
        "blk.1.attn_v.weight", "blk.1.attn_output.weight", "blk.1.ffn_down.weight",
    };
    for (const char* n : i8_names) V3_MAP[n].i8 = 1;

    for (int world : { 1, 2 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, world, 256, 0);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_OK);

        int n_q = 0, n_gq = 0;
        for (const auto& op : b.ops) {
            if (op.op == "had_quant_act_i8g") ++n_q;
            if (op.op == "gemm_nt_q") {
                ++n_gq;
                const RecParam* dt = param_of(op, "dtype");
                assert(dt && dt->sval == "i8a8h");
            }
        }
        /* 8 quantiser groups: L0(q/k/gate, v[valres], o, gu, dn), L1(v[valres], o, dn). */
        assert(n_q == 8 && n_gq == 10);

        const auto k_dec = rad_fake::kit(b, { 1 }, {});
        const auto k_pre = rad_fake::kit(b, {}, { 64 });
        const auto v = rad_fake::run_passes(b, ricursive_ktq::step,
                                            { k_dec.get(), k_pre.get() }, 0, world);
        CHECK_PASSES(b, v);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "had_quant_act_i8g") == 8);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "gemm_nt_q") == 10);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "had_quant_act_i8g") == 8);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "gemm_nt_q") == 10);
    }

    /* Mixed int8 + ktqi inside layer 0 shared-input Q/K/V/gate group -> refused. */
    V3_MAP["blk.0.attn_k.weight"].i8 = 0;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_FORMAT);
    }
    V3_MAP["blk.0.attn_k.weight"].i8 = 1;

    /* Rotated int8 LM head -> refused. */
    V3_MAP["output.weight"].i8 = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0);
        assert(ricursive_ktq::declare(&b, mb.refresh(), &ctx) == RAD_E_FORMAT);
    }
    V3_MAP.clear();
}

}  /* namespace */

int main() {
    test_bf16_declare_and_step();
    test_ktq_v3_aq_and_fuse();
    test_tp1_tp2_tp4_sharding();
    test_dflash2_ricursive();
    test_dflash2_metadata_refusals();
    test_refusals_and_variants();
    test_multi_instance_isolation();
    test_control_vector();
    test_prefetch_beside_and_off();
    test_dflash2_draft_coupling();
    test_m8_hardening_and_edge_cases();
    test_trunk_and_dflash2_fusions_and_fallbacks();
    test_r063_audit_edge_cases();
    test_r063_dflash2_consolidation_and_fusions();
    test_pp2xtp2_pipeline_stages();
    test_r16_head_proj_span();
    test_int8_records();
    assert(radtest::failures().load() == 0);
    std::printf("ricursive_ktq_test: all checks passed\n");
    return 0;
}
