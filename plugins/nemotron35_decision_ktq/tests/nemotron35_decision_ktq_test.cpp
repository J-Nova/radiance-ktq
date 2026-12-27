// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemotron35_decision_ktq_test.cpp -- host unit tests for nemotron35_decision_ktq (Nemotron-3.5-Decision-8B KTQ). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct V3Spec {
    int m = 96; /* 6.0 bpw (96/16) */
    int cb = KTQI_CB_MAD;
    int stacked = 0;
    int64_t rows = 0, cols = 0;
    int i8 = 0;
};

std::unordered_map<std::string, V3Spec> g_v3;
bool g_force_tok_ktqi = false;

int fake_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                         int64_t* shape, uint32_t* rank) {
    (void)b;
    if (!source || !out) return RAD_E_INVAL;
    auto it = g_v3.find(source);
    if (it != g_v3.end()) {
        const V3Spec& s = it->second;
        if (shape) {
            shape[0] = s.rows;
            shape[1] = s.cols;
        }
        if (rank) *rank = 2;
        if (s.i8) {
            rad_enc_clear(out);
            rad_enc_copy_str(out->scheme, "affine");
            rad_enc_copy_str(out->transform, "fwht128");
            rad_enc_add_plane(out, "codes", RAD_I8, 1, 1);
            rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
            return RAD_OK;
        }
        return ktqi_encoding_make(s.m, s.cb, s.stacked, s.rows, s.cols, out);
    }
    if (g_force_tok_ktqi && std::strcmp(source, "token_embd.weight") == 0) {
        if (shape) { shape[0] = 512; shape[1] = 256; }
        if (rank) *rank = 2;
        return ktqi_encoding_make(64, KTQI_CB_MAD, 0, 512, 256, out);
    }
    *out = rad_enc_plain(RAD_BF16);
    return RAD_OK;
}

}  /* namespace */

#define rad_weight_encoding fake_weight_encoding
#include "../nemotron35_decision_ktq.cpp"
#undef rad_weight_encoding

namespace {

using namespace rad_fake;

struct MetaBuild {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    RadModelMeta* finish(int n_layer, const char* quant = "ktq") {
        m.arch_id = "ministral3";
        m.quant = quant;
        m.n_layers = n_layer;
        m.n_embd = 256;
        m.n_head = 4;
        m.n_head_kv = 2;
        m.head_dim = 64;
        m.n_ff = 512;
        m.n_vocab = 512;
        m.n_ctx_train = 262144;
        m.rope_theta = 5000000.0f;
        m.rms_eps = 1e-5f;

        kv("model_type", "ministral3");
        kv("architectures", "NemotronForDecision");
        kv("is_causal", "false");
        kv("hidden_act", "silu");
        kv("sliding_window", "null");
        kv("mask_token_id", "100");
        kv("state_end_token_id", "101");
        kv("rope_parameters.rope_type", "yarn");
        kv("rope_parameters.factor", "16.0");
        kv("rope_parameters.beta_fast", "32.0");
        kv("rope_parameters.beta_slow", "1.0");
        kv("rope_parameters.mscale", "1.0");
        kv("rope_parameters.mscale_all_dim", "1.0");
        kv("rope_parameters.original_max_position_embeddings", "16384");
        kv("rope_parameters.llama_4_scaling_beta", "0.1");

        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

RadBuildCtx make_ctx(int64_t max_tok = 256, int64_t max_ctx = 4096, int64_t max_seqs = 4,
                     int64_t max_out_rows = 0) {
    RadBuildCtx c{};
    c.rank = 0;
    c.world_size = 1;
    c.max_tok = max_tok;
    c.max_ctx = max_ctx;
    c.max_seqs = max_seqs;
    c.max_out_rows = max_out_rows;
    c.kv_dtype = RAD_BF16;
    return c;
}

void register_ktq_trunk(int n_layer, int m_bits, bool ktq_head = false) {
    g_v3.clear();
    g_force_tok_ktqi = false;
    for (int l = 0; l < n_layer; ++l) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "blk.%d.attn_q.weight", l);
        g_v3[buf] = V3Spec{m_bits, KTQI_CB_MAD, 0, 256, 256, 0};
        std::snprintf(buf, sizeof buf, "blk.%d.attn_k.weight", l);
        g_v3[buf] = V3Spec{m_bits, KTQI_CB_MAD, 0, 128, 256, 0};
        std::snprintf(buf, sizeof buf, "blk.%d.attn_v.weight", l);
        g_v3[buf] = V3Spec{m_bits, KTQI_CB_MAD, 0, 128, 256, 0};
        std::snprintf(buf, sizeof buf, "blk.%d.attn_o.weight", l);
        g_v3[buf] = V3Spec{m_bits, KTQI_CB_MAD, 0, 256, 256, 0};
        std::snprintf(buf, sizeof buf, "blk.%d.ffn_gate_up.weight", l);
        g_v3[buf] = V3Spec{m_bits, KTQI_CB_MAD, 1, 1024, 256, 0};
        std::snprintf(buf, sizeof buf, "blk.%d.ffn_down.weight", l);
        g_v3[buf] = V3Spec{m_bits, KTQI_CB_MAD, 0, 256, 512, 0};
    }
    if (ktq_head) g_v3["output.weight"] = V3Spec{96, KTQI_CB_MAD, 0, 512, 256, 0};
}

void stamp_a8g128(MetaBuild& mb, int n_layer) {
    for (int l = 0; l < n_layer; ++l) {
        const char* pats[] = {
            "ktq.act.blk.%d.attn_q.weight",
            "ktq.act.blk.%d.attn_k.weight",
            "ktq.act.blk.%d.attn_v.weight",
            "ktq.act.blk.%d.attn_o.weight",
            "ktq.act.blk.%d.ffn_gate_up.weight",
            "ktq.act.blk.%d.ffn_down.weight",
        };
        for (const char* p : pats) {
            char buf[128];
            std::snprintf(buf, sizeof buf, p, l);
            mb.kv(buf, "a8g128");
        }
    }
}

int count_issued(const RadBuilder& b, const RadCtx* c, const char* op_name) {
    int n = 0;
    for (const auto& is : c->issues) {
        const RecOp* o = b.op_of(is.op);
        if (o && o->op == op_name) ++n;
    }
    return n;
}

void test_decision_bf16_and_ktq_head_and_aq() {
    /* 1. BF16 lm_head + m96 KTQ trunk (f16 activations) + multi-sequence readout at <SPECIAL_100>. */
    {
        register_ktq_trunk(2, 96, /*ktq_head=*/false);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_decision_ktq::g_model[0];
        assert(!m.wt_head.is_ktq);
        assert(m.b_hout != 0 && m.b_logits != 0 && b.logits == m.b_logits && b.pooled == 0);
        assert(b.kv_groups.empty());
        assert(m.aq_buf.buf == 0 && m.aq_buf.buf_f16 != 0 && m.aq_buf.rows_f16 == 256);
        assert(count_op(b, "attn_dense") == 2 && count_op(b, "embed_attn") == 0);
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") == nullptr);

        /* Two sequences in one batch: [0..16) and [16..32), readout at each sequence's last token. */
        std::vector<int32_t> tok(32, 42), pos(32), cu = {0, 16, 32}, oids = {15, 31};
        tok[15] = 100;
        tok[31] = 100;
        for (int i = 0; i < 16; ++i) {
            pos[(size_t)i] = i;
            pos[(size_t)(16 + i)] = i;
        }
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 32;
        bt.n_seq = 2;
        bt.n_out = 2;
        bt.max_q_len = 16;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        bt.out_ids = oids.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty());
        assert(report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "attn_dense") == 2);
        assert(count_issued(b, &rc, "gather_rows") == 1);
        assert(count_issued(b, &rc, "logits_gemm") == 1);
        assert(count_issued(b, &rc, "ktqi_dense") == 12);
    }

    /* 2. KTQ lm_head + --kld-style all-token out_ids + a8g128 AQ above/below 129 rows. */
    {
        register_ktq_trunk(2, 96, /*ktq_head=*/true);
        MetaBuild mb;
        stamp_a8g128(mb, 2);
        RadModelMeta* meta = mb.finish(2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, /*max_out_rows=*/256);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_decision_ktq::g_model[0];
        assert(m.wt_head.is_ktq);
        assert(m.aq_buf.buf != 0 && m.aq_buf.buf_f16 != 0);
        assert(m.aq_buf.rows_f16 == KTQI_AQ_MIN_ROWS - 1);
        assert(m.layers[0].aq_qkv.min_rows == KTQI_AQ_MIN_ROWS);

        /* T=200 (>=129): AQ active, all 200 rows emitted via ktqi_dense head. */
        std::vector<int32_t> tok(200, 7), pos(200), oids(200), cu = {0, 200};
        for (int i = 0; i < 200; ++i) { pos[(size_t)i] = i; oids[(size_t)i] = i; }
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 200;
        bt.n_seq = 1;
        bt.n_out = 200;
        bt.max_q_len = 200;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        bt.out_ids = oids.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "ktqi_actq") == 8);
        assert(count_issued(b, &rc, "silu") == 0);
        assert(count_issued(b, &rc, "ktqi_dense") == 13); /* 12 trunk + 1 head */
        assert(count_issued(b, &rc, "logits_gemm") == 0);
    }

    /* 3. m64 (4.0 bpw <= 5.1) + a8g128: automatic int8_verify fires AQ at T=32. */
    {
        register_ktq_trunk(1, 64, /*ktq_head=*/false);
        MetaBuild mb;
        stamp_a8g128(mb, 1);
        RadModelMeta* meta = mb.finish(1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        assert(nemotron35_decision_ktq::g_model[0].layers[0].aq_qkv.min_rows == KTQI_AQ_I8V_MIN_ROWS);
        assert(nemotron35_decision_ktq::g_model[0].aq_buf.rows_f16 == KTQI_AQ_I8V_MIN_ROWS - 1);

        std::vector<int32_t> tok(32, 1), pos(32), cu = {0, 32}, oids = {31};
        for (int i = 0; i < 32; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 32;
        bt.n_seq = 1;
        bt.n_out = 1;
        bt.max_q_len = 32;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        bt.out_ids = oids.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "ktqi_actq") == 4);
    }

    /* 4. CUB + fp8g128 trunk + CUB readout head: KtqNtPrep & KtqAq(f16) at T<=128, FP8 prefill at T>=129. */
    {
        g_v3.clear();
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            g_v3[p + "attn_q.weight"]      = {96, KTQI_CB_CUB, 0, 256, 256, 0};
            g_v3[p + "attn_k.weight"]      = {96, KTQI_CB_CUB, 0, 128, 256, 0};
            g_v3[p + "attn_v.weight"]      = {96, KTQI_CB_CUB, 0, 128, 256, 0};
            g_v3[p + "attn_o.weight"]      = {96, KTQI_CB_CUB, 0, 256, 256, 0};
            g_v3[p + "ffn_gate_up.weight"] = {88, KTQI_CB_CUB, 1, 1024, 256, 0};
            g_v3[p + "ffn_down.weight"]    = {88, KTQI_CB_CUB, 0, 256, 512, 0};
        }
        g_v3["output.weight"] = {112, KTQI_CB_CUB, 0, 512, 256, 0};
        MetaBuild mb;
        mb.kv("ktq.act.*", "fp8g128");
        RadModelMeta* meta = mb.finish(2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 4);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_decision_ktq::g_model[0];
        assert(m.wt_head.codebook == KTQI_CB_CUB && std::strcmp(m.wt_head.act, "fp8g128") == 0);
        assert(m.aq_buf.rows_f16 == KTQI_FP8_MIN_ROWS - 1);
        assert(find_b(b, "q") == nullptr && find_b(b, "k") == nullptr && find_b(b, "v") == nullptr);
        assert(m.layers[0].op_pack_q == 0 && m.layers[0].op_pack_k == 0);

        for (int T : {64, 200}) {
            std::vector<int32_t> tok((size_t)T, 1), pos((size_t)T), cu = {0, T}, oids = {T - 1};
            tok[(size_t)(T - 1)] = 100;
            for (int i = 0; i < T; ++i) pos[(size_t)i] = i;
            RadBatch bt{};
            bt.phase = RAD_PHASE_PREFILL; bt.n_tok = T; bt.n_seq = 1; bt.n_out = 1; bt.max_q_len = T;
            bt.token_ids = tok.data(); bt.positions = pos.data(); bt.cu_seqlens = cu.data(); bt.out_ids = oids.data();
            RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
            nemotron35_decision_ktq::step(&rc, &bt);
            assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
            assert(count_issued(b, &rc, "ktqi_nt_prep") == (T <= 128 ? 4 : 0));
            assert(count_issued(b, &rc, "ktqi_actq") == (T <= 128 ? 2 : 0));
            assert(count_issued(b, &rc, "ktqi_dense") == 13);
        }
    }
}

void test_per_tensor_int8_and_refusals() {
    /* 1. Per-tensor stock rotated INT8 (i8a8h) mixed with KTQ trunk projections. */
    {
        register_ktq_trunk(2, 96, /*ktq_head=*/false);
        g_v3["blk.0.attn_q.weight"].i8 = 1;
        g_v3["blk.0.attn_k.weight"].i8 = 1;
        g_v3["blk.0.attn_v.weight"].i8 = 1;
        g_v3["blk.1.ffn_down.weight"].i8 = 1;

        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_decision_ktq::g_model[0];
        assert(m.layers[0].wt_q.is_i8 && m.layers[0].wt_k.is_i8 && m.layers[0].wt_v.is_i8);
        assert(m.layers[0].i8_qkv.op_q != 0 && m.layers[1].i8_down.op_q != 0);

        std::vector<int32_t> tok(16, 1), pos(16), cu = {0, 16}, oids = {15};
        for (int i = 0; i < 16; ++i) pos[(size_t)i] = i;
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 16; bt.n_seq = 1; bt.n_out = 1; bt.max_q_len = 16;
        bt.token_ids = tok.data(); bt.positions = pos.data();
        bt.cu_seqlens = cu.data(); bt.out_ids = oids.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "had_quant_act_i8g") == 2);
        assert(count_issued(b, &rc, "gemm_nt_q") == 4);
        assert(count_issued(b, &rc, "ktqi_dense") == 8);
    }

    /* 2. Mixed QKV group (Q=i8, K/V=ktqi) must fail with RAD_E_FORMAT. */
    {
        register_ktq_trunk(1, 96);
        g_v3["blk.0.attn_q.weight"].i8 = 1;
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_E_FORMAT);
    }

    /* 3. i8 output.weight must fail with RAD_E_FORMAT. */
    {
        register_ktq_trunk(1, 96);
        g_v3["output.weight"] = V3Spec{96, KTQI_CB_MAD, 0, 512, 256, 1};
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_E_FORMAT);
    }

    /* 4. Non-BF16 token_embd must be rejected. */
    {
        register_ktq_trunk(1, 96);
        g_force_tok_ktqi = true;
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_E_UNSUPPORTED);
        g_force_tok_ktqi = false;
    }

    /* 5. Shape probe must not overwrite live slot 0. */
    {
        register_ktq_trunk(2, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);

        RadBuilder bp{};
        RadBuildCtx cp = make_ctx(64, 1024, 2, 0);
        cp.shape_probe = 1;
        assert(nemotron35_decision_ktq::declare(&bp, meta, &cp) == RAD_OK);
        assert(nemotron35_decision_ktq::g_model[0].g.max_tok == 256);
    }

    /* 6. Declare-time refusals: TP>1, drafting, audio, max_ctx>32768, causal=true, wrong arch. */
    {
        register_ktq_trunk(1, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1);

        RadBuilder b1{};
        RadBuildCtx c1 = make_ctx();
        c1.world_size = 2;
        assert(nemotron35_decision_ktq::declare(&b1, meta, &c1) == RAD_E_UNSUPPORTED);

        RadBuilder b2{};
        RadBuildCtx c2 = make_ctx();
        c2.max_spec = 4;
        assert(nemotron35_decision_ktq::declare(&b2, meta, &c2) == RAD_E_UNSUPPORTED);

        RadBuilder b3{};
        RadBuildCtx c3 = make_ctx(256, 65536, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b3, meta, &c3) == RAD_E_INVAL);

        RadBuilder b4{};
        RadBuildCtx c4 = make_ctx();
        c4.max_enc_patches = 64;
        assert(nemotron35_decision_ktq::declare(&b4, meta, &c4) == RAD_E_UNSUPPORTED);

        MetaBuild mb_causal;
        mb_causal.kv("is_causal", "true");
        RadModelMeta* m_causal = mb_causal.finish(1);
        /* Overwrite earlier is_causal by placing true last via a fresh minimal pack. */
        RadModelMeta mc = *m_causal;
        std::vector<const char*> kk, vv;
        for (int i = 0; i < m_causal->n_kv; ++i) {
            kk.push_back(m_causal->kv_key[i]);
            vv.push_back(std::strcmp(m_causal->kv_key[i], "is_causal") == 0 ? "true" : m_causal->kv_val[i]);
        }
        mc.kv_key = kk.data();
        mc.kv_val = vv.data();
        RadBuilder b5{};
        RadBuildCtx c5 = make_ctx();
        assert(nemotron35_decision_ktq::declare(&b5, &mc, &c5) == RAD_E_UNSUPPORTED);
    }

    /* 7. Step-time refusals: decode phase and chunked prefill (pos[0] != 0). */
    {
        register_ktq_trunk(1, 96);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(256, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);

        std::vector<int32_t> tok(4, 1), pos = {0, 1, 2, 3}, cu = {0, 4}, oids = {3};
        RadBatch bt{};
        bt.phase = RAD_PHASE_DECODE;
        bt.n_tok = 4; bt.n_seq = 1; bt.n_out = 1; bt.max_q_len = 4;
        bt.token_ids = tok.data(); bt.positions = pos.data();
        bt.cu_seqlens = cu.data(); bt.out_ids = oids.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(!rc.step_fail.empty());

        bt.phase = RAD_PHASE_PREFILL;
        bt.max_ctx_len = 16; /* chunked prefill continuation (host-readable bound) */
        RadCtx rc2{}; rc2.b = &b; rc2.world = 1; rc2.batch = &bt;
        nemotron35_decision_ktq::step(&rc2, &bt);
        assert(!rc2.step_fail.empty());

        bt.max_ctx_len = 0;
        pos = {16, 17, 18, 19};
        bt.positions_h = pos.data(); /* host mirror rejects non-zero start */
        RadCtx rc3{}; rc3.b = &b; rc3.world = 1; rc3.batch = &bt;
        nemotron35_decision_ktq::step(&rc3, &bt);
        assert(!rc3.step_fail.empty());

        /* 8. Device-pointer safety: step() must never dereference GPU-only pointers on CPU. */
        RadBatch bt_dev{};
        bt_dev.phase = RAD_PHASE_PREFILL;
        bt_dev.n_tok = 4; bt_dev.n_seq = 1; bt_dev.n_out = 1;
        bt_dev.max_q_len = 4; bt_dev.max_ctx_len = 0;
        bt_dev.token_ids = reinterpret_cast<const int32_t*>(uintptr_t{0xdeadbeef0000ULL});
        bt_dev.positions = reinterpret_cast<const int32_t*>(uintptr_t{0xdeadbeef1000ULL});
        bt_dev.cu_seqlens = reinterpret_cast<const int32_t*>(uintptr_t{0xdeadbeef2000ULL});
        bt_dev.out_ids = reinterpret_cast<const int32_t*>(uintptr_t{0xdeadbeef3000ULL});
        bt_dev.positions_h = nullptr;
        RadCtx rc_dev{}; rc_dev.b = &b; rc_dev.world = 1; rc_dev.batch = &bt_dev;
        nemotron35_decision_ktq::step(&rc_dev, &bt_dev);
        assert(rc_dev.step_fail.empty() && report_lint(lint_step(b, {&rc_dev})) == 0);
    }
}

void test_ffn_chunk_and_options() {
    assert(nemotron35_decision_ktq::option_count() == 1);
    const RadOptionSpec* opt = nemotron35_decision_ktq::option_at(0);
    assert(opt != nullptr && opt->key && std::strcmp(opt->key, "ffn-chunk") == 0);
    assert(opt->type == RAD_OPT_INT && opt->deflt && std::strcmp(opt->deflt, "8192") == 0);
    assert(nemotron35_decision_ktq::option_at(-1) == nullptr);
    assert(nemotron35_decision_ktq::option_at(1) == nullptr);

    /* 1. Default (8192), 0 (whole step), and < 0 refusal. */
    register_ktq_trunk(1, 96, /*ktq_head=*/false);
    {
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(1);
        RadBuildCtx ctx = make_ctx(10000, 16384, 4, 0);

        RadBuilder b_def{};
        assert(nemotron35_decision_ktq::declare(&b_def, meta, &ctx) == RAD_OK);
        assert(nemotron35_decision_ktq::g_model[0].ffn_rows == 8192);
        assert(find_b(b_def, "gate_up")->d.shape[0] == 8192);
        assert(find_b(b_def, "ff")->d.shape[0] == 8192);

        RadParam p_zero = RAD_INT("ffn-chunk", 0);
        meta->options = &p_zero;
        meta->n_options = 1;
        RadBuilder b_zero{};
        assert(nemotron35_decision_ktq::declare(&b_zero, meta, &ctx) == RAD_OK);
        assert(nemotron35_decision_ktq::g_model[0].ffn_rows == 10000);
        assert(find_b(b_zero, "gate_up")->d.shape[0] == 10000);
        assert(find_b(b_zero, "ff")->d.shape[0] == 10000);

        RadParam p_bad = RAD_INT("ffn-chunk", -1);
        meta->options = &p_bad;
        meta->n_options = 1;
        RadBuilder b_bad{};
        assert(stderr_of_rc([&] {
                   return nemotron35_decision_ktq::declare(&b_bad, meta, &ctx);
               }) == RAD_E_INVAL);
    }

    /* 2. ffn-chunk=2 multi-chunk execution at T=5 (chunks 2, 2, 1) + decision logits readout. */
    {
        register_ktq_trunk(2, 96, /*ktq_head=*/true);
        MetaBuild mb;
        RadModelMeta* meta = mb.finish(2);
        RadParam p_chunk = RAD_INT("ffn-chunk", 2);
        meta->options = &p_chunk;
        meta->n_options = 1;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(16, 4096, 4, 2);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_decision_ktq::g_model[0];
        assert(m.ffn_rows == 2 && m.aq_buf.rows_f16 == 2);

        std::vector<int32_t> tok = {10, 20, 30, 40, 100}, pos = {0, 1, 2, 3, 4}, cu = {0, 5}, oids = {4};
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5;
        bt.n_seq = 1;
        bt.n_out = 1;
        bt.max_q_len = 5;
        bt.token_ids = tok.data();
        bt.positions = pos.data();
        bt.cu_seqlens = cu.data();
        bt.out_ids = oids.data();
        RadCtx rc{};
        rc.b = &b;
        rc.world = 1;
        rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "attn_dense") == 2);
        assert(count_issued(b, &rc, "ktqi_actq") == 6);
        assert(count_issued(b, &rc, "silu") == 0);
        assert(count_issued(b, &rc, "ktqi_dense") == 21); /* 20 trunk + 1 head */
    }

    /* 3. All-i8a8h FFN sets aq_buf.rows_f16 == 0 and runs ffn-chunk=2 cleanly. */
    {
        register_ktq_trunk(2, 96, /*ktq_head=*/false);
        for (int l = 0; l < 2; ++l) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "blk.%d.ffn_gate_up.weight", l);
            g_v3[buf].i8 = 1;
            std::snprintf(buf, sizeof buf, "blk.%d.ffn_down.weight", l);
            g_v3[buf].i8 = 1;
        }
        MetaBuild mb;
        mb.kv("ffn-chunk", "2");
        RadModelMeta* meta = mb.finish(2);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(16, 4096, 4, 0);
        assert(nemotron35_decision_ktq::declare(&b, meta, &ctx) == RAD_OK);
        const auto& m = nemotron35_decision_ktq::g_model[0];
        assert(m.aq_buf.rows_f16 == 0 && m.aq_buf.buf_f16 == 0);

        std::vector<int32_t> tok(5, 1), pos = {0, 1, 2, 3, 4}, cu = {0, 5}, oids = {4};
        RadBatch bt{};
        bt.phase = RAD_PHASE_PREFILL;
        bt.n_tok = 5; bt.n_seq = 1; bt.n_out = 1; bt.max_q_len = 5;
        bt.token_ids = tok.data(); bt.positions = pos.data();
        bt.cu_seqlens = cu.data(); bt.out_ids = oids.data();
        RadCtx rc{}; rc.b = &b; rc.world = 1; rc.batch = &bt;
        nemotron35_decision_ktq::step(&rc, &bt);
        assert(rc.step_fail.empty() && report_lint(lint_step(b, {&rc})) == 0);
        assert(count_issued(b, &rc, "had_quant_act_i8g") == 12);
        assert(count_issued(b, &rc, "gemm_nt_q") == 12);
        assert(count_issued(b, &rc, "ktqi_dense") == 8);
    }
    g_v3.clear();
}

}  /* namespace */

int main() {
    test_decision_bf16_and_ktq_head_and_aq();
    test_per_tensor_int8_and_refusals();
    test_ffn_chunk_and_options();
    std::printf("nemotron35_decision_ktq_test: all checks passed\n");
    return 0;
}
