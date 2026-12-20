// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* deepseek41_ktq_test.cpp -- synthetic world=8 host unit test for deepseek41_ktq (ABI 52):
 * verifies probe(), declare(), and step() with 4-class _mod4 KTQ ETP, native mxfp4a8 DSpark,
 * L.e_gather RAD_RANGE arena-lending declaration, IQR dense GEMM, and RAD_OP_OPT fallback. */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../deepseek41_ktq.cpp"

namespace {

constexpr int64_t kLayers   = 2;
constexpr int64_t kEmbd     = 512;
constexpr int64_t kHeads    = 8;
constexpr int64_t kHeadDim  = 128;
constexpr int64_t kRope     = 64;
constexpr int64_t kQLora    = 128;
constexpr int64_t kOGroups  = 4;
constexpr int64_t kORank    = 128;
constexpr int64_t kExperts  = 16;     /* divisible by 4 for _mod4 ETP */
constexpr int64_t kTopK     = 2;
constexpr int64_t kFFExp    = 1280;  /* 10 blocks of 128 across world=8 -> non-uniform 128/256 slices */
constexpr int64_t kVocab    = 256;

struct MetaPack {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) {
                vals[i] = v;
                return;
            }
        }
        keys.push_back(k);
        vals.push_back(v);
    }

    const RadModelMeta* build() {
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

static MetaPack make_meta(bool with_dspark) {
    MetaPack p;
    p.m.arch_id         = "deepseek41";
    p.m.name            = "deepseek41-ktq-unit";
    p.m.quant           = "ktq";
    p.m.n_layers        = kLayers;
    p.m.n_embd          = kEmbd;
    p.m.n_head          = kHeads;
    p.m.n_head_kv       = 1;
    p.m.head_dim        = kHeadDim;
    p.m.n_vocab         = kVocab;
    p.m.n_ctx_train     = 4096;
    p.m.n_expert        = kExperts;
    p.m.n_expert_used   = kTopK;
    p.m.n_expert_shared = 1;
    p.m.rms_eps         = 1e-6f;
    p.m.rope_theta      = 10000.0f;
    p.m.rope_scale      = 1.0f;

    p.kv("deepseek41.block_count", std::to_string(kLayers));
    p.kv("deepseek41.embedding_length", std::to_string(kEmbd));
    p.kv("deepseek41.attention.head_count", std::to_string(kHeads));
    p.kv("deepseek41.attention.key_length", std::to_string(kHeadDim));
    p.kv("deepseek41.rope.dimension_count", std::to_string(kRope));
    p.kv("deepseek41.attention.q_lora_rank", std::to_string(kQLora));
    p.kv("deepseek41.attention.output_group_count", std::to_string(kOGroups));
    p.kv("deepseek41.attention.output_lora_rank", std::to_string(kORank));
    p.kv("deepseek41.attention.sliding_window", "64");
    p.kv("deepseek41.expert_count", std::to_string(kExperts));
    p.kv("deepseek41.expert_used_count", std::to_string(kTopK));
    p.kv("deepseek41.expert_feed_forward_length", std::to_string(kFFExp));
    p.kv("deepseek41.expert_weights_scale", "1.0");
    p.kv("deepseek41.expert_weights_norm", "1");
    p.kv("deepseek41.swiglu_clamp_exp", "10.0");
    p.kv("deepseek41.hyper_connection.count", "2");
    p.kv("deepseek41.hyper_connection.sinkhorn_iterations", "5");
    p.kv("deepseek41.hyper_connection.epsilon", "1e-6");
    p.kv("deepseek41.attention.indexer.head_count", "4");
    p.kv("deepseek41.attention.indexer.key_length", "64");
    p.kv("deepseek41.attention.indexer.top_k", "32");
    p.kv("deepseek41.attention.indexer.candidate_source_layer", "-1");
    p.kv("deepseek41.attention.indexer.candidate_top_k_blocks", "0");
    p.kv("deepseek41.attention.indexer.candidate_block_size", "0");
    p.kv("deepseek41.attention.compress_rope_freq_base", "10000.0");
    p.kv("deepseek41.attention.compress_ratios", "0,0");
    p.kv("deepseek41.ple.layers", "1");
    p.kv("deepseek41.ple.ngram_size", "2");
    p.kv("deepseek41.ple.heads_per_ngram", "2");
    p.kv("deepseek41.embedding_length_per_layer_input", "128");
    p.kv("deepseek41.ple.head_vocab_sizes", "64,64");
    p.kv("deepseek41.engram.pad_token_id", "0");

    if (with_dspark) {
        p.kv("deepseek41.nextn_predict_layers", "1");
        p.kv("deepseek41.dspark.block_size", "5");
        p.kv("deepseek41.dspark.noise_token_id", "2");
        p.kv("deepseek41.dspark.target_layers", "0,1");
        p.kv("deepseek41.dspark.markov_rank", "32");
        p.kv("deepseek41.dspark.expert_count", std::to_string(kExperts));
        p.kv("deepseek41.dspark.expert_used_count", std::to_string(kTopK));
    }
    return p;
}

static bool has_op(const RadBuilder& b, const char* name) {
    for (const auto& o : b.ops)
        if (o.op == name) return true;
    return false;
}

static void test_probe() {
    MetaPack mp = make_meta(true);
    const RadModelMeta* meta = mp.build();
    RadArchProbe p{};
    assert(deepseek41::probe(meta, &p) == RAD_OK);
    assert(p.shape_probe_ok == 1);
    assert(p.chain_pays == RAD_CHAIN_ALWAYS);
    assert(p.draft_depth == 5);
    std::printf("  -> probe() OK (shape_probe_ok=1, chain_pays=%d, draft_depth=%d)\n",
                p.chain_pays, p.draft_depth);
}

static void test_tp8_mod4_etp_and_dspark() {
    setenv("RADIANCE_DS41_ETP", "1", 1);
    setenv("RADIANCE_DS41_ENGRAM_SPLIT", "1", 1);
    setenv("RADIANCE_DS41_E2", "1", 1);
    setenv("RADIANCE_DS41_ROUTER1", "1", 1);

    MetaPack mp = make_meta(true);
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding q8_0  = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);

    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder fb{};
        fb.encs.push_back({ "blk.0.ffn_gate_up_exps.", ktq_gu });
        fb.encs.push_back({ "blk.0.ffn_down_exps.",    ktq_dn });
        fb.encs.push_back({ "blk.1.ffn_gate_up_exps.", ktq_gu });
        fb.encs.push_back({ "blk.1.ffn_down_exps.",    ktq_dn });
        /* Engram KV projection on layer 1: q8_0 enables RADIANCE_DS41_E2 row split. */
        fb.encs.push_back({ "blk.1.engram_kv.weight",  q8_0 });
        /* DSpark layer (blk.2): OCP MXFP4 routed experts -> native mxfp4a8 path. */
        fb.encs.push_back({ "blk.2.ffn_gate_up_exps.", mxfp4 });
        fb.encs.push_back({ "blk.2.ffn_down_exps.",    mxfp4 });

        /* Force optional custom fusions to be refused -> verify RAD_OP_OPT fallback leaves 0 required failures. */
        fb.refuse = {
            "ar_mhc_post_collapse_rmsnorm",
            "ar_gather_mhc_post_collapse_rmsnorm",
            "router_scored_topk_scatter",
            "gemm_nt_ggml_pair",
            "rmsnorm_rope_roundtrip_kv_store",
            "attn_sparse_sink_rope_roundtrip",
        };

        RadBuildCtx bctx{};
        bctx.rank = rank;
        bctx.world_size = 8;
        bctx.max_tok = 32;
        bctx.max_seqs = 4;
        bctx.max_ctx = 256;
        bctx.max_spec = 5;

        const int rc = deepseek41::declare(&fb, meta, &bctx);
        assert(rc == RAD_OK);
        assert(has_op(fb, KTQI_OP_MOE_GU4));
        assert(has_op(fb, KTQI_OP_MOE_DN4));
        assert(has_op(fb, "quant_act_fp8"));

        /* Verify every optional fusion attempt used rad_decl_op_optional. */
        for (const auto& o : fb.ops) {
            if (fb.refuse.count(o.op)) {
                assert(o.optional);
                assert(!o.resolved);
            }
        }

        /* Verify L.e_gather uses RAD_RANGE on M for arena-lending compatibility. */
        bool found_egather_range = false;
        for (const auto& o : fb.ops) {
            if (o.op == "all_gather") {
                for (const auto& rp : o.p) {
                    if (rp.key == "numel" && rp.kind == RAD_P_RANGE) found_egather_range = true;
                }
            }
        }
        assert(found_egather_range);

        /* Exercise prefill (T=8), decode (T=1), verify (T=6), and DSpark draft pass (T=5). */
        RadCtx fc{};
        fc.b = &fb;
        fc.rank = rank;
        fc.world = 8;

        int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        int32_t pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t seq[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        int32_t out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t cu[2] = { 0, 8 };
        int32_t q_len[1] = { 8 };
        int32_t ctx_len[1] = { 8 };
        int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t bt[4] = { 0, 1, 2, 3 };
        int32_t st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
        for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
            kvs[i].group = (rad_kvgroup)(i + 1);
            kvs[i].slot_mapping = slots;
            kvs[i].block_table = bt;
            kvs[i].block_table_pitch = 4;
            kvs[i].seqused = ctx_len;
            kvs[i].state_index = st_idx;
            kvs[i].state_index_pitch = 1;
            kvs[i].block_size = 16;
            kvs[i].max_blocks = 4;
        }

        RadBatch b{};
        b.n_seq = 1;
        b.token_ids = tok;
        b.positions = pos;
        b.seq_ids = seq;
        b.cu_seqlens = cu;
        b.q_lens = q_len;
        b.ctx_lens = ctx_len;
        b.max_ctx_len = 8;
        b.out_ids = out_ids;
        b.n_kv_groups = (int)kvs.size();
        b.kv = kvs.data();

        b.n_tok = 8; b.max_q_len = 8; b.n_out = 1; b.phase = RAD_PHASE_PREFILL; b.draft_pass = 0;
        deepseek41::step(&fc, &b);
        assert(!fc.issues.empty());
        assert(fc.step_fail.empty());

        fc.issues.clear();
        cu[1] = 1; q_len[0] = 1; b.n_tok = 1; b.max_q_len = 1; b.n_out = 1;
        b.phase = RAD_PHASE_DECODE; b.draft_pass = 0;
        deepseek41::step(&fc, &b);
        assert(!fc.issues.empty());
        assert(fc.step_fail.empty());

        fc.issues.clear();
        cu[1] = 6; q_len[0] = 6; b.n_tok = 6; b.max_q_len = 6; b.n_out = 6;
        b.phase = RAD_PHASE_DECODE; b.draft_pass = 0;
        deepseek41::step(&fc, &b);
        assert(!fc.issues.empty());
        assert(fc.step_fail.empty());

        fc.issues.clear();
        cu[1] = 5; q_len[0] = 5; b.n_tok = 5; b.max_q_len = 5; b.n_out = 5;
        b.phase = RAD_PHASE_DECODE; b.draft_pass = 1;
        deepseek41::step(&fc, &b);
        assert(!fc.issues.empty());
        assert(fc.step_fail.empty());
    }
    std::printf("  -> world=8 _mod4 ETP + DSpark mxfp4a8 + RAD_OP_OPT + L.e_gather RAD_RANGE OK\n");
}

static void test_multi_instance_trims_pcn3_and_draft_head_off() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");

    /* TP3 exact wire with slot_base = 8 and --spec-ngram (max_spec = 5, draft_head_off = 1):
     * - models[0] from the earlier TP8 declare stays intact (multi-instance slot_base + rank);
     * - DSpark stays off the card (drafter.kind == RAD_DRAFT_NONE) while verify T=6 runs cleanly;
     * - step_trims (kTrimRouteTable | kTrimOnes) and 3-rank ar_mhc_post_collapse_rmsnorm are on
     *   by default. */
    const deepseek41::Model* prev_slot0 = deepseek41::models[0].get();
    assert(prev_slot0 != nullptr);

    MetaPack mp = make_meta(true);
    mp.m.n_expert = 12;
    mp.kv("deepseek41.expert_count", "12");
    mp.kv("deepseek41.expert_feed_forward_length", "1536");
    mp.kv("deepseek41.dspark.expert_count", "12");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu3{}, ktq_dn3{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * 1536, kEmbd, &ktq_gu3) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, 1536, &ktq_dn3) == RAD_OK);

    RadBuilder fb{};
    fb.encs = {
        { "blk.0.ffn_gate_up_exps.", ktq_gu3 },
        { "blk.0.ffn_down_exps.",    ktq_dn3 },
        { "blk.1.ffn_gate_up_exps.", ktq_gu3 },
        { "blk.1.ffn_down_exps.",    ktq_dn3 },
    };
    RadBuildCtx bctx{};
    bctx.slot_base = 8;
    bctx.rank = 0;
    bctx.world_size = 3;
    bctx.max_tok = 32;
    bctx.max_seqs = 4;
    bctx.max_ctx = 256;
    bctx.max_spec = 5;
    bctx.draft_head_off = 1;

    assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
    assert(deepseek41::models[0].get() == prev_slot0);
    assert(deepseek41::models[8] != nullptr);
    assert(fb.drafter.kind == RAD_DRAFT_NONE);
    assert(deepseek41::models[8]->trim == (deepseek41::kTrimRouteTable | deepseek41::kTrimOnes));
    assert(deepseek41::models[8]->shared_one != 0);
    assert(deepseek41::models[8]->mw.ecnt_pitch > 0);
    assert(has_op(fb, "ar_mhc_post_collapse_rmsnorm"));

    /* shape_probe = 1 at slot_base = 8 reads models[8] and cleans up probe_model via RAII. */
    RadBuilder pb{};
    pb.encs = fb.encs;
    RadBuildCtx pctx = bctx;
    pctx.shape_probe = 1;
    pctx.max_tok = 16;
    assert(deepseek41::declare(&pb, meta, &pctx) == RAD_OK);
    assert(deepseek41::probe_model == nullptr);

    RadCtx fc{};
    fc.b = &fb;
    fc.slot_base = 8;
    fc.rank = 0;
    fc.world = 3;

    int32_t tok[6] = { 1, 2, 3, 4, 5, 6 };
    int32_t pos[6] = { 0, 1, 2, 3, 4, 5 };
    int32_t seq[6] = { 0, 0, 0, 0, 0, 0 };
    int32_t out_ids[6] = { 0, 1, 2, 3, 4, 5 };
    int32_t cu[2] = { 0, 6 };
    int32_t q_len[1] = { 6 };
    int32_t ctx_len[1] = { 6 };
    int32_t slots[6] = { 0, 1, 2, 3, 4, 5 };
    int32_t bt[4] = { 0, 1, 2, 3 };
    int32_t st_idx[1] = { 0 };
    std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
    for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
        kvs[i].group = (rad_kvgroup)(i + 1);
        kvs[i].slot_mapping = slots;
        kvs[i].block_table = bt;
        kvs[i].block_table_pitch = 4;
        kvs[i].seqused = ctx_len;
        kvs[i].state_index = st_idx;
        kvs[i].state_index_pitch = 1;
        kvs[i].block_size = 16;
        kvs[i].max_blocks = 4;
    }

    RadBatch b{};
    b.n_seq = 1;
    b.n_tok = 6;
    b.max_q_len = 6;
    b.max_ctx_len = 6;
    b.n_out = 6;
    b.phase = RAD_PHASE_DECODE;
    b.token_ids = tok;
    b.positions = pos;
    b.seq_ids = seq;
    b.cu_seqlens = cu;
    b.q_lens = q_len;
    b.ctx_lens = ctx_len;
    b.out_ids = out_ids;
    b.n_kv_groups = (int)kvs.size();
    b.kv = kvs.data();

    deepseek41::step(&fc, &b);
    assert(!fc.issues.empty());
    assert(fc.step_fail.empty());
    std::printf("  -> multi-instance slot_base + draft_head_off + default trims + TP3 ar_pcn3 OK\n");
}

static void test_mixed_trunk_ktq_mxfp4_and_tp8_allgather_f32() {
    setenv("RADIANCE_DS41_ETP", "0", 1);
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");

    MetaPack mp = make_meta(false);
    /* Enable CSA2 indexer compression with aw == world == 8 so L.i_sel_g all_gather is declared. */
    mp.kv("deepseek41.attention.output_group_count", "8");
    mp.kv("deepseek41.attention.compress_ratios", "2,2");
    mp.kv("deepseek41.attention.kv_source_layers", "0,0");
    mp.kv("deepseek41.attention.indexer.source_layers", "0,0");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* Mixed trunk container: layer 0 in KTQ trellis, layer 1 in native OCP MXFP4. */
    RadBuilder fb{};
    fb.encs = {
        { "blk.0.ffn_gate_up_exps.", ktq_gu },
        { "blk.0.ffn_down_exps.",    ktq_dn },
        { "blk.1.ffn_gate_up_exps.", mxfp4 },
        { "blk.1.ffn_down_exps.",    mxfp4 },
    };

    RadBuildCtx bctx{};
    bctx.slot_base = 16;
    bctx.rank = 0;
    bctx.world_size = 8;
    bctx.max_tok = 32;
    bctx.max_seqs = 4;
    bctx.max_ctx = 256;
    bctx.max_spec = 0;

    assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
    const deepseek41::Model* m = deepseek41::models[16].get();
    assert(m != nullptr);
    assert(m->layers.size() == 2);
    assert(m->layers[0].moe.c.expert_ktqi == 1);
    assert(m->layers[0].moe.c.expert_mx == 0);
    assert(m->layers[0].norm_fq == 0);
    assert(m->layers[1].moe.c.expert_ktqi == 0);
    assert(m->layers[1].moe.c.expert_mx == 1);
    assert(m->layers[1].norm_fq != 0);

    /* Verify TP8 indexer all_gather never uses i32 (stock libr4d rejects i32 at world=8). */
    bool found_f32_gather = false;
    for (const auto& o : fb.ops) {
        if (o.op != "all_gather") continue;
        for (const auto& rp : o.p) {
            if (rp.key == "dtype" && rp.kind == RAD_P_STR) {
                assert(rp.sval != "i32");
                if (rp.sval == "f32") found_f32_gather = true;
            }
        }
    }
    assert(found_f32_gather);

    RadCtx fc{};
    fc.b = &fb;
    fc.slot_base = 16;
    fc.rank = 0;
    fc.world = 8;

    int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    int32_t pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t seq[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    int32_t out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t cu[2] = { 0, 8 };
    int32_t q_len[1] = { 8 };
    int32_t ctx_len[1] = { 8 };
    int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t bt[4] = { 0, 1, 2, 3 };
    int32_t st_idx[1] = { 0 };
    std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
    for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
        kvs[i].group = (rad_kvgroup)(i + 1);
        kvs[i].slot_mapping = slots;
        kvs[i].block_table = bt;
        kvs[i].block_table_pitch = 4;
        kvs[i].seqused = ctx_len;
        kvs[i].state_index = st_idx;
        kvs[i].state_index_pitch = 1;
        kvs[i].block_size = 16;
        kvs[i].max_blocks = 4;
    }

    RadBatch b{};
    b.n_seq = 1;
    b.n_tok = 8;
    b.max_q_len = 8;
    b.max_ctx_len = 8;
    b.n_out = 1;
    b.phase = RAD_PHASE_PREFILL;
    b.token_ids = tok;
    b.positions = pos;
    b.seq_ids = seq;
    b.cu_seqlens = cu;
    b.q_lens = q_len;
    b.ctx_lens = ctx_len;
    b.out_ids = out_ids;
    b.n_kv_groups = (int)kvs.size();
    b.kv = kvs.data();

    deepseek41::step(&fc, &b);
    assert(!fc.issues.empty());
    assert(fc.step_fail.empty());

    fc.issues.clear();
    cu[1] = 1; q_len[0] = 1; b.n_tok = 1; b.max_q_len = 1; b.phase = RAD_PHASE_DECODE;
    deepseek41::step(&fc, &b);
    assert(!fc.issues.empty());
    assert(fc.step_fail.empty());
    std::printf("  -> mixed per-layer KTQ + trunk MXFP4 + TP8 f32 all_gather OK\n");
}

static void test_iqr_dense_optional_walk_and_vision_groups() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");

    MetaPack mp = make_meta(true);
    mp.kv("vision_config.hidden_size", "64");
    mp.kv("vision_config.num_attention_heads", "4");
    mp.kv("vision_config.intermediate_size", "128");
    mp.kv("vision_config.num_hidden_layers", "2");
    mp.kv("vision_config.patch_size", "14");
    mp.kv("vision_config.downsample_ratio", "3");
    mp.kv("vision_config.rope_theta", "10000.0");
    mp.kv("vision_config.rms_norm_eps", "1e-6");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{}, i8a8h{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    rad_enc_clear(&i8a8h);
    rad_enc_copy_str(i8a8h.scheme, "affine");
    rad_enc_copy_str(i8a8h.transform, "fwht128");
    rad_enc_add_plane(&i8a8h, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&i8a8h, "scale", RAD_BF16, 1, 128);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    RadBuilder fb{};
    fb.encs = {
        { "blk.0.attn_q_a.weight",  i8a8h },
        { "blk.0.ffn_gate_up_exps.", ktq_gu },
        { "blk.0.ffn_down_exps.",    ktq_dn },
        { "blk.1.ffn_gate_up_exps.", ktq_gu },
        { "blk.1.ffn_down_exps.",    ktq_dn },
        { "blk.2.ffn_gate_up_exps.", mxfp4 },
        { "blk.2.ffn_down_exps.",    mxfp4 },
    };
    fb.refuse = { "dspark_walk_step" };

    RadBuildCtx bctx{};
    bctx.slot_base = 0;
    bctx.rank = 0;
    bctx.world_size = 8;
    bctx.max_tok = 32;
    bctx.max_seqs = 4;
    bctx.max_ctx = 256;
    bctx.max_spec = 5;
    bctx.dspark_walk = 1;
    bctx.max_enc_patches = 9;

    assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    assert(m != nullptr && m->dsp.on && m->vis.on);
    assert(m->dsp.wstep.empty());

    /* 1. Scale view strips the 7-byte ".weight" suffix -> "blk.0.attn_q_a.scale". */
    bool found_scale_view = false;
    bool found_dspark_walk_opt = false;
    int min_vis_layer = 999, max_dsp_layer = -1;
    for (const auto& w : fb.weights) {
        if (w.name == "blk.0.attn_q_a.scale") found_scale_view = true;
        assert(w.name != "blk.0.attn_q_a.weight.scale");
        if (w.name.rfind("v.blk.", 0) == 0 && w.d.group.layer < min_vis_layer)
            min_vis_layer = w.d.group.layer;
        if (w.name.rfind("blk.2.", 0) == 0 && w.d.group.layer > max_dsp_layer)
            max_dsp_layer = w.d.group.layer;
    }
    assert(found_scale_view);
    /* 2. Vision tower layer groups sit past DSpark stages (disjoint movement units). */
    assert(max_dsp_layer == kLayers && min_vis_layer == kLayers + 1);

    /* 3. Refused dspark_walk_step used rad_decl_op_optional. */
    for (const auto& o : fb.ops) {
        if (o.op == "dspark_walk_step") {
            assert(o.optional && !o.resolved);
            found_dspark_walk_opt = true;
        }
    }
    assert(found_dspark_walk_opt);

    /* 4. lin_issue() emits had_quant_act_i8g followed by gemm_nt_q with 7 operands. */
    RadCtx fc{};
    fc.b = &fb;
    fc.slot_base = 0;
    fc.rank = 0;
    fc.world = 8;

    int32_t tok[4] = { 1, 2, 3, 4 };
    int32_t pos[4] = { 0, 1, 2, 3 };
    int32_t seq[4] = { 0, 0, 0, 0 };
    int32_t out_ids[4] = { 0, 1, 2, 3 };
    int32_t cu[2] = { 0, 4 };
    int32_t q_len[1] = { 4 };
    int32_t ctx_len[1] = { 4 };
    int32_t slots[4] = { 0, 1, 2, 3 };
    int32_t bt[4] = { 0, 1, 2, 3 };
    int32_t st_idx[1] = { 0 };
    std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
    for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
        kvs[i].group = (rad_kvgroup)(i + 1);
        kvs[i].slot_mapping = slots;
        kvs[i].block_table = bt;
        kvs[i].block_table_pitch = 4;
        kvs[i].seqused = ctx_len;
        kvs[i].state_index = st_idx;
        kvs[i].state_index_pitch = 1;
        kvs[i].block_size = 16;
        kvs[i].max_blocks = 4;
    }

    RadBatch b{};
    b.n_seq = 1; b.n_tok = 4; b.max_q_len = 4; b.max_ctx_len = 4; b.n_out = 1;
    b.phase = RAD_PHASE_PREFILL;
    b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
    b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
    b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();

    deepseek41::step(&fc, &b);
    assert(fc.step_fail.empty());
    bool saw_had_q = false, saw_gemm_q = false;
    for (const auto& is : fc.issues) {
        const RecOp* o = fb.op_of(is.op);
        if (!o) continue;
        if (o->op == "had_quant_act_i8g") saw_had_q = true;
        if (o->op == "gemm_nt_q") {
            saw_gemm_q = true;
            assert(is.opd.size() == 7);
            assert(is.opd[0].kind == RAD_OPK_BUF && is.opd[1].kind == RAD_OPK_BUF);
            assert(is.opd[2].kind == RAD_OPK_WEIGHT && is.opd[3].kind == RAD_OPK_WEIGHT);
            assert(is.opd[4].kind == RAD_OPK_BUF);
        }
    }
    assert(saw_had_q && saw_gemm_q);
    std::printf("  -> IQR dense scale/lin_issue + optional dspark_walk + disjoint vision groups OK\n");
}

static RadEncoding make_iq8r_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    return e;
}

static RadEncoding make_i8a8h_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_BF16, 1, 128);
    return e;
}

static int64_t param_i(const RecOp& o, const char* key, int64_t def = -1) {
    for (const auto& p : o.p) {
        if (p.key == key && p.kind == RAD_P_INT) return p.ival;
        if (p.key == key && p.kind == RAD_P_RANGE) return p.ihi;
    }
    return def;
}

static void test_iqr_iq8r_head_o_a_and_encoding_guards() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");

    /* TP2 with o_groups=4 -> aw=2, m.gr=2 so L.o_a exercises dense oa_group + cast copy.
     * Use kEmbd=512, kHeads=8, kHeadDim=128 -> gd = 512 (divisible by 256 for IQ8R). */
    MetaPack mp = make_meta(true);
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding iq8r  = make_iq8r_enc();
    const RadEncoding i8a8h = make_i8a8h_enc();

    /* 1. IQ8R output.weight + IQ8R dense q_a + IQ8R multi-group attn_output_a (m.gr=2) + KLD n_out=100. */
    {
        RadBuilder fb{};
        fb.encs = {
            { "output.weight",           iq8r },
            { "blk.0.attn_q_a.weight",   iq8r },
            { "blk.0.attn_output_a.",    iq8r },
            { "blk.2.attn_output_a.",    iq8r },
            { "blk.0.ffn_gate_up_exps.", ktq_gu },
            { "blk.0.ffn_down_exps.",    ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu },
            { "blk.1.ffn_down_exps.",    ktq_dn },
            { "blk.2.ffn_gate_up_exps.", mxfp4 },
            { "blk.2.ffn_down_exps.",    mxfp4 },
        };

        RadBuildCtx bctx{};
        bctx.slot_base = 0;
        bctx.rank = 0;
        bctx.world_size = 2;
        bctx.max_tok = 128;
        bctx.max_seqs = 4;
        bctx.max_ctx = 256;
        bctx.max_spec = 5;
        bctx.max_out_rows = 100;

        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && m->gr == 2 && m->head_qa != 0 && m->head_cast != 0 && m->dsp.on);
        assert(m->dsp.head_qa != 0 && m->dsp.head_cast != 0);
        assert(!has_op(fb, "logits_gemm"));
        assert(!has_op(fb, "logits_gemm_ggml"));
        assert(m->oa_group != 0 && m->dsp.oa_group != 0);
        assert(m->layers[0].o_a_copy.size() == 2 && m->layers[0].o_a_copy[0] != 0 &&
               m->layers[0].o_a_copy[1] != 0);

        /* Verify output.scale view uses scale,scale.1 + RAD_U8 and head scratch caps height at 64. */
        bool saw_out_scale = false;
        for (const auto& w : fb.weights) {
            if (w.name == "output.scale") {
                saw_out_scale = true;
                assert(w.d.dtype == RAD_U8);
                assert(w.d.shape[0] == kVocab / 2 && w.d.shape[1] == kEmbd);
            }
            assert(w.name != "output.weight.scale");
        }
        assert(saw_out_scale);
        bool saw_head_bf = false, saw_head_q8 = false;
        for (const auto& bf : fb.bufs) {
            if (bf.name == "head_bf16") { saw_head_bf = true; assert(bf.d.shape[0] == 64); }
            if (bf.name == "head_q8")   { saw_head_q8 = true; assert(bf.d.shape[0] == 64); }
        }
        assert(saw_head_bf && saw_head_q8);

        /* Run step with n_out=100 -> head slices into 64 + 36 rows and o_a_copy runs for both groups. */
        RadCtx fc{};
        fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 2;
        std::vector<int32_t> tok(100, 1), pos(100), seq(100, 0), out_ids(100), slots(100);
        for (int i = 0; i < 100; ++i) { pos[i] = i; out_ids[i] = i; slots[i] = i; }
        int32_t cu[2] = { 0, 100 }, q_len[1] = { 100 }, ctx_len[1] = { 100 };
        int32_t bt[16] = { 0 };
        int32_t st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
        for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
            kvs[i].group = (rad_kvgroup)(i + 1);
            kvs[i].slot_mapping = slots.data();
            kvs[i].block_table = bt;
            kvs[i].block_table_pitch = 16;
            kvs[i].seqused = ctx_len;
            kvs[i].state_index = st_idx;
            kvs[i].state_index_pitch = 1;
            kvs[i].block_size = 16;
            kvs[i].max_blocks = 16;
        }
        RadBatch b{};
        b.n_seq = 1; b.n_tok = 100; b.max_q_len = 100; b.max_ctx_len = 100; b.n_out = 100;
        b.phase = RAD_PHASE_PREFILL;
        b.token_ids = tok.data(); b.positions = pos.data(); b.seq_ids = seq.data();
        b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids.data();
        b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();

        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        std::vector<int64_t> head_chunks;
        int oa_copies = 0;
        for (const auto& is : fc.issues) {
            if (is.op == m->head_op) {
                head_chunks.push_back(is.n);
                assert(is.opd.size() == 7);
                const RecOp* o = fb.op_of(is.op);
                assert(o && param_i(*o, "group") == 256);
            }
            if (is.op == m->layers[0].o_a_copy[0] || is.op == m->layers[0].o_a_copy[1]) {
                ++oa_copies;
                assert(is.opd.size() == 2 && is.opd[1].cols == kORank);
            }
        }
        assert(head_chunks.size() == 2 && head_chunks[0] == 64 && head_chunks[1] == 36);
        assert(oa_copies == 2);

        /* Run DSpark query pass -> d.head uses IQ8R path and DSpark o_a_copy runs. */
        fc.issues.clear();
        cu[1] = 5; q_len[0] = 5; b.n_tok = 5; b.max_q_len = 5; b.n_out = 5;
        b.phase = RAD_PHASE_DECODE; b.draft_pass = 1;
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        bool saw_dsp_head = false;
        int dsp_oa_copies = 0;
        for (const auto& is : fc.issues) {
            if (is.op == m->dsp.head) {
                saw_dsp_head = true;
                assert(is.n == 5 && is.opd.size() == 7);
            }
            if (is.op == m->dsp.st[0].o_a_copy[0] || is.op == m->dsp.st[0].o_a_copy[1])
                ++dsp_oa_copies;
        }
        assert(saw_dsp_head && dsp_oa_copies == 2);
    }

    /* 2. Non-IQ8R IQR (i8a8h, group=128) on output.weight only: head path works and m.qops stays empty. */
    {
        RadBuilder fb{};
        fb.encs = {
            { "output.weight",           i8a8h },
            { "blk.0.ffn_gate_up_exps.", ktq_gu },
            { "blk.0.ffn_down_exps.",    ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu },
            { "blk.1.ffn_down_exps.",    ktq_dn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 1024; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && m->head_qa != 0 && m->head_group == 128);
        assert(m->qops.empty());
        assert(!has_op(fb, "logits_gemm"));
    }

    /* 3. IQR/IQ8R token_embd.weight is refused cleanly with RAD_E_DTYPE (no silent BF16 embed_lookup). */
    for (const RadEncoding& enc : { iq8r, i8a8h }) {
        RadBuilder fb{};
        fb.encs = {
            { "token_embd.weight",       enc },
            { "blk.0.ffn_gate_up_exps.", ktq_gu },
            { "blk.0.ffn_down_exps.",    ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu },
            { "blk.1.ffn_down_exps.",    ktq_dn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_E_DTYPE);
    }

    /* 4. Unknown non-plain encoding (ktqi) on dense weight is refused cleanly instead of BF16 fallback. */
    {
        RadEncoding ktq_dense{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kQLora, kEmbd, &ktq_dense) == RAD_OK);
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.attn_q_a.weight",   ktq_dense },
            { "blk.0.ffn_gate_up_exps.", ktq_gu },
            { "blk.0.ffn_down_exps.",    ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu },
            { "blk.1.ffn_down_exps.",    ktq_dn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
        assert(deepseek41::declare(&fb, meta, &bctx) != RAD_OK);
    }

    std::printf("  -> IQ8R/IQR head (64-row slice) + o_a_group + token_embd & dense encoding guards OK\n");
}

}  /* namespace */

int main() {
    std::printf("deepseek41_ktq_test (ABI %u):\n", RAD_ABI_VERSION);
    test_probe();
    test_tp8_mod4_etp_and_dspark();
    test_multi_instance_trims_pcn3_and_draft_head_off();
    test_mixed_trunk_ktq_mxfp4_and_tp8_allgather_f32();
    test_iqr_dense_optional_walk_and_vision_groups();
    test_iqr_iq8r_head_o_a_and_encoding_guards();
    std::printf("ALL deepseek41_ktq_test CHECKS PASSED\n");
    return 0;
}
