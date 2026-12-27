// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* deepseek41_ktq_test.cpp -- synthetic world=8 host unit test for deepseek41_ktq (ABI 53):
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
    assert(p.ckpt_snap_ok == 1);
    assert(p.draft_depth == 5);
    std::printf("  -> probe() OK (shape_probe_ok=1, chain_pays=%d, ckpt_snap_ok=1, draft_depth=%d)\n",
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

static int count_issued(const RadCtx& fc, const char* op_name) {
    int n = 0;
    for (const auto& is : fc.issues) {
        if (is.op > 0 && is.op <= fc.b->ops.size() && fc.b->ops[is.op - 1].op == op_name) ++n;
    }
    return n;
}

static void test_tp8_all_fusions_and_dspark_fast() {
    unsetenv("RADIANCE_DS41_AR8");
    unsetenv("RADIANCE_DS41_ATTN_PCN");
    unsetenv("RADIANCE_DS41_ARGATHER");
    unsetenv("RADIANCE_DS41_ROUTER1");
    unsetenv("RADIANCE_DS41_GQ");
    unsetenv("RADIANCE_DS41_K1");
    unsetenv("RADIANCE_DS41_DSPARK_WALK_FORM");
    setenv("RADIANCE_DS41_ETP", "1", 1);
    setenv("RADIANCE_DS41_E2", "1", 1);

    /* 3 trunk layers (ratios 0, 2, 2, Engram at L1) + 2 DSpark stages (block=5, dspark_walk=1)
     * with q8_0 dense weights, KTQ trunk experts, MXFP4 DSpark experts, and world=8 (o_groups=8). */
    MetaPack mp = make_meta(true);
    mp.m.n_layers = 3;
    mp.kv("deepseek41.block_count", "3");
    mp.kv("deepseek41.attention.output_group_count", "8");
    mp.kv("deepseek41.attention.compress_ratios", "0,2,2");
    mp.kv("deepseek41.attention.kv_source_layers", "1");
    mp.kv("deepseek41.attention.indexer.source_layers", "1");
    mp.kv("deepseek41.nextn_predict_layers", "2");
    mp.kv("deepseek41.dspark.target_layers", "0,2");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding q8_0  = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);

    RadBuilder fb{};
    fb.kv_block = 2;
    fb.encs = {
        { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
        { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
        { "blk.2.ffn_gate_up_exps.", ktq_gu }, { "blk.2.ffn_down_exps.", ktq_dn },
        { "blk.3.ffn_gate_up_exps.", mxfp4 },  { "blk.3.ffn_down_exps.", mxfp4 },
        { "blk.4.ffn_gate_up_exps.", mxfp4 },  { "blk.4.ffn_down_exps.", mxfp4 },
        { "attn_q_a.weight", q8_0 },
        { "attn_kv.weight",  q8_0 },
        { "engram_kv.weight", q8_0 },
    };

    RadBuildCtx bctx{};
    bctx.slot_base = 24;
    bctx.rank = 0;
    bctx.world_size = 8;
    bctx.max_tok = 96;
    bctx.max_seqs = 8;
    bctx.max_ctx = 512;
    bctx.max_spec = 8; /* max_spec > blk (5): relaxed per upstream Radiance PR #1432 */
    bctx.dspark_walk = 1;

    assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
    const deepseek41::Model* m = deepseek41::models[24].get();
    assert(m != nullptr && m->dsp.on);
    assert(fb.drafter.depth == 5);
    assert(m->dsp.wform == 1);
    assert(m->dsp.shared_one != 0);
    assert(m->ar_pcn_fin != 0 && m->ar_gpcn_fin != 0);
    assert(m->dsp.ar_pcn_fin != 0 && m->dsp.ar_gpcn_fin != 0);
    assert(m->layers[0].kv_fs != 0 && m->layers[1].kv_fs != 0 && m->layers[2].kv_fs != 0);
    assert(m->layers[1].comp_w != 0 && fb.weights[m->layers[1].comp_w - 1].d.dtype == RAD_BF16);
    assert(has_op(fb, "ar_mhc_post_collapse_rmsnorm"));
    assert(has_op(fb, "ar_gather_mhc_post_collapse_rmsnorm"));
    assert(has_op(fb, "router_scored_topk_scatter"));
    assert(has_op(fb, "gemm_nt_ggml_pair"));
    assert(has_op(fb, "rmsnorm_rope_roundtrip_kv_store"));
    assert(has_op(fb, "swiglu_clamped_quant_fp8"));

    /* Verify comp_w c_gemm declares w_dtype="bf16" and k_f/l_f read comp_bpos. */
    bool found_comp_bf16 = false;
    for (const auto& o : fb.ops) {
        if (o.op == "gemm_nt_f32") {
            for (const auto& rp : o.p)
                if (rp.key == "w_dtype" && rp.sval == "bf16") found_comp_bf16 = true;
        }
    }
    assert(found_comp_bf16);
    const RecOp& kf = fb.ops[m->layers[1].k_f - 1];
    bool kf_reads_bpos = false;
    for (rad_buf rb : kf.reads) if (rb == m->bpos) kf_reads_bpos = true;
    assert(kf_reads_bpos);

    /* Run decode T=6, boundary T=64 (fused AR taken), and T=80 (unfused AR fallback). */
    std::vector<int32_t> tok(96, 1), pos(96), seq(96, 0), out_ids(96), slots(96), bt(32);
    for (int i = 0; i < 96; ++i) { pos[i] = i; out_ids[i] = i; slots[i] = i; }
    for (int i = 0; i < 32; ++i) bt[i] = i;
    int32_t st_idx[8] = { 0 };
    int32_t cu[2] = { 0, 6 }, q_len[1] = { 6 }, ctx_len[1] = { 6 };
    std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
    for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
        kvs[i].group = (rad_kvgroup)(i + 1);
        kvs[i].slot_mapping = slots.data();
        kvs[i].block_table = bt.data();
        kvs[i].block_table_pitch = 32;
        kvs[i].seqused = ctx_len;
        kvs[i].state_index = st_idx;
        kvs[i].state_index_pitch = 1;
        kvs[i].block_size = 16;
        kvs[i].max_blocks = 32;
    }

    RadBatch b{};
    b.n_seq = 1; b.token_ids = tok.data(); b.positions = pos.data(); b.seq_ids = seq.data();
    b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids.data();
    b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();

    for (int64_t T : { 6, 48, 64, 80 }) {
        RadCtx fc{}; fc.b = &fb; fc.slot_base = 24; fc.rank = 0; fc.world = 8;
        cu[1] = (int32_t)T; q_len[0] = (int32_t)T; ctx_len[0] = (int32_t)T;
        b.n_tok = T; b.max_q_len = T; b.max_ctx_len = T; b.n_out = 1;
        b.phase = T <= 64 ? RAD_PHASE_DECODE : RAD_PHASE_PREFILL; b.draft_pass = 0;
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        if (T <= 48) {
            assert(count_issued(fc, "gemm_nt_ggml_pair") == 3);
            assert(count_issued(fc, "rmsnorm_rope_roundtrip_kv_store") == 3);
            assert(count_issued(fc, "router_scored_topk_scatter") == 3);
        }
        if (T <= 64) {
            assert(count_issued(fc, "ar_gather_mhc_post_collapse_rmsnorm") == 2); /* L1->L2 + L2->final */
            assert(count_issued(fc, "ar_mhc_post_collapse_rmsnorm") == 3);        /* 3 attn_pcn_f */
        } else {
            assert(count_issued(fc, "ar_gather_mhc_post_collapse_rmsnorm") == 0);
            assert(count_issued(fc, "ar_mhc_post_collapse_rmsnorm") == 0);
            assert(count_issued(fc, "all_reduce") >= 6);
        }
    }

    /* Run DSpark context pass (T=6) and query pass (T=5, S=1) verifying ALL DSpark fusions! */
    {
        RadCtx fc{}; fc.b = &fb; fc.slot_base = 24; fc.rank = 0; fc.world = 8;
        cu[1] = 6; q_len[0] = 6; ctx_len[0] = 6; b.n_tok = 6; b.max_q_len = 6; b.max_ctx_len = 6;
        b.n_out = 0; b.phase = RAD_PHASE_DECODE; b.draft_pass = -1;
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        assert(count_issued(fc, "rmsnorm_rope_roundtrip_kv_store") == 2);
    }
    {
        RadCtx fc{}; fc.b = &fb; fc.slot_base = 24; fc.rank = 0; fc.world = 8;
        cu[1] = 5; q_len[0] = 5; ctx_len[0] = 11; b.n_tok = 5; b.max_q_len = 5; b.max_ctx_len = 11;
        b.n_out = 5; b.phase = RAD_PHASE_DECODE; b.draft_pass = 1;
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        assert(count_issued(fc, "gemm_nt_ggml_pair") == 2);
        assert(count_issued(fc, "rmsnorm_rope_roundtrip_kv_store") == 2);
        assert(count_issued(fc, "ar_mhc_post_collapse_rmsnorm") == 2);        /* 2 DSpark attn_pcn_f */
        assert(count_issued(fc, "ar_gather_mhc_post_collapse_rmsnorm") == 2); /* S0->S1 + S1->final */
        assert(count_issued(fc, "router_scored_topk_scatter") == 2);
        assert(count_issued(fc, "swiglu_clamped_quant_fp8") == 2);
        assert(count_issued(fc, "dspark_walk_step") == 6);
    }

    /* Verify ckpt_cut splits Engram ngram_ids and compressor tail store with rad_ckpt_snap(). */
    {
        RadCtx fc{}; fc.b = &fb; fc.slot_base = 24; fc.rank = 0; fc.world = 8;
        int32_t ckpt_cu[3] = { 0, 12, 20 };
        cu[1] = 20; q_len[0] = 20; ctx_len[0] = 20; b.n_tok = 20; b.max_q_len = 20; b.max_ctx_len = 20;
        b.n_out = 1; b.phase = RAD_PHASE_PREFILL; b.draft_pass = 0;
        b.ckpt_cut = 12; b.ckpt_cu = ckpt_cu;
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        assert(fc.snaps.size() == 2); /* 1 Engram tok group + 1 compressor tail group */
    }

    /* Verify attention-zero rank omits rotary tables (upstream Radiance PR #1369). */
    {
        RadBuilder zb{}; zb.kv_block = 2; zb.encs = fb.encs;
        MetaPack zmp = make_meta(true);
        /* Replace existing KV key in-place so gi() reads the updated value. */
        auto set_kv = [&](const char* k, const char* v) {
            for (size_t i = 0; i < zmp.keys.size(); ++i) {
                if (zmp.keys[i] == k) { zmp.vals[i] = v; return; }
            }
            zmp.kv(k, v);
        };
        /* o_groups = 4 on world_size = 8 -> aw = 4, ranks 4..7 are attention-zero (m.zero = true). */
        set_kv("deepseek41.attention.output_group_count", "4");
        RadBuildCtx zc{}; zc.slot_base = 24; zc.rank = 4; zc.world_size = 8;
        zc.max_tok = 32; zc.max_seqs = 4; zc.max_ctx = 256; zc.max_spec = 5;
        zc.dspark_walk = 1;
        assert(deepseek41::declare(&zb, zmp.build(), &zc) == RAD_OK);
        const deepseek41::Model* zm = deepseek41::models[28].get();
        assert(zm && zm->zero && zm->cs_a == 0 && zm->cs_b == 0 && zm->rope_a == 0 && zm->dsp.q_tab == 0);
    }
    std::printf("  -> TP8 all fusions (trunk + DSpark) + comp_w BF16 + ckpt_cut + attn_zero + walk form=1 OK\n");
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

        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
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
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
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

    /* 4. Unknown non-plain encoding on dense weight is refused cleanly instead of BF16 fallback. */
    {
        RadEncoding bogus{};
        rad_enc_clear(&bogus);
        rad_enc_copy_str(bogus.scheme, "bogus_scheme");
        assert(rad_enc_add_plane(&bogus, "codes", RAD_U8, 1, 1) >= 0);
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.attn_q_a.weight",   bogus },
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

static void test_uneven_tp8_ktq_and_iq8r_shared_experts() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");

    MetaPack mp = make_meta(true);
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{}, ktq_sgu{}, ktq_sdn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_sgu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_sdn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding iq8r = make_iq8r_enc();

    /* 1. KTQ shared experts across uneven TP8 split (kFFExp=1280 -> ranks 0..4 hold 256 cols,
     * ranks 5..7 hold 0 cols). Requires s.cfg.n_ff_shared_all == kFFExp. */
    for (int rank : { 0, 5 }) {
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.",    ktq_gu },
            { "blk.0.ffn_down_exps.",       ktq_dn },
            { "blk.1.ffn_gate_up_exps.",    ktq_gu },
            { "blk.1.ffn_down_exps.",       ktq_dn },
            { "blk.2.ffn_gate_up_exps.",    mxfp4 },
            { "blk.2.ffn_down_exps.",       mxfp4 },
            { "blk.0.ffn_gate_up_shexp.",   ktq_sgu },
            { "blk.0.ffn_down_shexp.",      ktq_sdn },
            { "blk.1.ffn_gate_up_shexp.",   ktq_sgu },
            { "blk.1.ffn_down_shexp.",      ktq_sdn },
            { "blk.2.ffn_gate_up_shexp.",   ktq_sgu },
            { "blk.2.ffn_down_shexp.",      ktq_sdn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = rank; bctx.world_size = 8;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 5;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        const deepseek41::Model* m = deepseek41::models[rank].get();
        assert(m != nullptr);
        assert(m->layers[0].moe.c.n_ff_shared_all == kFFExp);
        assert(m->dsp.on && m->dsp.st[0].moe.c.n_ff_shared_all == kFFExp);
        if (rank == 0) {
            assert(m->layers[0].moe.sh_gu_ktq && m->layers[0].moe.sh_dn_ktq);
            assert(m->dsp.st[0].moe.sh_gu_ktq && m->dsp.st[0].moe.sh_dn_ktq);
        }
    }

    /* 2. IQ8R (group=256) shared experts on KTQ trunk layer and MXFP4 trunk layer at uneven TP8 rank 0. */
    {
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.",  ktq_gu },
            { "blk.0.ffn_down_exps.",     ktq_dn },
            { "blk.1.ffn_gate_up_exps.",  mxfp4 },
            { "blk.1.ffn_down_exps.",     mxfp4 },
            { "blk.0.ffn_gate_up_shexp.", iq8r },
            { "blk.0.ffn_down_shexp.",    iq8r },
            { "blk.1.ffn_gate_up_shexp.", iq8r },
            { "blk.1.ffn_down_shexp.",    iq8r },
        };
        fb.shapes["blk.0.ffn_gate_up_shexp.weight"] = { 2 * kFFExp, kEmbd };
        fb.shapes["blk.0.ffn_down_shexp.weight"]    = { kEmbd, kFFExp };
        fb.shapes["blk.1.ffn_gate_up_shexp.weight"] = { 2 * kFFExp, kEmbd };
        fb.shapes["blk.1.ffn_down_shexp.weight"]    = { kEmbd, kFFExp };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && m->layers[0].moe.sh_gu_ktq && m->layers[0].moe.sh_dn_ktq);
        assert(!m->layers[1].moe.sh_gu_ktq && m->layers[1].moe.sh_gate_up.i8 &&
               m->layers[1].moe.sh_gate_up.w_group == 256);
    }

    /* 3. Non-IQ8R rotated-int8 (i8a8h, group=128) shared experts on MXFP4 layer at uneven TP8 rank 0. */
    {
        const RadEncoding i8a8h = make_i8a8h_enc();
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.",  ktq_gu },
            { "blk.0.ffn_down_exps.",     ktq_dn },
            { "blk.1.ffn_gate_up_exps.",  mxfp4 },
            { "blk.1.ffn_down_exps.",     mxfp4 },
            { "blk.1.ffn_gate_up_shexp.", i8a8h },
            { "blk.1.ffn_down_shexp.",    i8a8h },
        };
        fb.shapes["blk.1.ffn_gate_up_shexp.weight"] = { 2 * kFFExp, kEmbd };
        fb.shapes["blk.1.ffn_down_shexp.weight"]    = { kEmbd, kFFExp };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && m->layers[1].moe.sh_gate_up.i8 &&
               m->layers[1].moe.sh_gate_up.w_group == 128);
    }

    std::printf("  -> uneven TP8 KTQ and IQ8R shared experts (n_ff_shared_all) OK\n");
}

static void test_mzero_tp8_tp4_collective_parity_and_rotary_guards() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    setenv("RADIANCE_DS41_AR8", "1", 1);
    setenv("RADIANCE_DS41_ARGATHER", "1", 1);

    /* Remove Engram on layer 1 so layer 1 declares ar_pcn_a and ar_gpcn_a. */
    MetaPack mp = make_meta(true);
    mp.kv("deepseek41.ple.layers", "");
    mp.kv("deepseek41.attention.output_group_count", "4"); /* TP8: aw=4 -> ranks 4..7 are m.zero */
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 1. TP8 o_groups=4: rank 0 (!m.zero) and rank 4 (m.zero) agree on ar_pcn_a / ar_gpcn_a,
     * and rank 4 declares no rotary tables or rope_table ops. */
    RadBuilder fb0{}, fb4{};
    for (int rank : { 0, 4 }) {
        RadBuilder& fb = (rank == 0) ? fb0 : fb4;
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu },
            { "blk.0.ffn_down_exps.",    ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu },
            { "blk.1.ffn_down_exps.",    ktq_dn },
            { "blk.2.ffn_gate_up_exps.", mxfp4 },
            { "blk.2.ffn_down_exps.",    mxfp4 },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = rank; bctx.world_size = 8;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 5;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
    }
    const deepseek41::Model* m0 = deepseek41::models[0].get();
    const deepseek41::Model* m4 = deepseek41::models[4].get();
    assert(m0 && !m0->zero && m4 && m4->zero);
    assert(m0->layers[1].ar_pcn_a != 0 && m4->layers[1].ar_pcn_a != 0);
    assert(m0->layers[1].ar_gpcn_a != 0 && m4->layers[1].ar_gpcn_a != 0);
    assert(m4->cs_a == 0 && m4->cs_b == 0 && m4->rope_a == 0 && m4->rope_b_step == 0 && m4->dsp.q_tab == 0);
    assert(!has_op(fb4, "rope_table"));

    /* Execute decode, prefill, and DSpark query on m.zero rank 4 without errors. */
    {
        RadCtx fc{};
        fc.b = &fb4; fc.slot_base = 0; fc.rank = 4; fc.world = 8;
        int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t seq[8] = { 0 }, out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 8 }, bt[4] = { 0 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs(fb4.kv_groups.size());
        for (size_t i = 0; i < fb4.kv_groups.size(); ++i) {
            kvs[i].group = (rad_kvgroup)(i + 1);
            kvs[i].slot_mapping = slots; kvs[i].block_table = bt; kvs[i].block_table_pitch = 4;
            kvs[i].seqused = ctx_len; kvs[i].state_index = st_idx; kvs[i].state_index_pitch = 1;
            kvs[i].block_size = 16; kvs[i].max_blocks = 4;
        }
        RadBatch b{};
        b.n_seq = 1; b.n_tok = 1; b.max_q_len = 1; b.max_ctx_len = 8; b.n_out = 1;
        b.phase = RAD_PHASE_DECODE; b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
        b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
        b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
        deepseek41::step(&fc, &b);
        assert(!fc.issues.empty() && fc.step_fail.empty());

        fc.issues.clear();
        cu[1] = 5; q_len[0] = 5; b.n_tok = 5; b.max_q_len = 5; b.n_out = 5; b.draft_pass = 1;
        deepseek41::step(&fc, &b);
        assert(!fc.issues.empty() && fc.step_fail.empty());
    }

    /* 2. TP4 o_groups=2: rank 2 (m.zero) also declares ar_pcn_a to stay paired with rank 0. */
    unsetenv("RADIANCE_DS41_AR8");
    unsetenv("RADIANCE_DS41_ARGATHER");
    {
        MetaPack mp4 = make_meta(false);
        mp4.kv("deepseek41.ple.layers", "");
        mp4.kv("deepseek41.attention.output_group_count", "2");
        const RadModelMeta* meta4 = mp4.build();
        RadBuilder r0{}, r2{};
        for (int rank : { 0, 2 }) {
            RadBuilder& fb = (rank == 0) ? r0 : r2;
            fb.encs = {
                { "blk.0.ffn_gate_up_exps.", ktq_gu },
                { "blk.0.ffn_down_exps.",    ktq_dn },
                { "blk.1.ffn_gate_up_exps.", ktq_gu },
                { "blk.1.ffn_down_exps.",    ktq_dn },
            };
            RadBuildCtx bctx{};
            bctx.slot_base = 8; bctx.rank = rank; bctx.world_size = 4;
            bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
            assert(deepseek41::declare(&fb, meta4, &bctx) == RAD_OK);
        }
        assert(deepseek41::models[8]->layers[1].ar_pcn_a != 0);
        assert(deepseek41::models[10]->zero && deepseek41::models[10]->layers[1].ar_pcn_a != 0);
    }

    std::printf("  -> TP8 and TP4 m.zero collective parity + rotary guards OK\n");
}

static void test_bpos_liveness_idx_range_shape_probe_and_v211_parity() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");

    MetaPack mp = make_meta(true);
    mp.kv("deepseek41.attention.output_group_count", "8");
    mp.kv("deepseek41.attention.compress_ratios", "2,2");
    mp.kv("deepseek41.attention.kv_source_layers", "0,0");
    mp.kv("deepseek41.attention.indexer.source_layers", "0,0");
    mp.kv("deepseek41.attention.indexer.candidate_source_layer", "0");
    mp.kv("deepseek41.attention.indexer.candidate_block_size", "4");
    mp.kv("deepseek41.attention.indexer.candidate_top_k_blocks", "8");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 1. DSpark rejects max_spec < block_size, accepts max_spec > block_size with depth == block_size. */
    {
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
            { "blk.2.ffn_gate_up_exps.", mxfp4 },  { "blk.2.ffn_down_exps.", mxfp4 },
        };
        RadBuildCtx bad{};
        bad.slot_base = 0; bad.rank = 0; bad.world_size = 8;
        bad.max_tok = 512; bad.max_seqs = 4; bad.max_ctx = 512; bad.max_spec = 3;
        assert(deepseek41::declare(&fb, meta, &bad) == RAD_E_UNSUPPORTED);
    }

    RadBuilder fb{};
    fb.encs = {
        { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
        { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
        { "blk.2.ffn_gate_up_exps.", mxfp4 },  { "blk.2.ffn_down_exps.", mxfp4 },
    };
    RadBuildCtx bctx{};
    bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
    bctx.max_tok = 512; bctx.max_seqs = 4; bctx.max_ctx = 512; bctx.max_spec = 8;
    assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    assert(m != nullptr && m->dsp.on && fb.drafter.depth == 5);
    assert(m->idx_split && m->layers[0].i_keep_g != 0 && m->layers[0].i_sel_g != 0);

    /* 2. comp_w is RAD_BF16 and c_gemm passes w_dtype="bf16". */
    bool saw_comp_bf16 = false;
    for (const auto& w : fb.weights)
        if (w.name == "blk.0.attn_compressor_kvg.weight") {
            saw_comp_bf16 = true;
            assert(w.d.dtype == RAD_BF16);
        }
    assert(saw_comp_bf16);
    const RecOp* cgemm = fb.op_of(m->layers[0].c_gemm);
    assert(cgemm != nullptr);
    bool saw_wdtype_bf16 = false;
    for (const auto& p : cgemm->p)
        if (p.key == "w_dtype" && p.kind == RAD_P_STR && p.sval == "bf16") saw_wdtype_bf16 = true;
    assert(saw_wdtype_bf16);

    /* 3. comp_bpos read edges recorded on k_f/k_rope and l_f/l_rope. */
    auto reads_buf = [&](rad_op h, rad_buf buf) {
        const RecOp* o = fb.op_of(h);
        if (!o) return false;
        for (rad_buf rb : o->reads) if (rb == buf) return true;
        return false;
    };
    assert(m->bpos != 0);
    assert(reads_buf(m->layers[0].k_f ? m->layers[0].k_f : m->layers[0].k_rope, m->bpos));
    assert(reads_buf(m->layers[0].l_f ? m->layers[0].l_f : m->layers[0].l_rope, m->bpos));

    /* 4. L.i_keep_g and L.i_sel_g use RAD_RANGE("numel", ...) and step() issues exact RAD_ISSUE_N. */
    auto has_range_numel = [&](rad_op h) {
        const RecOp* o = fb.op_of(h);
        if (!o) return false;
        for (const auto& p : o->p)
            if (p.key == "numel" && p.kind == RAD_P_RANGE) return true;
        return false;
    };
    assert(has_range_numel(m->layers[0].i_keep_g));
    assert(has_range_numel(m->layers[0].i_sel_g));

    /* 5. DSpark fusions (cn_a, kv_f, o_f, pcn_f/cn_f, d_kv_f, pcn_fin/cn_fin) declared. */
    assert(m->dsp.st[0].cn_a != 0 && m->dsp.st[0].kv_f != 0 && m->dsp.st[0].o_f != 0 &&
           (m->dsp.st[0].pcn_f != 0 || m->dsp.st[0].cn_f != 0) &&
           m->dsp.st[0].d_kv_f != 0 && (m->dsp.pcn_fin != 0 || m->dsp.cn_fin != 0));

    /* 6. shape_probe at max_tok=256 preserves op count and shrinks index_sel_rank. */
    RadBuilder pb{};
    pb.encs = fb.encs;
    RadBuildCtx pctx = bctx;
    pctx.shape_probe = 1;
    pctx.max_tok = 256;
    assert(deepseek41::declare(&pb, meta, &pctx) == RAD_OK);
    assert(pb.ops.size() == fb.ops.size());
    int64_t real_sel_s = 0, probe_sel_s = 0;
    for (const auto& bf : fb.bufs) if (bf.name == "index_sel_rank") real_sel_s = bf.d.shape[0];
    for (const auto& bf : pb.bufs) if (bf.name == "index_sel_rank") probe_sel_s = bf.d.shape[0];
    assert(real_sel_s > 0 && probe_sel_s > 0 && probe_sel_s < real_sel_s);

    /* 7. Step at T=512 triggers idx_split: i_keep_g issues slice*kwords and i_sel_g issues slice*itopk. */
    RadCtx fc{};
    fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 8;
    std::vector<int32_t> tok(512, 1), pos(512), seq(512, 0), out_ids(512), slots(512);
    for (int i = 0; i < 512; ++i) { pos[i] = i; out_ids[i] = i; slots[i] = i; }
    int32_t cu[2] = { 0, 512 }, q_len[1] = { 512 }, ctx_len[1] = { 512 };
    std::vector<int32_t> bt(64, 0);
    int32_t st_idx[1] = { 0 };
    std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
    for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
        kvs[i].group = (rad_kvgroup)(i + 1);
        kvs[i].slot_mapping = slots.data(); kvs[i].block_table = bt.data(); kvs[i].block_table_pitch = 64;
        kvs[i].seqused = ctx_len; kvs[i].state_index = st_idx; kvs[i].state_index_pitch = 1;
        kvs[i].block_size = 16; kvs[i].max_blocks = 64;
    }
    RadBatch b{};
    b.n_seq = 1; b.n_tok = 512; b.max_q_len = 512; b.max_ctx_len = 512; b.n_out = 1;
    b.phase = RAD_PHASE_PREFILL;
    b.token_ids = tok.data(); b.positions = pos.data(); b.seq_ids = seq.data();
    b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids.data();
    b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();

    deepseek41::step(&fc, &b);
    assert(fc.step_fail.empty());
    bool saw_keep_g = false, saw_sel_g = false;
    const int64_t expected_slice = 512 / 8;
    for (const auto& is : fc.issues) {
        if (is.op == m->layers[0].i_keep_g) {
            saw_keep_g = true;
            assert(is.n == expected_slice * m->kwords);
        }
        if (is.op == m->layers[0].i_sel_g) {
            saw_sel_g = true;
            assert(is.n == expected_slice * m->c.itopk);
        }
    }
    assert(saw_keep_g && saw_sel_g);

    /* Run DSpark context (-1) and query (+1) passes exercising fused ops. */
    fc.issues.clear();
    cu[1] = 8; q_len[0] = 8; b.n_tok = 8; b.max_q_len = 8; b.n_out = 0; b.draft_pass = -1;
    deepseek41::step(&fc, &b);
    assert(!fc.issues.empty() && fc.step_fail.empty());

    fc.issues.clear();
    cu[1] = 5; q_len[0] = 5; b.n_tok = 5; b.max_q_len = 5; b.n_out = 5; b.draft_pass = 1;
    b.phase = RAD_PHASE_DECODE;
    deepseek41::step(&fc, &b);
    assert(!fc.issues.empty() && fc.step_fail.empty());

    std::printf("  -> comp_bpos reads + idx RAD_RANGE/RAD_ISSUE_N + shape_probe + v2.11.0 parity OK\n");
}

static void test_ar_mhc_pcn_row_caps_tp3_tp4_tp8() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    unsetenv("RADIANCE_DS41_GQ");
    unsetenv("RADIANCE_DS41_K1");

    /* Stock Radiance v2.13.0 kernelcommon/rad_ar_entry.h caps 3/4-rank
     * ar_mhc_post_collapse_rmsnorm at M <= 32, while libr4d_deepseek41 supports M <= 64 at 8 ranks.
     * Verify declared M bounds and step() handoff/fallback across T = 32, 33, 64, 65, 87, 96. */
    auto check_declared_cap = [](const RadBuilder& fb, const char* op_name, int expected_ops,
                                 int64_t expected_hi) {
        int found = 0;
        for (const auto& o : fb.ops) {
            if (o.op != op_name) continue;
            ++found;
            assert(param_i(o, "M", -1) == expected_hi);
        }
        assert(found == expected_ops);
    };

    auto run_step = [](RadBuilder& fb, int world, int64_t T) {
        RadCtx fc{};
        fc.b = &fb;
        fc.slot_base = 0;
        fc.rank = 0;
        fc.world = world;
        std::vector<int32_t> tok((size_t)T, 1), pos((size_t)T), seq((size_t)T, 0),
            out_ids((size_t)T), slots((size_t)T), bt(32);
        for (int64_t i = 0; i < T; ++i) {
            pos[(size_t)i] = (int32_t)i;
            out_ids[(size_t)i] = (int32_t)i;
            slots[(size_t)i] = (int32_t)i;
        }
        for (int i = 0; i < 32; ++i) bt[(size_t)i] = i;
        int32_t cu[2] = { 0, (int32_t)T };
        int32_t q_len[1] = { (int32_t)T };
        int32_t ctx_len[1] = { (int32_t)T };
        int32_t st_idx[16] = { 0 };
        std::vector<RadKVGroupBatch> kvs(fb.kv_groups.size());
        for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
            kvs[i].group = (rad_kvgroup)(i + 1);
            kvs[i].slot_mapping = slots.data();
            kvs[i].block_table = bt.data();
            kvs[i].block_table_pitch = 32;
            kvs[i].seqused = ctx_len;
            kvs[i].state_index = st_idx;
            kvs[i].state_index_pitch = 1;
            kvs[i].block_size = 16;
            kvs[i].max_blocks = 32;
        }
        RadBatch b{};
        b.n_seq = 1;
        b.n_tok = T;
        b.max_q_len = T;
        b.max_ctx_len = T;
        b.n_out = 1;
        b.phase = RAD_PHASE_DECODE;
        b.draft_pass = 0;
        b.token_ids = tok.data();
        b.positions = pos.data();
        b.seq_ids = seq.data();
        b.cu_seqlens = cu;
        b.q_lens = q_len;
        b.ctx_lens = ctx_len;
        b.out_ids = out_ids.data();
        b.n_kv_groups = (int)kvs.size();
        b.kv = kvs.data();
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        return fc;
    };

    /* 1. TP3 exact wire: M cap == 32; T = 32 uses fused PCN, T = 33/64/87/96 fall back. */
    {
        MetaPack mp = make_meta(false);
        mp.kv("deepseek41.ple.layers", "");
        mp.m.n_expert = 12;
        mp.kv("deepseek41.expert_count", "12");
        mp.kv("deepseek41.expert_feed_forward_length", "1536");
        const RadModelMeta* meta = mp.build();

        RadEncoding ktq_gu3{}, ktq_dn3{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * 1536, kEmbd, &ktq_gu3) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, 1536, &ktq_dn3) == RAD_OK);

        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu3 }, { "blk.0.ffn_down_exps.", ktq_dn3 },
            { "blk.1.ffn_gate_up_exps.", ktq_gu3 }, { "blk.1.ffn_down_exps.", ktq_dn3 },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 3;
        bctx.max_tok = 96; bctx.max_seqs = 16; bctx.max_ctx = 512; bctx.max_spec = 5;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        check_declared_cap(fb, "ar_mhc_post_collapse_rmsnorm", 4, 32);
        check_declared_cap(fb, "ar_gather_mhc_post_collapse_rmsnorm", 0, -1);

        const RadCtx fc32 = run_step(fb, 3, 32);
        assert(count_issued(fc32, "ar_mhc_post_collapse_rmsnorm") == 4);
        assert(count_issued(fc32, "ar_gather_mhc_post_collapse_rmsnorm") == 0);
        for (int64_t T : { 33, 64, 87, 96 }) {
            const RadCtx fc = run_step(fb, 3, T);
            assert(count_issued(fc, "ar_mhc_post_collapse_rmsnorm") == 0);
            assert(count_issued(fc, "ar_gather_mhc_post_collapse_rmsnorm") == 0);
            assert(count_issued(fc, "all_reduce") >= 4);
        }
    }

    /* 2. TP4 (both exact wire and lossy wire with min_bytes = 128 KiB): M cap == 32. */
    {
        MetaPack mp = make_meta(false);
        mp.kv("deepseek41.ple.layers", "");
        mp.kv("deepseek41.attention.output_group_count", "4");
        const RadModelMeta* meta = mp.build();

        RadEncoding ktq_gu{}, ktq_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);

        for (int lossy : { 0, 1 }) {
            RadBuilder fb{};
            fb.encs = {
                { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
                { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
            };
            RadBuildCtx bctx{};
            bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 4;
            bctx.max_tok = 96; bctx.max_seqs = 16; bctx.max_ctx = 512; bctx.max_spec = 5;
            bctx.tp_wire_lossy = lossy;
            bctx.tp_wire_min_bytes = 128 * 1024;
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

            check_declared_cap(fb, "ar_mhc_post_collapse_rmsnorm", 2, 32);
            check_declared_cap(fb, "ar_gather_mhc_post_collapse_rmsnorm", 0, -1);

            const RadCtx fc32 = run_step(fb, 4, 32);
            assert(count_issued(fc32, "ar_mhc_post_collapse_rmsnorm") == 2);
            assert(count_issued(fc32, "ar_gather_mhc_post_collapse_rmsnorm") == 0);
            for (int64_t T : { 33, 64, 87, 96 }) {
                const RadCtx fc = run_step(fb, 4, T);
                assert(count_issued(fc, "ar_mhc_post_collapse_rmsnorm") == 0);
                assert(count_issued(fc, "ar_gather_mhc_post_collapse_rmsnorm") == 0);
                assert(count_issued(fc, "all_reduce") >= 4);
            }
        }
    }

    /* 3. TP8 exact wire (libr4d_deepseek41): M cap == 64; T = 64 uses fused PCN, T = 65/87/96 fall back. */
    {
        setenv("RADIANCE_DS41_AR8", "1", 1);
        setenv("RADIANCE_DS41_ARGATHER", "1", 1);
        setenv("RADIANCE_DS41_ATTN_PCN", "1", 1);

        MetaPack mp = make_meta(false);
        mp.kv("deepseek41.ple.layers", "");
        mp.kv("deepseek41.attention.output_group_count", "8");
        const RadModelMeta* meta = mp.build();

        RadEncoding ktq_gu{}, ktq_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);

        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
        bctx.max_tok = 96; bctx.max_seqs = 16; bctx.max_ctx = 512; bctx.max_spec = 5;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        check_declared_cap(fb, "ar_mhc_post_collapse_rmsnorm", 4, 64);
        check_declared_cap(fb, "ar_gather_mhc_post_collapse_rmsnorm", 2, 64);

        const RadCtx fc64 = run_step(fb, 8, 64);
        assert(count_issued(fc64, "ar_mhc_post_collapse_rmsnorm") == 2);
        assert(count_issued(fc64, "ar_gather_mhc_post_collapse_rmsnorm") == 2);
        for (int64_t T : { 65, 87, 96 }) {
            const RadCtx fc = run_step(fb, 8, T);
            assert(count_issued(fc, "ar_mhc_post_collapse_rmsnorm") == 0);
            assert(count_issued(fc, "ar_gather_mhc_post_collapse_rmsnorm") == 0);
            assert(count_issued(fc, "all_reduce") >= 4);
        }

        unsetenv("RADIANCE_DS41_AR8");
        unsetenv("RADIANCE_DS41_ARGATHER");
        unsetenv("RADIANCE_DS41_ATTN_PCN");
    }

    std::printf("  -> ar_mhc_pcn row caps (TP3/TP4 M<=32, TP8 M<=64, T=33/65/87/96 fallback) OK\n");
}

static void init_kv_batches(const RadBuilder& fb, int32_t* slots, int32_t* bt, int32_t bt_pitch,
                            int32_t* ctx_len, int32_t* st_idx,
                            std::vector<RadKVGroupBatch>* out) {
    out->assign(fb.kv_groups.size(), RadKVGroupBatch{});
    for (size_t i = 0; i < fb.kv_groups.size(); ++i) {
        (*out)[i].group = (rad_kvgroup)(i + 1);
        (*out)[i].slot_mapping = slots;
        (*out)[i].block_table = bt;
        (*out)[i].block_table_pitch = bt_pitch;
        (*out)[i].seqused = ctx_len;
        (*out)[i].state_index = st_idx;
        (*out)[i].state_index_pitch = 1;
        (*out)[i].block_size = 16;
        (*out)[i].max_blocks = bt_pitch;
    }
}

static void test_ktqi_dense_aq_nt_prep_head_engram_xp_next() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    unsetenv("RADIANCE_DS41_Q_NORM_PAIR");
    unsetenv("RADIANCE_DS41_DEDUP_Q");

    MetaPack mp = make_meta(true);
    mp.kv("deepseek41.attention.output_group_count", "2");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{}, cub_qa{}, cub_kv{}, cub_qb{}, mad_qb{}, cub_o{}, mad_ekv{}, cub_head{}, cub_head_nat{}, mad_dhead{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kQLora, kEmbd, &cub_qa) == RAD_OK);
    assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kHeadDim, kEmbd, &cub_kv) == RAD_OK);
    assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kHeads * kHeadDim, kQLora, &cub_qb) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kHeads * kHeadDim, kQLora, &mad_qb) == RAD_OK);
    assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kEmbd, 2 * kORank, &cub_o) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 3 * kEmbd, 2 * 128, &mad_ekv) == RAD_OK);
    assert(ktqi_encoding_make_r16(80, KTQI_CB_CUB, 0, kVocab, kEmbd, &cub_head) == RAD_OK);
    assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kVocab, kEmbd, &cub_head_nat) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kVocab, kEmbd, &mad_dhead) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 1. TP2: cub + mad dense ktqi, KtqAq/KtqNtPrep, R16 head + DSpark slice, aligned e_kv_rows, xp_next. */
    {
        RadBuilder fb{};
        fb.encs = {
            { "blk.2.output.weight",       mad_dhead },
            { "output.weight",             cub_head },
            { "blk.0.attn_q_a.weight",     cub_qa },
            { "blk.0.attn_kv.weight",      cub_kv },
            { "blk.0.attn_q_b.weight",     cub_qb },
            { "blk.0.attn_output_b.weight", cub_o },
            { "blk.1.attn_q_b.weight",     mad_qb },
            { "blk.1.engram_kv.weight",    mad_ekv },
            { "blk.2.attn_kv.weight",      cub_kv },
            { "blk.0.ffn_gate_up_exps.",   ktq_gu },
            { "blk.0.ffn_down_exps.",      ktq_dn },
            { "blk.1.ffn_gate_up_exps.",   ktq_gu },
            { "blk.1.ffn_down_exps.",      ktq_dn },
            { "blk.2.ffn_gate_up_exps.",   mxfp4 },
            { "blk.2.ffn_down_exps.",      mxfp4 },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 256; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 5;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && !m->wktq.empty());
        assert(m->layers[0].moe.xp_next == &m->layers[1].moe);
        assert(m->layers[1].moe.xp_next == nullptr);
        assert(m->layers[1].e_kv_rows != 0);
        assert(m->head_ktq.r16 && m->head_st.op != 0 && m->head_st.span_op != 0 && m->head_st.gather_op != 0);
        assert(m->dsp.on && m->dsp.head_st.slice_op != 0);
        assert(m->layers[0].xn_prep.op != 0);
        assert(m->layers[0].qb_aq.any() && m->layers[0].qb_prep.op != 0);
        assert(m->layers[1].qb_aq.any());
        assert(m->dsp.ctx_aq.any() && m->dsp.ctx_prep.op != 0);

        /* Verify dead IQR q8/s8 scratch buffers were removed. */
        for (const auto& bf : fb.bufs) {
            assert(bf.name != "iqr_q8" && bf.name != "iqr_s8" &&
                   bf.name != "dspark_iqr_q8" && bf.name != "dspark_iqr_s8");
        }

        int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t seq[8] = { 0 }, out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, bt[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t cu[2] = { 0, 8 }, q_len[1] = { 8 }, ctx_len[1] = { 8 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs;
        init_kv_batches(fb, slots, bt, 8, ctx_len, st_idx, &kvs);

        auto run = [&](int phase, int draft_pass, int64_t n_tok, int64_t n_out) {
            RadCtx fc{};
            fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 2;
            cu[1] = (int32_t)n_tok; q_len[0] = (int32_t)n_tok;
            RadBatch b{};
            b.n_seq = 1; b.n_tok = n_tok; b.max_q_len = n_tok; b.max_ctx_len = 8;
            b.n_out = n_out; b.phase = phase; b.draft_pass = draft_pass;
            b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
            b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
            b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
            deepseek41::step(&fc, &b);
            assert(fc.step_fail.empty());
            return fc;
        };
        RadCtx fc_pf    = run(RAD_PHASE_PREFILL, 0, 8, 1);
        RadCtx fc_dec   = run(RAD_PHASE_DECODE, 0, 1, 1);
        RadCtx fc_ctx   = run(RAD_PHASE_DECODE, -1, 1, 0);
        RadCtx fc_draft = run(RAD_PHASE_DECODE, 1, 5, 5);
        assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc_pf })) == 0);
        assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc_dec, &fc_ctx, &fc_draft })) == 0);
    }

    /* 2. TP8: head_padded=true (32 rows/rank -> 128-row span) and unaligned ktqi e_kv_rows fallback. */
    {
        MetaPack mp8 = make_meta(true);
        const RadModelMeta* meta8 = mp8.build();
        RadBuilder fb{};
        fb.encs = {
            { "output.weight",             cub_head_nat },
            { "blk.1.engram_kv.weight",    mad_ekv },
            { "blk.0.ffn_gate_up_exps.",   ktq_gu },
            { "blk.0.ffn_down_exps.",      ktq_dn },
            { "blk.1.ffn_gate_up_exps.",   ktq_gu },
            { "blk.1.ffn_down_exps.",      ktq_dn },
            { "blk.2.ffn_gate_up_exps.",   mxfp4 },
            { "blk.2.ffn_down_exps.",      mxfp4 },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 5;
        assert(deepseek41::declare(&fb, meta8, &bctx) == RAD_OK);
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && m->head_padded && m->head_rows == 128 && m->head_st.pad_buf != 0);
        assert(m->layers[1].e_kv_rows == 0);

        RadCtx fc{};
        fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 8;
        int32_t tok[1] = { 1 }, pos[1] = { 0 }, seq[1] = { 0 }, out_ids[1] = { 0 };
        int32_t slots[1] = { 0 }, bt[4] = { 0 }, cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 1 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs;
        init_kv_batches(fb, slots, bt, 4, ctx_len, st_idx, &kvs);
        RadBatch b{};
        b.n_seq = 1; b.n_tok = 1; b.max_q_len = 1; b.max_ctx_len = 1; b.n_out = 1;
        b.phase = RAD_PHASE_DECODE; b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
        b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
        b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc })) == 0);
    }

    std::printf("  -> ktqi dense (cub+mad) + KtqAq/KtqNtPrep + R16/padded head + xp_next + lint_step OK\n");
}

static void test_glp_control_vector_and_dspark_coupling() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    unsetenv("RADIANCE_DS41_DSPARK_CAND");
    unsetenv("RADIANCE_DS41_COUPLE_QTEMP");
    setenv("RADIANCE_DS41_AR8", "1", 1);
    setenv("RADIANCE_DS41_ARGATHER", "1", 1);

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 1. GLP control vector: probe flag, refusal with DSpark, and steered vs unsteered TP8 decode/prefill. */
    {
        std::vector<float> dirs((size_t)(kLayers * kEmbd), 0.125f);
        std::vector<float> scales = { 0.0f, 1.0f };
        RadControlVector cv{};
        cv.dir = dirs.data();
        cv.scales = scales.data();
        cv.n_layers = kLayers;
        cv.n_embd = kEmbd;

        MetaPack mp_df = make_meta(true);
        const RadModelMeta* meta_df = mp_df.build();
        RadArchProbe p{};
        assert(deepseek41::probe(meta_df, &p) == RAD_OK);
        assert(p.control_vector_ok == 1 && p.control_vector_glp &&
               std::string(p.control_vector_glp) == "dsv41");

        RadBuilder fb_bad{};
        fb_bad.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
            { "blk.2.ffn_gate_up_exps.", mxfp4 },  { "blk.2.ffn_down_exps.", mxfp4 },
        };
        RadBuildCtx bad_ctx{};
        bad_ctx.rank = 0; bad_ctx.world_size = 8;
        bad_ctx.max_tok = 32; bad_ctx.max_seqs = 4; bad_ctx.max_ctx = 256; bad_ctx.max_spec = 5;
        bad_ctx.cvec = &cv;
        assert(deepseek41::declare(&fb_bad, meta_df, &bad_ctx) == RAD_E_UNSUPPORTED);

        MetaPack mp = make_meta(false);
        mp.kv("deepseek41.ple.layers", "");
        const RadModelMeta* meta = mp.build();
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 0;
        bctx.cvec = &cv;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m && m->cv_on != 0 && !m->overlap);
        assert(m->layers[1].cv_fold != 0 && m->layers[1].cv_dir != 0 && m->cn_fin != 0);

        int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t seq[8] = { 0 }, out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, bt[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 8 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs;
        init_kv_batches(fb, slots, bt, 8, ctx_len, st_idx, &kvs);

        auto run_cv = [&](int cv_flag, int phase, int64_t T) {
            RadCtx fc{};
            fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 8;
            cu[1] = (int32_t)T; q_len[0] = (int32_t)T;
            RadBatch b{};
            b.n_seq = 1; b.n_tok = T; b.max_q_len = T; b.max_ctx_len = 8; b.n_out = 1;
            b.phase = phase; b.control_vector = cv_flag;
            b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
            b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
            b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
            deepseek41::step(&fc, &b);
            assert(fc.step_fail.empty());
            assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc })) == 0);
            assert(count_issued(fc, "hc_project") == (cv_flag ? 1 : 0));
            assert(count_issued(fc, "hc_project_mean") == (cv_flag ? 1 : 0));
        };
        run_cv(1, RAD_PHASE_DECODE, 1);
        run_cv(0, RAD_PHASE_DECODE, 1);
        run_cv(1, RAD_PHASE_PREFILL, 8);
    }

    /* 2. DSpark draft_coupling: dflash_couple_propose, DSPARK_CAND/COUPLE_QTEMP, guards, and lint_step. */
    {
        MetaPack mp = make_meta(true);
        mp.kv("deepseek41.attention.output_group_count", "2");
        const RadModelMeta* meta = mp.build();
        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
            { "blk.2.ffn_gate_up_exps.", mxfp4 },  { "blk.2.ffn_down_exps.", mxfp4 },
        };

        /* coupling + dspark_walk -> refused; invalid cand/qtemp -> RAD_E_INVAL. */
        RadBuildCtx bad{};
        bad.rank = 0; bad.world_size = 2; bad.max_tok = 32; bad.max_seqs = 4; bad.max_ctx = 256;
        bad.max_spec = 5; bad.draft_coupling = 1; bad.dspark_walk = 1;
        assert(deepseek41::declare(&fb, meta, &bad) == RAD_E_UNSUPPORTED);

        bad.dspark_walk = 0;
        setenv("RADIANCE_DS41_DSPARK_CAND", "33", 1);
        assert(deepseek41::declare(&fb, meta, &bad) == RAD_E_INVAL);
        unsetenv("RADIANCE_DS41_DSPARK_CAND");

        setenv("RADIANCE_DS41_COUPLE_QTEMP", "0", 1);
        assert(deepseek41::declare(&fb, meta, &bad) == RAD_E_INVAL);
        unsetenv("RADIANCE_DS41_COUPLE_QTEMP");

        setenv("RADIANCE_DS41_DSPARK_CAND", "4", 1);
        setenv("RADIANCE_DS41_COUPLE_QTEMP", "0.5", 1);
        RadBuilder fb_ok{};
        fb_ok.encs = fb.encs;
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 5;
        bctx.draft_coupling = 1;
        assert(deepseek41::declare(&fb_ok, meta, &bctx) == RAD_OK);
        assert(has_op(fb_ok, "dflash_couple_propose"));
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m && m->dsp.cand == 4 && m->dsp.q_temp == 0.5);

        int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t seq[8] = { 0 }, out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, bt[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int32_t cu[2] = { 0, 5 }, q_len[1] = { 5 }, ctx_len[1] = { 8 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs;
        init_kv_batches(fb_ok, slots, bt, 8, ctx_len, st_idx, &kvs);

        RadCtx fc_noseq{};
        fc_noseq.b = &fb_ok; fc_noseq.slot_base = 0; fc_noseq.rank = 0; fc_noseq.world = 2;
        RadBatch b_noseq{};
        b_noseq.n_seq = 1; b_noseq.n_tok = 5; b_noseq.max_q_len = 5; b_noseq.max_ctx_len = 8;
        b_noseq.n_out = 5; b_noseq.phase = RAD_PHASE_DECODE; b_noseq.draft_pass = 1;
        b_noseq.token_ids = tok; b_noseq.positions = pos; b_noseq.seq_ids = nullptr;
        b_noseq.cu_seqlens = cu; b_noseq.q_lens = q_len; b_noseq.ctx_lens = ctx_len; b_noseq.out_ids = out_ids;
        b_noseq.n_kv_groups = (int)kvs.size(); b_noseq.kv = kvs.data();
        deepseek41::step(&fc_noseq, &b_noseq);
        assert(!fc_noseq.step_fail.empty());

        RadCtx fc_dec{};
        fc_dec.b = &fb_ok; fc_dec.slot_base = 0; fc_dec.rank = 0; fc_dec.world = 2;
        RadBatch b_dec = b_noseq;
        b_dec.seq_ids = seq; b_dec.draft_pass = 0; b_dec.n_out = 1;
        deepseek41::step(&fc_dec, &b_dec);
        assert(fc_dec.step_fail.empty());

        RadCtx fc_ctx{};
        fc_ctx.b = &fb_ok; fc_ctx.slot_base = 0; fc_ctx.rank = 0; fc_ctx.world = 2;
        RadBatch b_ctx = b_noseq;
        b_ctx.seq_ids = seq; b_ctx.draft_pass = -1; b_ctx.n_out = 0;
        deepseek41::step(&fc_ctx, &b_ctx);
        assert(fc_ctx.step_fail.empty());

        RadCtx fc{};
        fc.b = &fb_ok; fc.slot_base = 0; fc.rank = 0; fc.world = 2;
        b_noseq.seq_ids = seq;
        deepseek41::step(&fc, &b_noseq);
        assert(fc.step_fail.empty());
        assert(count_issued(fc, "dflash_couple_propose") == 1);
        assert(rad_fake::report_lint(rad_fake::lint_step(fb_ok, { &fc_dec, &fc_ctx, &fc })) == 0);

        unsetenv("RADIANCE_DS41_DSPARK_CAND");
        unsetenv("RADIANCE_DS41_COUPLE_QTEMP");
    }

    unsetenv("RADIANCE_DS41_AR8");
    unsetenv("RADIANCE_DS41_ARGATHER");
    std::printf("  -> GLP control vector (cv_fold/cv_cn) + DSpark coupling (dflash_couple_propose) OK\n");
}

static void test_expert_rates_custom_order_and_ktq_host_table() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    unsetenv("RADIANCE_DS41_EXPERT_RATES");
    unsetenv("RADIANCE_DS41_EXPERT_ORDER");

    MetaPack mp = make_meta(false);
    mp.kv("deepseek41.attention.output_group_count", "1");
    const RadModelMeta* meta = mp.build();

    /* 1. Multi-rate KTQ expert cohorts + ETP / EXPERT_ORDER guards. */
    {
        RadEncoding ktq_gu3{}, ktq_gu4{}, ktq_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu3) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_CUB, 1, 2 * kFFExp, kEmbd, &ktq_gu4) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);

        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.0.", ktq_gu4 },
            { "blk.0.ffn_gate_up_exps.1.", ktq_gu4 },
            { "blk.0.ffn_gate_up_exps.2.", ktq_gu4 },
            { "blk.0.ffn_gate_up_exps.3.", ktq_gu4 },
            { "blk.0.ffn_gate_up_exps.",   ktq_gu3 },
            { "blk.0.ffn_down_exps.",      ktq_dn },
            { "blk.1.ffn_gate_up_exps.",   ktq_gu3 },
            { "blk.1.ffn_down_exps.",      ktq_dn },
        };

        setenv("RADIANCE_DS41_EXPERT_RATES", "1", 1);

        /* Non-40x384 checkpoint rejects binary EXPERT_ORDER file cleanly. */
        setenv("RADIANCE_DS41_EXPERT_ORDER", "/nonexistent/ds41_order.bin", 1);
        RadBuildCtx bad_ord{};
        bad_ord.rank = 0; bad_ord.world_size = 2; bad_ord.max_tok = 32; bad_ord.max_seqs = 4; bad_ord.max_ctx = 256;
        assert(deepseek41::declare(&fb, meta, &bad_ord) == RAD_E_UNSUPPORTED);
        unsetenv("RADIANCE_DS41_EXPERT_ORDER");

        /* EXPERT_RATES=1 rejects ETP=1 cleanly. */
        setenv("RADIANCE_DS41_ETP", "1", 1);
        RadBuildCtx bad{};
        bad.rank = 0; bad.world_size = 8; bad.max_tok = 32; bad.max_seqs = 4; bad.max_ctx = 256;
        assert(deepseek41::declare(&fb, meta, &bad) == RAD_E_UNSUPPORTED);
        unsetenv("RADIANCE_DS41_ETP");

        RadBuilder fb_ok{};
        fb_ok.encs = fb.encs;
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 2;
        bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256;
        assert(deepseek41::declare(&fb_ok, meta, &bctx) == RAD_OK);
        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m && !m->custom_split && !m->etp);
        assert(m->layers[0].expert_order.size() == (size_t)kExperts);
        assert(m->layers[0].moe.cohorts.size() >= 2);
        bool saw_row_order = false;
        for (const auto& w : fb_ok.weights) {
            if (w.row_order.size() == (size_t)kExperts && w.row_order == m->layers[0].expert_order)
                saw_row_order = true;
        }
        assert(saw_row_order);

        RadCtx fc{};
        fc.b = &fb_ok; fc.slot_base = 0; fc.rank = 0; fc.world = 2;
        int32_t tok[1] = { 1 }, pos[1] = { 0 }, seq[1] = { 0 }, out_ids[1] = { 0 };
        int32_t slots[1] = { 0 }, bt[4] = { 0 }, cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 1 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs;
        init_kv_batches(fb_ok, slots, bt, 4, ctx_len, st_idx, &kvs);
        RadBatch b{};
        b.n_seq = 1; b.n_tok = 1; b.max_q_len = 1; b.max_ctx_len = 1; b.n_out = 1;
        b.phase = RAD_PHASE_DECODE; b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
        b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
        b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
        deepseek41::step(&fc, &b);
        assert(fc.step_fail.empty());
        assert(rad_fake::report_lint(rad_fake::lint_step(fb_ok, { &fc })) == 0);

        unsetenv("RADIANCE_DS41_EXPERT_RATES");
        unsetenv("RADIANCE_DS41_EXPERT_ORDER");
    }

    /* 2. KtqHostTable: ktq_eblock + engram-placement options (disk/ram/vram/invalid) and ktq_hpack. */
    {
        RadEncoding ktq_gu{}, ktq_dn{}, eb{}, hp{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
        assert(ktq_eblock_encoding_make(128, 1024, &eb) == RAD_OK);
        assert(ktq_hpack_encoding_make(128, 128, KTQ_HPACK_I8, RAD_BF16, 0, 128 * 128, &hp) == RAD_OK);

        for (const char* mode : { "disk", "ram", "vram" }) {
            MetaPack mp_opt = make_meta(false);
            mp_opt.kv("deepseek41.attention.output_group_count", "1");
            RadParam opt = RAD_STR("engram-placement", mode);
            mp_opt.build();
            mp_opt.m.options = &opt;
            mp_opt.m.n_options = 1;

            RadBuilder fb{};
            fb.encs = {
                { "per_layer_token_embd.weight", eb },
                { "blk.0.ffn_gate_up_exps.",     ktq_gu },
                { "blk.0.ffn_down_exps.",        ktq_dn },
                { "blk.1.ffn_gate_up_exps.",     ktq_gu },
                { "blk.1.ffn_down_exps.",        ktq_dn },
            };
            RadBuildCtx bctx{};
            bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 1;
            bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256;
            assert(deepseek41::declare(&fb, &mp_opt.m, &bctx) == RAD_OK);
            assert(has_op(fb, "embed_lookup_eblock"));
            const deepseek41::Model* m = deepseek41::models[0].get();
            assert(m && m->ple_host.is_eblock());
            const bool dev = std::strcmp(mode, "disk") != 0;
            assert(m->ple_host.eblock_device() == dev);

            RadCtx fc{};
            fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 1;
            int32_t tok[1] = { 1 }, pos[1] = { 0 }, seq[1] = { 0 }, out_ids[1] = { 0 };
            int32_t slots[1] = { 0 }, bt[4] = { 0 }, cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 1 }, st_idx[1] = { 0 };
            std::vector<RadKVGroupBatch> kvs;
            init_kv_batches(fb, slots, bt, 4, ctx_len, st_idx, &kvs);
            RadBatch b{};
            b.n_seq = 1; b.n_tok = 1; b.max_q_len = 1; b.max_ctx_len = 1; b.n_out = 1;
            b.phase = RAD_PHASE_DECODE; b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
            b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
            b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
            deepseek41::step(&fc, &b);
            assert(fc.step_fail.empty());
            assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc })) == 0);
        }

        /* Invalid engram-placement option returns RAD_E_INVAL. */
        {
            MetaPack mp_bad = make_meta(false);
            RadParam bad_opt = RAD_STR("engram-placement", "bogus");
            mp_bad.build();
            mp_bad.m.options = &bad_opt;
            mp_bad.m.n_options = 1;
            RadBuilder fb{};
            fb.encs = {
                { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
                { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
            };
            RadBuildCtx bctx{};
            bctx.rank = 0; bctx.world_size = 1; bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256;
            assert(deepseek41::declare(&fb, &mp_bad.m, &bctx) == RAD_E_INVAL);
        }

        /* ktq_hpack table uses embed_lookup_packed cleanly. */
        {
            RadBuilder fb{};
            fb.encs = {
                { "per_layer_token_embd.weight", hp },
                { "blk.0.ffn_gate_up_exps.",     ktq_gu },
                { "blk.0.ffn_down_exps.",        ktq_dn },
                { "blk.1.ffn_gate_up_exps.",     ktq_gu },
                { "blk.1.ffn_down_exps.",        ktq_dn },
            };
            RadBuildCtx bctx{};
            bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 1;
            bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256;
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
            assert(has_op(fb, "embed_lookup_packed"));
            const deepseek41::Model* m = deepseek41::models[0].get();
            assert(m && m->ple_host.is_packed());
        }
    }

    std::printf("  -> EXPERT_RATES/EXPERT_ORDER + KtqHostTable (ktq_eblock/engram-placement + ktq_hpack) OK\n");
}

static void test_query_norm_pairs_and_reuse_dedup() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    setenv("RADIANCE_DS41_Q_NORM_PAIR", "1", 1);
    setenv("RADIANCE_DS41_DEDUP_Q", "1", 1);

    MetaPack mp = make_meta(true);
    mp.kv("deepseek41.attention.output_group_count", "1");
    const RadModelMeta* meta = mp.build();

    RadEncoding ktq_gu{}, ktq_dn{};
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
    assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
    const RadEncoding mxfp4 = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding i8a8h = make_i8a8h_enc();

    RadBuilder fb{};
    fb.encs = {
        { "attn_q_a.weight",         i8a8h },
        { "attn_q_b.weight",         i8a8h },
        { "attn_kv.weight",          i8a8h },
        { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
        { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
        { "blk.2.ffn_gate_up_exps.", mxfp4 },  { "blk.2.ffn_down_exps.", mxfp4 },
    };
    fb.shapes["blk.0.attn_q_a.weight"] = { kQLora, kEmbd };
    fb.shapes["blk.0.attn_q_b.weight"] = { kHeads * kHeadDim, kQLora };
    fb.shapes["blk.0.attn_kv.weight"]  = { kHeadDim, kEmbd };
    fb.shapes["blk.1.attn_q_a.weight"] = { kQLora, kEmbd };
    fb.shapes["blk.1.attn_q_b.weight"] = { kHeads * kHeadDim, kQLora };
    fb.shapes["blk.1.attn_kv.weight"]  = { kHeadDim, kEmbd };
    fb.shapes["blk.2.attn_q_a.weight"] = { kQLora, kEmbd };
    fb.shapes["blk.2.attn_q_b.weight"] = { kHeads * kHeadDim, kQLora };
    fb.shapes["blk.2.attn_kv.weight"]  = { kHeadDim, kEmbd };

    RadBuildCtx bctx{};
    bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 1;
    bctx.max_tok = 32; bctx.max_seqs = 4; bctx.max_ctx = 256; bctx.max_spec = 5;
    assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);

    const deepseek41::Model* m = deepseek41::models[0].get();
    assert(m && m->fuse_qb && m->dedup_q);
    assert(m->layers[0].reuse_kv && m->layers[1].reuse_kv);

    int32_t tok[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t seq[8] = { 0 }, out_ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, bt[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 8 }, st_idx[1] = { 0 };
    std::vector<RadKVGroupBatch> kvs;
    init_kv_batches(fb, slots, bt, 8, ctx_len, st_idx, &kvs);

    RadCtx fc{};
    fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 1;
    RadBatch b{};
    b.n_seq = 1; b.n_tok = 1; b.max_q_len = 1; b.max_ctx_len = 8; b.n_out = 1;
    b.phase = RAD_PHASE_DECODE; b.token_ids = tok; b.positions = pos; b.seq_ids = seq;
    b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids;
    b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
    deepseek41::step(&fc, &b);
    assert(fc.step_fail.empty());
    assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc })) == 0);

    RadCtx fc_ctx{};
    fc_ctx.b = &fb; fc_ctx.slot_base = 0; fc_ctx.rank = 0; fc_ctx.world = 1;
    RadBatch b_ctx = b;
    b_ctx.draft_pass = -1; b_ctx.n_out = 0;
    deepseek41::step(&fc_ctx, &b_ctx);
    assert(fc_ctx.step_fail.empty());

    RadCtx fc_draft{};
    fc_draft.b = &fb; fc_draft.slot_base = 0; fc_draft.rank = 0; fc_draft.world = 1;
    cu[1] = 5; q_len[0] = 5; b.n_tok = 5; b.max_q_len = 5; b.n_out = 5; b.draft_pass = 1;
    deepseek41::step(&fc_draft, &b);
    assert(fc_draft.step_fail.empty());
    assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc, &fc_ctx, &fc_draft })) == 0);

    unsetenv("RADIANCE_DS41_Q_NORM_PAIR");
    unsetenv("RADIANCE_DS41_DEDUP_Q");
    std::printf("  -> query_norm_pair + plan_query_pairs (reuse_kv/reuse_context) + lint_step OK\n");
}

static void test_long_ctx_dsa_and_tp_prefetch() {
    unsetenv("RADIANCE_DS41_ETP");
    unsetenv("RADIANCE_DS41_ENGRAM_SPLIT");
    unsetenv("RADIANCE_DS41_E2");
    unsetenv("RADIANCE_DS41_ROUTER1");
    unsetenv("RADIANCE_KTQ_PREFETCH_KB");
    unsetenv("KTQI_PLAIN_DEC");
    unsetenv("RADIANCE_KTQ_PREFETCH_CUB");
    unsetenv("RADIANCE_KTQ_PREFETCH_MAD");
    unsetenv("RADIANCE_KTQ_PREFETCH_KTQ");

    /* 1. Long-context (> 256K, 1M) DSA indexer bounds, shape_probe, and step() parity. */
    {
        MetaPack mp = make_meta(false);
        mp.m.n_ctx_train = 1048576;
        mp.kv("deepseek41.ple.layers", "");
        mp.kv("deepseek41.attention.output_group_count", "8");
        mp.kv("deepseek41.attention.compress_ratios", "1,0");
        mp.kv("deepseek41.attention.kv_source_layers", "0");
        mp.kv("deepseek41.attention.indexer.source_layers", "0");
        mp.kv("deepseek41.attention.indexer.top_k", "512");
        mp.kv("deepseek41.attention.indexer.candidate_source_layer", "0");
        mp.kv("deepseek41.attention.indexer.candidate_top_k_blocks", "16");
        mp.kv("deepseek41.attention.indexer.candidate_block_size", "64");
        const RadModelMeta* meta = mp.build();

        RadEncoding ktq_gu{}, ktq_dn{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);

        RadBuilder fb{};
        fb.encs = {
            { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
            { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
        };
        RadBuildCtx bctx{};
        bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = 8;
        bctx.max_tok = 1024; bctx.max_seqs = 4; bctx.max_ctx = 1048576;
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        assert(deepseek41::declare(&fb, meta, &bctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");

        const deepseek41::Model* m = deepseek41::models[0].get();
        assert(m != nullptr && m->cmax == 1048577);
        assert(m->irows == 256 && m->iparts >= 4 && m->idx_split);
        assert(m->layers[0].i_score != 0 && m->layers[0].i_cand != 0 && m->layers[0].i_topk != 0);

        RadBuilder pb{};
        pb.encs = fb.encs;
        RadBuildCtx pctx = bctx;
        pctx.shape_probe = 1;
        pctx.max_tok = 48;
        assert(deepseek41::declare(&pb, meta, &pctx) == RAD_OK);
        assert(pb.ops.size() == fb.ops.size());
        const deepseek41::Model* pm = deepseek41::models[0].get();
        assert(pm == m && pm->cmax == 1048577 && pm->irows == 256);
        const RecBuf* pscore = rad_fake::find_b(pb, "index_score");
        assert(pscore != nullptr && pscore->d.shape[0] == 48 && pscore->d.shape[1] == 1048577);

        std::vector<int32_t> tok(512, 1), pos(512), seq(512, 0), out_ids(512), slots(512), bt(65536, 0);
        for (int i = 0; i < 512; ++i) { pos[i] = 524288 + i; out_ids[i] = i; slots[i] = i; }
        int32_t cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 524289 }, st_idx[1] = { 0 };
        std::vector<RadKVGroupBatch> kvs;
        init_kv_batches(fb, slots.data(), bt.data(), 65536, ctx_len, st_idx, &kvs);

        auto run = [&](int phase, int64_t T, int32_t ctx_m) {
            RadCtx fc{};
            fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = 8;
            cu[1] = (int32_t)T; q_len[0] = (int32_t)T; ctx_len[0] = ctx_m;
            RadBatch b{};
            b.n_seq = 1; b.n_tok = T; b.max_q_len = T; b.max_ctx_len = ctx_m;
            b.n_out = 1; b.phase = phase; b.draft_pass = 0;
            b.token_ids = tok.data(); b.positions = pos.data(); b.seq_ids = seq.data();
            b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids.data();
            b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
            deepseek41::step(&fc, &b);
            assert(fc.step_fail.empty());
            assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc })) == 0);
        };
        run(RAD_PHASE_DECODE, 1, 524289);
        run(RAD_PHASE_DECODE, 6, 1048570);
        run(RAD_PHASE_PREFILL, 64, 524288);
        run(RAD_PHASE_PREFILL, 512, 1048576);
    }

    /* 2. TP8 weight prefetch: default 16 MiB on temporal weights, weight_prefetch_off=1, KTQ gating, decode vs prefill. */
    {
        setenv("RADIANCE_DS41_AR8", "1", 1);
        setenv("RADIANCE_DS41_ATTN_PCN", "1", 1);
        MetaPack mp1 = make_meta(false);
        mp1.kv("deepseek41.ple.layers", "");
        mp1.kv("deepseek41.attention.output_group_count", "1");
        const RadModelMeta* meta1 = mp1.build();

        MetaPack mp = make_meta(false);
        mp.kv("deepseek41.ple.layers", "");
        mp.kv("deepseek41.attention.output_group_count", "8");
        const RadModelMeta* meta = mp.build();

        RadEncoding ktq_gu{}, ktq_dn{}, cub_qa{}, cub_head{};
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * kFFExp, kEmbd, &ktq_gu) == RAD_OK);
        assert(ktqi_encoding_make(48, KTQI_CB_MAD, 0, kEmbd, kFFExp, &ktq_dn) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kQLora, kEmbd, &cub_qa) == RAD_OK);
        assert(ktqi_encoding_make(80, KTQI_CB_CUB, 0, kVocab, kEmbd, &cub_head) == RAD_OK);

        auto decl_run = [&](int world, int wp_off, bool ktq_dense, bool force_ktq = false) {
            RadBuilder fb{};
            fb.encs = {
                { "blk.0.ffn_gate_up_exps.", ktq_gu }, { "blk.0.ffn_down_exps.", ktq_dn },
                { "blk.1.ffn_gate_up_exps.", ktq_gu }, { "blk.1.ffn_down_exps.", ktq_dn },
            };
            if (ktq_dense) {
                fb.encs.push_back({ "blk.1.attn_q_a.weight", cub_qa });
                fb.encs.push_back({ "output.weight", cub_head });
            }
            RadBuildCtx bctx{};
            bctx.slot_base = 0; bctx.rank = 0; bctx.world_size = world;
            bctx.max_tok = 64; bctx.max_seqs = 4; bctx.max_ctx = 256;
            bctx.weight_prefetch_off = wp_off;
            assert(deepseek41::declare(&fb, (world == 1 ? meta1 : meta), &bctx) == RAD_OK);

            int n_decl_pf = 0;
            for (const auto& o : fb.ops) if (o.op == "prefetch") ++n_decl_pf;
            const bool expect_4 = !ktq_dense || force_ktq;
            if (world <= 1 || wp_off) assert(n_decl_pf == 0);
            else if (expect_4)        assert(n_decl_pf == 4); /* 2 layers * (sh_gate_up + next/head) */
            else                      assert(n_decl_pf == 2); /* sh_gate_up only when KTQI_PLAIN_DEC=0 */

            std::vector<int32_t> tok(64, 1), pos(64), seq(64, 0), out_ids(64), slots(64), bt(64, 0);
            for (int i = 0; i < 64; ++i) { pos[i] = i; out_ids[i] = i; slots[i] = i; }
            int32_t cu[2] = { 0, 1 }, q_len[1] = { 1 }, ctx_len[1] = { 8 }, st_idx[1] = { 0 };
            std::vector<RadKVGroupBatch> kvs;
            init_kv_batches(fb, slots.data(), bt.data(), 64, ctx_len, st_idx, &kvs);

            auto step_n = [&](int phase, int64_t T) {
                RadCtx fc{};
                fc.b = &fb; fc.slot_base = 0; fc.rank = 0; fc.world = world;
                cu[1] = (int32_t)T; q_len[0] = (int32_t)T;
                RadBatch b{};
                b.n_seq = 1; b.n_tok = T; b.max_q_len = T; b.max_ctx_len = 8;
                b.n_out = 1; b.phase = phase; b.draft_pass = 0;
                b.token_ids = tok.data(); b.positions = pos.data(); b.seq_ids = seq.data();
                b.cu_seqlens = cu; b.q_lens = q_len; b.ctx_lens = ctx_len; b.out_ids = out_ids.data();
                b.n_kv_groups = (int)kvs.size(); b.kv = kvs.data();
                deepseek41::step(&fc, &b);
                assert(fc.step_fail.empty());
                assert(rad_fake::report_lint(rad_fake::lint_step(fb, { &fc })) == 0);
                return count_issued(fc, "prefetch");
            };

            const int dec1  = step_n(RAD_PHASE_DECODE, 1);
            const int dec32 = step_n(RAD_PHASE_DECODE, 32);
            const int dec33 = step_n(RAD_PHASE_DECODE, 33);
            const int pf8   = step_n(RAD_PHASE_PREFILL, 8);
            if (world <= 1 || wp_off) {
                assert(dec1 == 0 && dec32 == 0 && dec33 == 0 && pf8 == 0);
            } else if (expect_4) {
                assert(dec1 == 4 && dec32 == 4 && dec33 == 0 && pf8 == 0);
            } else {
                assert(dec1 == 2 && dec32 == 2 && dec33 == 0 && pf8 == 0);
            }
        };

        decl_run(1, 0, false);
        decl_run(8, 1, false);
        decl_run(8, 0, false);
        decl_run(8, 0, true);
        setenv("RADIANCE_KTQ_PREFETCH_KTQ", "1", 1);
        decl_run(8, 0, true, true);
        unsetenv("RADIANCE_KTQ_PREFETCH_KTQ");
        unsetenv("RADIANCE_DS41_AR8");
        unsetenv("RADIANCE_DS41_ATTN_PCN");
    }

    std::printf("  -> long-ctx (> 256K / 1M) DSA indexer + TP8 weight prefetch (16 MiB, weight_prefetch_off, KTQ gating) OK\n");
}

}  /* namespace */

int main() {
    std::printf("deepseek41_ktq_test (ABI %u):\n", RAD_ABI_VERSION);
    test_probe();
    test_tp8_mod4_etp_and_dspark();
    test_multi_instance_trims_pcn3_and_draft_head_off();
    test_mixed_trunk_ktq_mxfp4_and_tp8_allgather_f32();
    test_tp8_all_fusions_and_dspark_fast();
    test_iqr_dense_optional_walk_and_vision_groups();
    test_iqr_iq8r_head_o_a_and_encoding_guards();
    test_uneven_tp8_ktq_and_iq8r_shared_experts();
    test_mzero_tp8_tp4_collective_parity_and_rotary_guards();
    test_bpos_liveness_idx_range_shape_probe_and_v211_parity();
    test_ar_mhc_pcn_row_caps_tp3_tp4_tp8();
    test_ktqi_dense_aq_nt_prep_head_engram_xp_next();
    test_glp_control_vector_and_dspark_coupling();
    test_expert_rates_custom_order_and_ktq_host_table();
    test_query_norm_pairs_and_reuse_dedup();
    test_long_ctx_dsa_and_tp_prefetch();
    std::printf("ALL deepseek41_ktq_test CHECKS PASSED\n");
    return 0;
}
