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
    bctx.max_spec = 8; /* max_spec > blk (5): relaxed per upstream PR #1432 */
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

    /* Verify attention-zero rank omits rotary tables (PR #1369) and shape_probe shrinks index_score (PR #1368). */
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

}  /* namespace */

int main() {
    std::printf("deepseek41_ktq_test (ABI %u):\n", RAD_ABI_VERSION);
    test_probe();
    test_tp8_mod4_etp_and_dspark();
    test_multi_instance_trims_pcn3_and_draft_head_off();
    test_mixed_trunk_ktq_mxfp4_and_tp8_allgather_f32();
    test_tp8_all_fusions_and_dspark_fast();
    test_iqr_dense_optional_walk_and_vision_groups();
    std::printf("ALL deepseek41_ktq_test CHECKS PASSED\n");
    return 0;
}
