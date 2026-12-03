/* qwen4exp_exl3_test.cpp -- synthetic dummy integration tests for qwen4exp_exl3 and
 * qwen4moe_exl3 covering:
 *   1. Qwen4-MoE (huggingface/transformers#51678 defaults: 2048 hidden, 16Q/2KV, 512E x 512
 *      top-10, indexer_head_dim=256, hc_lowrank=320, layer_types="indexed_attention") on TP1/TP2/TP4.
 *   2. Qwen4-35B-A3B-1118 (sgl-amd-mono#227: 2048 hidden, 16Q/2KV, 256E x 512 top-8,
 *      indexer_head_dim=128, hc_lowrank=256, output_gate_type="sigmoid", PLE on layer 2, MTP head)
 *      on TP1/TP2/TP4.
 *   3. Qwen3.8-Flash-Next (2560 hidden, 24Q/2KV, 512E x 640 top-10, hc_lowrank=320) verifying
 *      expert-parallel fallback at TP2 when 640 does not divide evenly by 128 * world.
 *   4. Optional QSA disabled mode (dense kv_block=16).
 *   5. Refusal tests for invalid metadata and non-EXL3 routed experts.
 */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "exl3i_encoding.h"
#include "rad_test.h"

#include <cstring>
#include <string>
#include <vector>

namespace {

int     TEST_EXPERTS_PLAIN = 0;
int     TEST_DENSE_EXL3    = 1;
int64_t TEST_N_EMBD        = 2048;
int64_t TEST_N_FF_EXP      = 512;
int64_t TEST_N_FF_SHEXP    = 512;
int64_t TEST_N_FF_DENSE    = 12288;
int64_t TEST_Q_DIM         = 4096;
int64_t TEST_KV_DIM        = 512;
int64_t TEST_GDN_CONV_DIM  = 8192;
int64_t TEST_GDN_V_DIM     = 4096;
int64_t TEST_GDN_NV        = 32;

int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                         int64_t* shape, uint32_t* rank) {
    if (!source) return rad_weight_encoding(b, source, out, shape, rank);

    auto ret_exl3 = [&](int64_t rows, int64_t cols, int stacked, int m) -> int {
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return exl3i_encoding_make(m, EXL3I_CB_MAD, stacked, rows, cols, out);
    };
    auto ret_bf16 = [&](int64_t rows, int64_t cols) -> int {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = rows; shape[1] = cols; }
        if (rank) *rank = 2;
        return RAD_OK;
    };

    /* Routed experts: EXL3-V3 (format 15) unless refusal test asks for plain BF16. */
    if (std::strstr(source, ".ffn_gate_up_exps.")) {
        return TEST_EXPERTS_PLAIN ? ret_bf16(2 * TEST_N_FF_EXP, TEST_N_EMBD)
                                  : ret_exl3(2 * TEST_N_FF_EXP, TEST_N_EMBD, 1, 56);
    }
    if (std::strstr(source, ".ffn_down_exps.")) {
        return TEST_EXPERTS_PLAIN ? ret_bf16(TEST_N_EMBD, TEST_N_FF_EXP)
                                  : ret_exl3(TEST_N_EMBD, TEST_N_FF_EXP, 0, 64);
    }

    /* Shared expert: BF16 or EXL3. */
    if (std::strstr(source, ".ffn_gate_up_shexp"))
        return ret_bf16(2 * TEST_N_FF_SHEXP, TEST_N_EMBD);
    if (std::strstr(source, ".ffn_down_shexp"))
        return ret_bf16(TEST_N_EMBD, TEST_N_FF_SHEXP);
    if (std::strstr(source, ".ffn_gate_shexp"))
        return ret_bf16(1, TEST_N_EMBD);

    /* Dense trunk projections: EXL3-V3 when TEST_DENSE_EXL3, else plain BF16. */
    if (TEST_DENSE_EXL3) {
        if (std::strstr(source, ".attn_qg.weight"))
            return ret_exl3(2 * TEST_Q_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".attn_k.weight") || std::strstr(source, ".attn_v.weight"))
            return ret_exl3(TEST_KV_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".attn_output.weight"))
            return ret_exl3(TEST_N_EMBD, TEST_Q_DIM, 0, 80);
        if (std::strstr(source, ".ssm_qkv.weight"))
            return ret_exl3(TEST_GDN_CONV_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".ssm_z.weight"))
            return ret_exl3(TEST_GDN_V_DIM, TEST_N_EMBD, 0, 80);
        if (std::strstr(source, ".ssm_out.weight"))
            return ret_exl3(TEST_N_EMBD, TEST_GDN_V_DIM, 0, 80);
        if (std::strstr(source, ".ffn_gate_up.weight"))
            return ret_exl3(2 * TEST_N_FF_DENSE, TEST_N_EMBD, 1, 64);
        if (std::strstr(source, ".ffn_down.weight"))
            return ret_exl3(TEST_N_EMBD, TEST_N_FF_DENSE, 0, 64);
    }
    if (std::strstr(source, ".ssm_a.") || std::strstr(source, ".ssm_b."))
        return ret_bf16(TEST_GDN_NV, TEST_N_EMBD);

    return rad_weight_encoding(b, source, out, shape, rank);
}

}  /* namespace */

#define rad_weight_encoding test_weight_encoding
#include "../qwen4exp_exl3.cpp"
#undef rad_weight_encoding

#undef QWEN4_EXL3_NS
#undef QWEN4_EXL3_ARCH_ID
#undef QWEN4_EXL3_META_PREFIX
#undef QWEN4_EXL3_DESC
#define rad_weight_encoding test_weight_encoding
#define QWEN4_EXL3_NS qwen4moe_exl3
#define QWEN4_EXL3_ARCH_ID "qwen4moe"
#define QWEN4_EXL3_META_PREFIX "qwen4moe"
#define QWEN4_EXL3_DESC "Qwen4-MoE test build"
#include "../qwen4exp_exl3.cpp"
#undef QWEN4_EXL3_DESC
#undef QWEN4_EXL3_META_PREFIX
#undef QWEN4_EXL3_ARCH_ID
#undef QWEN4_EXL3_NS
#undef rad_weight_encoding

#undef QWEN4_EXL3_DENSE
#define rad_weight_encoding test_weight_encoding
#define QWEN4_EXL3_DENSE 1
#define QWEN4_EXL3_NS qwen4_exl3
#define QWEN4_EXL3_ARCH_ID "qwen4"
#define QWEN4_EXL3_META_PREFIX "qwen4"
#define QWEN4_EXL3_DESC "Qwen4 dense test build"
#include "../qwen4exp_exl3.cpp"
#undef QWEN4_EXL3_DESC
#undef QWEN4_EXL3_META_PREFIX
#undef QWEN4_EXL3_ARCH_ID
#undef QWEN4_EXL3_NS
#undef QWEN4_EXL3_DENSE
#undef rad_weight_encoding

namespace {

struct MetaVec {
    std::vector<std::string> keys;
    std::vector<std::string> vals;
    std::vector<const char*> kptrs;
    std::vector<const char*> vptrs;

    void add(const char* k, const char* v) {
        keys.emplace_back(k);
        vals.emplace_back(v);
    }

    RadModelMeta build(const char* arch_id, int64_t n_layer, int64_t n_embd,
                       int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                       int64_t n_ff, int64_t n_vocab = 248320) {
        kptrs.clear();
        vptrs.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kptrs.push_back(keys[i].c_str());
            vptrs.push_back(vals[i].c_str());
        }
        RadModelMeta m{};
        m.arch_id     = arch_id;
        m.quant       = "exl3";
        m.n_layers    = n_layer;
        m.n_embd      = n_embd;
        m.n_head      = n_head;
        m.n_head_kv   = n_head_kv;
        m.head_dim    = head_dim;
        m.n_ff        = n_ff;
        m.n_vocab     = n_vocab;
        m.rms_eps     = 1e-6f;
        m.rope_theta  = 10000000.0f;
        m.rope_scale  = 1.0f;
        m.n_kv        = (int)kptrs.size();
        m.kv_key      = kptrs.data();
        m.kv_val      = vptrs.data();
        return m;
    }
};

RadBuildCtx make_ctx(int rank = 0, int world = 1, int max_spec = 0) {
    RadBuildCtx c{};
    c.rank       = rank;
    c.world_size = world;
    c.max_tok    = 64;
    c.max_seqs   = 4;
    c.max_ctx    = 8192;
    c.max_spec   = max_spec;
    c.kv_dtype   = RAD_BF16;
    return c;
}

bool has_op(const RadBuilder& fb, const char* op_name) {
    for (const auto& o : fb.ops)
        if (o.op == op_name) return true;
    return false;
}

int count_op(const RadBuilder& fb, const char* op_name) {
    int n = 0;
    for (const auto& o : fb.ops)
        if (o.op == op_name) ++n;
    return n;
}

void run_dummy_step(RadBuilder& fb, int64_t n_tok, int phase, int max_ctx_len,
                    void (*step_fn)(RadCtx*, const RadBatch*),
                    uint64_t (*pk_fn)(RadCtx*, const RadBatch*, const int32_t*) = nullptr,
                    uint64_t* out_pk = nullptr) {
    RadCtx ctx{};
    ctx.b = &fb;
    ctx.rank = 0;
    ctx.world = 1;
    ctx.slot_base = 0;
    std::vector<int32_t> tok_ids((size_t)n_tok, 42);
    std::vector<int32_t> pos((size_t)n_tok);
    std::vector<int32_t> slots((size_t)n_tok);
    for (int64_t i = 0; i < n_tok; ++i) {
        pos[(size_t)i] = max_ctx_len + (int32_t)i;
        slots[(size_t)i] = (int32_t)i;
    }
    int32_t cu[2] = { 0, (int32_t)n_tok };
    int32_t ctx_lens[1] = { max_ctx_len };
    int32_t seqused[1] = { max_ctx_len + (int32_t)n_tok };
    int32_t btable[16] = { 0, 1, 2, 3 };
    int32_t sidx[1] = { 0 };
    int32_t num_acc[1] = { 1 };
    int32_t out_ids[1] = { (int32_t)(n_tok - 1) };

    std::vector<RadKVGroupBatch> kvb;
    std::vector<int32_t> used_max;
    for (size_t g = 0; g < fb.kv_groups.size(); ++g) {
        RadKVGroupBatch kb{};
        kb.group = (rad_kvgroup)(g + 1);
        kb.slot_mapping = slots.data();
        kb.block_table = btable;
        kb.block_table_pitch = 4;
        kb.seqused = seqused;
        kb.state_index = sidx;
        kb.state_index_pitch = 1;
        kvb.push_back(kb);
        used_max.push_back(seqused[0]);
    }

    RadBatch batch{};
    batch.n_tok        = n_tok;
    batch.n_seq        = 1;
    batch.n_out        = 1;
    batch.phase        = phase;
    batch.max_q_len    = (int32_t)n_tok;
    batch.max_ctx_len  = max_ctx_len;
    batch.token_ids    = tok_ids.data();
    batch.positions    = pos.data();
    batch.cu_seqlens   = cu;
    batch.ctx_lens     = ctx_lens;
    batch.num_accepted = num_acc;
    batch.out_ids      = out_ids;
    batch.kv           = kvb.data();
    batch.n_kv_groups  = (int)kvb.size();
    batch.kv_used_max_h = used_max.data();

    if (pk_fn && out_pk) *out_pk = pk_fn(&ctx, &batch, used_max.data());
    step_fn(&ctx, &batch);
}

}  /* namespace */

/* 1. Qwen4-MoE (huggingface/transformers#51678 defaults) across TP1, TP2, TP4. */
TEST(qwen4moe_pr51678_defaults_declare_and_step_tp1_tp2_tp4) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_EXL3    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("layer_types",
           "[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"indexed_attention\"]");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "512");
    mv.add("num_experts_per_tok", "10");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("norm_topk_prob", "1");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "256");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");

    const RadModelMeta meta = mv.build("qwen4moe", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        const RadBuildCtx ctx = make_ctx(0, world, 0);
        const int rc = qwen4moe_exl3::declare(&fb, &meta, &ctx);
        REQUIRE_EQ(rc, RAD_OK);

        /* Verify width-sharded TP on 512-wide EXL3-V3 experts: 512 / world per rank. */
        const auto& m = qwen4moe_exl3::g_model[0];
        CHECK_EQ(m.moecfg.n_expert, 512LL);
        CHECK_EQ(m.moecfg.n_ff_exp, 512LL / world);
        CHECK_EQ(m.moecfg.expert_base, 0LL);
        CHECK(m.has_qsa);
        CHECK_EQ(m.qsacfg.head_dim, 256LL);
        CHECK_EQ(m.g.gqa(), world == 4 ? 4LL : 8LL);

        CHECK(has_op(fb, "hc_enter"));
        CHECK(has_op(fb, "hc_read"));
        CHECK(has_op(fb, "hc_write"));
        CHECK(has_op(fb, "exl3i_dense"));
        CHECK(has_op(fb, "moe_exl3_gate_up"));
        CHECK(has_op(fb, "moe_exl3_down"));
        CHECK(has_op(fb, "qsa_score"));
        CHECK(has_op(fb, "qsa_select"));
        CHECK(has_op(fb, "gdn_recurrent_update"));

        /* Step decode (below and above QSA exactness bound 2051) and prefill. */
        uint64_t pk_lo = 0, pk_hi = 0, pk_pre = 0;
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 64, qwen4moe_exl3::step,
                       qwen4moe_exl3::pass_key, &pk_lo);
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 4096, qwen4moe_exl3::step,
                       qwen4moe_exl3::pass_key, &pk_hi);
        run_dummy_step(fb, 8, RAD_PHASE_PREFILL, 0, qwen4moe_exl3::step,
                       qwen4moe_exl3::pass_key, &pk_pre);
        CHECK(pk_lo != 0);
        CHECK(pk_hi != 0);
        CHECK(pk_lo != pk_hi);   /* Exactness side bit toggles across budget + ratio - 1. */
        CHECK(pk_pre != 0);      /* Generalized pass_key accepts gqa=8 (TP1/2) and gqa=4 (TP4). */
    }
}

/* 2. Qwen4-35B-A3B-1118 (sgl-amd-mono#227) with PLE on layer 2 + MTP draft head. */
TEST(qwen4exp_pr227_35b_a3b_with_ple_and_mtp_tp1_tp2_tp4) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_EXL3    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "256");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "256");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");
    mv.add("ple_layer_ids", "[2]");
    mv.add("ple_embed_dim", "2048");
    mv.add("ple_conv_kernel_size", "4");
    mv.add("ngram_size", "3");
    mv.add("heads_per_ngram", "8");
    mv.add("ngram_vocab_size_base", "1024");
    mv.add("make_ngram_vocab_size_divisible_by", "128");
    mv.add("split_ngram_parts", "4");
    mv.add("eos_token_id", "248044");
    mv.add("mtp_num_hidden_layers", "1");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 2, 256, 512);

    for (int world : {1, 2, 4}) {
        RadBuilder fb;
        const RadBuildCtx ctx = make_ctx(0, world, /*max_spec=*/3);
        const int rc = qwen4exp_exl3::declare(&fb, &meta, &ctx);
        REQUIRE_EQ(rc, RAD_OK);

        const auto& m = qwen4exp_exl3::g_model[0];
        CHECK_EQ(m.ples.size(), (size_t)1);
        CHECK_EQ(m.ples[0].layer, 1LL);   /* 1-indexed [2] -> 0-indexed layer 1 */
        CHECK(m.have_mtp);
        CHECK_EQ(m.qsacfg.head_dim, 128LL);
        CHECK(has_op(fb, "ngram_ids"));
        CHECK(has_op(fb, "ple_gate"));
        CHECK(has_op(fb, "ple_conv"));
        CHECK(has_op(fb, "mtp_enter"));

        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 32, qwen4exp_exl3::step);
    }
}

/* 3. Qwen3.8-Flash-Next (2560 hidden, 24Q/2KV, 512E x 640 top-10): EP fallback at TP2. */
TEST(qwen4exp_flash_next_ep_fallback_at_tp2) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_EXL3    = 1;
    TEST_N_EMBD        = 2560;
    TEST_N_FF_EXP      = 640;
    TEST_N_FF_SHEXP    = 640;
    TEST_Q_DIM         = 6144;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 10240;
    TEST_GDN_V_DIM     = 6144;
    TEST_GDN_NV        = 48;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "48");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("output_gate_type", "sigmoid");
    mv.add("num_experts", "512");
    mv.add("num_experts_per_tok", "10");
    mv.add("shared_expert_intermediate_size", "640");
    mv.add("indexer_n_heads", "4");
    mv.add("indexer_kv_heads", "1");
    mv.add("indexer_head_dim", "128");
    mv.add("indexer_budget", "2048");
    mv.add("indexer_compress_ratio", "4");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2560, 24, 2, 256, 640);

    RadBuilder fb;
    const RadBuildCtx ctx = make_ctx(/*rank=*/1, /*world=*/2, 0);
    const int rc = qwen4exp_exl3::declare(&fb, &meta, &ctx);
    REQUIRE_EQ(rc, RAD_OK);

    const auto& m = qwen4exp_exl3::g_model[1];
    /* 640 % (128 * 2) != 0 -> automatic whole-expert EP: rank 1 owns [256, 512) at full 640. */
    CHECK_EQ(m.moecfg.n_expert, 256LL);
    CHECK_EQ(m.moecfg.expert_base, 256LL);
    CHECK_EQ(m.moecfg.n_ff_exp, 640LL);
    CHECK_EQ(m.g.gqa(), 12LL);
}

/* 4. Qwen4-Exp with QSA fields omitted: dense attention with kv_block=16 and no QSA ops. */
TEST(qwen4exp_without_qsa_uses_dense_block_16) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_EXL3    = 0;   /* Also verify BF16 dense trunk + EXL3-V3 routed experts mix. */
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    MetaVec mv;
    mv.add("hc_count", "4");
    mv.add("hc_lowrank", "320");
    mv.add("partial_rotary_factor", "0.25");
    mv.add("full_attention_interval", "4");
    mv.add("linear_num_key_heads", "16");
    mv.add("linear_num_value_heads", "32");
    mv.add("linear_key_head_dim", "128");
    mv.add("linear_value_head_dim", "128");
    mv.add("linear_conv_kernel_dim", "4");
    mv.add("num_experts", "64");
    mv.add("num_experts_per_tok", "8");
    mv.add("shared_expert_intermediate_size", "512");

    const RadModelMeta meta = mv.build("qwen4exp", /*n_layer=*/4, 2048, 16, 2, 256, 512);
    RadBuilder fb;
    const RadBuildCtx ctx = make_ctx(0, 1, 0);
    const int rc = qwen4exp_exl3::declare(&fb, &meta, &ctx);
    REQUIRE_EQ(rc, RAD_OK);

    const auto& m = qwen4exp_exl3::g_model[0];
    CHECK(!m.has_qsa);
    CHECK_EQ(count_op(fb, "qsa_score"), 0);
    CHECK_EQ(m.layers[3].attn.kv_block, (int64_t)rad::arch::RAD_KV_BLOCK);
    CHECK(std::strcmp(m.gcfg.act, "silu") == 0);   /* output_gate_type omitted -> hidden_act silu */
}

/* 5. Refusal tests: invalid configs and non-EXL3 routed experts are rejected cleanly. */
TEST(invalid_configs_and_plain_experts_are_refused) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_EXL3    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_EXP      = 512;
    TEST_N_FF_SHEXP    = 512;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    auto base_mv = []() {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("full_attention_interval", "4");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("num_experts", "64");
        mv.add("num_experts_per_tok", "8");
        mv.add("shared_expert_intermediate_size", "512");
        return mv;
    };

    const RadBuildCtx ctx = make_ctx(0, 1, 0);

    /* (a) hc_count <= 1 refused. */
    {
        MetaVec mv;
        mv.add("hc_count", "1");
        mv.add("hc_lowrank", "320");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_exl3::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (b) Unsupported output_gate_type refused. */
    {
        MetaVec mv = base_mv();
        mv.add("output_gate_type", "gelu");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_exl3::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (c) Unsupported layer_types entry refused. */
    {
        MetaVec mv = base_mv();
        mv.add("layer_types",
               "[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"bogus_attn\"]");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_exl3::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (d) QSA indexer_kv_heads != 1 refused. */
    {
        MetaVec mv = base_mv();
        mv.add("indexer_n_heads", "4");
        mv.add("indexer_kv_heads", "2");
        mv.add("indexer_head_dim", "256");
        mv.add("indexer_budget", "2048");
        mv.add("indexer_compress_ratio", "4");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_exl3::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (e) PLE placed on a full/indexed attention layer (1-indexed layer 4) refused. */
    {
        MetaVec mv = base_mv();
        mv.add("ple_layer_ids", "[4]");
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_exl3::declare(&fb, &meta, &ctx),
                 RAD_E_INVAL);
    }

    /* (f) Non-EXL3 (plain BF16) routed experts refused with RAD_E_DTYPE. */
    {
        TEST_EXPERTS_PLAIN = 1;
        MetaVec mv = base_mv();
        const RadModelMeta meta = mv.build("qwen4moe", 4, 2048, 16, 2, 256, 512);
        RadBuilder fb;
        CHECK_EQ(qwen4moe_exl3::declare(&fb, &meta, &ctx),
                 RAD_E_DTYPE);
        TEST_EXPERTS_PLAIN = 0;
    }
}

/* ----------------------------------------------------------------------------
 * Test 6: Qwen4 dense (huggingface/transformers#51678 Qwen4TextConfig defaults:
 * hidden=2048, intermediate=12288, 16Q/2KV, head_dim=256, indexer_n_heads=16,
 * indexer_head_dim=256, hc_count=4, hc_lowrank=320) on TP1/TP2/TP4 + MTP + refusals.
 * ---------------------------------------------------------------------------- */
TEST(qwen4_dense_pr51678_tp1_tp2_tp4_and_mtp) {
    TEST_EXPERTS_PLAIN = 0;
    TEST_DENSE_EXL3    = 1;
    TEST_N_EMBD        = 2048;
    TEST_N_FF_DENSE    = 12288;
    TEST_Q_DIM         = 4096;
    TEST_KV_DIM        = 512;
    TEST_GDN_CONV_DIM  = 8192;
    TEST_GDN_V_DIM     = 4096;
    TEST_GDN_NV        = 32;

    for (int world : {1, 2, 4}) {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("layer_types",
               "[\"linear_attention\",\"linear_attention\",\"linear_attention\","
               "\"indexed_attention\"]");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("output_gate_type", "silu");
        mv.add("indexer_n_heads", "16");
        mv.add("indexer_kv_heads", "1");
        mv.add("indexer_head_dim", "256");
        mv.add("indexer_budget", "2048");
        mv.add("indexer_compress_ratio", "4");
        mv.add("mtp_num_hidden_layers", "1");

        const RadModelMeta meta = mv.build("qwen4", 4, 2048, 16, 2, 256, 12288);
        const RadBuildCtx ctx = make_ctx(0, world, 1);

        RadBuilder fb;
        REQUIRE_EQ(qwen4_exl3::declare(&fb, &meta, &ctx), RAD_OK);

        const auto& m = qwen4_exl3::g_model[0];
        CHECK_EQ(m.g.n_ff, 12288LL / world);
        CHECK_EQ(m.g.gqa(), world == 4 ? 4LL : 8LL);
        CHECK(m.has_qsa);
        CHECK_EQ(m.qsacfg.heads, 16LL);
        CHECK_EQ(m.qsacfg.head_dim, 256LL);
        CHECK(m.have_mtp);

        /* Dense SwiGLU MLP + trunk projections use exl3i_dense; zero routed MoE ops. */
        CHECK(count_op(fb, "exl3i_dense") > 0);
        CHECK_EQ(count_op(fb, "moe_exl3_gate_up"), 0);
        CHECK_EQ(count_op(fb, "moe_exl3_down"), 0);
        CHECK_EQ(count_op(fb, "silu_mul"), 5); /* 4 trunk layers + 1 MTP layer */
        CHECK_EQ(count_op(fb, "qsa_score"), 2); /* 1 trunk QSA layer + 1 MTP QSA layer */
        CHECK(has_op(fb, "hc_read"));
        CHECK(has_op(fb, "hc_write"));
        CHECK_EQ(count_op(fb, "mtp_enter"), 1);

        /* Exercise decode, prefill, pass_key, and MTP draft pass. */
        uint64_t pk_lo = 0, pk_hi = 0, pk_pre = 0;
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 64, qwen4_exl3::step,
                       qwen4_exl3::pass_key, &pk_lo);
        run_dummy_step(fb, 1, RAD_PHASE_DECODE, 4096, qwen4_exl3::step,
                       qwen4_exl3::pass_key, &pk_hi);
        run_dummy_step(fb, 8, RAD_PHASE_PREFILL, 0, qwen4_exl3::step,
                       qwen4_exl3::pass_key, &pk_pre);
        CHECK(pk_lo != 0);
        CHECK(pk_hi != 0);
        CHECK(pk_lo != pk_hi);
        CHECK(pk_pre != 0);

        RadCtx dc{};
        dc.b = &fb;
        dc.rank = 0;
        dc.world = world;
        dc.slot_base = 0;
        int32_t tok_ids[2] = {10, 20};
        int32_t out_ids[1] = {1};
        int32_t pos[2] = {0, 1};
        int32_t slots[2] = {0, 1};
        int32_t ctx_lens[1] = {2};
        int32_t seqused[1] = {4};
        int32_t btable[16] = {0, 1, 2, 3};
        int32_t sidx[1] = {0};
        int32_t cu[2] = {0, 2};
        std::vector<RadKVGroupBatch> kvs;
        for (size_t gi = 0; gi < fb.kv_groups.size(); ++gi) {
            RadKVGroupBatch kb{};
            kb.group = (rad_kvgroup)(gi + 1);
            kb.slot_mapping = slots;
            kb.block_table = btable;
            kb.block_table_pitch = 4;
            kb.seqused = seqused;
            kb.state_index = sidx;
            kb.state_index_pitch = 1;
            kvs.push_back(kb);
        }
        RadBatch bd{};
        bd.n_tok = 2;
        bd.n_seq = 1;
        bd.n_out = 1;
        bd.phase = RAD_PHASE_DECODE;
        bd.draft_pass = -1;
        bd.max_q_len = 2;
        bd.max_ctx_len = 2;
        bd.token_ids = tok_ids;
        bd.out_ids = out_ids;
        bd.positions = pos;
        bd.ctx_lens = ctx_lens;
        bd.cu_seqlens = cu;
        bd.kv = kvs.data();
        bd.n_kv_groups = (int)kvs.size();
        qwen4_exl3::step(&dc, &bd);
        CHECK(!dc.issues.empty());
    }

    /* Dense Qwen4 refusals: routed experts and PLE tables must both be rejected. */
    const RadBuildCtx ctx = make_ctx(0, 1, 0);
    {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("full_attention_interval", "4");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("num_experts", "64");
        const RadModelMeta meta = mv.build("qwen4", 4, 2048, 16, 2, 256, 12288);
        RadBuilder fb;
        CHECK_EQ(qwen4_exl3::declare(&fb, &meta, &ctx), RAD_E_INVAL);
    }
    {
        MetaVec mv;
        mv.add("hc_count", "4");
        mv.add("hc_lowrank", "320");
        mv.add("partial_rotary_factor", "0.25");
        mv.add("full_attention_interval", "4");
        mv.add("linear_num_key_heads", "16");
        mv.add("linear_num_value_heads", "32");
        mv.add("linear_key_head_dim", "128");
        mv.add("linear_value_head_dim", "128");
        mv.add("linear_conv_kernel_dim", "4");
        mv.add("ple_layer_ids", "[2]");
        const RadModelMeta meta = mv.build("qwen4", 4, 2048, 16, 2, 256, 12288);
        RadBuilder fb;
        CHECK_EQ(qwen4_exl3::declare(&fb, &meta, &ctx), RAD_E_INVAL);
    }
}

RAD_TEST_MAIN()
