/* bailing_exl3_test.cpp -- host unit test for bailing_exl3 (Ling-3.0 / LingSante EXL3-V3). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "exl3i_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct V3Weight {
    const char* name;
    int m, cb, stacked;
    int64_t rows, cols;
    int r16 = 0;
};

static const V3Weight* V3_WEIGHTS = nullptr;
static int N_V3 = 0;
static int EXPERTS_PLAIN = 0;
static int HAS_VIT_WEIGHTS = 0;
static int FORCE_BETA_EXL3I = 0;

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    for (int i = 0; source && i < N_V3; ++i) {
        if (!std::strcmp(source, V3_WEIGHTS[i].name)) {
            if (shape) {
                shape[0] = V3_WEIGHTS[i].rows;
                shape[1] = V3_WEIGHTS[i].cols;
            }
            if (rank) *rank = 2;
            return V3_WEIGHTS[i].r16
                ? exl3i_encoding_make_r16(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb,
                                          V3_WEIGHTS[i].stacked, V3_WEIGHTS[i].rows,
                                          V3_WEIGHTS[i].cols, out)
                : exl3i_encoding_make(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb,
                                      V3_WEIGHTS[i].stacked, V3_WEIGHTS[i].rows,
                                      V3_WEIGHTS[i].cols, out);
        }
    }
    if (source && std::strstr(source, "v.patch.weight")) {
        if (!HAS_VIT_WEIGHTS) return RAD_E_NOTFOUND;
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = 1152; shape[1] = 1536; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && FORCE_BETA_EXL3I && std::strstr(source, ".attn_beta.")) {
        exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 32, 2560, out);
        if (shape) { shape[0] = 32; shape[1] = 2560; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && (std::strstr(source, "probe.") || std::strstr(source, ".ffn_gate_up_exps."))) {
        if (EXPERTS_PLAIN) {
            *out = rad_enc_plain(RAD_BF16);
        } else {
            exl3i_encoding_make(64, EXL3I_CB_MAD, 1, 2 * 768, 2560, out);
        }
        if (shape) { shape[0] = 2 * 768; shape[1] = 2560; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && std::strstr(source, ".ffn_down_exps.")) {
        if (EXPERTS_PLAIN) {
            *out = rad_enc_plain(RAD_BF16);
        } else {
            exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 2560, 768, out);
        }
        if (shape) { shape[0] = 2560; shape[1] = 768; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    if (source && (std::strstr(source, ".ffn_gate_up_shexp.") ||
                   std::strstr(source, ".ffn_down_shexp.") ||
                   std::strstr(source, ".attn_beta.") ||
                   std::strstr(source, ".attn_kv_a.") ||
                   std::strstr(source, ".attn_kv_b.") ||
                   std::strstr(source, ".attn_head_gate.") ||
                   std::strstr(source, "mtp.eh_proj."))) {
        *out = rad_enc_plain(RAD_BF16);
        return RAD_OK;
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../bailing_exl3.cpp"
#undef rad_weight_encoding

namespace {

struct MetaBuild {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    RadModelMeta* finish(int64_t n_layers = 42, bool mtp = true, bool vl = false,
                         int64_t vit_out = 4096) {
        m = RadModelMeta{};
        m.arch_id = "bailinghybrid";
        m.name = vl ? "LingSante-3.1-air-VL" : "Ling-3.0-flash-Sante";
        m.quant = "exl3";
        m.n_layers = n_layers;
        m.n_embd = 2560;
        m.n_head = 32;
        m.n_head_kv = 32;
        m.head_dim = 128;
        m.n_ff = 6144;
        m.n_vocab = 157184;
        m.n_ctx_train = 131072;
        m.n_expert = 512;
        m.n_expert_used = 8;
        m.n_expert_shared = 1;
        m.rms_eps = 1e-6f;
        m.rope_theta = 600000.0f;
        m.rope_scale = 1.0f;

        const char* p = vl ? "text_config." : "";
        kv(std::string(p) + "num_attention_heads", "32");
        kv(std::string(p) + "head_dim", "128");
        kv(std::string(p) + "qk_nope_head_dim", "128");
        kv(std::string(p) + "qk_rope_head_dim", "64");
        kv(std::string(p) + "v_head_dim", "128");
        kv(std::string(p) + "kv_lora_rank", "512");
        kv(std::string(p) + "num_experts", "512");
        kv(std::string(p) + "num_experts_per_tok", "8");
        kv(std::string(p) + "n_group", "8");
        kv(std::string(p) + "topk_group", "4");
        kv(std::string(p) + "moe_intermediate_size", "768");
        kv(std::string(p) + "moe_shared_expert_intermediate_size", "768");
        kv(std::string(p) + "num_shared_experts", "1");
        kv(std::string(p) + "intermediate_size", "6144");
        kv(std::string(p) + "first_k_dense_replace", "2");
        kv(std::string(p) + "layer_group_size", "6");
        kv(std::string(p) + "short_conv_kernel_size", "4");
        kv(std::string(p) + "q_lora_rank", "0");
        kv(std::string(p) + "no_kda_lora", "1");
        kv(std::string(p) + "kda_safe_gate", "1");
        kv(std::string(p) + "kda_lower_bound", "-5");
        kv(std::string(p) + "rope_interleave", "1");
        kv(std::string(p) + "gated_attention_proj_granularity_type", "head_wise");
        kv(std::string(p) + "score_function", "sigmoid");
        kv(std::string(p) + "routed_scaling_factor", "2.5");
        kv(std::string(p) + "norm_topk_prob", "1");
        if (mtp) kv(std::string(p) + "num_nextn_predict_layers", "1");

        std::string exp_lim, sh_lim;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (l) { exp_lim += " "; sh_lim += " "; }
            exp_lim += (l >= 35 ? "4" : "0");
            sh_lim  += (l >= 40 ? "7" : l >= 34 ? "5" : "0");
        }
        kv(std::string(p) + "expert_swiglu_limit_list", exp_lim);
        kv(std::string(p) + "share_expert_swiglu_limit_list", sh_lim);

        if (vl) {
            kv("model_type", "bailing_moe_v3_vl");
            kv("vision_config.model_type", "qwen3_moe_vit");
            kv("vision_config.depth", "27");
            kv("vision_config.hidden_size", "1152");
            kv("vision_config.intermediate_size", "4304");
            kv("vision_config.num_heads", "16");
            kv("vision_config.patch_size", "16");
            kv("vision_config.temporal_patch_size", "2");
            kv("vision_config.in_channels", "3");
            kv("vision_config.spatial_merge_size", "2");
            kv("vision_config.num_position_embeddings", "2304");
            kv("vision_config.out_hidden_size", std::to_string(vit_out));
        }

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

RadBuildCtx make_ctx(int rank = 0, int world = 1, int64_t max_tok = 128, int max_spec = 0,
                     int64_t enc_patches = 0) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 1;
    c.max_ctx = 8192;
    c.max_spec = max_spec;
    c.max_enc_patches = enc_patches;
    return c;
}

static std::vector<std::string> V3_ALL_NAMES;
static std::vector<V3Weight> V3_ALL;

void reg_ling_exl3i(int64_t n_layers = 42, bool mtp = true, bool with_head = true) {
    V3_ALL.clear();
    V3_ALL_NAMES.clear();
    const int64_t E = 2560, W = 4096, QW = 6144, FF = 6144, V = 157184;
    auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int stacked, int r16 = 0) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        V3_ALL_NAMES.push_back(nm);
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 64, EXL3I_CB_MAD, stacked, rows, cols, r16 });
    };
    for (int l = 0; l < (int)n_layers; ++l) {
        if ((l + 1) % 6 == 0) {
            add("blk.%d.attn_q.weight",      l, QW, E, 0);
            add("blk.%d.attn_output.weight", l, E, W, 0);
        } else {
            add("blk.%d.attn_q.weight",      l, W, E, 0);
            add("blk.%d.attn_k.weight",      l, W, E, 0);
            add("blk.%d.attn_v.weight",      l, W, E, 0);
            add("blk.%d.attn_forget.weight", l, W, E, 0);
            add("blk.%d.attn_gate.weight",   l, W, E, 0);
            add("blk.%d.attn_output.weight", l, E, W, 0);
        }
        if (l < 2) {
            add("blk.%d.ffn_gate_up.weight", l, 2 * FF, E, 1);
            add("blk.%d.ffn_down.weight",    l, E, FF, 0);
        }
    }
    if (mtp) {
        const int l = (int)n_layers;
        add("blk.%d.attn_q.weight",      l, QW, E, 0);
        add("blk.%d.attn_output.weight", l, E, W, 0);
    }
    if (with_head) {
        V3_ALL_NAMES.push_back("output.weight");
        V3_ALL.push_back({ V3_ALL_NAMES.back().c_str(), 96, EXL3I_CB_MAD, 0, V, E, 1 });
    }
    V3_WEIGHTS = V3_ALL.data();
    N_V3 = (int)V3_ALL.size();
}

void undeclare_decomp(RadBuilder& b) {
    for (const char* op : { "mla_q_pack", "mla_expand_rows", "attn_partial",
                            "mla_expand_paged", "attn_partial_merge", "attn_combine",
                            "mla_gate_slice" })
        b.undeclared.insert(op);
}

void test_flash_probe_and_tp() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, true, false);
    RadArchProbe p{};
    assert(bailing_exl3::probe(m, &p) == RAD_OK);
    assert(p.draft_depth == 3);
    assert(p.shape_probe_ok == 1);

    reg_ling_exl3i(42, true, true);
    for (int world : { 1, 2, 4 }) {
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            RadBuilder b{};
            undeclare_decomp(b);
            RadBuildCtx ctx = make_ctx(rank, world, 128, 3);
            assert(bailing_exl3::declare(&b, m, &ctx) == RAD_OK);
            assert(b.asked_undeclared.empty());
            assert(b.drafter_name == "mtp");
            assert(b.drafter.kind == RAD_DRAFT_SERIAL);

            int exl3_dense_cnt = 0, moe_gu_cnt = 0, moe_dn_cnt = 0, clamp_cnt = 0;
            for (const auto& op : b.ops) {
                if (op.op == "exl3i_dense") {
                    ++exl3_dense_cnt;
                    long long N = 0, K = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "N") N = pr.ival;
                        if (pr.key == "K") K = pr.ival;
                    }
                    assert(N > 0 && N % 128 == 0);
                    assert(K > 0 && K % 128 == 0);
                } else if (op.op == "moe_exl3_gate_up") {
                    ++moe_gu_cnt;
                    long long ne = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "n_expert") ne = pr.ival;
                        if (pr.key == "limit" && pr.dval == 4.0) ++clamp_cnt;
                    }
                    assert(ne == 512 / world);
                } else if (op.op == "moe_exl3_down") {
                    ++moe_dn_cnt;
                }
            }
            /* 43 heads (35 KDA + 7 MLA + 1 MTP) * 2 (q, output) + 35 KDA * 4 (k, v, gate, forget)
             * + 2 dense MLP * 2 (gate_up, down) + 2 heads (trunk, MTP share the weight) = 232 */
            assert(exl3_dense_cnt == 232);
            /* 40 trunk MoE layers + 1 MTP MoE layer = 41 */
            assert(moe_gu_cnt == 41 && moe_dn_cnt == 41);
            /* Layers 35..41 carry SwiGLU limit 4.0 */
            assert(clamp_cnt == 7);

            auto dc = rad_fake::kit(b, { 1 }, {});
            auto mx = rad_fake::kit(b, { 1, 1 }, { 16 }, 32);
            auto his = rad_fake::history_pass(b, *mx);
            auto r2 = rad_fake::round_pass(b, 3, 2);
            auto v = rad_fake::run_passes(b, bailing_exl3::step,
                                          { dc.get(), mx.get(), his.get(), r2.get() },
                                          rank, world);
            CHECK_PASSES(b, v);
        }
    }
}

void test_decomp_prefill_conditional() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, false, false);
    reg_ling_exl3i(42, false, true);

    /* Baseline ABI 46 kernels (decomp ops undeclared): zero decomp ops or scratch buffers
     * declared, and T >= 64 prefill runs through absorbed mla_attn_paged. */
    {
        RadBuilder b_stock{};
        undeclare_decomp(b_stock);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_exl3::declare(&b_stock, m, &ctx) == RAD_OK);
        assert(b_stock.asked_undeclared.empty());
        for (const auto& op : b_stock.ops)
            assert(op.op != "mla_q_pack" && op.op != "mla_expand_paged" &&
                   op.op != "attn_partial");
        for (const auto& buf : b_stock.bufs)
            assert(buf.name.find("mla_scratch") == std::string::npos);
        auto pf_stock = rad_fake::kit(b_stock, {}, { 64 }, 64);
        auto v_stock = rad_fake::run_passes(b_stock, bailing_exl3::step,
                                            { pf_stock.get() }, 0, 1);
        CHECK_PASSES(b_stock, v_stock);
        int n_absorbed = 0;
        for (const auto& is : v_stock[0]->issues)
            if (const auto* o = b_stock.op_of(is.op); o && o->op == "mla_attn_paged")
                ++n_absorbed;
        assert(n_absorbed == 7);
    }

    /* Partial kernel refusal: falls back cleanly without allocating decomp scratch buffers. */
    {
        RadBuilder b_part{};
        b_part.refuse.insert("attn_partial");
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_exl3::declare(&b_part, m, &ctx) == RAD_OK);
        for (const auto& buf : b_part.bufs)
            assert(buf.name.find("mla_scratch") == std::string::npos);
        auto pf_part = rad_fake::kit(b_part, {}, { 64 }, 64);
        auto v_part = rad_fake::run_passes(b_part, bailing_exl3::step,
                                           { pf_part.get() }, 0, 1);
        CHECK_PASSES(b_part, v_part);
    }

    /* Full decompressed prefill ops resolved: prefill with T >= 64 uses decomp, while a 32-row
     * verify decode (the KDA verify cap) and mixed batches stay on absorbed mla_attn_paged. */
    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 128, 31);
    assert(bailing_exl3::declare(&b, m, &ctx) == RAD_OK);
    int q_pack_cnt = 0;
    for (const auto& op : b.ops)
        if (op.op == "mla_q_pack") ++q_pack_cnt;
    assert(q_pack_cnt == 7);
    auto pf = rad_fake::kit(b, {}, { 64 }, 64);
    auto dc32 = rad_fake::kit(b, { 32 }, {}, 64);
    auto mx65 = rad_fake::kit(b, { 1 }, { 64 }, 64);
    auto v = rad_fake::run_passes(b, bailing_exl3::step,
                                  { pf.get(), dc32.get(), mx65.get() }, 0, 1);
    CHECK_PASSES(b, v);
    auto count_op = [&](const auto& pass, const char* name) {
        int n = 0;
        for (const auto& is : pass->issues)
            if (const auto* o = b.op_of(is.op); o && o->op == name) ++n;
        return n;
    };
    assert(count_op(v[0], "mla_q_pack") == 7 && count_op(v[0], "mla_attn_paged") == 0);
    assert(count_op(v[1], "mla_q_pack") == 0 && count_op(v[1], "mla_attn_paged") == 7);
    assert(count_op(v[2], "mla_q_pack") == 0 && count_op(v[2], "mla_attn_paged") == 7);

    /* The history walk is bounded by the batch's max_ctx_len (the kit: 128 before this
     * 64-token prompt) capped by the block table's reach: one 8192-row block here. */
    auto pf_hist = rad_fake::kit(b, {}, { 64 }, 128);
    auto v_hist = rad_fake::run_passes(b, bailing_exl3::step, { pf_hist.get() }, 0, 1);
    CHECK_PASSES(b, v_hist);
    int n_expand_paged = 0, n_partial_nc = 0, n_partial_merge = 0;
    for (const auto& is : v_hist[0]->issues) {
        const auto* o = b.op_of(is.op);
        if (!o) continue;
        if (o->op == "mla_expand_paged") {
            ++n_expand_paged;
        } else if (o->op == "attn_partial") {
            for (const auto& pr : o->p)
                if (pr.key == "causal" && pr.ival == 0) ++n_partial_nc;
        } else if (o->op == "attn_partial_merge") {
            ++n_partial_merge;
        }
    }
    assert(n_expand_paged == 7 && n_partial_nc == 7 && n_partial_merge == 7);
}

void test_vl_handling() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, false, true, 4096);
    RadArchProbe p{};
    assert(bailing_exl3::probe(m, &p) == RAD_OK);
    assert(p.draft_depth == 0);

    reg_ling_exl3i(42, false, true);
    HAS_VIT_WEIGHTS = 1;
    RadBuilder b{};
    undeclare_decomp(b);
    RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
    /* out_hidden_size=4096 != hidden_size=2560 falls back cleanly to text-only serving. */
    assert(bailing_exl3::declare(&b, m, &ctx) == RAD_OK);
    assert(b.encoder_name.empty());

    /* batch->enc must fail explicitly rather than corrupting text state. */
    RadCtx c{};
    c.b = &b;
    RadBatch enc{};
    enc.enc = 1;
    enc.n_tok = 4;
    bailing_exl3::step(&c, &enc);
    assert(!c.step_fail.empty());

    /* Compatible vision tower (out_hidden_size == hidden_size) declares VisionTower cleanly. */
    MetaBuild mb_ok;
    RadModelMeta* m_ok = mb_ok.finish(42, false, true, 2560);
    RadBuilder b_ok{};
    undeclare_decomp(b_ok);
    assert(bailing_exl3::declare(&b_ok, m_ok, &ctx) == RAD_OK);
    assert(!bailing_exl3::g_model[0].vit.L.empty());
    HAS_VIT_WEIGHTS = 0;
}

void test_refusals() {
    MetaBuild mb;
    RadModelMeta* m = mb.finish(42, false, false);
    reg_ling_exl3i(42, false, true);

    /* Plain BF16 experts must be refused. */
    EXPERTS_PLAIN = 1;
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_exl3::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }
    EXPERTS_PLAIN = 0;

    /* EXL3I on 32-row attn_beta must be refused. */
    FORCE_BETA_EXL3I = 1;
    {
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_exl3::declare(&b, m, &ctx) == RAD_E_DTYPE);
    }
    FORCE_BETA_EXL3I = 0;

    /* Invalid exl3.act.* value must be refused with RAD_E_FORMAT. */
    {
        MetaBuild mb_bad;
        mb_bad.kv("exl3.act.blk.0.attn_q.weight", "bogus_act");
        RadModelMeta* m_bad = mb_bad.finish(42, false, false);
        RadBuilder b{};
        undeclare_decomp(b);
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(bailing_exl3::declare(&b, m_bad, &ctx) == RAD_E_FORMAT);
    }
}

void test_aq_5planes_and_mtp() {
    reg_ling_exl3i(42, true, true);
    /* Also make mtp.eh_proj EXL3I a8g128; copy names safely before rebuilding V3_ALL pointers. */
    V3_ALL_NAMES.push_back("mtp.eh_proj.weight");
    V3_ALL.push_back({ nullptr, 64, EXL3I_CB_MAD, 0, 2560, 5120, 0 });
    for (size_t i = 0; i < V3_ALL.size(); ++i) V3_ALL[i].name = V3_ALL_NAMES[i].c_str();
    V3_WEIGHTS = V3_ALL.data();
    N_V3 = (int)V3_ALL.size();

    MetaBuild mb;
    for (const auto& nm : V3_ALL_NAMES) mb.kv("exl3.act." + nm, "a8g128");
    RadModelMeta* m = mb.finish(42, true, false);

    RadBuilder b{};
    undeclare_decomp(b);
    RadBuildCtx ctx = make_ctx(0, 1, 512, 3);
    assert(bailing_exl3::declare(&b, m, &ctx) == RAD_OK);

    int kda_5plane = 0, kda_5plane_res = 0, eh_none = 0;
    for (const auto& op : b.ops) {
        if (op.op != EXL3I_OP_ACTQ) continue;
        std::string pre, form;
        long long planes = 0, K = 0, res = 0;
        for (const auto& pr : op.p) {
            if (pr.key == "pre") pre = pr.sval;
            if (pr.key == "form") form = pr.sval;
            if (pr.key == "planes") planes = pr.ival;
            if (pr.key == "K") K = pr.ival;
            if (pr.key == "res") res = pr.ival;
        }
        if (form == "xb") continue;
        if (pre == "rmsnorm" && planes == 5) {
            if (res == 0) ++kda_5plane;
            else          ++kda_5plane_res;
        }
        if (pre == "none" && planes == 1 && K == 5120) ++eh_none;
    }
    /* 35 KDA layers pack q, k, v, forget, gate into 5 planes (base + res=1); single-consumer pre=none eh_proj skips AQ. */
    assert(kda_5plane == 35 && kda_5plane_res == 35 && eh_none == 0);

    /* R16 output.weight must never attach to AQ (aq_planes == 0). */
    for (const auto& op : b.ops) {
        if (op.op != "exl3i_dense") continue;
        if (b.weights[op.w[0] - 1].name == "output.weight.record") {
            for (const auto& pr : op.p) assert(pr.key != "aq_planes" || pr.ival == 0);
        }
    }

    auto pf = rad_fake::kit(b, {}, { 512 }, 512);
    auto dc = rad_fake::kit(b, { 1 }, {});
    auto his = rad_fake::history_pass(b, *dc);
    auto r2 = rad_fake::round_pass(b, 1, 2);
    auto v = rad_fake::run_passes(b, bailing_exl3::step,
                                  { pf.get(), dc.get(), his.get(), r2.get() }, 0, 1);
    CHECK_PASSES(b, v);
}

void test_shape_probe_and_multi_instance() {
    MetaBuild mb0, mb1;
    RadModelMeta* m0 = mb0.finish(42, true, false);
    RadModelMeta* m1 = mb1.finish(42, false, false);
    reg_ling_exl3i(42, true, true);

    RadBuilder b0{}, b1{}, bp{};
    undeclare_decomp(b0); undeclare_decomp(b1); undeclare_decomp(bp);
    RadBuildCtx c0 = make_ctx(0, 1, 128, 3);
    RadBuildCtx c1 = make_ctx(0, 1, 128, 0); c1.slot_base = 1;
    RadBuildCtx cp = make_ctx(0, 1, 128, 0); cp.shape_probe = 1;

    assert(bailing_exl3::declare(&b0, m0, &c0) == RAD_OK);
    assert(bailing_exl3::declare(&b1, m1, &c1) == RAD_OK);
    /* shape_probe on slot 0 must not overwrite live g_model[0].have_mtp == true. */
    assert(bailing_exl3::declare(&bp, m1, &cp) == RAD_OK);
    assert(bailing_exl3::g_model[0].have_mtp == true);
    assert(bailing_exl3::g_model[1].have_mtp == false);

    auto dc0 = rad_fake::kit(b0, { 1 }, {});
    auto dc1 = rad_fake::kit(b1, { 1 }, {});
    RadCtx r0{}; r0.b = &b0; r0.rank = 0; r0.world = 1; r0.slot_base = 0; r0.batch = &dc0->b;
    RadCtx r1{}; r1.b = &b1; r1.rank = 0; r1.world = 1; r1.slot_base = 1; r1.batch = &dc1->b;
    bailing_exl3::step(&r0, &dc0->b);
    bailing_exl3::step(&r1, &dc1->b);
    assert(r0.step_fail.empty() && r1.step_fail.empty());
    assert(report_lint(lint_step(b0, { &r0 })) == 0);
    assert(report_lint(lint_step(b1, { &r1 })) == 0);

    /* Non-empty ctx->scope must prefix MTP buffers and weights alongside trunk names. */
    RadBuilder bs{};
    undeclare_decomp(bs);
    RadBuildCtx cs = make_ctx(0, 1, 128, 3);
    cs.shape_probe = 1;
    cs.scope = "s1";
    assert(bailing_exl3::declare(&bs, m0, &cs) == RAD_OK);
    bool has_scoped_mtp_x = false, has_scoped_eh = false;
    for (const auto& bf : bs.bufs) if (bf.name == "s1.mtp.x") has_scoped_mtp_x = true;
    for (const auto& wt : bs.weights) if (wt.name == "s1.mtp.eh_proj.weight") has_scoped_eh = true;
    assert(has_scoped_mtp_x && has_scoped_eh);
}

}  /* namespace */

int main() {
    test_flash_probe_and_tp();
    test_decomp_prefill_conditional();
    test_vl_handling();
    test_refusals();
    test_aq_5planes_and_mtp();
    test_shape_probe_and_multi_instance();
    assert(radtest::failures().load() == 0);
    printf("bailing_exl3_test: all checks passed\n");
    return 0;
}
