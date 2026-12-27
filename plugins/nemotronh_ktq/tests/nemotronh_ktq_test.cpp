// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemotronh_ktq_test.cpp -- host unit test for nemotronh_ktq (Nemotron-H 74B-A9B KTQ). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "ktqi_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct V3Weight {
    int m = 64, cb = KTQI_CB_MAD, stacked = 0;
    int64_t rows = 0, cols = 0;
    int r16 = 0;
    int i8 = 0;
    int i8_group = 128;
};

static std::unordered_map<std::string, V3Weight> V3_MAP;
static std::vector<std::pair<int64_t, int64_t>> LAYER_EF;
static int EXPERTS_PLAIN = 0;
static int EXPERT_UP_M = 48;
static int EXPERT_DN_M = 64;
static int HAS_RADIO_WEIGHTS = 0;
static int FORCE_SSM_DT_KTQI = 0;
static int FORCE_TOK_KTQI = 0;

static int parse_blk_layer(const char* source) {
    if (!source) return -1;
    const char* p = std::strncmp(source, "blk.", 4) == 0 ? source : std::strstr(source, ".blk.");
    if (!p) return -1;
    if (*p == '.') ++p;
    char* end = nullptr;
    const long l = std::strtol(p + 4, &end, 10);
    if (end == p + 4 || *end != '.') return -1;
    return (int)l;
}

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    if (source) {
        const char* base = std::strncmp(source, "s1.", 3) == 0 ? source + 3 : source;
        auto it = V3_MAP.find(source);
        if (it == V3_MAP.end() && base != source) it = V3_MAP.find(base);
        if (it != V3_MAP.end()) {
            const V3Weight& w = it->second;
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
                if (w.i8_group == 256) {
                    rad_enc_add_plane(out, "scale", RAD_U8, 1, 256);
                    rad_enc_add_plane(out, "scale.1", RAD_BF16, 1, 0);
                } else {
                    rad_enc_add_plane(out, "scale", RAD_BF16, 1, w.i8_group);
                }
                return RAD_OK;
            }
            return w.r16 ? ktqi_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : ktqi_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
        if (std::strstr(source, "v.patch.weight")) {
            if (!HAS_RADIO_WEIGHTS) return RAD_E_NOTFOUND;
            *out = rad_enc_plain(RAD_BF16);
            if (shape) { shape[0] = 1280; shape[1] = 2304; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (FORCE_TOK_KTQI && !std::strcmp(base, "token_embd.weight")) {
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 131072, 2688, out);
            if (shape) { shape[0] = 131072; shape[1] = 2688; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (FORCE_SSM_DT_KTQI && std::strstr(source, ".ssm_dt.weight")) {
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 128, 2688, out);
            if (shape) { shape[0] = 128; shape[1] = 2688; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (std::strstr(source, ".ffn_up_exps.")) {
            const int l = parse_blk_layer(source);
            const int64_t F = (l >= 0 && l < (int)LAYER_EF.size() && LAYER_EF[(size_t)l].second > 0)
                                  ? LAYER_EF[(size_t)l].second
                                  : 2048;
            if (EXPERTS_PLAIN) *out = rad_enc_plain(RAD_BF16);
            else ktqi_encoding_make(EXPERT_UP_M, KTQI_CB_MAD, 0, F, 1024, out);
            if (shape) { shape[0] = F; shape[1] = 1024; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (std::strstr(source, ".ffn_down_exps.")) {
            const int l = parse_blk_layer(source);
            const int64_t F = (l >= 0 && l < (int)LAYER_EF.size() && LAYER_EF[(size_t)l].second > 0)
                                  ? LAYER_EF[(size_t)l].second
                                  : 2048;
            if (EXPERTS_PLAIN) *out = rad_enc_plain(RAD_BF16);
            else ktqi_encoding_make(EXPERT_DN_M, KTQI_CB_MAD, 0, 1024, F, out);
            if (shape) { shape[0] = 1024; shape[1] = F; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (std::strstr(source, ".ssm_dt.weight") || !std::strcmp(base, "token_embd.weight")) {
            *out = rad_enc_plain(RAD_BF16);
            return RAD_OK;
        }
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../nemotronh_ktq.cpp"
#undef rad_weight_encoding

namespace {

enum HeadMode { kHeadBf16, kHeadKtqNatural, kHeadKtqR16 };
enum SharedMode { kSharedBf16, kSharedKtq, kSharedMixedF16 };

static const std::pair<int64_t, int64_t> kPuzzle12[12] = {
    { 240, 1536 }, { 240, 2048 },
    { 304, 1536 }, { 304, 2048 }, { 304, 2304 },
    { 368, 2048 }, { 368, 2304 }, { 368, 2560 },
    { 432, 2304 }, { 432, 2560 },
    { 496, 2304 }, { 496, 2560 }
};

struct MetaBuild {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};
    std::vector<std::string> kinds;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    RadModelMeta* finish(bool lili = true, bool radio = false, bool aq_all = true,
                         const std::vector<std::pair<int64_t, int64_t>>* ef_list = nullptr) {
        m = RadModelMeta{};
        m.arch_id = "nemotronh";
        m.name = "Nemotron-3.5-Bolt-74B-A9B-KTQ";
        m.quant = "ktq";
        m.n_layers = 88;
        m.n_embd = 2688;
        m.n_head = 32;
        m.n_head_kv = 2;
        m.head_dim = 128;
        m.n_ff = 5376;
        m.n_vocab = 131072;
        m.n_ctx_train = 262144;
        m.n_expert = 496;
        m.n_expert_used = 9;
        m.n_expert_shared = 1;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;

        /* 88 layers: 40 mamba, 40 moe, 8 attention. */
        kinds.clear();
        std::string lbt;
        int nm = 0, ne = 0, na = 0;
        for (int l = 0; l < 88; ++l) {
            std::string k;
            if (na < 8 && (l % 11 == 5)) { k = "attention"; ++na; }
            else if (nm <= ne && nm < 40) { k = "mamba"; ++nm; }
            else if (ne < 40) { k = "moe"; ++ne; }
            else { k = "mamba"; ++nm; }
            kinds.push_back(k);
            if (l) lbt += " ";
            lbt += k;
        }
        assert(nm == 40 && ne == 40 && na == 8);

        kv("layers_block_type", lbt);
        kv("mamba_num_heads", "128");
        kv("mamba_head_dim", "64");
        kv("ssm_state_size", "128");
        kv("n_groups", "8");
        kv("conv_kernel", "4");
        kv("use_conv_bias", "1");
        kv("mamba_proj_bias", "0");
        kv("use_bias", "0");
        kv("mamba_hidden_act", "silu");
        kv("mlp_hidden_act", "relu2");
        kv("moe_latent_size", "1024");
        kv("moe_shared_expert_intermediate_size", "5376");
        kv("n_shared_experts", "1");
        kv("scoring_func", "sigmoid");
        kv("n_group", "1");
        kv("topk_group", "1");
        kv("routed_scaling_factor", "5.0");
        kv("norm_topk_prob", "1");
        kv("attention_bias", "0");
        kv("mlp_bias", "0");
        kv("num_nextn_predict_layers", "0");
        kv("residual_in_fp32", "0");
        kv("tie_word_embeddings", "0");

        int moe_idx = 0;
        for (int l = 0; l < 88; ++l) {
            if (kinds[(size_t)l] != "moe") continue;
            const auto& ef = ef_list ? (*ef_list)[(size_t)moe_idx % ef_list->size()]
                                     : kPuzzle12[moe_idx % 12];
            ++moe_idx;
            const std::string p = "block_configs." + std::to_string(l) + ".";
            kv(p + "n_routed_experts", std::to_string(ef.first));
            kv(p + "moe_intermediate_size", std::to_string(ef.second));
            kv(p + "num_experts_per_tok", "9");
        }

        if (lili) {
            kv("draft.architectures", "[\"LiLiCorr\"]");
            kv("draft.num_hidden_layers", "4");
            kv("draft.head_dim", "128");
            kv("draft.num_attention_heads", "32");
            kv("draft.num_key_value_heads", "2");
            kv("draft.intermediate_size", "5120");
            kv("draft.rms_norm_eps", "1e-5");
            kv("draft.rope_theta", "10000.0");
            kv("draft.dflash_config.block_size", "8");
            kv("draft.dflash_config.conv_kernel_size", "2");
            kv("draft.dflash_config.conv_group_size", "16");
            kv("draft.dflash_config.target_layer_ids", "5 19 33 47 61");
            kv("draft.dflash_config.lilicorr_enabled", "1");
            kv("draft.dflash_config.attention_sink_bias", "1");
            kv("draft.dflash_config.lilicorr_candidate_topk", "8");
            kv("draft.dflash_config.lilicorr_hidden_size", "1024");
            kv("draft.dflash_config.lilicorr_num_heads", "8");
            kv("draft.dflash_config.lilicorr_num_layers", "2");
            kv("draft.dflash_config.lilicorr_mlp_ratio", "2.0");
            kv("draft.dflash_config.lilicorr_factor_dim", "1024");
            kv("draft.dflash_config.mask_token_id", "2");
        }

        if (radio) {
            kv("vision_config.model_type", "radio");
            kv("vision_config.num_hidden_layers", "4");
            kv("vision_config.hidden_size", "1280");
            kv("vision_config.num_attention_heads", "16");
            kv("vision_config.mlp_ratio", "4.0");
            kv("vision_config.patch_size", "16");
            kv("vision_config.layer_norm_eps", "1e-6");
            kv("vision_config.max_img_size", "2048");
            kv("vision_config.num_cls_tokens", "1");
            kv("vision_config.num_registers", "4");
            kv("vision_config.video_temporal_patch_size", "2");
            kv("vision_config.num_channels", "3");
            kv("downsample_ratio", "0.5");
            kv("projector_hidden_size", "4096");
        }

        if (aq_all) {
            for (const auto& it : V3_MAP) {
                if (it.first == "output.weight") continue;
                kv("ktq.act." + it.first, "a8g128");
            }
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

void reg_bolt_ktqi(const MetaBuild& mb, HeadMode head_mode, SharedMode sh_mode,
                    const std::vector<std::pair<int64_t, int64_t>>* ef_list = nullptr) {
    V3_MAP.clear();
    LAYER_EF.assign(88, { 0, 0 });
    const int64_t E = 2688, Wa = 8192, GNa = 1024, L = 1024, Sh = 5376, V = 131072;
    auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int m = 64) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        V3_MAP[nm] = { m, KTQI_CB_MAD, 0, rows, cols, 0 };
    };
    int moe_idx = 0;
    for (int l = 0; l < 88; ++l) {
        const std::string& k = mb.kinds[(size_t)l];
        if (k == "mamba") {
            add("blk.%d.ssm_in_z.weight", l, Wa, E);
            add("blk.%d.ssm_in_xbc.weight", l, Wa + 2 * GNa, E);
            add("blk.%d.ssm_out.weight", l, E, Wa);
        } else if (k == "attention") {
            add("blk.%d.attn_q.weight", l, 4096, E);
            add("blk.%d.attn_k.weight", l, 256, E);
            add("blk.%d.attn_v.weight", l, 256, E);
            add("blk.%d.attn_output.weight", l, E, 4096);
        } else {
            LAYER_EF[(size_t)l] = ef_list ? (*ef_list)[(size_t)moe_idx % ef_list->size()]
                                          : kPuzzle12[moe_idx % 12];
            ++moe_idx;
            add("blk.%d.ffn_latent_in.weight", l, L, E);
            add("blk.%d.ffn_latent_out.weight", l, E, L);
            if (sh_mode != kSharedBf16) {
                add("blk.%d.ffn_up_shexp.weight", l, Sh, E);
                add("blk.%d.ffn_down_shexp.weight", l, E, Sh);
            }
        }
    }
    if (head_mode == kHeadKtqNatural) {
        V3_MAP["output.weight"] = { 96, KTQI_CB_MAD, 0, V, E, 0 };
    } else if (head_mode == kHeadKtqR16) {
        V3_MAP["output.weight"] = { 96, KTQI_CB_MAD, 0, V, E, 1 };
    }
}

RadBuildCtx make_ctx(int rank = 0, int world = 1, int64_t max_tok = 512, int max_spec = 0,
                     int64_t enc_patches = 0) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 4;
    c.max_ctx = 8192;
    c.max_spec = max_spec;
    c.max_enc_patches = enc_patches;
    return c;
}

void test_probe_and_puzzle_88_tp() {
    std::printf("[TEST] probe + 88-layer Puzzle (12 E/F classes) across TP1/2/4...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, true, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);

    MetaBuild mb;
    RadModelMeta* m = mb.finish(true, true, true);

    RadArchProbe p{};
    assert(nemotronh_ktq::probe(m, &p) == RAD_OK);
    assert(p.shape_probe_ok == 1);
    assert(p.ar_slots_bounded == 1);
    assert(p.draft_depth == 7);
    assert(p.draft_depth_fixed == 1);
    assert(p.enc_merge == 4);

    for (int world : { 1, 2, 4 }) {
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(rank, world, 512, 0, 0);
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
            const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
            /* At TP4, F=2304 mod4 (widest=640) shares its 640-wide workspace with F=2560/4=640
             * across E in {368, 432, 496} (12 - 3 = 9 classes). */
            assert(mod.classes.size() == (size_t)(world == 4 ? 9 : 12));

            for (const auto& kv : mod.classes) {
                const rad_buf ecnt = kv.second.ecnt;
                assert(ecnt > 0);
                assert(b.bufs[ecnt - 1].d.kind == RAD_BUF_PERSIST);
            }

            int moe_up_cnt = 0, moe_dn_cnt = 0, pf_cnt = 0;
            int aq_mamba = 0, aq_attn = 0, aq_res1 = 0, aq_f16 = 0, aq_f16_res1 = 0;
            for (const auto& op : b.ops) {
                if (op.op == "prefetch") {
                    ++pf_cnt;
                    long long pf_b = 0;
                    for (const auto& pr : op.p)
                        if (pr.key == "bytes") pf_b = pr.ival;
                    assert(pf_b > 0 && pf_b <= nemotronh_ktq::kPrefetchBytes);
                }
                if (op.op == KTQI_OP_MOE_GU) assert(false);
                if (op.op == KTQI_OP_MOE_UP || op.op == "moe_ktq_up_mod4") {
                    ++moe_up_cnt;
                    bool got_relu2 = false, got_hrot = false;
                    for (const auto& pr : op.p) {
                        if (pr.key == "act" && pr.sval == "relu2") got_relu2 = true;
                        if (pr.key == "h_rot" && pr.ival == 1) got_hrot = true;
                    }
                    assert(got_relu2 && got_hrot);
                } else if (op.op == KTQI_OP_MOE_DN || op.op == KTQI_OP_MOE_DN4) {
                    ++moe_dn_cnt;
                } else if (op.op == KTQI_OP_ACTQ) {
                    std::string pre, form;
                    long long planes = 0, res = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "pre") pre = pr.sval;
                        if (pr.key == "form") form = pr.sval;
                        if (pr.key == "planes") planes = pr.ival;
                        if (pr.key == "res") res = pr.ival;
                    }
                    if (form == "xb") continue;
                    if (form == "f16") {
                        if (res == 1) ++aq_f16_res1;
                        else          ++aq_f16;
                        continue;
                    }
                    if (res == 1) {
                        ++aq_res1;
                    } else if (pre == "rmsnorm") {
                        if (planes == 3) ++aq_attn;
                        else if (planes == 2) {
                            /* 40 Mamba (h_buf != 0) + 40 LatentMoE (2 planes when sh_up KTQ). */
                            ++aq_mamba;
                        }
                    }
                }
            }
            assert(moe_up_cnt == 40 && moe_dn_cnt == 40);
            if (world > 1) {
                /* All-KTQ container skips temporal prefetch on nontemporal KTQ w_codes. */
                assert(pf_cnt == 0);
            }
            assert(aq_attn == 8);
            assert(aq_mamba == 80);
            assert(aq_res1 == 88);
            assert(aq_f16 == 88);
            assert(aq_f16_res1 == 88);

            auto dc = rad_fake::kit(b, { 1 }, {});
            auto pf = rad_fake::kit(b, {}, { 512 }, 512);
            auto mx = rad_fake::kit(b, { 1, 1 }, { 16 }, 32);
            auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                          { dc.get(), pf.get(), mx.get() }, rank, world);
            CHECK_PASSES(b, v);
        }
    }
}

void test_refusals() {
    std::printf("[TEST] Refusals (ssm_dt/token_embd ktqi, BF16 experts, TP3, spec>31, bad act)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, false);

    /* ssm_dt forced to ktqi -> RAD_E_DTYPE */
    FORCE_SSM_DT_KTQI = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_DTYPE);
    }
    FORCE_SSM_DT_KTQI = 0;

    /* token_embd forced to ktqi -> RAD_E_DTYPE */
    FORCE_TOK_KTQI = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_DTYPE);
    }
    FORCE_TOK_KTQI = 0;

    /* Plain BF16 experts -> RAD_E_UNSUPPORTED */
    EXPERTS_PLAIN = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }
    EXPERTS_PLAIN = 0;

    /* TP3 -> RAD_E_UNSUPPORTED */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 3, 128, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* max_spec > 31 -> RAD_E_UNSUPPORTED */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 32);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* is_draft == 1 -> RAD_E_INVAL */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        ctx.is_draft = 1;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_INVAL);
    }

    /* --spec-ngram sets max_spec > 0 and draft_head_off = 1: must skip LiLiCorr taps cleanly */
    {
        MetaBuild mb_lc;
        RadModelMeta* m_lc = mb_lc.finish(true, false, false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 7, 1);
        ctx.draft_head_off = 1;
        assert(nemotronh_ktq::declare(&b, m_lc, &ctx) == RAD_OK);
        assert(nemotronh_ktq::g_models[0]->n_taps == 0);
    }

    /* Invalid ktq.act -> RAD_E_FORMAT */
    {
        MetaBuild mb_bad;
        mb_bad.kv("ktq.act.blk.0.ssm_in_z.weight", "bogus");
        RadModelMeta* m_bad = mb_bad.finish(false, false, false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_ktq::declare(&b, m_bad, &ctx) == RAD_E_FORMAT);
    }
}

void test_tp4_kv_replication() {
    std::printf("[TEST] TP4 KV replication spans on attn_k / attn_v vs TP2...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqNatural, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    /* Find first attention layer */
    int attn_l = -1;
    for (int l = 0; l < 88; ++l)
        if (mb.kinds[(size_t)l] == "attention") { attn_l = l; break; }
    assert(attn_l >= 0);

    const std::string k_rec = "blk." + std::to_string(attn_l) + ".attn_k.weight.record";
    const std::string k_svh = "blk." + std::to_string(attn_l) + ".attn_k.weight.svh";
    const std::string k_suh = "blk." + std::to_string(attn_l) + ".attn_k.weight.suh";

    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 4, 128, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const int64_t want_lo = (rank / 2) * 128;
        const int64_t want_hi = want_lo + 128;
        bool saw_rec = false, saw_svh = false, saw_suh = false;
        for (const auto& w : b.weights) {
            if (w.name == k_rec) {
                saw_rec = true;
                assert(w.span_set && w.span_lo == want_lo / 16 && w.span_hi == want_hi / 16);
            } else if (w.name == k_svh) {
                saw_svh = true;
                assert(w.span_set && w.span_lo == want_lo && w.span_hi == want_hi);
            } else if (w.name == k_suh) {
                saw_suh = true;
                assert(!w.span_set);
            }
        }
        assert(saw_rec && saw_svh && saw_suh);
    }

    /* TP2: even KV shard, span_set == false */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        for (const auto& w : b.weights) {
            if (w.name == k_rec || w.name == k_svh) assert(!w.span_set);
        }
    }
}

void test_shared_experts_bf16_and_ktq() {
    std::printf("[TEST] Shared expert BF16 + KTQ across TP1/2/4 (5376 col-span)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);

    int moe_l = -1;
    for (int l = 0; l < 88; ++l)
        if (mb_seed.kinds[(size_t)l] == "moe") { moe_l = l; break; }
    assert(moe_l >= 0);
    const std::string dn_rec = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight.record";
    const std::string dn_suh = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight.suh";
    const std::string dn_svh = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight.svh";
    const std::string dn_bf16 = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight";

    const int64_t tp4_lo[4] = { 0, 1408, 2816, 4096 };
    const int64_t tp4_hi[4] = { 1408, 2816, 4096, 5376 };

    for (SharedMode sm : { kSharedBf16, kSharedKtq, kSharedMixedF16 }) {
        reg_bolt_ktqi(mb_seed, kHeadKtqR16, sm == kSharedBf16 ? kSharedBf16 : kSharedKtq);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, false);
        for (const auto& it : V3_MAP) {
            if (it.first == "output.weight") continue;
            if (sm == kSharedMixedF16 &&
                (it.first.find("shexp") != std::string::npos)) {
                V3_MAP[it.first].cb = KTQI_CB_CUB;
                V3_MAP[it.first].m = 72;
                mb.kv("ktq.act." + it.first, "f16");
            } else {
                mb.kv("ktq.act." + it.first, "a8g128");
            }
        }
        m = mb.finish(false, false, false);

        for (int world : { 1, 2, 4 }) {
            const int n_ranks = (world == 4) ? 4 : 1;
            for (int rank = 0; rank < n_ranks; ++rank) {
                RadBuilder b{};
                RadBuildCtx ctx = make_ctx(rank, world, 512, 0);
                setenv("RADIANCE_KTQ_PREFILL", "off", 1);
                setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
                unsetenv("RADIANCE_KTQ_PREFILL");

                if (sm == kSharedBf16) {
                    bool saw = false;
                    for (const auto& w : b.weights) {
                        if (w.name == dn_bf16) {
                            saw = true;
                            if (world == 4) {
                                assert(w.span_set && w.span_lo == tp4_lo[rank] &&
                                       w.span_hi == tp4_hi[rank]);
                            } else {
                                assert(!w.span_set);
                            }
                        }
                    }
                    assert(saw);
                } else {
                    bool saw_r = false, saw_su = false, saw_sv = false;
                    for (const auto& w : b.weights) {
                        if (w.name == dn_rec) {
                            saw_r = true;
                            if (world == 4) {
                                const int sh_m = (sm == kSharedMixedF16) ? 72 : 64;
                                assert(w.span_set &&
                                       w.span_lo == ktqi_row_words(tp4_lo[rank], sh_m) &&
                                       w.span_hi == ktqi_row_words(tp4_hi[rank], sh_m));
                            } else {
                                assert(!w.span_set);
                            }
                        } else if (w.name == dn_suh) {
                            saw_su = true;
                            if (world == 4) {
                                assert(w.span_set && w.span_lo == tp4_lo[rank] &&
                                       w.span_hi == tp4_hi[rank]);
                            } else {
                                assert(!w.span_set);
                            }
                        } else if (w.name == dn_svh) {
                            saw_sv = true;
                            assert(!w.span_set);
                        }
                    }
                    assert(saw_r && saw_su && saw_sv);
                }

                /* Verify LatentMoE AQ plane count: 2 planes only when both fc1 & sh_up are a8g128. */
                int aq_2plane = 0, aq_1plane = 0;
                for (const auto& op : b.ops) {
                    if (op.op != KTQI_OP_ACTQ) continue;
                    std::string form;
                    long long planes = 0, res = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "form") form = pr.sval;
                        if (pr.key == "planes") planes = pr.ival;
                        if (pr.key == "res") res = pr.ival;
                    }
                    if (form == "xb" || form == "f16" || res != 0) continue;
                    if (planes == 2) ++aq_2plane;
                    if (planes == 1) ++aq_1plane;
                }
                if (sm == kSharedKtq) {
                    assert(aq_2plane == 80 && aq_1plane == 0);
                } else {
                    assert(aq_2plane == 40 && aq_1plane == 40);
                }

                auto pf = rad_fake::kit(b, {}, { 512 }, 512);
                auto dc = rad_fake::kit(b, { 1 }, {});
                auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                              { pf.get(), dc.get() }, rank, world);
                CHECK_PASSES(b, v);

                /* Crucial ordering invariant: sh_up must be issued BEFORE fc2 overwrites w.h. */
                if (rank == 0 && world == 1) {
                    const std::string sh_up_nm = (sm == kSharedBf16)
                        ? ("blk." + std::to_string(moe_l) + ".ffn_up_shexp.weight")
                        : ("blk." + std::to_string(moe_l) + ".ffn_up_shexp.weight.record");
                    const std::string fc2_nm =
                        "blk." + std::to_string(moe_l) + ".ffn_latent_out.weight.record";
                    int idx_sh_up = -1, idx_fc2 = -1;
                    for (size_t ii = 0; ii < v[0]->issues.size(); ++ii) {
                        const RecOp* o = b.op_of(v[0]->issues[ii].op);
                        if (!o || o->w.empty()) continue;
                        const std::string& wn = b.weights[o->w[0] - 1].name;
                        if (wn == sh_up_nm) idx_sh_up = (int)ii;
                        if (wn == fc2_nm) idx_fc2 = (int)ii;
                    }
                    assert(idx_sh_up >= 0 && idx_fc2 >= 0 && idx_sh_up < idx_fc2);
                }
            }
        }
    }
}

void test_radio_present_and_fallback() {
    std::printf("[TEST] C-RADIO vision/video present vs text-only fallback...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, true, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, true, true);

    /* Vision weights absent: clean text-only fallback, batch->enc fails explicitly. */
    HAS_RADIO_WEIGHTS = 0;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(b.encoder_name.empty());
        assert(!nemotronh_ktq::g_models[0]->radio.on);

        RadCtx c{};
        c.b = &b;
        RadBatch enc{};
        enc.enc = 1;
        enc.enc_n_patch = 21;
        enc.enc_n_seg = 1;
        nemotronh_ktq::step(&c, &enc);
        assert(!c.step_fail.empty());
    }

    /* Vision weights present: C-RADIO declares vision+video encoder and executes step cleanly. */
    HAS_RADIO_WEIGHTS = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(b.encoder_name == "vision");
        assert(b.encoder.modalities == (RAD_MM_IMAGE | RAD_MM_VIDEO));
        assert(b.encoder.merge == 4);
        assert(nemotronh_ktq::g_models[0]->radio.on);

        const int64_t S = 1, gh = 4, gw = 4, npre = 5, Pn = S * (npre + gh * gw);
        const int64_t patch_dim = nemotronh_ktq::g_models[0]->radio.patch_dim;
        std::vector<uint16_t> pix((size_t)(Pn * patch_dim), 0);
        std::vector<int32_t> coord((size_t)(4 * Pn), 0);
        int32_t cu[2] = { 0, (int32_t)Pn };
        int32_t seg_h[1] = { (int32_t)gh }, seg_w[1] = { (int32_t)gw };
        RadBatch enc{};
        enc.enc = 1;
        enc.enc_n_patch = Pn;
        enc.enc_n_seg = S;
        enc.enc_seg_h = seg_h;
        enc.enc_seg_w = seg_w;
        enc.enc_pixels = pix.data();
        enc.enc_coord = coord.data();
        enc.enc_cu = cu;

        RadCtx c{};
        c.b = &b;
        c.batch = &enc;
        nemotronh_ktq::step(&c, &enc);
        assert(c.step_fail.empty());
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    HAS_RADIO_WEIGHTS = 0;
}

void test_lilicorr_head_modes() {
    std::printf("[TEST] Dflash2(lili=1) + LiliCorrKTQ with BF16, natural ktqi, and R16 ktqi...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, false);

    struct Case { HeadMode hm; int world; };
    const Case cases[] = {
        { kHeadBf16, 1 },
        { kHeadBf16, 4 },
        { kHeadKtqNatural, 1 },
        { kHeadKtqNatural, 4 },
        { kHeadKtqR16, 4 }
    };

    for (const Case& cs : cases) {
        reg_bolt_ktqi(mb_seed, cs.hm, kSharedKtq);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(true, false, true);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, cs.world, 512, 7, 0);
        ctx.max_seqs = 5;  /* sr = 35 > KTQI_SPAN_MAX_ROWS (32) exercises replicated full-vocab head */
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(b.drafter_name == "lilicorr");
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(b.drafter.depth == 7);
        assert(b.drafter.block == 8);
        assert(b.drafter.mask_token == 2);

        const auto& mod = *nemotronh_ktq::g_models[0];
        const bool expect_repl = (cs.hm == kHeadKtqR16 && cs.world > 1);
        assert(mod.wt_head.replicated == expect_repl);
        assert(mod.lili.head_repl == expect_repl);

        /* Verify lili_logits width, sample_logprobs vocab_off, all_gather, and lili_cand world. */
        const RecBuf* llog = nullptr;
        for (const auto& bf : b.bufs) {
            if (bf.name == "lili_logits") { llog = &bf; break; }
        }
        assert(llog != nullptr);
        assert(llog->d.shape[1] == (expect_repl || cs.world == 1 ? 131072 : 131072 / cs.world));

        bool saw_sample_lp = false, saw_vocab_off = false, saw_lili_cand = false;
        int64_t cand_world = -1, lp_nvocab = -1;
        bool saw_sgath_op = false;
        for (const auto& op : b.ops) {
            if (op.op == "sample_logprobs") {
                saw_sample_lp = true;
                for (const auto& pr : op.p) {
                    if (pr.key == "n_vocab") lp_nvocab = pr.ival;
                    if (pr.key == "vocab_off") saw_vocab_off = true;
                }
            } else if (op.op == "all_gather") {
                for (const auto& buf : op.reads) {
                    if (b.bufs[buf - 1].name == "lili_stats") saw_sgath_op = true;
                }
            } else if (op.op == "lili_cand") {
                saw_lili_cand = true;
                for (const auto& pr : op.p) {
                    if (pr.key == "world") cand_world = pr.ival;
                }
            }
        }
        assert(saw_sample_lp && saw_lili_cand);
        if (expect_repl) {
            assert(lp_nvocab == 131072);
            assert(!saw_vocab_off);
            assert(!saw_sgath_op);
            assert(cand_world == 1);
        } else if (cs.world > 1) {
            assert(lp_nvocab == 131072 / cs.world);
            assert(saw_vocab_off);
            assert(saw_sgath_op);
            assert(cand_world == cs.world);
        } else {
            assert(lp_nvocab == 131072);
            assert(!saw_vocab_off);
            assert(!saw_sgath_op);
            assert(cand_world == 1);
        }

        /* Execute trunk verify + context pass + query pass. */
        auto tr = rad_fake::kit(b, { 8 }, {});
        auto cp = rad_fake::context_pass(b, *tr);
        auto qp = rad_fake::query_pass(b, 1, 8, 7);
        std::vector<int32_t> arows(1, 0);
        qp->b.anchor_rows = arows.data();

        auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                      { tr.get(), cp.get(), qp.get() }, 0, cs.world);
        CHECK_PASSES(b, v);
    }
}

void test_multi_instance_and_shape_probe() {
    std::printf("[TEST] Multi-instance slot isolation + shape_probe + scope prefix...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);

    MetaBuild mb0, mb1;
    RadModelMeta* m0 = mb0.finish(true, false, true);
    RadModelMeta* m1 = mb1.finish(false, false, true);

    RadBuilder b0{}, b1{}, bp{};
    RadBuildCtx c0 = make_ctx(0, 1, 128, 7);
    RadBuildCtx c1 = make_ctx(0, 1, 128, 0); c1.slot_base = 1;
    RadBuildCtx cp = make_ctx(0, 1, 128, 0); cp.shape_probe = 1;

    assert(nemotronh_ktq::declare(&b0, m0, &c0) == RAD_OK);
    assert(nemotronh_ktq::declare(&b1, m1, &c1) == RAD_OK);
    assert(nemotronh_ktq::declare(&bp, m1, &cp) == RAD_OK);
    assert(nemotronh_ktq::g_models[0]->have_df == true);
    assert(nemotronh_ktq::g_models[1]->have_df == false);

    auto dc0 = rad_fake::kit(b0, { 1 }, {});
    auto dc1 = rad_fake::kit(b1, { 1 }, {});
    RadCtx r0{}; r0.b = &b0; r0.rank = 0; r0.world = 1; r0.slot_base = 0; r0.batch = &dc0->b;
    RadCtx r1{}; r1.b = &b1; r1.rank = 0; r1.world = 1; r1.slot_base = 1; r1.batch = &dc1->b;
    nemotronh_ktq::step(&r0, &dc0->b);
    nemotronh_ktq::step(&r1, &dc1->b);
    assert(r0.step_fail.empty() && r1.step_fail.empty());
    assert(report_lint(lint_step(b0, { &r0 })) == 0);
    assert(report_lint(lint_step(b1, { &r1 })) == 0);

    RadBuilder bs{};
    RadBuildCtx cs = make_ctx(0, 1, 128, 7);
    cs.shape_probe = 1;
    cs.scope = "s1";
    assert(nemotronh_ktq::declare(&bs, m0, &cs) == RAD_OK);
    bool has_res = false, has_dfsrc = false;
    for (const auto& bf : bs.bufs) {
        if (bf.name == "s1.residual") has_res = true;
        if (bf.name == "s1.dflash_src") has_dfsrc = true;
    }
    assert(has_res && has_dfsrc);
}

void test_control_vector() {
    std::printf("[TEST] Control vector (probe.control_vector_ok + HcProject declare/step)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadBf16, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    RadArchProbe pr{};
    assert(nemotronh_ktq::probe(m, &pr) == RAD_OK);
    assert(pr.control_vector_ok == 1);

    const int64_t n_layers = 6;
    const int64_t n_embd = 2688;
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
    RadBuildCtx ctx = make_ctx(0, 1, 64, 0);
    ctx.cvec = &cv;
    assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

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
    nemotronh_ktq::step(&rc, &dc->b);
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
    nemotronh_ktq::step(&rc2, &dc2->b);
    assert(rc2.step_fail.empty());
    assert(report_lint(lint_step(b, { &rc2 })) == 0);
    int issued_proj_off = 0;
    for (const auto& call : rc2.issues) {
        if (b.ops[(size_t)call.op - 1].op == "hc_project") ++issued_proj_off;
    }
    assert(issued_proj_off == 0);

    /* CAST v3 per-token multi-gate control vector (cv.dir == nullptr, cv.scales == nullptr) on TP2:
     * HcProject::layer_active marks tgate_gate_layer (1) and [tgate_first..tgate_last] (2) active so
     * layers 2 and 3 declare un-deferred norms/adds instead of skipping steering via ar_rmsnorm. */
    {
        std::vector<float> tg_tbl((size_t)(2 * n_embd), 0.25f);
        std::vector<float> tg_cfg(5, 0.5f);
        std::vector<float> tg_dir((size_t)n_embd, 0.125f);
        RadControlVector cv_tg{};
        cv_tg.n_layers = n_layers;
        cv_tg.n_embd = n_embd;
        cv_tg.tgate_n_gates = 1;
        cv_tg.tgate_gate_layer = 1;
        cv_tg.tgate_first = 2;
        cv_tg.tgate_last = 2;
        cv_tg.tgate_scale = 0.5f;
        cv_tg.tgate_tbl = tg_tbl.data();
        cv_tg.tgate_cfg = tg_cfg.data();
        cv_tg.tgate_dir = tg_dir.data();

        RadBuilder btg{};
        RadBuildCtx ctxtg = make_ctx(0, 2, 64, 0);
        ctxtg.cvec = &cv_tg;
        assert(nemotronh_ktq::declare(&btg, m, &ctxtg) == RAD_OK);
        assert(rad_fake::count_op(btg, "hc_token_gate_eval") == 1);
        assert(rad_fake::count_op(btg, "hc_token_gate_add") == 1);
        assert(nemotronh_ktq::g_models[0]->layers[2].mamba.op_arn == 0 &&
               nemotronh_ktq::g_models[0]->layers[2].attn.op_arn == 0 &&
               nemotronh_ktq::g_models[0]->layers[2].moe.op_arn == 0);
        assert(nemotronh_ktq::g_models[0]->layers[3].mamba.op_arn == 0 &&
               nemotronh_ktq::g_models[0]->layers[3].attn.op_arn == 0 &&
               nemotronh_ktq::g_models[0]->layers[3].moe.op_arn == 0);

        auto ktg = rad_fake::kit(btg, { 2 }, {});
        ktg->b.control_vector = 1;
        auto vtg = rad_fake::run_passes(btg, nemotronh_ktq::step, { ktg.get() }, 0, 2);
        CHECK_PASSES(btg, vtg);
        const auto opstg = rad_fake::issued_ops(btg, *vtg[0]);
        assert(rad_fake::count_issued(opstg, "hc_token_gate_eval") == 1);
        assert(rad_fake::count_issued(opstg, "hc_token_gate_add") == 1);
    }
}

void test_prefetch_beside_and_draft_coupling() {
    std::printf("[TEST] prefetch_beside (TP2, lane 1 vs ChainOn, decode<=32 vs >32/prefill/mixed), "
                "weight_prefetch_off, and draft_coupling refusal...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, true);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(true, false, true);

    /* TP1 declares 0 prefetches and sets dc.prefetch = 0. */
    {
        RadBuilder b1{};
        RadBuildCtx ctx1 = make_ctx(0, 1, 512, 7);
        assert(nemotronh_ktq::declare(&b1, m, &ctx1) == RAD_OK);
        assert(rad_fake::count_op(b1, "prefetch") == 0);
        assert(nemotronh_ktq::g_models[0]->df.cfg.prefetch == 0);
    }

    /* TP2 all-KTQ container: skips temporal prefetch on nontemporal KTQ w_codes (0 trunk/Mamba
     * prefetches), while keeping dc.prefetch = 12 MiB for BF16/FP8 drafter layers. With a BF16
     * output.weight on a KTQ trunk, only layer 87's output.weight prefetch is declared. */
    {
        RadBuilder b_ktq{};
        RadBuildCtx ctx_ktq = make_ctx(0, 2, 512, 7);
        assert(nemotronh_ktq::declare(&b_ktq, m, &ctx_ktq) == RAD_OK);
        assert(rad_fake::count_op(b_ktq, "prefetch") == 0);
        assert(nemotronh_ktq::g_models[0]->df.cfg.prefetch == nemotronh_ktq::kPrefetchBytes);

        reg_bolt_ktqi(mb_seed, kHeadBf16, kSharedKtq);
        MetaBuild mb_bh;
        RadModelMeta* m_bh = mb_bh.finish(true, false, true);
        RadBuilder b_bh{};
        assert(nemotronh_ktq::declare(&b_bh, m_bh, &ctx_ktq) == RAD_OK);
        assert(rad_fake::count_op(b_bh, "prefetch") == 1);
    }

    /* TP2 with non-KTQ (BF16) dense trunk + head (routed experts remain KTQ):
     * 88 next-layer trunk prefetch ops + 40 Mamba-2 op_pf_out prefetches (clamped <= 8 MiB),
     * plus dc.prefetch = 12 MiB. */
    V3_MAP.clear();
    MetaBuild mb_bf16;
    RadModelMeta* m_bf16 = mb_bf16.finish(true, false, false);
    {
        RadBuilder bp{};
        RadBuildCtx ctxp = make_ctx(0, 2, 512, 7);
        ctxp.max_seqs = 40;
        ctxp.tp_wire_lossy = 1;
        ctxp.tp_wire_min_bytes = 96 * 1024;
        assert(nemotronh_ktq::declare(&bp, m_bf16, &ctxp) == RAD_OK);
        assert(rad_fake::count_op(bp, "prefetch") == 88 + 40);
        assert(nemotronh_ktq::g_models[0]->df.cfg.prefetch == nemotronh_ktq::kPrefetchBytes);

        std::vector<const RecOp*> pf_next, pf_mamba;
        for (const auto& op : bp.ops) {
            if (op.op != "prefetch") continue;
            assert(op.w.size() == 1);
            const std::string& wname = bp.weights[(size_t)op.w[0] - 1].name;
            if (wname.find(".ssm_out.weight") != std::string::npos) pf_mamba.push_back(&op);
            else                                                    pf_next.push_back(&op);
        }
        assert(pf_mamba.size() == 40);
        for (const RecOp* o : pf_mamba) {
            const int64_t bytes = rad_fake::pint(o, "bytes");
            assert(bytes > 0 && bytes <= nemotronh_ktq::kMambaOutPrefetchBytes);
        }
        assert(pf_next.size() == 88);
        int pf_clamped = 0;
        for (size_t l = 0; l < 88; ++l) {
            const RecOp* o = pf_next[l];
            const auto& mod = *nemotronh_ktq::g_models[0];
            const auto* nx_wt = &mod.wt_head;
            if (l + 1 < 88) {
                const auto& nx = mod.layers[l + 1];
                nx_wt = nx.kind == nemotronh_ktq::kMamba ? &nx.mamba.wt_in_z
                      : nx.kind == nemotronh_ktq::kAttn  ? &nx.attn.wt_q
                                                         : &nx.moe.wt_fc1;
            }
            const int64_t want_bytes = nx_wt->pf_bytes(nemotronh_ktq::kPrefetchBytes);
            assert(rad_fake::pint(o, "bytes") == want_bytes);
            if (want_bytes < nemotronh_ktq::kPrefetchBytes) ++pf_clamped;
            assert(o->w.size() == 1);
            const std::string& wname = bp.weights[(size_t)o->w[0] - 1].name;
            if (l + 1 < 88) {
                const std::string& nxk = mb_bf16.kinds[l + 1];
                const std::string expect =
                    nxk == "mamba"     ? ("blk." + std::to_string(l + 1) + ".ssm_in_z.weight")
                  : nxk == "attention" ? ("blk." + std::to_string(l + 1) + ".attn_q.weight")
                                       : ("blk." + std::to_string(l + 1) + ".ffn_latent_in.weight");
                assert(wname == expect);
            } else {
                assert(wname == "output.weight");
            }
        }
        assert(pf_clamped >= 48);

        /* Decode (n_tok <= 32, D <= 4):
         * - T = 2 and T = 8 (< 96 KiB exact wire): 83 non-tapped layers fold op_ar into ar_rmsnorm
         *   (skipping op_pf) while 5 tapped layers (5, 19, 33, 47, 61) issue op_pf + 40 Mamba-2
         *   op_pf_out = 45 prefetches.
         * - T = 32 (>= 96 KiB lossy wire): ar_wire_is_exact is false on all 88 layers, so all
         *   88 op_pf + 40 Mamba-2 op_pf_out = 128 prefetches run. */
        auto k_dec = rad_fake::kit(bp, { 1, 1 }, {});
        auto k_ver = rad_fake::kit(bp, { 8 }, {});
        auto k_dec32 = rad_fake::kit(bp, std::vector<int>(4, 8), {});
        const std::pair<const rad_fake::Kit*, int> dec_cases[] = {
            { k_dec.get(), 45 },
            { k_ver.get(), 45 },
            { k_dec32.get(), 128 },
        };
        for (const auto& dc : dec_cases) {
            const auto* k = dc.first;
            const int want = dc.second;
            auto v0 = rad_fake::run_passes(bp, nemotronh_ktq::step, { k }, 0, 2);
            CHECK_PASSES(bp, v0);
            int pf0 = 0, lane1_pf = 0;
            for (const auto& is : v0[0]->issues) {
                const RecOp* o = bp.op_of(is.op);
                if (o && o->op == "prefetch") {
                    ++pf0;
                    if (is.lane == 1) ++lane1_pf;
                }
            }
            assert(pf0 == want && lane1_pf == want && !v0[0]->joins.empty());

            ChainOn ch(1);
            auto v1 = rad_fake::run_passes(bp, nemotronh_ktq::step, { k }, 0, 2);
            CHECK_PASSES(bp, v1);
            int pf1 = 0, lane0_pf = 0;
            for (const auto& is : v1[0]->issues) {
                const RecOp* o = bp.op_of(is.op);
                if (o && o->op == "prefetch") {
                    ++pf1;
                    if (is.lane == 0) ++lane0_pf;
                }
            }
            assert(pf1 == want && lane0_pf == want && v1[0]->joins.empty());
        }

        /* Decode with D = 5 (> 4) and n_tok = 32 (<= 32): op_pf_out is skipped, 88 next-layer run. */
        {
            auto k_d5 = rad_fake::kit(bp, { 8, 6, 6, 6, 6 }, {});
            auto vd5 = rad_fake::run_passes(bp, nemotronh_ktq::step, { k_d5.get() }, 0, 2);
            CHECK_PASSES(bp, vd5);
            assert(rad_fake::count_issued(rad_fake::issued_ops(bp, *vd5[0]), "prefetch") == 88);
        }

        /* Decode with n_tok == 33 (> 32), prefill with n_tok == 16, and mixed with n_tok == 9:
         * 0 prefetches issued. */
        auto k_dec33 = rad_fake::kit(bp, std::vector<int>(33, 1), {});
        auto k_pf16 = rad_fake::kit(bp, {}, { 16 }, 16);
        auto k_mix9 = rad_fake::kit(bp, { 1 }, { 8 }, 16);
        for (const auto* k : { k_dec33.get(), k_pf16.get(), k_mix9.get() }) {
            auto vx = rad_fake::run_passes(bp, nemotronh_ktq::step, { k }, 0, 2);
            CHECK_PASSES(bp, vx);
            assert(rad_fake::count_issued(rad_fake::issued_ops(bp, *vx[0]), "prefetch") == 0);
        }
    }

    /* TP2 when "prefetch" is undeclared -> 0 prefetches declared. */
    {
        RadBuilder bund{};
        bund.undeclared.insert("prefetch");
        RadBuildCtx ctxu = make_ctx(0, 2, 512, 7);
        assert(nemotronh_ktq::declare(&bund, m_bf16, &ctxu) == RAD_OK);
        assert(rad_fake::count_op(bund, "prefetch") == 0);
    }

    /* TP2 with weight_prefetch_off = 1 -> 0 prefetches declared and dc.prefetch == 0. */
    {
        RadBuilder boff{};
        RadBuildCtx ctxoff = make_ctx(0, 2, 512, 7);
        ctxoff.weight_prefetch_off = 1;
        assert(nemotronh_ktq::declare(&boff, m_bf16, &ctxoff) == RAD_OK);
        assert(rad_fake::count_op(boff, "prefetch") == 0);
        assert(nemotronh_ktq::g_models[0]->df.cfg.prefetch == 0);
    }
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);

    /* --draft-coupling on: refused cleanly with RAD_E_UNSUPPORTED when speculating, allowed when
     * max_spec == 0. */
    {
        RadBuilder bc{};
        RadBuildCtx ctxc = make_ctx(0, 1, 512, 7);
        ctxc.draft_coupling = 1;
        int rc = 0;
        const std::string err = stderr_of([&] {
            rc = nemotronh_ktq::declare(&bc, m, &ctxc);
        });
        assert(rc == RAD_E_UNSUPPORTED);
        assert(has(err, "LiLiCorr") && has(err, "coupled walk"));
    }
    {
        RadBuilder bc0{};
        RadBuildCtx ctxc0 = make_ctx(0, 1, 512, 0);
        ctxc0.draft_coupling = 1;
        assert(nemotronh_ktq::declare(&bc0, m, &ctxc0) == RAD_OK);
    }
}

struct EnvGuard {
    const char* name;
    bool had = false;
    std::string prev;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(name)) {
            had = true;
            prev = v;
        }
    }
    ~EnvGuard() {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
};

const RecWeight* find_weight(const RadBuilder& b, const std::string& name) {
    for (const auto& w : b.weights) {
        if (w.name == name) return &w;
    }
    return nullptr;
}

void test_per_layer_width_shard_and_ep_fallback() {
    std::printf("[TEST] Per-layer width-shard vs EP fallback and RADIANCE_EXPERTS_WHOLE=1...\n");
    EnvGuard whole_guard("RADIANCE_EXPERTS_WHOLE");
    unsetenv("RADIANCE_EXPERTS_WHOLE");

    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    int l_1536 = -1, l_2304 = -1;
    for (int l = 0; l < 88; ++l) {
        if (mb.kinds[(size_t)l] != "moe") continue;
        if (l_1536 < 0 && LAYER_EF[(size_t)l].second == 1536) l_1536 = l;
        if (l_2304 < 0 && LAYER_EF[(size_t)l].second == 2304) l_2304 = l;
    }
    assert(l_1536 >= 0 && l_2304 >= 0);

    /* TP2: both ff=1536 and ff=2304 are width-sharded (768 and 1152 per rank). */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(1, 2, 512, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        const auto& c1 = mod.layers[(size_t)l_1536].moe.moe.c;
        const auto& c2 = mod.layers[(size_t)l_2304].moe.moe.c;
        assert(c1.n_expert == 240 && c1.n_expert_all == 240 && c1.expert_base == 0 &&
               c1.probed_expert == 0 && c1.n_ff_exp == 768);
        assert(c2.n_expert == 304 && c2.n_expert_all == 304 && c2.expert_base == 0 &&
               c2.probed_expert == 0 && c2.n_ff_exp == 1152);

        const std::string p2 = "blk." + std::to_string(l_2304) + ".";
        const RecWeight* up_rec = find_weight(b, p2 + "ffn_up_exps.0.weight.record");
        const RecWeight* up_suh = find_weight(b, p2 + "ffn_up_exps.0.weight.suh");
        const RecWeight* up_svh = find_weight(b, p2 + "ffn_up_exps.0.weight.svh");
        const RecWeight* dn_rec = find_weight(b, p2 + "ffn_down_exps.0.weight.record");
        const RecWeight* dn_suh = find_weight(b, p2 + "ffn_down_exps.0.weight.suh");
        const RecWeight* dn_svh = find_weight(b, p2 + "ffn_down_exps.0.weight.svh");
        assert(up_rec && up_suh && up_svh && dn_rec && dn_suh && dn_svh);
        assert(up_rec->d.shard == RAD_SHARD_ROW && up_rec->d.shape[0] == 1152 / 16 &&
               up_rec->d.shape[1] == ktqi_row_words(1024, 48) && up_rec->d.n_row_parts == 0);
        assert(up_suh->d.shard == RAD_SHARD_NONE && up_suh->d.shape[0] == 1 &&
               up_suh->d.shape[1] == 1024);
        assert(up_svh->d.shard == RAD_SHARD_ROW && up_svh->d.shape[0] == 1152 &&
               up_svh->d.shape[1] == 1);
        assert(dn_rec->d.shard == RAD_SHARD_COL && dn_rec->d.shape[0] == 1024 / 16 &&
               dn_rec->d.shape[1] == ktqi_row_words(1152, 64));
        assert(dn_suh->d.shard == RAD_SHARD_COL && dn_suh->d.shape[0] == 1 &&
               dn_suh->d.shape[1] == 1152);
        assert(dn_svh->d.shard == RAD_SHARD_NONE && dn_svh->d.shape[0] == 1024 &&
               dn_svh->d.shape[1] == 1);

        const auto& w2 = mod.layers[(size_t)l_2304].moe.moe.w;
        assert(b.bufs[(size_t)w2.eoff - 1].d.shape[0] == 305);
        assert(b.bufs[(size_t)w2.ecnt - 1].d.shape[0] == 304);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, 1, 2);
        CHECK_PASSES(b, v);
    }

    /* TP4: ff=1536 uses 2-class width-sharding (384 per rank), while ff=2304 uses 4-class
     * ff_lo4/ff_hi4 width-sharding (640 widest per rank). */
    for (int rank : { 0, 1, 2, 3 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 4, 512, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        const auto& c1 = mod.layers[(size_t)l_1536].moe.moe.c;
        const auto& c2 = mod.layers[(size_t)l_2304].moe.moe.c;
        assert(c1.n_expert == 240 && c1.n_expert_all == 240 && c1.expert_base == 0 &&
               c1.probed_expert == 0 && c1.n_ff_exp == 384 && c1.n_ff_exp_full == 1536);
        assert(c2.n_expert == 304 && c2.n_expert_all == 304 && c2.expert_base == 0 &&
               c2.probed_expert == 0 && c2.n_ff_exp == 640 && c2.n_ff_exp_full == 2304);
        assert(mod.layers[(size_t)l_2304].moe.moe.ktq_up_mod4);
        assert(mod.layers[(size_t)l_2304].moe.moe.op_dn_gather == 0);

        const std::string p1 = "blk." + std::to_string(l_1536) + ".";
        const RecWeight* up1 = find_weight(b, p1 + "ffn_up_exps.0.weight.record");
        const RecWeight* dn1 = find_weight(b, p1 + "ffn_down_exps.0.weight.suh");
        assert(up1 && dn1);
        assert(up1->d.shard == RAD_SHARD_ROW && up1->d.shape[0] == 384 / 16);
        assert(dn1->d.shard == RAD_SHARD_COL && dn1->d.shape[1] == 384);

        const std::string p2 = "blk." + std::to_string(l_2304) + ".";
        for (int q = 0; q < 4; ++q) {
            int64_t lo = 0, hi = 0;
            nemotronh_ktq::slice_of(2304 / 128, 4, rank, q, &lo, &hi);
            assert(c2.ff_lo4[q] == lo * 128 && c2.ff_hi4[q] == hi * 128);
            const std::string eq = std::to_string(q);
            const RecWeight* up2_rec = find_weight(b, p2 + "ffn_up_exps." + eq + ".weight.record");
            const RecWeight* dn2_suh = find_weight(b, p2 + "ffn_down_exps." + eq + ".weight.suh");
            assert(up2_rec && dn2_suh);
            assert(up2_rec->span_set && up2_rec->span_lo == lo * 8 && up2_rec->span_hi == hi * 8);
            assert(dn2_suh->span_set && dn2_suh->span_lo == lo * 128 && dn2_suh->span_hi == hi * 128);
        }

        const auto& w1 = mod.layers[(size_t)l_1536].moe.moe.w;
        const auto& w2 = mod.layers[(size_t)l_2304].moe.moe.w;
        assert(b.bufs[(size_t)w1.eoff - 1].d.shape[0] == 241);
        assert(b.bufs[(size_t)w1.ecnt - 1].d.shape[0] == 240);
        assert(b.bufs[(size_t)w2.eoff - 1].d.shape[0] == 305);
        assert(b.bufs[(size_t)w2.ecnt - 1].d.shape[0] == 304);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, rank, 4);
        CHECK_PASSES(b, v);
    }

    /* When moe_ktq_up_mod4 is undeclared on TP4, ff=2304 falls back cleanly to EP. */
    for (int rank : { 0, 3 }) {
        RadBuilder b{};
        b.undeclared.insert("moe_ktq_up_mod4");
        RadBuildCtx ctx = make_ctx(rank, 4, 512, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        const auto& c2 = mod.layers[(size_t)l_2304].moe.moe.c;
        assert(c2.n_expert == 76 && c2.n_expert_all == 304 && c2.expert_base == rank * 76 &&
               c2.probed_expert == rank * 76 && c2.n_ff_exp == 2304);
        const std::string p2 = "blk." + std::to_string(l_2304) + ".";
        const std::string e0 = std::to_string(rank * 76);
        const RecWeight* up2_rec = find_weight(b, p2 + "ffn_up_exps." + e0 + ".weight.record");
        assert(up2_rec && up2_rec->d.shard == RAD_SHARD_NONE && up2_rec->d.shape[0] == 2304 / 16);
    }

    /* RADIANCE_EXPERTS_WHOLE=1 forces EP fallback even when ff divides 128 * world. */
    setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(1, 2, 512, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        const auto& c1 = mod.layers[(size_t)l_1536].moe.moe.c;
        const auto& c2 = mod.layers[(size_t)l_2304].moe.moe.c;
        assert(c1.n_expert == 120 && c1.n_expert_all == 240 && c1.expert_base == 120 &&
               c1.probed_expert == 120 && c1.n_ff_exp == 1536);
        assert(c2.n_expert == 152 && c2.n_expert_all == 304 && c2.expert_base == 152 &&
               c2.probed_expert == 152 && c2.n_ff_exp == 2304);

        const RecWeight* up1 = find_weight(b, "blk." + std::to_string(l_1536) +
                                              ".ffn_up_exps.120.weight.record");
        const RecWeight* up2 = find_weight(b, "blk." + std::to_string(l_2304) +
                                              ".ffn_up_exps.152.weight.record");
        assert(up1 && up1->d.shard == RAD_SHARD_NONE && up1->d.shape[0] == 1536 / 16);
        assert(up2 && up2->d.shard == RAD_SHARD_NONE && up2->d.shape[0] == 2304 / 16);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, 1, 2);
        CHECK_PASSES(b, v);
    }

    /* Non-divisible expert count (ne_all=10) at TP4 works width-sharded, refused under WHOLE=1. */
    {
        const std::vector<std::pair<int64_t, int64_t>> ef10 = { { 10, 2048 } };
        MetaBuild mb10_seed;
        mb10_seed.finish(false, false, false, &ef10);
        reg_bolt_ktqi(mb10_seed, kHeadKtqR16, kSharedKtq, &ef10);
        MetaBuild mb10;
        RadModelMeta* m10 = mb10.finish(false, false, true, &ef10);

        unsetenv("RADIANCE_EXPERTS_WHOLE");
        RadBuilder bw{};
        RadBuildCtx ctxw = make_ctx(0, 4, 512, 0);
        assert(nemotronh_ktq::declare(&bw, m10, &ctxw) == RAD_OK);

        setenv("RADIANCE_EXPERTS_WHOLE", "1", 1);
        RadBuilder be{};
        RadBuildCtx ctxe = make_ctx(0, 4, 512, 0);
        assert(nemotronh_ktq::declare(&be, m10, &ctxe) == RAD_E_UNSUPPORTED);
    }
}

void test_classes_key_no_collision() {
    std::printf("[TEST] m.classes key avoids collision between width-sharded and EP layers...\n");
    EnvGuard whole_guard("RADIANCE_EXPERTS_WHOLE");
    unsetenv("RADIANCE_EXPERTS_WHOLE");

    struct Case {
        int world;
        std::vector<std::pair<int64_t, int64_t>> ef;
        int64_t expected_ff;
    };
    const Case cases[] = {
        { 2, { { 240, 2304 }, { 240, 1152 } }, 1152 },
        { 4, { { 240, 1536 }, { 240, 384 } }, 384 }
    };

    for (const Case& cs : cases) {
        MetaBuild mb_seed;
        mb_seed.finish(false, false, false, &cs.ef);
        reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq, &cs.ef);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, true, &cs.ef);

        int la = -1, lb = -1;
        for (int l = 0; l < 88; ++l) {
            if (mb.kinds[(size_t)l] != "moe") continue;
            if (la < 0) la = l;
            else if (lb < 0) { lb = l; break; }
        }
        assert(la >= 0 && lb >= 0);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(1, cs.world, 512, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        assert(mod.classes.size() == 2);

        const auto& ca = mod.layers[(size_t)la].moe.moe.c;
        const auto& cb = mod.layers[(size_t)lb].moe.moe.c;
        assert(ca.n_expert_all == 240 && cb.n_expert_all == 240);
        assert(ca.n_ff_exp == cs.expected_ff && cb.n_ff_exp == cs.expected_ff);
        assert(ca.top_k == 9 && cb.top_k == 9);
        assert(ca.n_expert == 240 && cb.n_expert == 240 / cs.world);

        const auto& wa = mod.layers[(size_t)la].moe.moe.w;
        const auto& wb = mod.layers[(size_t)lb].moe.moe.w;
        assert(wa.eoff != wb.eoff && wa.ecnt != wb.ecnt);
        assert(b.bufs[(size_t)wa.eoff - 1].d.shape[0] == 241);
        assert(b.bufs[(size_t)wa.ecnt - 1].d.shape[0] == 240);
        assert(b.bufs[(size_t)wb.eoff - 1].d.shape[0] == (240 / cs.world) + 1);
        assert(b.bufs[(size_t)wb.ecnt - 1].d.shape[0] == 240 / cs.world);
        assert(b.bufs[(size_t)wa.eoff - 1].name != b.bufs[(size_t)wb.eoff - 1].name);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, 1, cs.world);
        CHECK_PASSES(b, v);
    }
}

void test_kv_dtype_and_max_out_rows() {
    std::printf("[TEST] --kv-cache-dtype i8 / i4r refusal and max_out_rows > max_tok...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(true, false, true);

    /* --kv-cache-dtype i8 propagates to both kv_attn and kv_draft and passes lint_step. */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 128, 7, 0);
        ctx.kv_dtype = RAD_I8;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        bool saw_kv_attn_i8 = false, saw_kv_draft_i8 = false;
        for (const auto& kv : b.kv_groups) {
            if (kv.name == "kv_attn" && kv.d.dtype == RAD_I8) saw_kv_attn_i8 = true;
            if (kv.name == "kv_draft" && kv.d.dtype == RAD_I8) saw_kv_draft_i8 = true;
        }
        assert(saw_kv_attn_i8 && saw_kv_draft_i8);
        for (const auto& op : b.ops) {
            if (op.op == "kv_store" || op.op == "attn_paged" || op.op == "attn_paged_sink") {
                assert(rad_fake::pstr(&op, "kv_dtype") == "i8");
            }
        }
        auto tr = rad_fake::kit(b, { 8 }, {});
        auto cp = rad_fake::context_pass(b, *tr);
        auto qp = rad_fake::query_pass(b, 1, 8, 7);
        std::vector<int32_t> arows(1, 0);
        qp->b.anchor_rows = arows.data();
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                      { tr.get(), cp.get(), qp.get() }, 0, 2);
        CHECK_PASSES(b, v);
    }

    /* --kv-cache-dtype i4r is refused cleanly. */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 0);
        ctx.kv_dtype = RAD_I4R;
        int rc = 0;
        const std::string err = stderr_of([&] {
            rc = nemotronh_ktq::declare(&b, m, &ctx);
        });
        assert(rc == RAD_E_UNSUPPORTED);
        assert(has(err, "i4r"));
    }

    /* max_out_rows > max_tok sizes logit_input and logits for KL mode. */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 64, 0, 0);
        ctx.max_out_rows = 80;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const RecBuf* hout = rad_fake::find_b(b, "logit_input");
        const RecBuf* lgt = rad_fake::find_b(b, "logits");
        assert(hout && hout->d.shape[0] == 80);
        assert(lgt && lgt->d.shape[0] == 80);

        auto pf = rad_fake::kit(b, {}, { 64 }, 0);
        std::vector<int32_t> out_ids(70, 0);
        for (int i = 0; i < 70; ++i) out_ids[(size_t)i] = i % 64;
        pf->b.n_out = 70;
        pf->b.out_ids = out_ids.data();
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { pf.get() }, 0, 1);
        CHECK_PASSES(b, v);
    }
}

void test_tp_multimodal_and_simultaneous_radio_lili() {
    std::printf("[TEST] Simultaneous C-RADIO + LiLiCorr (disjoint grp_layer) + TP2/TP4 MM order...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, true, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(true, true, true);

    HAS_RADIO_WEIGHTS = 1;
    for (int world : { 1, 2, 4 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, world, 256, 7, 256);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        assert(b.encoder_name == "vision");
        assert(b.drafter_name == "lilicorr");

        /* C-RADIO blocks live in grp_layer(88 + 64 + i), disjoint from LiLiCorr 88..91. */
        std::set<int> radio_layers, draft_layers;
        for (const auto& w : b.weights) {
            if (w.name.rfind("v.blk.", 0) == 0) radio_layers.insert(w.d.group.layer);
        }
        rad_kvgroup kv_drf = 0;
        for (const auto& kv : b.kv_groups) {
            if (kv.name == "kv_draft") kv_drf = (rad_kvgroup)(&kv - b.kv_groups.data() + 1);
        }
        assert(kv_drf != 0);
        for (const auto& bd : b.binds) {
            if (bd.second == kv_drf) draft_layers.insert(bd.first);
        }
        assert(radio_layers.size() == 4 && draft_layers.size() == 4);
        assert(*radio_layers.begin() == 88 + 64);
        assert(*draft_layers.begin() == 88 && *draft_layers.rbegin() == 91);
        for (int rl : radio_layers) assert(draft_layers.count(rl) == 0);

        /* Multimodal trunk step: scatter_rows must run BEFORE op_embed_ar on TP2/TP4. */
        auto mm_tr = rad_fake::kit(b, { 8 }, {});
        std::vector<uint16_t> mm_emb(4 * 2688, 0);
        int32_t mm_rows[4] = { 1, 2, 3, 4 };
        mm_tr->b.n_mm_rows = 4;
        mm_tr->b.mm_embd = mm_emb.data();
        mm_tr->b.mm_rows = mm_rows;

        auto cp = rad_fake::context_pass(b, *mm_tr);
        auto qp = rad_fake::query_pass(b, 1, 8, 7);
        std::vector<int32_t> arows(1, 0);
        qp->b.anchor_rows = arows.data();

        auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                      { mm_tr.get(), cp.get(), qp.get() }, 0, world);
        CHECK_PASSES(b, v);
        if (world > 1) {
            int idx_scatter = -1, idx_ar = -1;
            for (size_t ii = 0; ii < v[0]->issues.size(); ++ii) {
                const RecOp* o = b.op_of(v[0]->issues[ii].op);
                if (!o) continue;
                if (o->op == "scatter_rows" && idx_scatter < 0) idx_scatter = (int)ii;
                if ((o->op == "all_reduce" || o->op == "ar_rmsnorm") && idx_ar < 0)
                    idx_ar = (int)ii;
            }
            assert(idx_scatter >= 0 && idx_ar >= 0 && idx_scatter < idx_ar);
        }
    }
    HAS_RADIO_WEIGHTS = 0;
}

void test_puzzle_bare_prefix() {
    std::printf("[TEST] Bare nemotron_h_puzzle checkpoint prefix (backbone.* / lm_head.weight)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    mb.kv("model_type", "nemotron_h_puzzle");
    RadModelMeta* m = mb.finish(false, false, true);

    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 0);
    assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

    const RecMap* tok_m = rad_fake::find_map(b, "token_embd.weight");
    const RecMap* out_m = rad_fake::find_map(b, "output.weight");
    const RecMap* nrm_m = rad_fake::find_map(b, "output_norm.weight");
    const RecMap* ssm_m = rad_fake::find_map(b, "blk.0.ssm_in_z.weight");
    const RecMap* moe_m = rad_fake::find_map(b, "blk.1.ffn_latent_in.weight");
    assert(tok_m && tok_m->src.size() == 2 && tok_m->src[0] == "backbone.embeddings.weight" &&
           tok_m->src[1] == "language_model.backbone.embeddings.weight");
    assert(out_m && out_m->src.size() == 2 && out_m->src[0] == "lm_head.weight" &&
           out_m->src[1] == "language_model.lm_head.weight");
    assert(nrm_m && nrm_m->src.size() == 2 && nrm_m->src[0] == "backbone.norm_f.weight");
    assert(ssm_m && ssm_m->src[0] == "backbone.layers.0.mixer.in_proj.weight");
    assert(moe_m && moe_m->src[0] == "backbone.layers.1.mixer.fc1_latent_proj.weight");

    auto dc = rad_fake::kit(b, { 1 }, {});
    auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get() }, 0, 1);
    CHECK_PASSES(b, v);
}

void test_hardening_guards_and_null_handles() {
    std::printf("[TEST] Hardening guards (n_layers<=0, norm-group, LiLiCorr dims, RADIO, NULL ops)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, true, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);

    /* 1. n_layers <= 0 refused cleanly without crash. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, true);
        m->n_layers = 0;
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 0);
        assert(stderr_of_rc([&] { return nemotronh_ktq::declare(&b, m, &ctx); }) ==
               RAD_E_UNSUPPORTED);
        m->n_layers = -1;
        assert(stderr_of_rc([&] { return nemotronh_ktq::declare(&b, m, &ctx); }) ==
               RAD_E_UNSUPPORTED);
    }

    /* 2. Mamba norm-group exact check (8192 != 4 * 1024). */
    {
        MetaBuild mb;
        mb.kv("n_groups", "4");
        RadModelMeta* m = mb.finish(false, false, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 0);
        assert(stderr_of_rc([&] { return nemotronh_ktq::declare(&b, m, &ctx); }) ==
               RAD_E_UNSUPPORTED);
    }

    /* 3. AttnNoPeKTQ::step null KV pointers -> rad_step_fail. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        auto dc = rad_fake::kit(b, { 1 }, {});
        dc->kv[0].slot_mapping = nullptr;
        RadCtx rc{};
        rc.b = &b; rc.rank = 0; rc.world = 1; rc.batch = &dc->b;
        nemotronh_ktq::step(&rc, &dc->b);
        assert(!rc.step_fail.empty());
    }

    /* 4. LiLiCorr zero dimension guards (n_head, hs, mlp, fdim). */
    for (const char* bad_kv : { "draft.dflash_config.lilicorr_num_heads",
                                "draft.dflash_config.lilicorr_hidden_size",
                                "draft.dflash_config.lilicorr_mlp_ratio",
                                "draft.dflash_config.lilicorr_factor_dim" }) {
        MetaBuild mb;
        mb.kv(bad_kv, "0");
        RadModelMeta* m = mb.finish(true, false, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 7, 0);
        assert(stderr_of_rc([&] { return nemotronh_ktq::declare(&b, m, &ctx); }) ==
               RAD_E_UNSUPPORTED);
    }

    /* 5. C-RADIO max_img_size % patch != 0, shape_probe max_seg clamp, and Radio::step guards. */
    HAS_RADIO_WEIGHTS = 1;
    {
        MetaBuild mb;
        mb.kv("vision_config.max_img_size", "2050");
        RadModelMeta* m = mb.finish(false, true, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(stderr_of_rc([&] { return nemotronh_ktq::declare(&b, m, &ctx); }) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, true, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 32, 0, 256);
        ctx.shape_probe = 1;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        bool saw_attn_dense = false;
        for (const auto& op : b.ops) {
            if (op.op == "attn_dense") {
                saw_attn_dense = true;
                assert(rad_fake::pint(&op, "max_seqlen") == 32);
            }
        }
        assert(saw_attn_dense);
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, true, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

        const int64_t patch_dim = nemotronh_ktq::g_models[0]->radio.patch_dim;
        std::vector<uint16_t> pix((size_t)(21 * patch_dim), 0);
        std::vector<int32_t> coord((size_t)(4 * 21), 0);
        int32_t cu[3] = { 0, 21, 34 };
        int32_t seg_h[2] = { 4, 2 }, seg_w[2] = { 4, 2 };

        auto check_enc_fail = [&](RadBatch enc) {
            RadCtx rc{};
            rc.b = &b; rc.batch = &enc;
            nemotronh_ktq::step(&rc, &enc);
            assert(!rc.step_fail.empty());
        };

        /* Null pixels / coord / cu */
        {
            RadBatch enc{};
            enc.enc = 1; enc.enc_n_patch = 21; enc.enc_n_seg = 1;
            enc.enc_seg_h = seg_h; enc.enc_seg_w = seg_w;
            enc.enc_coord = coord.data(); enc.enc_cu = cu;
            check_enc_fail(enc);
        }
        {
            RadBatch enc{};
            enc.enc = 1; enc.enc_n_patch = 21; enc.enc_n_seg = 1;
            enc.enc_seg_h = seg_h; enc.enc_seg_w = seg_w;
            enc.enc_pixels = pix.data(); enc.enc_cu = cu;
            check_enc_fail(enc);
        }
        {
            RadBatch enc{};
            enc.enc = 1; enc.enc_n_patch = 21; enc.enc_n_seg = 1;
            enc.enc_seg_h = seg_h; enc.enc_seg_w = seg_w;
            enc.enc_pixels = pix.data(); enc.enc_coord = coord.data();
            check_enc_fail(enc);
        }
        /* gh % merge != 0 (gh = 1, gw = 4, merge = 2) */
        {
            int32_t bad_h[1] = { 1 }, bad_w[1] = { 4 };
            std::vector<uint16_t> pix9((size_t)(9 * patch_dim), 0);
            std::vector<int32_t> coord9((size_t)(4 * 9), 0);
            int32_t cu9[2] = { 0, 9 };
            RadBatch enc{};
            enc.enc = 1; enc.enc_n_patch = 9; enc.enc_n_seg = 1;
            enc.enc_seg_h = bad_h; enc.enc_seg_w = bad_w;
            enc.enc_pixels = pix9.data(); enc.enc_coord = coord9.data(); enc.enc_cu = cu9;
            check_enc_fail(enc);
        }
        /* Inconsistent enc_seg_h[1] across segments */
        {
            std::vector<uint16_t> pix34((size_t)(34 * patch_dim), 0);
            std::vector<int32_t> coord34((size_t)(4 * 34), 0);
            RadBatch enc{};
            enc.enc = 1; enc.enc_n_patch = 34; enc.enc_n_seg = 2;
            enc.enc_seg_h = seg_h; enc.enc_seg_w = seg_w;
            enc.enc_pixels = pix34.data(); enc.enc_coord = coord34.data(); enc.enc_cu = cu;
            check_enc_fail(enc);
        }
    }

    /* 6. RAD_NULL_HANDLE checks in Radio and LiliCorrKTQ. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, true, true);
        for (const char* op_name : { "grid_embed_cpe", "attn_dense" }) {
            RadBuilder b{};
            b.refuse.insert(op_name);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_INVAL);
        }
    }
    HAS_RADIO_WEIGHTS = 0;
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(true, false, true);
        for (const char* op_name : { "lili_attn", "silu" }) {
            RadBuilder b{};
            b.refuse.insert(op_name);
            RadBuildCtx ctx = make_ctx(0, 1, 128, 7, 0);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_INVAL);
        }
    }
}

void test_moe_router_fuse_inv_and_sideops() {
    std::printf("[TEST] MoE router_sigmoid_topk_scatter, w.inv, 3-stage SideOps, and T>2048 flush...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    /* Find first MoE layer to verify op ordering precisely. */
    int moe_l = -1;
    for (int l = 0; l < 88; ++l) {
        if (mb.kinds[(size_t)l] == "moe") { moe_l = l; break; }
    }
    assert(moe_l >= 0);
    const std::string p = "blk." + std::to_string(moe_l) + ".";

    for (int world : { 1, 2, 4 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, world, 4096, 0, 0);
        ctx.max_seqs = 8;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

        /* Declared router_sigmoid_topk_scatter + moe_scatter_inv + moe_gather_inv across 40 MoE layers. */
        assert(rad_fake::count_op(b, "router_sigmoid_topk_scatter") == 40);
        assert(rad_fake::count_op(b, "moe_scatter_inv") == 40);
        assert(rad_fake::count_op(b, "moe_gather_inv") == 40);

        /* Shared arm buffers are marked concurrent for SideOps overlap. */
        const RecBuf* sup = rad_fake::find_b(b, "shared_up");
        const RecBuf* sff = rad_fake::find_b(b, "shared_ff");
        const RecBuf* sout = rad_fake::find_b(b, "shared_out");
        assert(sup && sff && sout);
        std::set<rad_buf> conc(b.concurrent.begin(), b.concurrent.end());
        assert(conc.count((rad_buf)(sup - b.bufs.data() + 1)));
        assert(conc.count((rad_buf)(sff - b.bufs.data() + 1)));
        assert(conc.count((rad_buf)(sout - b.bufs.data() + 1)));

        /* Helper to find first issue index matching op name (and optional weight name). */
        auto find_issue = [&](const RadCtx& rc, const std::string& op_name,
                              const std::string& w_name = "", int nth = 0) -> int {
            for (size_t ii = 0; ii < rc.issues.size(); ++ii) {
                const RecOp* o = b.op_of(rc.issues[ii].op);
                if (!o || o->op != op_name) continue;
                if (!w_name.empty()) {
                    bool match = false;
                    for (rad_weight wh : o->w) {
                        if (wh && b.weights[(size_t)wh - 1].name == w_name) match = true;
                    }
                    if (!match) continue;
                }
                if (nth-- == 0) return (int)ii;
            }
            return -1;
        };

        /* 1. Single decode (T = 1): router_sigmoid_topk_scatter runs (40x), sh_dn stays AFTER moe_ktq_down. */
        {
            auto k1 = rad_fake::kit(b, { 1 }, {});
            auto v1 = rad_fake::run_passes(b, nemotronh_ktq::step, { k1.get() }, 0, world);
            CHECK_PASSES(b, v1);
            const auto ops1 = rad_fake::issued_ops(b, *v1[0]);
            assert(rad_fake::count_issued(ops1, "router_sigmoid_topk_scatter") == 40);
            assert(rad_fake::count_issued(ops1, "moe_scatter_inv") == 0);
            assert(rad_fake::count_issued(ops1, "moe_gather_inv") == 40);
            const int i_dn = find_issue(*v1[0], KTQI_OP_MOE_DN, p + "ffn_down_exps.0.weight.record");
            const int i_sdn = find_issue(*v1[0], rad::ktq::kKtqiDenseOp, p + "ffn_down_shexp.weight.record");
            assert(i_dn >= 0 && i_sdn > i_dn);
        }

        /* 2. Batched decode / verify (T = 8, in [2, 32]): at TP2/TP4 sh_dn moves BEFORE moe_ktq_down. */
        {
            auto k8 = rad_fake::kit(b, { 8 }, {});
            auto v8 = rad_fake::run_passes(b, nemotronh_ktq::step, { k8.get() }, 0, world);
            CHECK_PASSES(b, v8);
            const int i_up = find_issue(*v8[0], KTQI_OP_MOE_UP, p + "ffn_up_exps.0.weight.record");
            const int i_sup = find_issue(*v8[0], rad::ktq::kKtqiDenseOp, p + "ffn_up_shexp.weight.record");
            const int i_sact = find_issue(*v8[0], "act_mul", "", 1); /* layer 0 mamba has act_mul #0 */
            const int i_dn = find_issue(*v8[0], KTQI_OP_MOE_DN, p + "ffn_down_exps.0.weight.record");
            const int i_sdn = find_issue(*v8[0], rad::ktq::kKtqiDenseOp, p + "ffn_down_shexp.weight.record");
            const int i_gat = find_issue(*v8[0], "moe_gather_inv");
            const int i_fc2 = find_issue(*v8[0], rad::ktq::kKtqiDenseOp, p + "ffn_latent_out.weight.record");
            assert(i_up >= 0 && i_sup > i_up && i_sact > i_sup && i_dn > i_sact && i_gat > i_dn &&
                   i_fc2 > i_gat);
            if (world >= 2) assert(i_sdn > i_sact && i_sdn < i_dn);
            else            assert(i_sdn > i_dn && i_sdn < i_gat);
        }

        /* 3. Multi-pass prefill (T = 4096 > 2048): sd.flush() runs shared arm after 2nd gather, before fc2. */
        {
            auto k4k = rad_fake::kit(b, {}, { 4096 }, 0);
            auto v4k = rad_fake::run_passes(b, nemotronh_ktq::step, { k4k.get() }, 0, world);
            CHECK_PASSES(b, v4k);
            assert(v4k[0]->snaps.empty());
            const auto ops4k = rad_fake::issued_ops(b, *v4k[0]);
            assert(rad_fake::count_issued(ops4k, "router_sigmoid_topk_scatter") == 0);
            assert(rad_fake::count_issued(ops4k, "moe_scatter_inv") == 80);
            assert(rad_fake::count_issued(ops4k, KTQI_OP_MOE_DNG) == (world == 4 ? 56 : 80));
            assert(rad_fake::count_issued(ops4k, "moe_gather_inv") == (world == 4 ? 24 : 0));
            const int i_gat2 = find_issue(*v4k[0], KTQI_OP_MOE_DNG, "", 1);
            const int i_sup = find_issue(*v4k[0], rad::ktq::kKtqiDenseOp, p + "ffn_up_shexp.weight.record");
            const int i_sdn = find_issue(*v4k[0], rad::ktq::kKtqiDenseOp, p + "ffn_down_shexp.weight.record");
            const int i_fc2 = find_issue(*v4k[0], rad::ktq::kKtqiDenseOp, p + "ffn_latent_out.weight.record");
            assert(i_gat2 >= 0 && i_sup > i_gat2 && i_sdn > i_sup && i_fc2 > i_sdn);
        }

        /* 4. Mid-chunk checkpoint snapshot (ckpt_snap_ok) on Mamba-2 layers. */
        {
            auto kck = rad_fake::kit(b, {}, { 128 }, 0);
            int32_t ck_cu[3] = { 0, 64, 128 };
            kck->b.ckpt_cut = 64;
            kck->b.ckpt_cu = ck_cu;
            auto vck = rad_fake::run_passes(b, nemotronh_ktq::step, { kck.get() }, 0, world);
            CHECK_PASSES(b, vck);
            const auto opsck = rad_fake::issued_ops(b, *vck[0]);
            const int n_mamba_prefill = rad_fake::count_issued(opsck, "ssd_update");
            assert(n_mamba_prefill > 0 && (n_mamba_prefill % 2) == 0);
            assert((int)vck[0]->snaps.size() == n_mamba_prefill);
        }
    }
}

void test_issue_256_arn_i8v_dng_span_p2() {
    std::printf("[TEST] Issue #256: TP2 ar_rmsnorm + a8g128 coexistence, K4/K6 int8_verify, "
                "down_gather, span_pass_step, final norm elision, R16 lm_head span...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);

    /* 1. K4 (weighted avg <= 5.1 bpw) turns int8_verify on; K6 (> 5.1 bpw) turns it off. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, false);
        EXPERT_UP_M = 48;
        EXPERT_DN_M = 64;
        RadBuilder bk4{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
        assert(nemotronh_ktq::declare(&bk4, m, &ctx) == RAD_OK);
        bool saw_on = false;
        for (const auto& op : bk4.ops) {
            if (op.op == rad::ktq::kKtqiDenseOp && rad_fake::pint(&op, "int8_verify") == 1)
                saw_on = true;
        }
        assert(saw_on);

        for (auto& kv : V3_MAP) kv.second.m = 96;
        EXPERT_UP_M = 96;
        EXPERT_DN_M = 96;
        RadBuilder bk6{};
        assert(nemotronh_ktq::declare(&bk6, m, &ctx) == RAD_OK);
        bool saw_k6_on = false;
        for (const auto& op : bk6.ops) {
            if (op.op == rad::ktq::kKtqiDenseOp && rad_fake::pint(&op, "int8_verify") == 1)
                saw_k6_on = true;
        }
        assert(!saw_k6_on);

        EXPERT_UP_M = 48;
        EXPERT_DN_M = 64;
        reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    }

    /* 2. TP2 exact wire without a8g128: 89 ar_rmsnorm (embed + 87 inter-layer + final),
     * 0 all_reduce, 0 add_rmsnorm, 0 add; n_out == 0 elides final norm/arn; R16 lm_head span
     * uses all_gather for n_out <= 16 and falls back for n_out > 16. */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, false);
        setenv("RADIANCE_KTQ_PREFILL", "off", 1);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 4096, 0, 0);
        ctx.max_seqs = 36;
        ctx.span_pass_step = 1;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        unsetenv("RADIANCE_KTQ_PREFILL");
        assert(nemotronh_ktq::g_models[0]->op_logits_span != 0);
        assert(nemotronh_ktq::g_models[0]->op_logits_gather != 0);

        /* Decode with n_out = 4 (<= 32): 89 ar_rmsnorm, 0 all_reduce, 1 all_gather for lm_head. */
        auto kd4 = rad_fake::kit(b, { 1, 1, 1, 1 }, {});
        auto vd4 = rad_fake::run_passes(b, nemotronh_ktq::step, { kd4.get() }, 0, 2);
        CHECK_PASSES(b, vd4);
        const auto ops4 = rad_fake::issued_ops(b, *vd4[0]);
        assert(rad_fake::count_issued(ops4, "ar_rmsnorm") == 89);
        assert(rad_fake::count_issued(ops4, "all_reduce") == 0);
        assert(rad_fake::count_issued(ops4, "add_rmsnorm") == 0);
        assert(rad_fake::count_issued(ops4, "add") == 40); /* 40 MoE shared-arm op_join adds, 0 residual adds */
        assert(rad_fake::count_issued(ops4, "all_gather") == 1);

        /* Decode with n_out = 20 (<= 32): takes span + all_gather; n_out = 34 (> 32) falls back to op_logits. */
        auto kd20 = rad_fake::kit(b, std::vector<int>(20, 1), {});
        auto vd20 = rad_fake::run_passes(b, nemotronh_ktq::step, { kd20.get() }, 0, 2);
        CHECK_PASSES(b, vd20);
        const auto ops20 = rad_fake::issued_ops(b, *vd20[0]);
        assert(rad_fake::count_issued(ops20, "ar_rmsnorm") == 89);
        assert(rad_fake::count_issued(ops20, "all_gather") == 1);

        auto kd34 = rad_fake::kit(b, std::vector<int>(34, 1), {});
        auto vd34 = rad_fake::run_passes(b, nemotronh_ktq::step, { kd34.get() }, 0, 2);
        CHECK_PASSES(b, vd34);
        const auto ops34 = rad_fake::issued_ops(b, *vd34[0]);
        assert(rad_fake::count_issued(ops34, "ar_rmsnorm") == 89);
        assert(rad_fake::count_issued(ops34, "all_gather") == 0);

        /* Prefill T = 4096 with n_out == 0 and span_pass_step = 1:
         * - 1 MoE pass instead of 2 (40 moe_scatter_inv + 40 moe_ktq_down_gather).
         * - Final norm/add/ar_rmsnorm elided (88 ar_rmsnorm, 1 trailing layer all_reduce, 0 add). */
        auto kpf = rad_fake::kit(b, {}, { 4096 }, 0);
        kpf->b.n_out = 0;
        auto vpf = rad_fake::run_passes(b, nemotronh_ktq::step, { kpf.get() }, 0, 2);
        CHECK_PASSES(b, vpf);
        const auto opspf = rad_fake::issued_ops(b, *vpf[0]);
        assert(rad_fake::count_issued(opspf, "moe_scatter_inv") == 40);
        assert(rad_fake::count_issued(opspf, KTQI_OP_MOE_DNG) == 40);
        assert(rad_fake::count_issued(opspf, "moe_gather_inv") == 0);
        assert(rad_fake::count_issued(opspf, "ar_rmsnorm") == 88);
        assert(rad_fake::count_issued(opspf, "all_reduce") == 1);
        assert(rad_fake::count_issued(opspf, "add") == 40); /* 40 MoE shared-arm op_join adds, 0 residual/final adds */
        assert(rad_fake::count_issued(opspf, "add_rmsnorm") == 0);
        assert(rad_fake::count_issued(opspf, "gather_rows") == 0);
        assert(rad_fake::count_issued(opspf, "all_gather") == 80); /* 40 MoE layers x 2 row-split router all_gathers (ids + weights), 0 lm_head */
    }

    /* 3. TP2 coexistence with a8g128:
     * - T = 1 (form=xb) and T = 32 (int8_verify): input norm uses ktqi_actq + standalone all_reduce,
     *   while final norm still fuses into ar_rmsnorm (88 ktqi_actq, 1 ar_rmsnorm, 88 all_reduce).
     * - T = 8 (2..16 band): default KTQ_FUSE_AQ_F16 uses form="f16" ktqi_actq (88 ktqi_actq, 1
     *   ar_rmsnorm, 88 all_reduce); with KTQ_FUSE_AQ_F16=0, all 89 collectives fuse into
     *   ar_rmsnorm (0 ktqi_actq, 89 ar_rmsnorm, 0 all_reduce). */
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, true);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 256, 0, 0);
        ctx.max_seqs = 8;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

        auto k1 = rad_fake::kit(b, { 1 }, {});
        auto k8 = rad_fake::kit(b, { 8 }, {});
        auto k32 = rad_fake::kit(b, {}, { 32 }, 1);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { k1.get(), k8.get(), k32.get() }, 0, 2);
        CHECK_PASSES(b, v);
        for (size_t idx : { (size_t)0, (size_t)1, (size_t)2 }) {
            const auto ops = rad_fake::issued_ops(b, *v[idx]);
            assert(rad_fake::count_issued(ops, "ktqi_actq") == 88);
            assert(rad_fake::count_issued(ops, "ar_rmsnorm") == 1);
            assert(rad_fake::count_issued(ops, "all_reduce") == 88);
        }

        EnvGuard aq_f16_guard("KTQ_FUSE_AQ_F16");
        setenv("KTQ_FUSE_AQ_F16", "0", 1);
        RadBuilder b_off{};
        assert(nemotronh_ktq::declare(&b_off, m, &ctx) == RAD_OK);
        auto k8_off = rad_fake::kit(b_off, { 8 }, {});
        auto v_off = rad_fake::run_passes(b_off, nemotronh_ktq::step, { k8_off.get() }, 0, 2);
        CHECK_PASSES(b_off, v_off);
        const auto ops8 = rad_fake::issued_ops(b_off, *v_off[0]);
        assert(rad_fake::count_issued(ops8, "ktqi_actq") == 0);
        assert(rad_fake::count_issued(ops8, "ar_rmsnorm") == 89);
        assert(rad_fake::count_issued(ops8, "all_reduce") == 0);
    }
}

void test_int8_records() {
    std::printf("[TEST] Per-tensor stock int8 (i8a8h) records across Mamba/Attn/LatentMoE (TP1/TP2 + refusals)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadBf16, kSharedKtq);

    /* Find first mamba, attention, and moe layers and mark them rotated int8. */
    int l_m = -1, l_a = -1, l_e = -1;
    for (int l = 0; l < 88; ++l) {
        if (l_m < 0 && mb_seed.kinds[(size_t)l] == "mamba") l_m = l;
        if (l_a < 0 && mb_seed.kinds[(size_t)l] == "attention") l_a = l;
        if (l_e < 0 && mb_seed.kinds[(size_t)l] == "moe") l_e = l;
    }
    assert(l_m >= 0 && l_a >= 0 && l_e >= 0);
    auto set_i8 = [&](const char* fmt, int l, int v) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        V3_MAP[nm].i8 = v;
    };
    set_i8("blk.%d.ssm_in_z.weight", l_m, 1);
    set_i8("blk.%d.ssm_in_xbc.weight", l_m, 1);
    set_i8("blk.%d.ssm_out.weight", l_m, 1);
    set_i8("blk.%d.attn_q.weight", l_a, 1);
    set_i8("blk.%d.attn_k.weight", l_a, 1);
    set_i8("blk.%d.attn_v.weight", l_a, 1);
    set_i8("blk.%d.attn_output.weight", l_a, 1);
    set_i8("blk.%d.ffn_latent_in.weight", l_e, 1);
    set_i8("blk.%d.ffn_latent_out.weight", l_e, 1);
    set_i8("blk.%d.ffn_up_shexp.weight", l_e, 1);
    set_i8("blk.%d.ffn_down_shexp.weight", l_e, 1);

    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    for (int world : { 1, 2 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, world, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);

        int n_q = 0, n_gq = 0;
        for (const auto& op : b.ops) {
            if (op.op == "had_quant_act_i8g") ++n_q;
            if (op.op == "gemm_nt_q") {
                ++n_gq;
                bool is_i8a8h = false;
                for (const auto& p : op.p)
                    if (p.key == "dtype" && p.sval == "i8a8h") is_i8a8h = true;
                assert(is_i8a8h);
            }
        }
        /* 7 quantiser groups: mamba(in, out), attn(in, out), moe(fc1+sh_up, fc2, sh_dn); 11 GEMMs. */
        assert(n_q == 7 && n_gq == 11);

        auto k_dec = rad_fake::kit(b, { 1 }, {});
        auto k_pre = rad_fake::kit(b, {}, { 32 });
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                      { k_dec.get(), k_pre.get() }, 0, world);
        CHECK_PASSES(b, v);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "had_quant_act_i8g") == 7);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "gemm_nt_q") == 11);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "had_quant_act_i8g") == 7);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "gemm_nt_q") == 11);
    }

    /* Mixed int8 + ktqi inside Mamba shared-input group -> refused. */
    set_i8("blk.%d.ssm_in_xbc.weight", l_m, 0);
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_FORMAT);
    }
    set_i8("blk.%d.ssm_in_xbc.weight", l_m, 1);

    /* Mixed int8 + ktqi inside LatentMoE fc1 + sh_up shared-input group -> refused. */
    set_i8("blk.%d.ffn_up_shexp.weight", l_e, 0);
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_FORMAT);
    }
    set_i8("blk.%d.ffn_up_shexp.weight", l_e, 1);

    /* Rotated int8 LM head -> refused. */
    V3_MAP["output.weight"] = { 96, KTQI_CB_MAD, 0, 131072, 2688, 0, 1 };
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_E_FORMAT);
    }
    V3_MAP.clear();
}

void test_iq8r_shared_expert_sg256() {
    std::printf("[TEST] IQ8R (i8_group=256) shared expert sg=256 alignment across TP1/2/4...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    for (int l = 0; l < 88; ++l) {
        if (mb_seed.kinds[(size_t)l] != "moe") continue;
        const std::string dn = "blk." + std::to_string(l) + ".ffn_down_shexp.weight";
        V3_MAP[dn].i8 = 1;
        V3_MAP[dn].i8_group = 256;
    }

    int moe_l = -1;
    for (int l = 0; l < 88; ++l)
        if (mb_seed.kinds[(size_t)l] == "moe") { moe_l = l; break; }
    assert(moe_l >= 0);
    const std::string dn_nm = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight";
    const std::string up_rec = "blk." + std::to_string(moe_l) + ".ffn_up_shexp.weight.record";

    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    /* TP1: unspanned [5376] */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const RecWeight* wdn = find_weight(b, dn_nm);
        assert(wdn && !wdn->span_set && wdn->d.shape[1] == 5376);
        auto pf = rad_fake::kit(b, {}, { 128 }, 0);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { pf.get() }, 0, 1);
        CHECK_PASSES(b, v);
    }

    /* TP2: 21 * 256 -> rank 0 gets [0, 2816), rank 1 gets [2816, 5376). */
    const int64_t tp2_lo[2] = { 0, 2816 }, tp2_hi[2] = { 2816, 5376 };
    for (int rank : { 0, 1 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 2, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const RecWeight* wdn = find_weight(b, dn_nm);
        const RecWeight* wup = find_weight(b, up_rec);
        assert(wdn && wup);
        assert(wdn->span_set && wdn->span_lo == tp2_lo[rank] && wdn->span_hi == tp2_hi[rank]);
        assert(wup->span_set && wup->span_lo == tp2_lo[rank] / 16 && wup->span_hi == tp2_hi[rank] / 16);
        assert((tp2_hi[rank] - tp2_lo[rank]) % 256 == 0);
        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 128 }, 0);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, rank, 2);
        CHECK_PASSES(b, v);
    }

    /* TP4: 21 * 256 -> {1536, 1280, 1280, 1280} all 256-aligned. */
    const int64_t tp4_lo[4] = { 0, 1536, 2816, 4096 };
    const int64_t tp4_hi[4] = { 1536, 2816, 4096, 5376 };
    for (int rank : { 0, 1, 2, 3 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 4, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const RecWeight* wdn = find_weight(b, dn_nm);
        const RecWeight* wup = find_weight(b, up_rec);
        assert(wdn && wup);
        assert(wdn->span_set && wdn->span_lo == tp4_lo[rank] && wdn->span_hi == tp4_hi[rank]);
        assert(wup->span_set && wup->span_lo == tp4_lo[rank] / 16 && wup->span_hi == tp4_hi[rank] / 16);
        assert((tp4_hi[rank] - tp4_lo[rank]) % 256 == 0);
        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 128 }, 0);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, rank, 4);
        CHECK_PASSES(b, v);
    }
    V3_MAP.clear();
}

void test_tp4_mod4_uneven_widths_and_expert_file_tier() {
    std::printf("[TEST] TP4 ff_lo4/ff_hi4 (ff=1792, 2304) and ctx->expert_file_tier EP...\n");
    EnvGuard whole_guard("RADIANCE_EXPERTS_WHOLE");
    unsetenv("RADIANCE_EXPERTS_WHOLE");

    const std::vector<std::pair<int64_t, int64_t>> ef_mix = {
        { 240, 1536 }, { 304, 1792 }, { 368, 2304 }
    };
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false, &ef_mix);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq, &ef_mix);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true, &ef_mix);

    int l_1536 = -1, l_1792 = -1, l_2304 = -1;
    for (int l = 0; l < 88; ++l) {
        if (mb.kinds[(size_t)l] != "moe") continue;
        if (l_1536 < 0 && LAYER_EF[(size_t)l].second == 1536) l_1536 = l;
        if (l_1792 < 0 && LAYER_EF[(size_t)l].second == 1792) l_1792 = l;
        if (l_2304 < 0 && LAYER_EF[(size_t)l].second == 2304) l_2304 = l;
    }
    assert(l_1536 >= 0 && l_1792 >= 0 && l_2304 >= 0);

    for (int rank : { 0, 1, 2, 3 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 4, 512, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        const auto& c1 = mod.layers[(size_t)l_1536].moe.moe.c;
        const auto& c2 = mod.layers[(size_t)l_1792].moe.moe.c;
        const auto& c3 = mod.layers[(size_t)l_2304].moe.moe.c;
        assert(c1.n_ff_exp == 384 && !mod.layers[(size_t)l_1536].moe.moe.ktq_up_mod4);
        assert(c2.n_ff_exp == 512 && c2.n_ff_exp_full == 1792 &&
               mod.layers[(size_t)l_1792].moe.moe.ktq_up_mod4 &&
               mod.layers[(size_t)l_1792].moe.moe.op_dn_gather == 0);
        assert(c3.n_ff_exp == 640 && c3.n_ff_exp_full == 2304 &&
               mod.layers[(size_t)l_2304].moe.moe.ktq_up_mod4 &&
               mod.layers[(size_t)l_2304].moe.moe.op_dn_gather == 0);
        for (int q = 0; q < 4; ++q) {
            int64_t lo = 0, hi = 0;
            nemotronh_ktq::slice_of(1792 / 128, 4, rank, q, &lo, &hi);
            assert(c2.ff_lo4[q] == lo * 128 && c2.ff_hi4[q] == hi * 128);
        }
        assert(rad_fake::count_op(b, "moe_ktq_up_mod4") > 0);
        assert(rad_fake::count_op(b, KTQI_OP_MOE_DN4) > 0);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, rank, 4);
        CHECK_PASSES(b, v);
    }

    /* ctx->expert_file_tier = 1 forces whole-expert EP on both even (1536) and mod4 (1792, 2304). */
    for (int rank : { 0, 3 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 4, 512, 0, 0);
        ctx.expert_file_tier = 1;
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
        const auto& c1 = mod.layers[(size_t)l_1536].moe.moe.c;
        const auto& c2 = mod.layers[(size_t)l_1792].moe.moe.c;
        const auto& c3 = mod.layers[(size_t)l_2304].moe.moe.c;
        assert(c1.n_expert == 60 && c1.n_expert_all == 240 && c1.expert_base == rank * 60 &&
               c1.n_ff_exp == 1536);
        assert(c2.n_expert == 76 && c2.n_expert_all == 304 && c2.expert_base == rank * 76 &&
               c2.n_ff_exp == 1792);
        assert(c3.n_expert == 92 && c3.n_expert_all == 368 && c3.expert_base == rank * 92 &&
               c3.n_ff_exp == 2304);
        assert(rad_fake::count_op(b, "moe_ktq_up_mod4") == 0);
        assert(rad_fake::count_op(b, KTQI_OP_MOE_DN4) == 0);

        auto dc = rad_fake::kit(b, { 1 }, {});
        auto pf = rad_fake::kit(b, {}, { 512 }, 512);
        auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { dc.get(), pf.get() }, rank, 4);
        CHECK_PASSES(b, v);
    }
    V3_MAP.clear();
}

void test_nt_prep_aq_f16_and_act_same() {
    std::printf("[TEST] KtqNtPrep, KtqAq(form=f16), fp8g128/i8g128, and ktq_act_same...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);

    /* 1. Pure cub (act="f16") trunk: aq_f16 serves T <= 128, ktqi_nt_prep serves T > 128. */
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    for (auto& kv : V3_MAP) {
        if (kv.first == "output.weight") continue;
        kv.second.cb = KTQI_CB_CUB;
        kv.second.m = 72;
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, false);

        for (int world : { 1, 2 }) {
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(0, world, 256, 0, 0);
            ctx.max_seqs = 8;
            if (world == 2) {
                ctx.tp_wire_lossy = 1;
                ctx.tp_wire_min_bytes = 0;
            }
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");

            /* 40 Mamba + 8 Attn + 40 LatentMoE = 88 ktqi_nt_prep sites (plus res=1 + plain). */
            int n_prep_primary = 0, n_prep_res = 0, n_aq_f16 = 0;
            for (const auto& op : b.ops) {
                if (op.op == "ktqi_nt_prep") {
                    const long long lo = rad_fake::pint(&op, "M");
                    const long long res = rad_fake::pint(&op, "res");
                    if (res == 1) ++n_prep_res;
                    else if (rad_fake::pstr(&op, "pre") == "rmsnorm") {
                        assert(lo == KTQI_AQ_MIN_ROWS);
                        ++n_prep_primary;
                    }
                } else if (op.op == KTQI_OP_ACTQ && rad_fake::pstr(&op, "form") == "f16" &&
                           rad_fake::pint(&op, "res") != 1) {
                    ++n_aq_f16;
                }
            }
            assert(n_prep_primary == 88 && n_prep_res == 88 && n_aq_f16 == 88);

            const auto& mod = *nemotronh_ktq::g_models[0];
            assert(mod.aq.buf_f16 != 0 && mod.nt_prep.buf != 0);
            std::set<rad_buf> conc(b.concurrent.begin(), b.concurrent.end());
            assert(conc.count(mod.aq.buf_f16));
            assert(conc.count(mod.nt_prep.buf));

            /* T=8 -> ktqi_actq(form=f16), T=256 -> ktqi_nt_prep. */
            auto k8 = rad_fake::kit(b, { 8 }, {});
            auto k256 = rad_fake::kit(b, {}, { 256 }, 0);
            auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { k8.get(), k256.get() }, 0, world);
            CHECK_PASSES(b, v);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), KTQI_OP_ACTQ) == 88);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[0]), "ktqi_nt_prep") == 0);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), KTQI_OP_ACTQ) == 0);
            assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v[1]), "ktqi_nt_prep") == 88);
        }

        /* With KTQ_FUSE_AQ_F16=0 on TP2: T=8 uses ar_rmsnorm + plain ktqi_nt_prep, T=256 uses
         * fused ktqi_nt_prep (res=1). */
        EnvGuard aq_f16_guard("KTQ_FUSE_AQ_F16");
        setenv("KTQ_FUSE_AQ_F16", "0", 1);
        {
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(0, 2, 256, 0, 0);
            ctx.max_seqs = 8;
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
            auto k8 = rad_fake::kit(b, { 8 }, {});
            auto k256 = rad_fake::kit(b, {}, { 256 }, 0);
            auto v = rad_fake::run_passes(b, nemotronh_ktq::step, { k8.get(), k256.get() }, 0, 2);
            CHECK_PASSES(b, v);
            const auto ops8 = rad_fake::issued_ops(b, *v[0]);
            const auto ops256 = rad_fake::issued_ops(b, *v[1]);
            assert(rad_fake::count_issued(ops8, "ar_rmsnorm") == 89);
            assert(rad_fake::count_issued(ops8, "ktqi_nt_prep") == 88);
            assert(rad_fake::count_issued(ops256, "ktqi_nt_prep") == 88);
        }

        /* KTQ_FUSE_NT_PREP=0 disables ktqi_nt_prep cleanly. */
        EnvGuard prep_guard("KTQ_FUSE_NT_PREP");
        setenv("KTQ_FUSE_NT_PREP", "0", 1);
        {
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
            setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
            assert(rad_fake::count_op(b, "ktqi_nt_prep") == 0);
        }
    }

    /* 2. mad with act="i8g128" uses KtqAq(form="f16") at T=64 (<= 128). */
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    {
        MetaBuild mb;
        for (const auto& it : V3_MAP) {
            if (it.first == "output.weight") continue;
            mb.kv("ktq.act." + it.first, "i8g128");
        }
        RadModelMeta* m = mb.finish(false, false, false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        auto k64 = rad_fake::kit(b, {}, { 64 }, 0);
        auto v64 = rad_fake::run_passes(b, nemotronh_ktq::step, { k64.get() }, 0, 1);
        CHECK_PASSES(b, v64);
        assert(rad_fake::count_issued(rad_fake::issued_ops(b, *v64[0]), KTQI_OP_ACTQ) == 88);
    }

    /* 3. ktq_act_same refuses mad a8g128 fc1 + mad f16 sh_up with RAD_E_FORMAT. */
    reg_bolt_ktqi(mb_seed, kHeadBf16, kSharedKtq);
    {
        MetaBuild mb;
        int moe_l = -1;
        for (int l = 0; l < 88; ++l)
            if (mb_seed.kinds[(size_t)l] == "moe") { moe_l = l; break; }
        assert(moe_l >= 0);
        const std::string bad_w = "blk." + std::to_string(moe_l) + ".ffn_up_shexp.weight";
        for (const auto& it : V3_MAP)
            mb.kv("ktq.act." + it.first, it.first == bad_w ? "f16" : "a8g128");
        RadModelMeta* m = mb.finish(false, false, false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 0);
        assert(stderr_of_rc([&] { return nemotronh_ktq::declare(&b, m, &ctx); }) == RAD_E_FORMAT);
    }
    V3_MAP.clear();
}

void test_xp_next_and_lilicorr_r16_span() {
    std::printf("[TEST] xp_next 40-layer MoE chain + LiliCorrKTQ R16 span at TP2/TP4 (srows=7,14)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, false);
    reg_bolt_ktqi(mb_seed, kHeadKtqR16, kSharedKtq);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(true, false, true);

    /* 1. Verify xp_next links all 40 MoE layers cleanly across interleaved Mamba/Attn layers. */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 256, 7, 0);
        assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
        const auto& mod = *nemotronh_ktq::g_models[0];
        const rad::ktq::MoeQKTQ* prev = nullptr;
        int n_moe = 0, n_links = 0;
        for (const auto& lay : mod.layers) {
            if (lay.kind != nemotronh_ktq::kMoe) continue;
            ++n_moe;
            assert(lay.moe.moe.xp.n_parts == 4);
            assert(lay.moe.moe.xp.sigmoid == 1);
            assert(lay.moe.moe.xp.score_bias != 0);
            if (prev) {
                assert(prev->xp_next == &lay.moe.moe);
                ++n_links;
            }
            prev = &lay.moe.moe;
        }
        assert(n_moe == 40 && n_links == 39);
        assert(prev != nullptr && prev->xp_next == nullptr);
    }

    /* 2. R16 replicated output.weight uses decl_ktq_proj_span + all_gather when srows <= KTQI_SPAN_MAX_ROWS (32). */
    for (int world : { 2, 4 }) {
        for (int max_seqs : { 1, 2 }) {
            const int64_t want_srows = (int64_t)max_seqs * 7;
            const int64_t want_vr = 131072 / world;
            for (int rank : { 0, world - 1 }) {
                RadBuilder b{};
                RadBuildCtx ctx = make_ctx(rank, world, 256, 7, 0);
                ctx.max_seqs = max_seqs;
                setenv("RADIANCE_KTQ_PREFILL", "off", 1);
                setenv("RADIANCE_KTQ_PREFILL", "off", 1);
            assert(nemotronh_ktq::declare(&b, m, &ctx) == RAD_OK);
            unsetenv("RADIANCE_KTQ_PREFILL");
                unsetenv("RADIANCE_KTQ_PREFILL");
                const auto& mod = *nemotronh_ktq::g_models[ctx.slot_base + ctx.rank];
                assert(mod.wt_head.replicated);
                assert(mod.lili.head_repl);
                assert(mod.lili.head_span);
                assert(mod.lili.srows == want_srows);

                const RecBuf* llog = rad_fake::find_b(b, "lili_logits");
                assert(llog && llog->d.shape[0] == want_srows && llog->d.shape[1] == want_vr);

                const RecOp* op_l = b.op_of(mod.lili.op_logits);
                assert(op_l && op_l->op == rad::ktq::kKtqiDenseOp);
                assert(rad_fake::pint(op_l, "N") == want_vr);
                assert(rad_fake::pint(op_l, "row0") == (int64_t)rank * want_vr);
                assert(rad_fake::pint(op_l, "rec_rows") == 131072);

                const RecOp* op_lp = b.op_of(mod.lili.op_stats);
                assert(op_lp && op_lp->op == "sample_logprobs");
                assert(rad_fake::pint(op_lp, "n_vocab") == want_vr);
                assert(rad_fake::pint(op_lp, "vocab_off") == (int64_t)rank * want_vr);

                assert(mod.lili.op_sgath != 0);
                const RecOp* op_c = b.op_of(mod.lili.op_cand);
                assert(op_c && rad_fake::pint(op_c, "world") == world);

                auto tr = rad_fake::kit(b, std::vector<int>((size_t)max_seqs, 8), {});
                auto cp = rad_fake::context_pass(b, *tr);
                auto qp = rad_fake::query_pass(b, max_seqs, 8, 7);
                std::vector<int32_t> arows((size_t)max_seqs, 0);
                for (int s = 0; s < max_seqs; ++s) arows[(size_t)s] = s * 8;
                qp->b.anchor_rows = arows.data();

                auto v = rad_fake::run_passes(b, nemotronh_ktq::step,
                                              { tr.get(), cp.get(), qp.get() }, rank, world);
                CHECK_PASSES(b, v);
            }
        }
    }
    V3_MAP.clear();
}

}  /* namespace */

int main() {
    test_probe_and_puzzle_88_tp();
    test_refusals();
    test_tp4_kv_replication();
    test_shared_experts_bf16_and_ktq();
    test_radio_present_and_fallback();
    test_lilicorr_head_modes();
    test_multi_instance_and_shape_probe();
    test_control_vector();
    test_prefetch_beside_and_draft_coupling();
    test_per_layer_width_shard_and_ep_fallback();
    test_classes_key_no_collision();
    test_kv_dtype_and_max_out_rows();
    test_tp_multimodal_and_simultaneous_radio_lili();
    test_puzzle_bare_prefix();
    test_hardening_guards_and_null_handles();
    test_moe_router_fuse_inv_and_sideops();
    test_issue_256_arn_i8v_dng_span_p2();
    test_int8_records();
    test_iq8r_shared_expert_sg256();
    test_tp4_mod4_uneven_widths_and_expert_file_tier();
    test_nt_prep_aq_f16_and_act_same();
    test_xp_next_and_lilicorr_r16_span();
    assert(radtest::failures().load() == 0);
    std::printf("nemotronh_ktq_test: all checks passed\n");
    return 0;
}
