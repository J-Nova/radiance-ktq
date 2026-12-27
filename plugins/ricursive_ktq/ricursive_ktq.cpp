// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
// Derived from StillDeadcode/radiance kernels/libr4d and arch/common (v2.9.0), modified for KTQ.
/* ricursive_ktq.cpp -- Ricursive (Ripple-65B-Preview / RicursiveForCausalLM) KTQ plugin.
 *
 * Implements Plugin ABI 53 for (ricursive, ktq) with RAD_ARCH_CLAIM_NO_IMPORTS:
 *   - Dense PeriNorm Transformer trunk (BF16 and KTQ mad across TP1, TP2, TP4):
 *       embed_lookup scaled by embed_scale before seeding value_residual;
 *       4 PeriNorm RMSNorm weights per layer (wadd = 0.0, eps = 1e-6);
 *       per-head Q/K RMSNorm;
 *       valres_lerp blending value_residual and attn_norm output before v_proj;
 *       4:1 hybrid attention: sliding_attention (window = sliding_window, NeoX RoPE)
 *         in RAD_KV_WINDOW vs full_attention (window = 0, NoPE) in RAD_KV_FULL;
 *       gated attention (attn_gate + gate_full_precision = true) via KtqAq sigmoid_mul
 *         or act_mul / sigmoid + mul;
 *       clamped SwiGLU (swiglu_clamped with limit = ffn_clamp_threshold, no silu_mul AQ bypass);
 *       untied lm_head (BF16 or KTQ natural/R16).
 *   - Official DFlash2 drafter (rad_block_dflash2_ktq.h): 5 layers (4 sliding + 1 full NoPE),
 *       split RAD_KV_WINDOW / RAD_KV_FULL KV pools, 4-tap grouped conv, block_size = 16,
 *       selector_rank = 256, selector_top_k = 32, and drafter query embed_scale = 1.0.
 */
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_block_dflash_common.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "ktqi_rerank.h"
#include "rad_block_dflash2_ktq.h"

namespace ricursive_ktq {

using namespace rad::arch;
using namespace rad::ktq;

constexpr int64_t kPrefetchBytes    = (int64_t)12 << 20;
constexpr int64_t kPrefetchStepRows = 32;

static inline int64_t prefetch_step_rows(const RadBatch* batch) {
    return (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows) ? 1 : INT64_MAX;
}

static int parse_df2_repl_opt(const RadModelMeta* meta) {
    const char* opt = (meta && meta->options && meta->n_options > 0)
        ? rad_param_gets(meta->options, meta->n_options, "df2-repl", "auto")
        : "auto";
    if (!opt || !opt[0] || std::strcmp(opt, "auto") == 0) {
        const char* env = std::getenv("RADIANCE_DF2_REPL");
        return (env && env[0] == '1' && !env[1]) ? 1 : 0;
    }
    if (std::strcmp(opt, "on") == 0) return 1;
    if (std::strcmp(opt, "off") == 0) return 0;
    return -1;
}

struct RicursiveSpec {
    double embed_scale = 1.0;
    double ffn_clamp = 0.0;
    int64_t sliding_window = 1024;
    bool use_valres = true;
    bool use_gated_attention = true;
    bool gate_full_precision = true;
    std::vector<int> is_full;
};

static const char* meta_val(const RadModelMeta* m, const char* key) {
    if (!m || !key) return nullptr;
    for (int i = 0; i < m->n_kv; ++i)
        if (m->kv_key[i] && !std::strcmp(m->kv_key[i], key)) return m->kv_val[i];
    return nullptr;
}

static bool parse_strict_i64(const char* s, int64_t* out) {
    if (!s || !*s) return false;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
    if (!*s) return false;
    const char* p = s;
    if (*p == '-' || *p == '+') ++p;
    if (*p < '0' || *p > '9') return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s) return false;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
    if (*end != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static int read_dflash_trained_block(const RadModelMeta* meta, int64_t* out_trained) {
    *out_trained = 0;
    for (const char* k : { "draft.block_size", "draft.dflash_config.block_size" }) {
        const char* s = meta_val(meta, k);
        if (!s || !*s || !std::strcmp(s, "null")) continue;
        int64_t bs = 0;
        if (!parse_strict_i64(s, &bs) || bs < 2 || (bs & (bs - 1)) != 0) {
            std::fprintf(stderr, "radiance: ricursive_ktq: %s is '%s': must be a power of "
                                 "two >= 2\n", k, s);
            return RAD_E_FORMAT;
        }
        if (*out_trained == 0) *out_trained = bs;
    }
    return RAD_OK;
}

static int parse_strict_layer_ids(const char* key, const char* s, int64_t n_layer, int* out,
                                  int max_ids, int* out_count) {
    *out_count = 0;
    if (!s || !*s) return RAD_OK;

    auto is_ws = [](char ch) {
        return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
    };

    int n = 0;
    const char* p = s;
    while (*p) {
        while (*p && is_ws(*p)) ++p;
        if (!*p) break;
        const char* tok = p;
        while (*p && !is_ws(*p)) ++p;
        const size_t len = (size_t)(p - tok);

        if (n >= max_ids) {
            std::fprintf(stderr, "radiance: ricursive_ktq: %s names more than %d layer IDs\n",
                         key, max_ids);
            return RAD_E_INVAL;
        }
        for (size_t i = 0; i < len; ++i) {
            if (tok[i] < '0' || tok[i] > '9') {
                std::fprintf(stderr, "radiance: ricursive_ktq: %s contains invalid layer ID "
                                     "'%.*s'\n", key, (int)len, tok);
                return RAD_E_INVAL;
            }
        }
        int64_t v = 0;
        bool oob = false;
        for (size_t i = 0; i < len; ++i) {
            const int64_t d = tok[i] - '0';
            if (v > (INT64_MAX - d) / 10 || v * 10 + d >= n_layer) {
                oob = true;
                break;
            }
            v = v * 10 + d;
        }
        if (oob || v < 0 || v >= n_layer) {
            std::fprintf(stderr, "radiance: ricursive_ktq: %s layer ID '%.*s' is out of range "
                                 "[0, %lld)\n", key, (int)len, tok, (long long)n_layer);
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n; ++i) {
            if (out[i] == (int)v) {
                std::fprintf(stderr, "radiance: ricursive_ktq: %s contains duplicate layer ID "
                                     "%d\n", key, (int)v);
                return RAD_E_INVAL;
            }
        }
        out[n++] = (int)v;
    }
    *out_count = n;
    return RAD_OK;
}

static int parse_opt_double(const RadModelMeta* m, const char* key, double dflt, double* out) {
    const char* s = meta_text_gets(m, key, nullptr);
    if (!s || !*s || !std::strcmp(s, "null")) {
        *out = dflt;
        return RAD_OK;
    }
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s) {
        fprintf(stderr, "radiance: ricursive_ktq: '%s' = '%s' is not a valid number\n", key, s);
        return RAD_E_INVAL;
    }
    while (*end == ' ' || *end == '\t' || *end == '\n') ++end;
    if (*end != '\0' || !std::isfinite(v)) {
        fprintf(stderr, "radiance: ricursive_ktq: '%s' = '%s' is not a finite number\n", key, s);
        return RAD_E_INVAL;
    }
    *out = v <= 0.0 ? dflt : v;
    return RAD_OK;
}

static int parse_hybrid_layer_pattern(const char* s, int64_t n_layers, std::vector<int>* is_full) {
    is_full->clear();
    const char* p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' ||
               *p == ',' || *p == '[' || *p == ']') {
            ++p;
        }
        if (!*p) break;
        const char* tok = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
               *p != ',' && *p != '[' && *p != ']') {
            ++p;
        }
        const size_t len = (size_t)(p - tok);
        if (len == 1 && tok[0] == '1') {
            is_full->push_back(0); /* 1 = sliding_attention */
        } else if (len == 1 && tok[0] == '0') {
            is_full->push_back(1); /* 0 = full_attention */
        } else {
            fprintf(stderr, "radiance: ricursive_ktq: hybrid_layer_pattern contains invalid "
                            "entry '%.*s' (expected 0 or 1)\n", (int)len, tok);
            return RAD_E_INVAL;
        }
    }
    if ((int64_t)is_full->size() != n_layers) {
        fprintf(stderr, "radiance: ricursive_ktq: hybrid_layer_pattern names %zu layers, "
                        "model has %lld\n", is_full->size(), (long long)n_layers);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

static int read_spec(const RadModelMeta* meta, RicursiveSpec& s) {
    if (!meta || meta->n_layers <= 0) return RAD_E_INVAL;

    const char* act = meta_text_gets(meta, "hidden_act", "silu");
    if (std::strcmp(act, "silu") != 0) {
        fprintf(stderr, "radiance: ricursive_ktq: hidden_act '%s' is unsupported; requires silu\n",
                act);
        return RAD_E_INVAL;
    }
    if (meta_text_getb(meta, "attention_bias", false)) {
        fprintf(stderr, "radiance: ricursive_ktq: attention_bias=true is unsupported\n");
        return RAD_E_INVAL;
    }
    if (meta_text_getb(meta, "mlp_bias", false)) {
        fprintf(stderr, "radiance: ricursive_ktq: mlp_bias=true is unsupported\n");
        return RAD_E_INVAL;
    }
    if (meta_text_getb(meta, "tie_word_embeddings", false)) {
        fprintf(stderr, "radiance: ricursive_ktq: tie_word_embeddings=true is unsupported\n");
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(parse_opt_double(meta, "embed_scale", 1.0, &s.embed_scale));
    RAD_ARCH_TRY(parse_opt_double(meta, "ffn_clamp_threshold", 0.0, &s.ffn_clamp));

    s.use_valres = meta_text_getb(meta, "use_valres", true);
    s.use_gated_attention = meta_text_getb(meta, "use_gated_attention", true);
    s.gate_full_precision = meta_text_getb(meta, "gate_full_precision", true);
    if (s.use_gated_attention && !s.gate_full_precision) {
        fprintf(stderr, "radiance: ricursive_ktq: gate_full_precision=false is refused when "
                        "use_gated_attention=true\n");
        return RAD_E_INVAL;
    }

    s.sliding_window = meta_text_geti(meta, "sliding_window", 1024);
    const char* lt = meta_text_gets(meta, "layer_types", nullptr);
    const char* hlp = meta_text_gets(meta, "hybrid_layer_pattern", nullptr);
    if (lt && *lt) {
        RAD_ARCH_TRY(parse_layer_kinds("ricursive", lt, {"full_attention"}, "sliding_attention",
                                       &s.is_full));
        if ((int64_t)s.is_full.size() != meta->n_layers) {
            fprintf(stderr, "radiance: ricursive_ktq: layer_types names %zu layers, model has %lld\n",
                    s.is_full.size(), (long long)meta->n_layers);
            return RAD_E_INVAL;
        }
    } else if (hlp && *hlp && std::strcmp(hlp, "null") != 0) {
        RAD_ARCH_TRY(parse_hybrid_layer_pattern(hlp, meta->n_layers, &s.is_full));
    } else {
        s.is_full.resize((size_t)meta->n_layers);
        for (int64_t l = 0; l < meta->n_layers; ++l)
            s.is_full[(size_t)l] = ((l % 5) == 4) ? 1 : 0;
    }

    bool any_swa = false;
    for (int f : s.is_full) any_swa = any_swa || (f == 0);
    if (any_swa && s.sliding_window <= 0) {
        fprintf(stderr, "radiance: ricursive_ktq: sliding_window %lld must be > 0 for "
                        "sliding_attention layers\n", (long long)s.sliding_window);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

static int check_not_ktqi(RadBuilder* b, const char* name) {
    RadEncoding enc{};
    if (rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK &&
        ktqi_encoding_is(&enc)) {
        fprintf(stderr, "radiance: ricursive_ktq: '%s' must remain BF16, not ktqi\n", name);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

static rad_op decl_ar(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return exact ? decl_all_reduce_exact(b, g, x, g.n_embd, g.max_tok, g.dtype)
                 : decl_all_reduce(b, g, x);
}

/* ============================== Attention Sublayer ============================== */

struct AttnRicursive {
    struct Wire {
        rad_buf x = 0;
        rad_buf h = 0;
        rad_buf ar = 0;
        rad_buf vr_seed = 0;
        rad_buf vr = 0;
        rad_buf q = 0;
        rad_buf k = 0;
        rad_buf v = 0;
        rad_buf g = 0;
        rad_buf sig = 0;
        rad_buf attn = 0;
        KtqAqBuf* aq = nullptr;
        KtqNtPrepBuf* nt_prep = nullptr;
    };

    Geom g{};
    Wire w{};
    int layer = 0;
    bool full = false;
    bool use_valres = false;
    bool use_gate = false;
    int64_t window = 0;
    rad_kvgroup kv = 0;

    rad_weight w_norm = 0, w_post_norm = 0, w_qn = 0, w_kn = 0, w_valres = 0;
    KtqDenseWeight wt_q{}, wt_k{}, wt_v{}, wt_g{}, wt_o{};
    KtqAq aq_in{}, aq_v{}, aq_o{};
    KtqNtPrep prep_in{}, prep_o{};
    KtqI8In i8_in{}, i8_v{}, i8_o{};

    rad_op op_norm = 0, op_addnorm = 0, op_valres = 0;
    rad_op op_q = 0, op_k = 0, op_v = 0, op_g = 0;
    rad_op op_qnorm = 0, op_knorm = 0, op_qrope = 0, op_krope = 0;
    rad_op op_attn = 0, op_kv_store = 0, op_qkr_store = 0;
    rad_op op_sigmoid = 0, op_mul = 0, op_gate_act = 0;
    rad_op op_o = 0, op_ar = 0, op_post_norm = 0, op_ar_post_norm = 0, op_add = 0;
    rad_op op_pf = 0;
    rad_weight pf_w = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const RicursiveSpec& s, int l,
                rad_kvgroup group, const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        layer = l;
        full = s.is_full[(size_t)l] != 0;
        use_valres = s.use_valres;
        use_gate = s.use_gated_attention;
        window = full ? 0 : s.sliding_window;
        kv = group;

        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.%d.input_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post_norm.weight", l),
                              nm.ckpt("%s.%d.post_attention_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l),
                              nm.ckpt("%s.%d.self_attn.q_norm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l),
                              nm.ckpt("%s.%d.self_attn.k_norm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q.weight", l),
                              nm.ckpt("%s.%d.self_attn.q_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),
                              nm.ckpt("%s.%d.self_attn.k_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),
                              nm.ckpt("%s.%d.self_attn.v_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l),
                              nm.ckpt("%s.%d.self_attn.o_proj.weight", pre, l)));
        if (use_gate) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_gate.weight", l),
                                  nm.ckpt("%s.%d.self_attn.g_proj.weight", pre, l)));
        }
        if (use_valres) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_valres_lambda", l),
                                  nm.ckpt("%s.%d.self_attn.value_res_lambda", pre, l)));
        }

        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_post_norm = decl_w(b, nm.f("blk.%d.attn_post_norm.weight", l), RAD_F32, { g.n_embd },
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_qn = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, { g.head_dim },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_kn = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, { g.head_dim },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm || !w_post_norm || !w_qn || !w_kn) return RAD_E_INVAL;

        if (use_valres) {
            w_valres = decl_w(b, nm.f("blk.%d.attn_valres_lambda", l), RAD_F32, { 1 },
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            if (!w_valres) return RAD_E_INVAL;
        }

        const bool kv_spanned = g.world > g.n_head_kv_all;
        const int64_t kv_lo = kv_spanned ? g.kv_off : 0;
        const int64_t kv_hi = kv_spanned ? g.kv_off + kv_dim : 0;
        const int64_t kv_tot = kv_spanned ? g.n_head_kv_all * g.head_dim : 0;

        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_q.weight", l), q_dim, g.n_embd,
                                      RAD_SHARD_ROW, grp, 0, nullptr, &wt_q, g.world));
        RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_k.weight", l), kv_dim, g.n_embd,
                                           RAD_SHARD_ROW, grp, 0, nullptr, &wt_k, g.world,
                                           kv_lo, kv_hi, kv_tot));
        RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_v.weight", l), kv_dim, g.n_embd,
                                           RAD_SHARD_ROW, grp, 0, nullptr, &wt_v, g.world,
                                           kv_lo, kv_hi, kv_tot));
        if (use_gate) {
            RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_gate.weight", l), q_dim, g.n_embd,
                                          RAD_SHARD_ROW, grp, 0, nullptr, &wt_g, g.world));
        }
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_o, g.world));

        {
            const KtqDenseWeight* ex[4] = {};
            int nex = 0;
            if (wt_q.is_ktq) ex[nex++] = &wt_q;
            if (wt_k.is_ktq) ex[nex++] = &wt_k;
            if (!use_valres && wt_v.is_ktq) ex[nex++] = &wt_v;
            if (use_gate && wt_g.is_ktq) ex[nex++] = &wt_g;
            if (nex == 4) RAD_ARCH_TRY(ktq_act_same("attn in", l, { ex[0], ex[1], ex[2], ex[3] }));
            else if (nex == 3) RAD_ARCH_TRY(ktq_act_same("attn in", l, { ex[0], ex[1], ex[2] }));
            else if (nex == 2) RAD_ARCH_TRY(ktq_act_same("attn in", l, { ex[0], ex[1] }));
        }

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        /* When use_valres is active, valres_lerp reads w.h, so aq_in covers {q, k[, g]} and
         * writes h_buf = w.h; v_proj reads the valres_lerp output w.vr without aq_in. */
        const rad_buf h_out = use_valres ? w.h : 0;
        if (use_valres) {
            if (use_gate) {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k, &wt_g }, w.aq, w.x, 0,
                                           w_norm, h_out));
            } else {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k }, w.aq, w.x, 0,
                                           w_norm, h_out));
            }
        } else {
            if (use_gate) {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k, &wt_v, &wt_g }, w.aq, w.x,
                                           0, w_norm, 0));
            } else {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k, &wt_v }, w.aq, w.x,
                                           0, w_norm, 0));
            }
        }
        if (aq_in.any() && ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);
        if (w.nt_prep) {
            bool prep_need_h = use_valres || !ktq_aq_f16_weight(wt_q) || !ktq_aq_f16_weight(wt_k);
            if (!use_valres) prep_need_h = prep_need_h || !ktq_aq_f16_weight(wt_v);
            if (use_gate) prep_need_h = prep_need_h || !ktq_aq_f16_weight(wt_g);
            const rad_buf prep_h_out = prep_need_h ? w.h : 0;
            if (use_valres) {
                if (use_gate) {
                    RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                 { &wt_q, &wt_k, &wt_g }, w.nt_prep, w.x,
                                                 &aq_in, "rmsnorm", g.eps, g.wadd, 0, w_norm,
                                                 prep_h_out));
                } else {
                    RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                 { &wt_q, &wt_k }, w.nt_prep, w.x,
                                                 &aq_in, "rmsnorm", g.eps, g.wadd, 0, w_norm,
                                                 prep_h_out));
                }
            } else {
                if (use_gate) {
                    RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                 { &wt_q, &wt_k, &wt_v, &wt_g }, w.nt_prep, w.x,
                                                 &aq_in, "rmsnorm", g.eps, g.wadd, 0, w_norm,
                                                 prep_h_out));
                } else {
                    RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                                 { &wt_q, &wt_k, &wt_v }, w.nt_prep, w.x,
                                                 &aq_in, "rmsnorm", g.eps, g.wadd, 0, w_norm,
                                                 prep_h_out));
                }
            }
            if (prep_in.op && ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
        }

        if (use_valres) {
            if (use_gate) {
                RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h,
                                           { &wt_q, &wt_k, &wt_g }));
            } else {
                RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h,
                                           { &wt_q, &wt_k }));
            }
        } else {
            if (use_gate) {
                RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h,
                                           { &wt_q, &wt_k, &wt_v, &wt_g }));
            } else {
                RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h,
                                           { &wt_q, &wt_k, &wt_v }));
            }
        }

        const KtqAq* aqi_decl = aq_in.any() ? &aq_in : nullptr;
        const KtqNtPrep* prepi_decl = prep_in.op ? &prep_in : nullptr;
        op_q = decl_ktq_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_q, w.h, w.q, aqi_decl, 0,
                             prepi_decl);
        op_k = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k, w.h, w.k, aqi_decl, 1,
                             prepi_decl);
        if (use_valres) {
            if (use_gate)
                op_g = decl_ktq_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_g, w.h, w.g,
                                      aqi_decl, 2, prepi_decl);
            op_valres = rw(b, RAD_OP(b, "valres_lerp",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                RAD_INT("hidden", g.n_embd),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(w_valres)),
                           { w.vr_seed, w.h }, { w.vr });
            RAD_ARCH_TRY(aq_v.declare(b, g.max_tok, g.n_embd, "none", 0.0, 0.0,
                                       g.act_dtype, { &wt_v }, w.aq, w.vr, 0,
                                       0, 0, /*allow_xb=*/false));
            RAD_ARCH_TRY(i8_v.declare(b, nm.f("blk.%d.attn_v_in", l), g.max_tok, g.n_embd, w.vr,
                                      { &wt_v }));
            const KtqAq* aqv_decl = aq_v.any() ? &aq_v : nullptr;
            op_v = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.vr, w.v,
                                  aqv_decl, 0);
        } else {
            op_v = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.h, w.v,
                                  aqi_decl, 2, prepi_decl);
            if (use_gate)
                op_g = decl_ktq_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_g, w.h, w.g,
                                      aqi_decl, 3, prepi_decl);
        }

        op_qnorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                           RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_qn)),
                      { w.q }, { w.q });
        op_knorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                           RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_kn)),
                      { w.k }, { w.k });

        if (!full) {
            op_qrope = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim,
                                       "neox"),
                          { w.q }, { w.q });
            op_krope = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim,
                                       "neox"),
                          { w.k }, { w.k });
            if (!op_qrope || !op_krope) return RAD_E_INVAL;
        }

        /* Declare attn_paged before kv_store so rad_kv_block_size(b, kv) resolves cleanly. */
        op_attn = rw(b, RAD_OP(b, "attn_paged",
                               RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                          RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                          RAD_INT("causal", 1), RAD_INT("window", window),
                                          RAD_INT("n_head", g.n_head),
                                          RAD_INT("block_size", RAD_KV_BLOCK),
                                          RAD_INT("max_seqs", g.max_seqs),
                                          RAD_INT("max_ctx", g.max_ctx),
                                          RAD_STR("q_dtype", g.dtype),
                                          RAD_STR("kv_dtype", g.kv_dtype)),
                               RAD_NOWEIGHTS),
                     { w.q }, { w.attn });
        op_kv_store = rw(b, RAD_OP(b, "kv_store",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                              RAD_INT("head_dim", g.head_dim),
                                              RAD_INT("n_head_kv", g.n_head_kv),
                                              RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                              RAD_STR("kv_dtype", g.kv_dtype)),
                                   RAD_NOWEIGHTS),
                         { w.k, w.v }, {});
        if (ktq_fuse_on(KTQ_FUSE_QK) &&
            (g.head_dim == 128 || g.head_dim == 256 || g.head_dim == 512) &&
            !std::strcmp(g.dtype, "bf16") &&
            (!std::strcmp(g.kv_dtype, "bf16") || !std::strcmp(g.kv_dtype, "i8")) &&
            !g.rope_mc && g.yarn.factor == 0.0f &&
            rad_op_declared(b, "qkv_norm_rope_kv_store")) {
            RadParam ps[14] = {
                RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                RAD_F64("scale", g.rope_scale), RAD_STR("mode", "neox"),
                RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype),
                RAD_INT("v_norm", 0), RAD_INT("block_size", rad_kv_block_size(b, kv)),
                RAD_STR("kv_dtype", g.kv_dtype), RAD_INT("rotary_dim", 0),
            };
            const rad_weight ws[2] = { w_qn, w_kn };
            const rad_op o = rad_decl_op_optional(b, "qkv_norm_rope_kv_store", ps, full ? 14 : 13, ws, 2);
            if (o && rad_op_resolved(b, o))
                op_qkr_store = rw(b, o, { w.q, w.k, w.v }, { w.q, w.k });
        }

        const rad_buf proj_out = w.ar ? w.ar : w.h;
        RAD_ARCH_TRY(i8_o.declare(b, nm.f("blk.%d.attn_out_in", l), g.max_tok, q_dim, w.attn,
                                  { &wt_o }));
        if (use_gate) {
            op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                                 RAD_INT("n", g.head_dim),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            { w.g }, { w.sig });
            op_mul = rw(b, RAD_OP(b, "mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        { w.attn, w.sig }, { w.attn });
            if (ktq_fuse_on(KTQ_FUSE_GATE) && rad_op_declared(b, "act_mul")) {
                const rad_op o = RAD_OP(b, "act_mul",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                   RAD_INT("n", q_dim),
                                                   RAD_STR("act", "sigmoid"),
                                                   RAD_STR("dtype", g.dtype)),
                                        RAD_NOWEIGHTS);
                if (o && rad_op_resolved(b, o)) op_gate_act = rw(b, o, { w.g, w.attn }, { w.attn });
            }
            RAD_ARCH_TRY(aq_o.declare(b, g.max_tok, q_dim, "sigmoid_mul", 0.0, 0.0, g.act_dtype,
                                      { &wt_o }, w.aq, w.attn, w.g, 0, 0));
            if (w.nt_prep) {
                RAD_ARCH_TRY(prep_o.declare(b, g.max_tok, q_dim, g.act_dtype, { &wt_o },
                                            w.nt_prep, w.attn, &aq_o, "sigmoid_mul",
                                            0.0, 0.0, w.g, 0, 0, /*allow_single=*/true));
            }
            op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, proj_out,
                                 aq_o.any() ? &aq_o : nullptr, 0,
                                 prep_o.op ? &prep_o : nullptr);
        } else {
            op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, proj_out);
        }

        op_ar = decl_ar(b, g, proj_out);
        op_post_norm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                               RAD_INT("n", g.n_embd), RAD_F64("eps", g.eps),
                                               RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_post_norm)),
                          { proj_out }, { w.h });
        if (w.ar) op_ar_post_norm = decl_ar_rmsnorm(b, g, w_post_norm, proj_out, 0, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });

        if (!op_norm || !op_q || !op_k || !op_v || (use_valres && !op_valres) ||
            (use_gate && (!op_g || !op_sigmoid || !op_mul)) || !op_qnorm || !op_knorm ||
            !op_attn || !op_kv_store || !op_o || (g.world > 1 && !op_ar) || !op_post_norm ||
            !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer,
              int64_t pf_h = INT64_MAX) const {
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table : nullptr;
        const int32_t* used = kvb ? kvb->seqused : nullptr;
        const int64_t T = batch->n_tok;

        const KtqNtPrep* prepi = nullptr;
        const KtqAq* aqi = issue_in_norm_prep(c, T, pend, op_add, op_addnorm, op_norm, aq_in,
                                              prep_in, w.x, w.h, w_norm, &prepi);
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_q, T, wt_q, w.h, w.q, aqi, prepi);
        issue_ktq_proj(c, op_k, T, wt_k, w.h, w.k, aqi, prepi);
        if (use_gate) issue_ktq_proj(c, op_g, T, wt_g, w.h, w.g, aqi, prepi);
        if (use_valres) {
            RAD_ISSUE_N(c, op_valres, T, brows(w.vr_seed, T), brows(w.h, T), RAD_W(w_valres),
                        brows(w.vr, T));
            const KtqAq* aqv = aq_v.issue(c, T);
            i8_v.issue(c, T);
            issue_ktq_proj(c, op_v, T, wt_v, w.vr, w.v, aqv, nullptr);
        } else {
            issue_ktq_proj(c, op_v, T, wt_v, w.h, w.v, aqi, prepi);
        }

        if (op_qkr_store) {
            RAD_ISSUE_N(c, op_qkr_store, T, brows(w.q, T), brows(w.k, T), brows(w.v, T),
                        rope_posmc(g, batch, T), RAD_W(w_qn), RAD_W(w_kn),
                        praw(slot, RAD_I32, T), kv_cache(kv, layer));
        } else {
            RAD_ISSUE_N(c, op_qnorm, T * g.n_head, brows(w.q, T), RAD_W(w_qn), brows(w.q, T));
            RAD_ISSUE_N(c, op_knorm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_kn), brows(w.k, T));
            if (!full) {
                RAD_ISSUE(c, op_qrope, brows(w.q, T), rope_posmc(g, batch, T));
                RAD_ISSUE(c, op_krope, brows(w.k, T), rope_posmc(g, batch, T));
            }
            RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                      kv_cache(kv, layer));
        }
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn, T));

        const KtqAq* aqo = nullptr;
        const KtqNtPrep* prepo = nullptr;
        if (use_gate) {
            aqo = aq_o.issue(c, T);
            if (!aqo) prepo = prep_o.issue(c, T);
            if (!aqo && !prepo) {
                if (op_gate_act) {
                    RAD_ISSUE_N(c, op_gate_act, T, brows(w.g, T), brows(w.attn, T),
                                brows(w.attn, T));
                } else {
                    RAD_ISSUE_N(c, op_sigmoid, T * g.n_head, brows(w.g, T), brows(w.sig, T));
                    RAD_ISSUE(c, op_mul, brows(w.attn, T), brows(w.sig, T), brows(w.attn, T));
                }
            }
        }
        const rad_buf proj_out = w.ar ? w.ar : w.h;
        i8_o.issue(c, T);
        issue_ktq_proj(c, op_o, T, wt_o, w.attn, proj_out, aqo, prepo);
        prefetch_beside(c, op_pf, pf_w, pf_h);
        if (op_ar_post_norm && ar_wire_is_exact(g, T)) {
            RAD_ISSUE_N(c, op_ar_post_norm, T, brows(proj_out, T), RAD_NONE,
                        RAD_W(w_post_norm), brows(w.h, T));
        } else {
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(proj_out, T), RAD_NONE);
            RAD_ISSUE(c, op_post_norm, brows(proj_out, T), RAD_W(w_post_norm), brows(w.h, T));
        }
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== MLP Sublayer ============================== */

struct MlpRicursive {
    struct Wire {
        rad_buf x = 0;
        rad_buf h = 0;
        rad_buf ar = 0;
        rad_buf gate_up = 0;
        rad_buf ffn = 0;
        KtqAqBuf* aq = nullptr;
        KtqNtPrepBuf* nt_prep = nullptr;
    };

    Geom g{};
    Wire w{};
    double clamp_limit = 0.0;

    rad_weight w_norm = 0, w_post_norm = 0;
    KtqDenseWeight wt_gate_up{}, wt_down{};
    KtqAq aq_in{}, aq_down{};
    KtqNtPrep prep_in{}, prep_down{};
    KtqI8In i8_in{}, i8_down{};

    rad_op op_norm = 0, op_addnorm = 0, op_gate_up = 0, op_act = 0;
    rad_op op_down = 0, op_ar = 0, op_post_norm = 0, op_ar_post_norm = 0, op_add = 0;
    rad_op op_pf = 0;
    rad_weight pf_w = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const RicursiveSpec& s, int l,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        clamp_limit = s.ffn_clamp;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.%d.pre_feedforward_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post_norm.weight", l),
                              nm.ckpt("%s.%d.post_feedforward_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ffn_gate_up.weight", l),
                                { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, l),
                                  nm.ckpt("%s.%d.mlp.up_proj.weight", pre, l) },
                                0));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down.weight", l),
                              nm.ckpt("%s.%d.mlp.down_proj.weight", pre, l)));

        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_post_norm = decl_w(b, nm.f("blk.%d.ffn_post_norm.weight", l), RAD_F32, { g.n_embd },
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm || !w_post_norm) return RAD_E_INVAL;

        const int64_t parts[2] = { g.n_ff, g.n_ff };
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_gate_up.weight", l), 2 * g.n_ff,
                                      g.n_embd, RAD_SHARD_ROW, grp, 2, parts, &wt_gate_up,
                                      g.world));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_down.weight", l), g.n_embd, g.n_ff,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_down, g.world));

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_gate_up }, w.aq, w.x, 0, w_norm, 0));
        if (aq_in.any() && ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);
        if (w.nt_prep) {
            RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype, { &wt_gate_up },
                                         w.nt_prep, w.x, &aq_in, "rmsnorm", g.eps, g.wadd,
                                         0, w_norm, 0, /*allow_single=*/true));
            if (prep_in.op && ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
        }
        RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ffn_in", l), g.max_tok, g.n_embd, w.h,
                                   { &wt_gate_up }));

        op_gate_up = decl_ktq_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, wt_gate_up, w.h,
                                   w.gate_up, aq_in.any() ? &aq_in : nullptr, 0,
                                   prep_in.op ? &prep_in : nullptr);

        const rad_buf proj_out = w.ar ? w.ar : w.h;
        if (clamp_limit > 0.0) {
            op_act = rw(b, RAD_OP(b, "swiglu_clamped",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_F64("limit", clamp_limit),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        { w.gate_up }, { w.ffn });
            RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, g.n_ff, "swiglu_clamped", 0.0, 0.0,
                                         g.act_dtype, { &wt_down }, w.aq, w.gate_up, 0, 0, 0,
                                         /*allow_xb=*/true, clamp_limit));
            if (w.nt_prep) {
                RAD_ARCH_TRY(prep_down.declare(b, g.max_tok, g.n_ff, g.act_dtype, { &wt_down },
                                               w.nt_prep, w.gate_up, &aq_down, "swiglu_clamped",
                                               0.0, 0.0, 0, 0, 0, /*allow_single=*/true,
                                               clamp_limit));
            }
        } else {
            op_act = rw(b, RAD_OP(b, "silu_mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        { w.gate_up }, { w.ffn });
            RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, g.n_ff, "silu_mul", 0.0, 0.0, g.act_dtype,
                                         { &wt_down }, w.aq, w.gate_up, 0, 0, 0));
            if (w.nt_prep) {
                RAD_ARCH_TRY(prep_down.declare(b, g.max_tok, g.n_ff, g.act_dtype, { &wt_down },
                                               w.nt_prep, w.gate_up, &aq_down, "silu_mul",
                                               0.0, 0.0, 0, 0, 0, /*allow_single=*/true));
            }
        }
        RAD_ARCH_TRY(i8_down.declare(b, nm.f("blk.%d.ffn_down_in", l), g.max_tok, g.n_ff, w.ffn,
                                     { &wt_down }));
        op_down = decl_ktq_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down, w.ffn,
                                proj_out, aq_down.any() ? &aq_down : nullptr, 0,
                                prep_down.op ? &prep_down : nullptr);

        op_ar = decl_ar(b, g, proj_out);
        op_post_norm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                               RAD_INT("n", g.n_embd), RAD_F64("eps", g.eps),
                                               RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_post_norm)),
                          { proj_out }, { w.h });
        if (w.ar) op_ar_post_norm = decl_ar_rmsnorm(b, g, w_post_norm, proj_out, 0, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });

        if (!op_norm || !op_gate_up || !op_act || !op_down || (g.world > 1 && !op_ar) ||
            !op_post_norm || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T, bool pend, bool defer, int64_t pf_h = INT64_MAX) const {
        const KtqNtPrep* prepi = nullptr;
        const KtqAq* aqi = issue_in_norm_prep(c, T, pend, op_add, op_addnorm, op_norm, aq_in,
                                              prep_in, w.x, w.h, w_norm, &prepi);
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_gate_up, T, wt_gate_up, w.h, w.gate_up, aqi, prepi);
        const KtqAq* aqd = aq_down.issue(c, T);
        const KtqNtPrep* prepd = aqd ? nullptr : prep_down.issue(c, T);
        if (!aqd && !prepd) RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn, T));
        i8_down.issue(c, T);
        const rad_buf proj_out = w.ar ? w.ar : w.h;
        issue_ktq_proj(c, op_down, T, wt_down, w.ffn, proj_out, aqd, prepd);
        prefetch_beside(c, op_pf, pf_w, pf_h);
        if (op_ar_post_norm && ar_wire_is_exact(g, T)) {
            RAD_ISSUE_N(c, op_ar_post_norm, T, brows(proj_out, T), RAD_NONE,
                        RAD_W(w_post_norm), brows(w.h, T));
        } else {
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(proj_out, T), RAD_NONE);
            RAD_ISSUE(c, op_post_norm, brows(proj_out, T), RAD_W(w_post_norm), brows(w.h, T));
        }
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== Model & DFlash2 ============================== */

struct Layer {
    AttnRicursive attn{};
    MlpRicursive mlp{};
    HcProject proj{};
};

struct Model {
    Names nm{};
    Geom g{};
    RicursiveSpec s{};
    std::vector<Layer> layers;

    rad_kvgroup kv_swa = 0, kv_full = 0;
    rad_buf b_x = 0, b_vr_seed = 0, b_vr = 0, b_h = 0, b_ar = 0, b_proj_on = 0;
    rad_buf b_q = 0, b_k = 0, b_v = 0, b_g = 0, b_sig = 0, b_attn = 0;
    rad_buf b_gate_up = 0, b_ffn = 0, b_hout = 0, b_logits = 0, b_logits_span = 0;
    KtqAqBuf aq{};
    KtqNtPrepBuf nt_prep{};

    rad_weight w_tok = 0, w_out_norm = 0;
    KtqDenseWeight wt_head{};
    rad_op op_embed = 0, op_embed_ar = 0, op_vr_seed = 0;
    rad_op op_final_norm = 0, op_final_addnorm = 0, op_final_add = 0;
    rad_op op_gather = 0, op_logits = 0, op_logits_span = 0, op_logits_gather = 0;
    int64_t head_span_rows = 0;
    bool defer_add = false;

    enum { MAX_TAPS = 8 };
    int n_taps = 0;
    int tap_layer[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op op_tap = 0;
    bool have_df = false;
    rad_kvgroup kv_draft = 0, kv_draft_full = 0;
    Dflash2 df{};
    Dflash2::Wire dfw{};
};

static std::unique_ptr<Model> g_models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> g_probe_model;

static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer, int df2_repl_opt) {
    Names& nm = m.nm;
    Dflash2::Config dc{};
    dc.repl_layers = (m.g.world > 1) && (df2_repl_opt > 0);
    Geom dg{};
    if (dc.repl_layers) {
        Geom repl_target = m.g;
        repl_target.world = 1;
        repl_target.rank  = 0;
        RAD_ARCH_TRY(drafter_geom(dg, repl_target, meta, "DFlash2", /*kv_repl_ok=*/true));
        dg.world     = m.g.world;
        dg.rank      = m.g.rank;
        dg.n_vocab   = m.g.n_vocab;
        dg.vocab_off = m.g.vocab_off;
    } else {
        RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DFlash2", /*kv_repl_ok=*/true));
    }
    if (dg.n_layer <= 0 || dg.n_layer > Dflash2::MAX_LAYERS) {
        fprintf(stderr, "radiance: ricursive_ktq: DFlash2 has %lld layers; supports 1..%d\n",
                (long long)dg.n_layer, Dflash2::MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }

    dc.short_block  = 1;
    dc.fuse_qk      = ktq_fuse_on(KTQ_FUSE_QK);
    dc.fuse_addnorm = ktq_fuse_on(KTQ_FUSE_ADDNORM);
    dc.fuse_norm_q  = ktq_fuse_on(KTQ_FUSE_ADDNORM);
    dc.fuse_gated   = ktq_fuse_on(KTQ_FUSE_GATE);
    dc.prefetch     = (dg.world > 1 && !dc.repl_layers && !ctx->weight_prefetch_off)
        ? kPrefetchBytes : 0;
    dc.n_taps      = m.n_taps;
    dc.block       = ctx->max_spec + 1;
    {
        const char* cks = meta_val(meta, "draft.dflash_config.conv_kernel_size");
        if (cks && *cks && std::strcmp(cks, "null") != 0) {
            if (!parse_strict_i64(cks, &dc.taps)) {
                fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.conv_kernel_size "
                                "is '%s': must be an integer\n", cks);
                return RAD_E_INVAL;
            }
        } else {
            dc.taps = 4;
        }
        if (dc.taps <= 0) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.conv_kernel_size "
                            "%lld must be > 0\n", (long long)dc.taps);
            return RAD_E_INVAL;
        }
        if (dc.taps != 4) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.conv_kernel_size "
                            "%lld is unsupported; requires 4\n", (long long)dc.taps);
            return RAD_E_UNSUPPORTED;
        }
    }
    {
        const char* cgs = meta_val(meta, "draft.dflash_config.conv_group_size");
        if (cgs && *cgs && std::strcmp(cgs, "null") != 0) {
            if (!parse_strict_i64(cgs, &dc.group)) {
                fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.conv_group_size "
                                "is '%s': must be an integer\n", cgs);
                return RAD_E_INVAL;
            }
        } else {
            dc.group = 16;
        }
        if (dc.group <= 0 || dg.n_embd % dc.group != 0) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.conv_group_size "
                            "%lld is invalid for hidden_size %lld\n",
                    (long long)dc.group, (long long)dg.n_embd);
            return RAD_E_INVAL;
        }
        if (dc.group != 16) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.conv_group_size "
                            "%lld is unsupported; requires 16\n", (long long)dc.group);
            return RAD_E_UNSUPPORTED;
        }
    }
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 256);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 32);
    dc.causal      = meta_text_getb(meta, "is_causal", false, "draft.") ? 1 : 0;
    if (ctx->draft_tree != 0) {
        if (!ctx->draft_coupling) {
            fprintf(stderr, "radiance: ricursive_ktq: --draft-tree is unsupported\n");
            return RAD_E_UNSUPPORTED;
        }
        rad_note(b, "DFlash2 tree: --draft-coupling on uses chain verification");
    }
    dc.tree        = false;
    dc.window      = 0; /* Per-layer windows use split kv_draft_win and kv_draft_full pools. */
    dc.escale      = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    dc.omul        = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    dc.scap        = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);

    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: ricursive_ktq: invalid DFlash2 selector geometry (rank %lld, "
                        "top_k %lld)\n", (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }
    if (dc.sel_topk > Dflash2::kRerankR || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
        fprintf(stderr, "radiance: ricursive_ktq: DFlash2 selector geometry (rank %lld, "
                        "top_k %lld) exceeds limits (rank <= %d, top_k <= %lld)\n",
                (long long)dc.sel_rank, (long long)dc.sel_topk,
                RAD_DFLASH_COUPLE_MAX_R, (long long)Dflash2::kRerankR);
        return RAD_E_UNSUPPORTED;
    }
    int64_t trained = 0;
    RAD_ARCH_TRY(read_dflash_trained_block(meta, &trained));
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: ricursive_ktq: DFlash2 block_size %lld (max_spec %d) must be "
                        "a power of two >= 2\n", (long long)dc.block, ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block) {
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld drafts) and runs at %lld",
                 (long long)trained, (long long)(trained - 1), (long long)dc.block);
    }
    if (dc.omul != 1.0 || dc.scap != 0.0) {
        fprintf(stderr, "radiance: ricursive_ktq: DFlash2 output_multiplier %g or softcap %g is "
                        "unsupported\n", dc.omul, dc.scap);
        return RAD_E_UNSUPPORTED;
    }

    const int32_t mask_token = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                      rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (mask_token < 0) {
        fprintf(stderr, "radiance: ricursive_ktq: DFlash2 checkpoint lacks mask_token_id\n");
        return RAD_E_FORMAT;
    }
    /* Mask padded vocabulary rows (e.g. Ripple-65B-Preview: 100278..100351) out of the coarse
     * draft head's top-k so quantization noise cannot propose non-token IDs. Keep mask_token
     * itself valid for embed_lookup, and guard against checkpoints where pad/bos/eos >= mask. */
    {
        const char* uv_s = meta_text_gets(meta, "unpadded_vocab_size", nullptr);
        const char* vr_s = meta_text_gets(meta, "vocab_real", nullptr);
        const char* explicit_key = nullptr;
        const char* explicit_val = nullptr;
        if (uv_s && *uv_s && std::strcmp(uv_s, "null") != 0) {
            explicit_key = "unpadded_vocab_size";
            explicit_val = uv_s;
        } else if (vr_s && *vr_s && std::strcmp(vr_s, "null") != 0) {
            explicit_key = "vocab_real";
            explicit_val = vr_s;
        }
        int64_t vocab_real = 0;
        if (explicit_key) {
            if (!parse_strict_i64(explicit_val, &vocab_real) ||
                vocab_real <= 0 || vocab_real > dg.n_vocab_all) {
                fprintf(stderr, "radiance: ricursive_ktq: %s '%s' must be in (0, %lld]\n",
                        explicit_key, explicit_val, (long long)dg.n_vocab_all);
                return RAD_E_INVAL;
            }
        } else {
            int64_t max_special = meta_text_geti(meta, "pad_token_id", -1);
            max_special = std::max(
                max_special, static_cast<int64_t>(meta_text_geti(meta, "bos_token_id", -1)));
            const char* eos_s = meta_text_gets(meta, "eos_token_id", nullptr);
            if (eos_s && *eos_s && std::strcmp(eos_s, "null") != 0) {
                const char* p = eos_s;
                while (*p) {
                    while (*p && (*p == ' ' || *p == '\t' || *p == ',' || *p == '[' || *p == ']'))
                        ++p;
                    if (!*p) break;
                    char* end = nullptr;
                    const long long v = std::strtoll(p, &end, 10);
                    if (end == p) {
                        ++p;
                        continue;
                    }
                    if (v > max_special) max_special = (int64_t)v;
                    p = end;
                }
            }
            if (mask_token > 0 && (int64_t)mask_token > max_special &&
                (int64_t)mask_token < dg.n_vocab_all) {
                vocab_real = (int64_t)mask_token;
            }
        }
        if (vocab_real > 0 && vocab_real < dg.n_vocab_all) dc.vocab_real = vocab_real;
    }

    const int64_t d_swa_win = meta_text_geti(meta, "sliding_window", 4096, "draft.");
    const char* dlt = meta_text_gets(meta, "layer_types", nullptr, "draft.");
    std::vector<int> d_is_full;
    if (dlt && *dlt) {
        RAD_ARCH_TRY(parse_layer_kinds("ricursive.draft", dlt, {"full_attention"},
                                       "sliding_attention", &d_is_full));
        if ((int64_t)d_is_full.size() != dg.n_layer) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.layer_types names %zu layers, "
                            "drafter has %lld\n", d_is_full.size(), (long long)dg.n_layer);
            return RAD_E_INVAL;
        }
    } else if (meta_text_getb(meta, "use_sliding_window", false, "draft.")) {
        d_is_full.assign((size_t)dg.n_layer, 0);
    } else {
        d_is_full.assign((size_t)dg.n_layer, 1);
    }
    int64_t n_df_full = 0, n_df_win = 0;
    for (int64_t i = 0; i < dg.n_layer; ++i) {
        if (!d_is_full[(size_t)i] && d_swa_win <= 0) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.sliding_window %lld must be > 0\n",
                    (long long)d_swa_win);
            return RAD_E_INVAL;
        }
        dc.full_layer[i] = (d_is_full[(size_t)i] != 0);
        dc.layer_window[i] = dc.full_layer[i] ? 0 : d_swa_win;
        if (dc.full_layer[i]) ++n_df_full;
        else ++n_df_win;
    }

    const char* nrl = meta_text_gets(meta, "no_rope_layers", nullptr, "draft.");
    if (nrl && *nrl && std::strcmp(nrl, "null") != 0) {
        int ids[Dflash2::MAX_LAYERS] = {};
        int n_nr = 0;
        RAD_ARCH_TRY(parse_strict_layer_ids("draft.no_rope_layers", nrl, dg.n_layer, ids,
                                            Dflash2::MAX_LAYERS, &n_nr));
        if (n_nr <= 0) {
            fprintf(stderr, "radiance: ricursive_ktq: draft.no_rope_layers yields no valid "
                            "layer IDs\n");
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n_nr; ++i) dc.no_rope[ids[i]] = true;
    } else {
        for (int64_t i = 0; i < dg.n_layer; ++i) dc.no_rope[i] = (d_is_full[(size_t)i] != 0);
    }

    /* Split drafter KV when layers mix sliding_attention and full_attention (Ripple's DFlash2:
     * 4 layers at window=4096 + layer 4 capped at its 16384-token training horizon, or unbounded
     * when draft.dflash_config.training_context == 0). Reclaims ~2.2 GiB/card in BF16 KV and
     * keeps layer 4 inside its trained NoPE distribution. */
    const int64_t draft_full_win =
        rad_meta_geti(meta, "draft.dflash_config.training_context", 16384);
    if (draft_full_win < 0) {
        fprintf(stderr, "radiance: ricursive_ktq: draft.dflash_config.training_context %lld "
                        "must be >= 0\n", (long long)draft_full_win);
        return RAD_E_INVAL;
    }
    int64_t drf_window = d_swa_win;
    if (n_df_full > 0 && n_df_win > 0 && d_swa_win > 0) {
        RadKVGroupDecl kw{};
        kw.kind      = RAD_KV_WINDOW;
        kw.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
        if (kw.dtype == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
        kw.window    = d_swa_win;
        kw.n_head_kv = dg.n_head_kv;
        kw.head_dim  = dg.head_dim;
        m.kv_draft = rad_decl_kv_group(b, nm.f("kv_draft_win"), &kw);
        if (!m.kv_draft) return RAD_E_INVAL;

        RadKVGroupDecl kf = kw;
        kf.kind   = draft_full_win > 0 ? RAD_KV_WINDOW : RAD_KV_FULL;
        kf.window = draft_full_win > 0 ? draft_full_win : 0;
        m.kv_draft_full = rad_decl_kv_group(b, nm.f("kv_draft_full"), &kf);
        if (!m.kv_draft_full) return RAD_E_INVAL;

        for (int64_t l = 0; l < dg.n_layer; ++l) {
            const rad_kvgroup grp = dc.full_layer[l] ? m.kv_draft_full : m.kv_draft;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, base_layer + (int)l, grp));
        }
        dg.kv_dtype    = rad_dtype_name(kw.dtype);
        dc.full_window = kf.window;
        m.df.kv_full   = m.kv_draft_full;
        drf_window     = kf.window > 0 ? std::max(d_swa_win, kf.window) : 0;
    } else {
        const int64_t kv_win = n_df_full > 0 ? (draft_full_win > 0 ? draft_full_win : 0) : d_swa_win;
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, kv_win, base_layer, &m.kv_draft));
        dc.full_window = kv_win;
        drf_window     = kv_win;
    }
    if (dc.repl_layers) {
        RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_draft));
        if (m.kv_draft_full) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_draft_full));
    }

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    if (dg.max_tok < dc.block) {
        if (!ctx->shape_probe) {
            fprintf(stderr, "radiance: ricursive_ktq: max_tok %lld is smaller than DFlash2 "
                            "block_size %lld\n", (long long)dg.max_tok, (long long)dc.block);
            return RAD_E_INVAL;
        }
        dg.max_tok = dc.block;
    }
    const int64_t lo_rows = dc.short_rows > 0 ? dc.short_rows : Dflash2::kShortBlock;
    const int64_t block_lo = dc.short_block && lo_rows >= 2 && dc.block > lo_rows ? lo_rows : 0;
    const int64_t qr = std::min<int64_t>(dg.max_seqs * dc.block, dg.max_tok);
    const int64_t sr_full = std::min<int64_t>(dg.max_seqs, qr / dc.block) * dc.steps();
    const int64_t sr_lo = block_lo > 0
        ? std::min<int64_t>(dg.max_seqs, qr / block_lo) * (block_lo - 1)
        : 0;
    const int64_t sr = std::max(sr_full, sr_lo);
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),       dg.act_dtype, { dg.max_tok, dg.n_embd });
    dw.ck      = decl_b(b, nm.f("df_ck"),      dg.act_dtype, { dg.max_tok, kvd });
    dw.cv      = decl_b(b, nm.f("df_cv"),      dg.act_dtype, { dg.max_tok, kvd });
    dw.x       = decl_b(b, nm.f("df_x"),       dg.act_dtype, { qr, dg.n_embd });
    dw.h       = decl_b(b, nm.f("df_h"),       dg.act_dtype, { qr, dg.n_embd });
    dw.h2      = decl_b(b, nm.f("df_h2"),      dg.act_dtype, { qr, dg.n_embd });
    dw.coef    = decl_b(b, nm.f("df_coef"),    dg.act_dtype, { qr, dc.coef_dim(dg.n_embd) });
    dw.q       = decl_b(b, nm.f("df_q"),       dg.act_dtype, { qr, qd });
    dw.k       = decl_b(b, nm.f("df_k"),       dg.act_dtype, { qr, kvd });
    dw.v       = decl_b(b, nm.f("df_v"),       dg.act_dtype, { qr, kvd });
    dw.attn    = decl_b(b, nm.f("df_attn"),    dg.act_dtype, { qr, qd });
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, { qr, 2 * dg.n_ff });
    dw.ffn     = decl_b(b, nm.f("df_ffn"),     dg.act_dtype, { qr, dg.n_ff });

    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: ricursive_ktq: rotated int8 DFlash2 requires widths in "
                        "%lld-column groups\n", (long long)dqg);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq  = decl_b(b, nm.f("df_srcq"), dqt,     { dg.max_tok, dc.n_taps * dg.n_embd });
    dw.srcs  = decl_b(b, nm.f("df_srcs"), RAD_F32, { dg.max_tok, dqs(dc.n_taps * dg.n_embd) });
    dw.cq    = decl_b(b, nm.f("df_cq"),   dqt,     { dg.max_tok, dg.n_embd });
    dw.cs    = decl_b(b, nm.f("df_cs"),   RAD_F32, { dg.max_tok, dqs(dg.n_embd) });
    dw.h2q   = decl_b(b, nm.f("df_h2q"),  dqt,     { qr, dg.n_embd });
    dw.h2s   = decl_b(b, nm.f("df_h2s"),  RAD_F32, { qr, dqs(dg.n_embd) });
    dw.atq   = decl_b(b, nm.f("df_atq"),  dqt,     { qr, qd });
    dw.ats   = decl_b(b, nm.f("df_ats"),  RAD_F32, { qr, dqs(qd) });
    dw.ffq   = decl_b(b, nm.f("df_ffq"),  dqt,     { qr, dg.n_ff });
    dw.ffs   = decl_b(b, nm.f("df_ffs"),  RAD_F32, { qr, dqs(dg.n_ff) });
    dw.sel_h = decl_b(b, nm.f("df_selh"), dg.act_dtype, { sr, dg.n_embd });
    dw.hp    = decl_b(b, nm.f("df_hp"),   dg.act_dtype, { sr, dc.sel_rank });
    dw.dq    = decl_b(b, nm.f("df_dq"),   RAD_I8,       { sr, dg.n_embd });
    dw.ds    = decl_b(b, nm.f("df_ds"),   RAD_F32,      { sr, 1 });
    dw.dsum  = decl_b(b, nm.f("df_dsum"), RAD_F32,      { dg.n_embd / 128, spad });
    dw.dlog  = decl_b(b, nm.f("df_dlog"), dg.act_dtype, { sr, Dflash2::head_rows(dg) });

    const bool dh_shard = Dflash2::head_sharded(dg);
    {
        const char* rn = nm.f("dflash.rerank_head.weight");
        RAD_ARCH_TRY(map_copy(b, rn, nm.ckpt("lm_head.weight")));
        const uint32_t hd = weight_codes_dtype(b, rn, RAD_BF16);
        if ((hd == RAD_F8E4M3 || hd == RAD_I8) && (dh_shard || dg.world <= 1)) {
            m.df.w_lm = decl_w(b, rn, hd, { dg.n_vocab, dg.n_embd }, RAD_ACCESS_VOCAB,
                               RAD_SHARD_ROW, grp_model());
            if (!m.df.w_lm) return RAD_E_INVAL;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    if (!m.df.w_lm && m.wt_head.is_ktq) {
        const rad_op o = decl_ktqi_rerank(b, m.wt_head, m.g, sr, Dflash2::kRerankR,
                                          dh_shard, m.df.rr_w);
        if (o) {
            m.df.op_rr_ext = o;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    if (!m.df.w_lm && !m.df.op_rr_ext && !m.wt_head.is_ktq && m.wt_head.w_bf16 &&
        (dh_shard || dg.world <= 1)) {
        const uint32_t hd = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
        if (hd == RAD_BF16) {
            m.df.w_lm = m.wt_head.w_bf16;
            m.df.top_w = Dflash2::kRerankR;
        }
    }

    if ((m.df.w_lm || m.df.op_rr_ext) && m.df.top_w < dc.sel_topk) return RAD_E_INVAL;
    const int64_t tw = m.df.w_lm || m.df.op_rr_ext ? m.df.top_w : dc.sel_topk;
    dw.cand   = decl_b(b, nm.f("df_cand"),       RAD_I32, { sr, tw });
    dw.unary  = decl_b(b, nm.f("df_unary"),      RAD_F32, { sr, tw });
    if (dh_shard) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, { sr, tw, 2 });
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, { sr, (int64_t)dg.world * tw, 2 });
    }
    if (m.df.op_rr_ext) {
        const rad_buf rd[2] = { dw.sel_h, dw.cand };
        const rad_buf wr[3] = { dw.cand, dw.unary, dw.dpair };
        rad_op_reads(b, m.df.op_rr_ext, rd, 2);
        rad_op_writes(b, m.df.op_rr_ext, wr, dh_shard ? 3 : 2);
    }
    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, { dg.max_seqs, dc.steps() });
    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.hp ||
        !dw.dq || !dw.ds || !dw.dsum || !dw.dlog || !dw.cand || !dw.unary ||
        (dh_shard && (!dw.dpair || !dw.dgath)) || !dw.tokens)
        return RAD_E_INVAL;

    if (ctx->draft_coupling) {   /* --draft-coupling: as qwen35_fp8 (abi/rad_spechub.h) */
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            rad_note(b, "--draft-coupling on: DFlash2's coupled walk takes at most %d drafts, %d "
                        "candidates and a selector rank that is a multiple of %d up to %d",
                     RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K, RAD_DFLASH_EDGE_PARTS,
                     RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        if (!rad_op_declared(b, "dflash_couple_propose")) {
            fprintf(stderr, "radiance: ricursive_ktq: --draft-coupling on requires "
                            "dflash_couple_propose\n");
            return RAD_E_UNSUPPORTED;
        }
        dc.tree = false;
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 { dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 { dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS },
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.w_tok, "draft",
                              nm.ckpt("lm_head.weight"), dw));
    m.have_df = true;

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = drf_window;
    drf.mask_token     = mask_token;
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, m.df.block_lo));

    rad_note(b, "DFlash2 drafter: %lld layers at %d..%d, %lld heads / %lld kv x %lld, "
                "taps %lld group %lld, block %lld, window %lld / full_window %lld, "
                "vocab_real %lld, escale %g",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dc.taps, (long long)dc.group, (long long)dc.block,
             (long long)d_swa_win, (long long)dc.full_window, (long long)dc.vocab_real, dc.escale);
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    *out = RadArchProbe{};
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->control_vector_ok = 1;
    if (dflash_kind(meta) == 2) {
        int64_t bs = 0;
        RAD_ARCH_TRY(read_dflash_trained_block(meta, &bs));
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const RadChatFormat kRicursiveChatFormat = {
    .struct_size = sizeof(RadChatFormat),
    .name = "ricursive",
    .reasoning_open = "<think>\n",
    .reasoning_close = "</think>\n",
    .reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT,
};

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return &kRicursiveChatFormat;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;
    if (meta->quant && std::strcmp(meta->quant, "exl3") == 0) {
        rad_note(b, "deprecated legacy quant='exl3' container claim; migrate to quant='ktq' (exl3 compat removed in r0.9.0)");
    }
    const int slot = rad_build_slot(ctx);
    if (!ctx->shape_probe && (slot < 0 || slot >= MAX_SLOTS)) return RAD_E_INVAL;

    auto& holder = ctx->shape_probe ? g_probe_model : g_models[slot];
    holder = std::make_unique<Model>();
    struct ProbeReset {
        std::unique_ptr<Model>* ptr = nullptr;
        ~ProbeReset() {
            if (ptr) ptr->reset();
        }
    } probe_reset{ ctx->shape_probe ? &g_probe_model : nullptr };

    KtqActScope act_scope(meta, "ricursive_ktq");
    Model& m = *holder;
    Geom& g = m.g;
    RicursiveSpec& s = m.s;
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;

    const int world = ctx->world_size ? ctx->world_size : 1;
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: ricursive_ktq: --tp %d is unsupported; supports 1, 2 or 4 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(read_spec(meta, s));
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    g.wadd = 0.0f;
    g.wadd_qk = 0.0f;
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));

    const int df2_repl_opt = parse_df2_repl_opt(meta);
    if (df2_repl_opt < 0) {
        fprintf(stderr, "radiance: ricursive_ktq: invalid plugin-options df2-repl value "
                        "(expected auto, on, or off)\n");
        return RAD_E_INVAL;
    }

    const KtqKernelOpts kopts = ktq_kernel_opts_build(
        b, "ricursive_ktq", (int)g.n_layer,
        { "blk.%d.attn_q.weight", "blk.%d.attn_k.weight", "blk.%d.attn_v.weight",
          "blk.%d.attn_gate.weight", "blk.%d.attn_output.weight",
          "blk.%d.ffn_gate_up.weight", "blk.%d.ffn_down.weight" },
        [&](const char* pattern, int l) { return nm.f(pattern, l); },
        !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopts_scope(&kopts);

    if (g.n_vocab_all % g.world != 0) {
        fprintf(stderr, "radiance: ricursive_ktq: vocab_size %lld is not divisible by %d ranks\n",
                (long long)g.n_vocab_all, g.world);
        return RAD_E_UNSUPPORTED;
    }
    if (g.n_embd % 128 != 0 || g.q_dim() % 128 != 0 || g.kv_dim() % 128 != 0 ||
        g.n_ff % 128 != 0 || g.n_vocab % 128 != 0) {
        fprintf(stderr, "radiance: ricursive_ktq: per-rank n_embd %lld, q_dim %lld, kv_dim %lld, "
                        "n_ff %lld, n_vocab %lld must be multiples of 128\n",
                (long long)g.n_embd, (long long)g.q_dim(), (long long)g.kv_dim(),
                (long long)g.n_ff, (long long)g.n_vocab);
        return RAD_E_SHAPE;
    }

    /* KV cache groups: sliding_attention in RAD_KV_WINDOW and full_attention in RAD_KV_FULL. */
    {
        bool any_swa = false, any_full = false;
        for (int64_t l = 0; l < g.n_layer; ++l) {
            any_swa = any_swa || (s.is_full[(size_t)l] == 0);
            any_full = any_full || (s.is_full[(size_t)l] != 0);
        }
        const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
        if (kvdt == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
        g.kv_dtype = rad_dtype_name(kvdt);
        if (any_swa) {
            RadKVGroupDecl sd{};
            sd.kind = RAD_KV_WINDOW;
            sd.dtype = kvdt;
            sd.window = s.sliding_window;
            sd.n_head_kv = g.n_head_kv;
            sd.head_dim = g.head_dim;
            m.kv_swa = rad_decl_kv_group(b, nm.f("kv_swa"), &sd);
            if (!m.kv_swa) return RAD_E_INVAL;
        }
        if (any_full) {
            RadKVGroupDecl fd{};
            fd.kind = RAD_KV_FULL;
            fd.dtype = kvdt;
            fd.window = 0;
            fd.n_head_kv = g.n_head_kv;
            fd.head_dim = g.head_dim;
            m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &fd);
            if (!m.kv_full) return RAD_E_INVAL;
        }
    }

    const int64_t T = g.max_tok, E = g.n_embd, q_dim = g.q_dim(), kv_dim = g.kv_dim();
    auto bf = [&](const char* n, std::initializer_list<int64_t> shp) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shp);
    };

    m.b_x       = bf("residual", { T, E });
    m.b_h       = bf("normed", { T, E });
    /* Separate ar_out buffer for TP2 ar_rmsnorm so x and y never alias when res == RAD_NONE.
     * Stock libr4d.so serves both P2P (ar_rmsnorm_bf16) and non-P2P (ar_rmsnorm_bf16_host);
     * lossy wire (!ar_wire_is_exact), TP4, KTQ_FUSE_ADDNORM off, or refusal falls back to
     * all_reduce + rmsnorm. */
    if (world == 2 && ktq_fuse_on(KTQ_FUSE_ADDNORM) && rad_op_declared(b, "ar_rmsnorm")) {
        m.b_ar = bf("ar_out", { T, E });
        if (!m.b_ar) return RAD_E_INVAL;
    }
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf b_row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
    m.b_q       = bf("attn_q", { T, q_dim });
    m.b_k       = bf("attn_k", { T, kv_dim });
    m.b_v       = bf("attn_v", { T, kv_dim });
    m.b_attn    = bf("attn_out", { T, q_dim });
    m.b_gate_up = bf("mlp_gate_up", { T, 2 * g.n_ff });
    m.b_ffn     = bf("ffn", { T, g.n_ff });
    m.b_hout    = bf("logit_input", { g.max_logit_rows, E });
    if (s.use_valres) {
        m.b_vr_seed = bf("valres_seed", { T, E });
        m.b_vr      = bf("valres_in", { T, E });
    }
    if (s.use_gated_attention) {
        m.b_g   = bf("attn_g", { T, q_dim });
        m.b_sig = bf("attn_sig", { T, q_dim });
    }
    if (!m.b_x || !m.b_h || !m.b_q || !m.b_k || !m.b_v || !m.b_attn || !m.b_gate_up || !m.b_ffn ||
        !m.b_hout || (s.use_valres && (!m.b_vr_seed || !m.b_vr)) ||
        (s.use_gated_attention && (!m.b_g || !m.b_sig)))
        return RAD_E_INVAL;

    const int in_planes = s.use_gated_attention ? 4 : 3;
    m.aq.name              = nm.f("aq");
    m.aq.rows              = T;
    m.aq.width             = ktq_aq_row_width({ { E, in_planes }, { q_dim, 1 }, { g.n_ff, 1 } });
    m.aq.name_xb           = nm.f("aq_xb");
    m.aq.rows_xb           = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb          = ktq_aq_xb_row_width({ { E, in_planes }, { q_dim, 1 }, { g.n_ff, 1 } });
    m.aq.name_f16          = nm.f("aq_f16");
    int64_t f16_cap = std::max<int64_t>(ktq_aq_f16_max_rows(), (int64_t)(KTQI_FP8_MIN_ROWS - 1));
#ifdef KTQI_I8_MIN_ROWS
    f16_cap = std::max<int64_t>(f16_cap, (int64_t)(KTQI_I8_MIN_ROWS - 1));
#endif
    m.aq.rows_f16          = std::min<int64_t>(T, f16_cap);
    m.aq.width_f16         = ktq_aq_f16_row_width({ { E, in_planes }, { q_dim, 1 }, { g.n_ff, 1 } });
    m.aq.allow_f16_weights = true;

    m.nt_prep.name         = nm.f("nt_prep");
    m.nt_prep.rows         = T;
    m.nt_prep.width        = ktq_nt_prep_row_width({ { E, in_planes }, { q_dim, 1 }, { g.n_ff, 1 } });

    if (rad_ctx_draft_head(ctx) && dflash_kind(meta) == 2) {
        const char* key = "draft.dflash_config.target_layer_ids";
        const char* tids = rad_meta_gets(meta, key, nullptr);
        if (!tids) {
            key = "draft.target_layer_ids";
            tids = rad_meta_gets(meta, key, nullptr);
        }
        if (!tids || !*tids) {
            fprintf(stderr, "radiance: ricursive_ktq: DFlash2 drafter lacks "
                            "draft.dflash_config.target_layer_ids\n");
            return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(parse_strict_layer_ids(key, tids, g.n_layer, m.tap_layer,
                                            Model::MAX_TAPS, &m.n_taps));
        if (m.n_taps <= 0) {
            fprintf(stderr, "radiance: ricursive_ktq: %s yields no valid layer IDs\n", key);
            return RAD_E_INVAL;
        }
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(check_not_ktqi(b, nm.f("token_embd.weight")));
    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, E },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.w_tok) return RAD_E_INVAL;

    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { E }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    if (!m.w_out_norm) return RAD_E_INVAL;

    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, E, RAD_SHARD_ROW,
                                  grp_model(), 0, nullptr, &m.wt_head, world));
    if (m.wt_head.is_i8) {
        fprintf(stderr, "radiance: ricursive_ktq: output.weight is an int8 weight; only trunk "
                        "linears take int8 records (the head writes f32 logits)\n");
        return RAD_E_FORMAT;
    }
    const int64_t head_vocab = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, head_vocab });
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    if (s.embed_scale != 1.0) {
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                             RAD_INT("n_vocab", g.n_vocab),
                                             RAD_STR("dtype", g.dtype),
                                             RAD_INT("vocab_offset", g.vocab_off),
                                             RAD_F64("mult", s.embed_scale)),
                                  RAD_WEIGHTS(m.w_tok)),
                        {}, { m.b_x });
    } else {
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                             RAD_INT("n_vocab", g.n_vocab),
                                             RAD_STR("dtype", g.dtype),
                                             RAD_INT("vocab_offset", g.vocab_off)),
                                  RAD_WEIGHTS(m.w_tok)),
                        {}, { m.b_x });
    }
    m.op_embed_ar = decl_ar(b, g, m.b_x, /*exact=*/true);
    if (s.use_valres) m.op_vr_seed = cast_op(b, T, E, g.dtype, g.dtype, m.b_x, m.b_vr_seed);
    if (!m.op_embed || (world > 1 && !m.op_embed_ar) || (s.use_valres && !m.op_vr_seed))
        return RAD_E_INVAL;

    if (m.n_taps > 0) {
        m.b_dfsrc = decl_b(b, nm.f("dflash_src"), RAD_BF16, { T, (int64_t)m.n_taps * E });
        m.op_tap = cast_op(b, T, E, g.dtype, g.dtype, m.b_x, m.b_dfsrc);
        if (!m.b_dfsrc || !m.op_tap) return RAD_E_INVAL;
    }

    AttnRicursive::Wire aw{};
    aw.x = m.b_x;
    aw.h = m.b_h;
    aw.ar = m.b_ar;
    aw.vr_seed = m.b_vr_seed;
    aw.vr = m.b_vr;
    aw.q = m.b_q;
    aw.k = m.b_k;
    aw.v = m.b_v;
    aw.g = m.b_g;
    aw.sig = m.b_sig;
    aw.attn = m.b_attn;
    aw.aq = &m.aq;
    aw.nt_prep = &m.nt_prep;

    MlpRicursive::Wire mw{};
    mw.x = m.b_x;
    mw.h = m.b_h;
    mw.ar = m.b_ar;
    mw.gate_up = m.b_gate_up;
    mw.ffn = m.b_ffn;
    mw.aq = &m.aq;
    mw.nt_prep = &m.nt_prep;

    m.layers.resize((size_t)g.n_layer);
    for (int l = 0; l < (int)g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const rad_kvgroup kv = s.is_full[(size_t)l] ? m.kv_full : m.kv_swa;
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, s, l, kv, aw, "model.layers"));
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, s, l, mw, "model.layers"));
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%d.proj", l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, b_row_gates));
    }

    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        /* Skip nontemporal KTQ w_codes: ktqi reads w_codes with KTQR4D_NT=1 to bypass RDNA 4's
         * 64 MB MALL, so temporal prefetch pollutes MALL and evicts KV/activations. */
        for (size_t l = 0; l < m.layers.size(); ++l) {
            Layer& lay = m.layers[l];
            if (!lay.mlp.wt_gate_up.is_ktq) {
                lay.attn.pf_w  = lay.mlp.wt_gate_up.pf_weight();
                lay.attn.op_pf = decl_prefetch(b, lay.attn.pf_w,
                                               lay.mlp.wt_gate_up.pf_bytes(kPrefetchBytes));
            }
            if (l + 1 < m.layers.size()) {
                const KtqDenseWeight& nx = m.layers[l + 1].attn.wt_q;
                if (!nx.is_ktq) {
                    lay.mlp.pf_w  = nx.pf_weight();
                    lay.mlp.op_pf = decl_prefetch(b, lay.mlp.pf_w, nx.pf_bytes(kPrefetchBytes));
                }
            } else {
                if (!m.wt_head.is_ktq) {
                    lay.mlp.pf_w  = m.wt_head.pf_weight();
                    lay.mlp.op_pf = decl_prefetch(b, lay.mlp.pf_w,
                                                  m.wt_head.pf_bytes(kPrefetchBytes));
                }
            }
        }
    }

    m.defer_add = ktq_fuse_on(KTQ_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.w_out_norm)),
                         { m.b_x }, { m.b_h });
    m.op_final_addnorm = decl_addnorm(b, g, g.wadd, m.w_out_norm, m.b_x, m.b_h);
    if (m.defer_add) {
        m.op_final_add = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            { m.b_x, m.b_h }, { m.b_x });
    }
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                     { m.b_h }, { m.b_hout });
    if (m.wt_head.is_ktq) {
        m.op_logits = decl_ktq_proj(b, g.max_logit_rows, head_vocab, E, g.dtype, m.wt_head,
                                     m.b_hout, m.b_logits);
    } else {
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                              RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.wt_head.w_bf16)),
                         { m.b_hout }, { m.b_logits });
    }
    if (!m.op_final_norm || (m.defer_add && !m.op_final_add) || !m.op_gather || !m.op_logits)
        return RAD_E_INVAL;
    if (m.wt_head.is_ktq && m.wt_head.replicated && m.wt_head.r16 && g.world > 1) {
        const int64_t V = g.n_vocab_all, Vr = V / g.world;
        if (V % (128 * g.world) == 0 && (Vr / 8) % 4 == 0) {
            const int64_t rows = std::min<int64_t>(g.max_logit_rows, KTQI_SPAN_MAX_ROWS);
            m.b_logits_span = decl_b(b, nm.f("logits_span"), RAD_F32, { rows, Vr });
            if (!m.b_logits_span) return RAD_E_INVAL;
            m.op_logits_span = decl_ktq_proj_span(b, rows, Vr, E, m.wt_head, g.rank * Vr, V,
                                                  m.b_hout, m.b_logits_span);
            m.op_logits_gather = rw(b, RAD_OP(b, "all_gather",
                                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                                         RAD_RANGE("numel", Vr, rows * Vr),
                                                         RAD_STR("dtype", "f32"),
                                                         RAD_INT("row", Vr / 8)),
                                              RAD_NOWEIGHTS),
                                    { m.b_logits_span }, { m.b_logits });
            if (m.op_logits_span && m.op_logits_gather &&
                rad_op_resolved(b, m.op_logits_span) &&
                rad_op_resolved(b, m.op_logits_gather)) {
                m.head_span_rows = rows;
            } else {
                m.op_logits_span = m.op_logits_gather = 0;
            }
        }
    }

    if (m.n_taps > 0) RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)g.n_layer, df2_repl_opt));

    rad_note(b, "Ricursive (ricursive_ktq): TP%d, %lld layers, hidden %lld, ffn %lld, "
                "heads %lld/%lld x %lld, embed_scale %g, valres %d, gate %d, swiglu_clamp %g, "
                "drafter %s",
             world, (long long)g.n_layer, (long long)E, (long long)g.n_ff_all,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             s.embed_scale, s.use_valres ? 1 : 0, s.use_gated_attention ? 1 : 0, s.ffn_clamp,
             m.have_df ? "DFlash2" : "none");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    const int slot = rad_slot(c);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS || !g_models[slot]) {
        rad_step_fail(c, "ricursive_ktq: rank or slot out of range or not declared");
        return;
    }
    Model& m = *g_models[slot];
    const int64_t T = batch->n_tok, E = m.g.n_embd;

    if (batch->draft_pass != 0) {
        if (!m.have_df) {
            rad_step_fail(c, "ricursive_ktq: drafter pass requested, and no drafter is declared");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_x, T));
    if (m.op_embed_ar) RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);
    if (m.op_vr_seed) RAD_ISSUE(c, m.op_vr_seed, brows(m.b_x, T), brows(m.b_vr_seed, T));

    const int64_t pf_h = prefetch_step_rows(batch);
    bool pend = false;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        bool tap = false;
        for (int t = 0; t < m.n_taps; ++t) tap = tap || (m.tap_layer[t] == (int)li);
        const bool defer_attn = m.defer_add;
        const bool defer_mlp = m.defer_add && !tap && !l.proj.steered();

        l.attn.step(c, batch, pend, defer_attn, pf_h);
        l.mlp.step(c, T, defer_attn, defer_mlp, pf_h);
        pend = defer_mlp;
        l.proj.step(c, batch, 0, T);

        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] == (int)li) {
                RAD_ISSUE(c, m.op_tap, brows(m.b_x, T),
                          bcol(m.b_dfsrc, (int64_t)t * E, E, T));
            }
        }
    }

    if (pend && m.op_final_addnorm) {
        RAD_ISSUE(c, m.op_final_addnorm, brows(m.b_x, T), brows(m.b_h, T), RAD_W(m.w_out_norm),
                  brows(m.b_h, T));
    } else {
        if (pend)
            RAD_ISSUE(c, m.op_final_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
        RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_h, T));
    }

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
            issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.b_hout,
                           m.b_logits_span);
            RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * (m.g.n_vocab_all / m.g.world),
                        brows(m.b_logits_span, batch->n_out), brows(m.b_logits, batch->n_out));
        } else {
            issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
        }
    }
}

}  /* namespace ricursive_ktq */

#ifndef RAD_ARCH_NO_EXPORTS
static const char* const kOptAutoOnOffVals[] = { "auto", "on", "off" };

static const RadOptionSpec kRicursiveOptions[] = {
    { "df2-repl", RAD_OPT_ENUM, "auto", kOptAutoOnOffVals, 3,
      "replicate DFlash2 transformer layers across TP ranks (auto follows RADIANCE_DF2_REPL, default off)" },
};

extern "C" int rad_plugin_option_count(void) {
    return (int)(sizeof(kRicursiveOptions) / sizeof(kRicursiveOptions[0]));
}

extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return (i < 0 || i >= rad_plugin_option_count()) ? nullptr : &kRicursiveOptions[i];
}

RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    ricursive_ktq,
    "ricursive_ktq",
    "0.2.0",
    "Ricursive (RicursiveForCausalLM): PeriNorm, ValRes, 4:1 SWA/NoPE gated attention, clamped "
    "SwiGLU, DFlash2 (KTQ)",
    {"ricursive", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"ricursive", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(ricursive_ktq)
RAD_ARCH_CHAT_FORMAT(ricursive_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
