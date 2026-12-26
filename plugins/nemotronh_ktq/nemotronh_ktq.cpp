// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/nemotronh, modified for KTQ.
/* nemotronh_ktq.cpp -- Nemotron-H (nemotron_h_omni / nemotron_h_puzzle) KTQ plugin.
 *
 * Implements Plugin ABI 53 for (nemotronh, ktq) with rad_arch_serves_imports() == 0:
 *   - Heterogeneous 88-layer Puzzle trunk (`layers_block_type`, per-layer `block_configs`):
 *       Mamba-2 (40 layers): KTQ `ssm_in_z` and `ssm_in_xbc` (row-mapped from `in_proj.weight`)
 *         sharing a 2-plane `KtqAq` or `KtqNtPrep` (`h_buf = w.h` for BF16 `ssm_dt`),
 *         `ple_conv_bias`, `ssd_update` (anchor state when speculating), grouped `RMSNormGated`,
 *         KTQ `ssm_out`.
 *       NoPE GQA Attention (8 layers): separate KTQ `attn_q`, `attn_k`, `attn_v` sharing a
 *         3-plane `KtqAq` or `KtqNtPrep` (`h_buf = 0` when all three read AQ/prep) with TP4 KV
 *         replication via `decl_ktq_weight_span`, `kv_store`, `attn_paged`, and KTQ `attn_output`.
 *       Latent MoE (40 layers): `ffn_latent_in` (`RAD_SHARD_NONE`), shared expert (`ffn_up_shexp`
 *         issued before `ffn_latent_out` overwrites `w.h`; supports BF16, rotated i8/IQ8R, and KTQ
 *         across TP1/2/4 with `sg`-aligned `RAD_SHARD_COL` span support on `ffn_down_shexp`),
 *         `MoeQKTQ` (`c.ungated=1`, `c.expert_ktqi=1`, TP4 4-class `ff_lo4`/`ff_hi4` when `eb % 4`,
 *         `xp_next` next-layer expert prefetch, `moe_ktq_up` `relu2` + `moe_ktq_down`),
 *         `ffn_latent_out`.
 *   - Keeps `token_embd.weight` and `ssm_dt.weight` in BF16 (refusing `ktqi` with `RAD_E_DTYPE`).
 *   - Optional BF16 C-RADIO v4-H vision/video tower (`radio.h`) with text-only fallback when
 *     vision weights are absent.
 *   - Optional LiLiCorr drafter (`Dflash2(lili=1)` + `LiliCorrKTQ`) supporting BF16 and `ktqi`
 *     (natural or R16 replicated, with `decl_ktq_proj_span` when `srows <= KTQI_SPAN_MAX_ROWS`)
 *     `output.weight`.
 */
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <arch/rad_arch.h>
#include "rad_block_dflash2_ktq.h"
#include <arch/rad_block_hc.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"
#include "rad_block_moe_q_ktq.h"
#include "rad_block_lilicorr_ktq.h"
#include "radio.h"

namespace nemotronh_ktq {

using namespace rad::arch;
using namespace rad::ktq;

constexpr int64_t kPrefetchBytes        = (int64_t)12 << 20;
constexpr int64_t kPrefetchStepRows     = 32;
constexpr int64_t kMambaOutPrefetchBytes = (int64_t)8 << 20;
constexpr int64_t kMambaOutPrefetchSeqs  = 4;

static int64_t prefetch_height(const RadBatch* batch) {
    return (batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows) ? 1 : INT64_MAX;
}

enum Kind { kMamba, kMoe, kAttn };

struct Shape {
    int64_t n_embd = 0, n_layer = 0, heads = 0, head_dim = 0, state = 0, groups = 0, conv = 0,
            latent = 0, ff_shared = 0;
    double route_scale = 1.0;
    std::vector<Kind> kind;
    std::vector<int64_t> experts, ff, top_k;
};

static const char* nh_gets(const RadModelMeta* m, const char* key, const char* fallback) {
    if (!m || !key) return fallback;
    if (const char* v = rad_meta_gets(m, key, nullptr)) return v;
    char buf[192];
    std::snprintf(buf, sizeof buf, "llm_config.%s", key);
    if (const char* v = rad_meta_gets(m, buf, nullptr)) return v;
    std::snprintf(buf, sizeof buf, "text_config.%s", key);
    if (const char* v = rad_meta_gets(m, buf, nullptr)) return v;
    return fallback;
}

static int64_t nh_geti(const RadModelMeta* m, const char* key, int64_t fallback) {
    if (!m || !key) return fallback;
    if (rad_meta_gets(m, key, nullptr)) return rad_meta_geti(m, key, fallback);
    char buf[192];
    std::snprintf(buf, sizeof buf, "llm_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_geti(m, buf, fallback);
    std::snprintf(buf, sizeof buf, "text_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_geti(m, buf, fallback);
    return fallback;
}

static double nh_getf(const RadModelMeta* m, const char* key, double fallback) {
    if (!m || !key) return fallback;
    if (rad_meta_gets(m, key, nullptr)) return rad_meta_getf(m, key, fallback);
    char buf[192];
    std::snprintf(buf, sizeof buf, "llm_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_getf(m, buf, fallback);
    std::snprintf(buf, sizeof buf, "text_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_getf(m, buf, fallback);
    return fallback;
}

static int check_not_ktqi(RadBuilder* b, const char* name) {
    RadEncoding enc{};
    if (rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK &&
        ktqi_encoding_is(&enc)) {
        fprintf(stderr, "radiance: nemotronh_ktq: '%s' must remain BF16/F32, not ktqi\n", name);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

static void slice_of(int64_t blocks, int world, int rank, int first, int64_t* lo, int64_t* hi) {
    const int p = ((rank - first) % world + world) % world;
    const int64_t base = blocks / world, extra = blocks % world;
    *lo = p * base + std::min<int64_t>(p, extra);
    *hi = *lo + base + (p < extra ? 1 : 0);
}

static rad_op decl_ar(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return exact ? decl_all_reduce_exact(b, g, x, g.n_embd, g.max_tok, g.dtype)
                 : decl_all_reduce(b, g, x);
}

/* ============================== Mamba-2 (KTQ) ============================== */

struct MambaKTQ {
    struct Wire {
        rad_buf x = 0;        /* [T, n_embd] residual stream */
        rad_buf h = 0;        /* [T, n_embd] normed input, then out projection */
        rad_buf z = 0;        /* [T, W] */
        rad_buf xbc = 0;      /* [T, W + 2 * GN] */
        rad_buf conv = 0;     /* [T, W + 2 * GN] */
        rad_buf dt = 0;       /* [T, H] */
        rad_buf y = 0;        /* [T, W] */
        rad_buf core_out = 0; /* [T, W] */
        KtqAqBuf* aq = nullptr;
        KtqNtPrepBuf* nt_prep = nullptr;
    };

    static constexpr int64_t kNormGroup = 1024;

    Geom g{};
    Wire w{};
    int layer = 0;
    int64_t H = 0, P = 0, N = 0, G = 0, W = 0, GN = 0;
    rad_kvgroup state = 0, history = 0;

    rad_weight w_norm = 0, w_dt = 0;
    rad_weight taps = 0, bias = 0, alog = 0, dtb = 0, dskip = 0, gain = 0, pf_w = 0;
    KtqDenseWeight wt_in_z{}, wt_in_xbc{}, wt_out{};
    KtqAq aq_in{};
    KtqNtPrep prep_in{};
    KtqI8In i8_in{}, i8_out{};

    rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_arn_embed = 0;
    rad_op op_in_z = 0, op_in_xbc = 0, op_in_dt = 0;
    rad_op op_conv = 0, op_prefill = 0, op_verify = 0, op_gate = 0, op_gnorm = 0, op_gain = 0;
    rad_op op_out = 0, op_pf = 0, op_pf_out = 0, op_ar = 0, op_add = 0;
    int64_t pf_out_rows = 0, pf_out_seqs = 0;

    bool arn_at(int64_t T) const {
        return op_arn && ar_wire_is_exact(g, T) && !((aq_in.op || aq_in.op_xb) && aq_in.takes(T));
    }
    bool arn_embed_at(int64_t T) const {
        return op_arn_embed && ar_wire_is_exact(g, T) && !((aq_in.op || aq_in.op_xb) && aq_in.takes(T));
    }

    int64_t pf_out_bytes() const {
        if (wt_out.is_ktq || g.n_embd <= 0 || W <= 0) return 0;
        return wt_out.pf_bytes(kMambaOutPrefetchBytes);
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& s, int l,
                const Wire& wire, const char* layer_pre, const char* mx_pre,
                rad_kvgroup st, rad_kvgroup cv, bool want_arn = false,
                bool want_arn_embed = false) {
        g = geom;
        w = wire;
        layer = l;
        state = st;
        history = cv;
        H = s.heads / g.world;
        P = s.head_dim;
        N = s.state;
        G = s.groups / g.world;
        W = H * P;
        GN = G * N;
        const int64_t Wa = s.heads * s.head_dim, GNa = s.groups * s.state;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, st));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, cv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.norm.weight", layer_pre)));
        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

        /* Row maps from in_proj: [z (8192) | x (8192) | B (1024) | C (1024) | dt (128)]. */
        const char* src = nm.ckpt("%s.in_proj.weight", mx_pre);
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_in_z.weight", l), { { src, 0, Wa } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_in_xbc.weight", l),
                              { { src, (int)Wa, Wa + 2 * GNa } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_dt.weight", l),
                              { { src, (int)(2 * Wa + 2 * GNa), s.heads } }));

        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_in_z.weight", l), W, g.n_embd,
                                      RAD_SHARD_ROW, grp, 0, nullptr, &wt_in_z, g.world));
        const int64_t xbc_parts[3] = { W, GN, GN };
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_in_xbc.weight", l), W + 2 * GN, g.n_embd,
                                      RAD_SHARD_ROW, grp, 3, xbc_parts, &wt_in_xbc, g.world));
        if (wt_in_z.is_ktq && wt_in_xbc.is_ktq)
            RAD_ARCH_TRY(ktq_act_same("mamba ssm_in_z / ssm_in_xbc", l, { &wt_in_z, &wt_in_xbc }));

        RAD_ARCH_TRY(check_not_ktqi(b, nm.f("blk.%d.ssm_dt.weight", l)));
        w_dt = decl_w(b, nm.f("blk.%d.ssm_dt.weight", l), RAD_BF16, { H, g.n_embd },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!w_dt) return RAD_E_INVAL;

        const char *tn = nm.f("blk.%d.ssm_conv1d.weight", l),
                   *bn = nm.f("blk.%d.ssm_conv1d.bias", l),
                   *an = nm.f("blk.%d.ssm_a_log", l), *dn = nm.f("blk.%d.ssm_dt.bias", l),
                   *sn = nm.f("blk.%d.ssm_d", l), *gn = nm.f("blk.%d.ssm_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, tn, nm.ckpt("%s.conv1d.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, bn, nm.ckpt("%s.conv1d.bias", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, an, nm.ckpt("%s.A_log", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, dn, nm.ckpt("%s.dt_bias", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, sn, nm.ckpt("%s.D", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, gn, nm.ckpt("%s.norm.weight", mx_pre)));
        taps = decl_w(b, tn, RAD_BF16, { W + 2 * GN, s.conv }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp, 0, { W, GN, GN });
        bias = decl_w(b, bn, RAD_BF16, { W + 2 * GN }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp, 0,
                      { W, GN, GN });
        alog = decl_w(b, an, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        dtb = decl_w(b, dn, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        dskip = decl_w(b, sn, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        gain = decl_w(b, gn, RAD_F32, { W }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!taps || !bias || !alog || !dtb || !dskip || !gain) return RAD_E_INVAL;

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_out.weight", l),
                              nm.ckpt("%s.out_proj.weight", mx_pre)));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ssm_out.weight", l), g.n_embd, W,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_out, g.world));

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        /* Pass h_buf = w.h so BF16 ssm_dt still reads normed rows on the AQ / nt_prep path. */
        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_in_z, &wt_in_xbc }, w.aq, w.x, 0, w_norm, w.h));
        if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);
        if (!aq_in.op && w.nt_prep) {
            RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                         { &wt_in_z, &wt_in_xbc }, w.nt_prep, w.x, &aq_in,
                                         "rmsnorm", g.eps, g.wadd, 0, w_norm, w.h));
            if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
            prep_in.declare_plain(b, w.h);
        }
        if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
        if (want_arn_embed) op_arn_embed = decl_ar_rmsnorm(b, g, w_norm, w.x, 0, w.h);
        RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ssm_in", l), g.max_tok, g.n_embd, w.h,
                                   { &wt_in_z, &wt_in_xbc }));

        const KtqNtPrep* prepm = prep_in.op ? &prep_in : nullptr;
        op_in_z = decl_ktq_proj(b, g.max_tok, W, g.n_embd, g.dtype, wt_in_z, w.h, w.z, &aq_in,
                                KtqAq::plane_of({ &wt_in_z, &wt_in_xbc }, &wt_in_z), prepm);
        op_in_xbc = decl_ktq_proj(b, g.max_tok, W + 2 * GN, g.n_embd, g.dtype, wt_in_xbc, w.h,
                                   w.xbc, &aq_in,
                                   KtqAq::plane_of({ &wt_in_z, &wt_in_xbc }, &wt_in_xbc), prepm);
        op_in_dt = decl_gemm_nt(b, g, H, g.n_embd, w_dt, w.h, w.dt);

        op_conv = rw(b, RAD_OP(b, "ple_conv_bias",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W + 2 * GN),
                                          RAD_INT("width", s.conv), RAD_INT("dilation", 1),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(taps, bias)),
                     { w.xbc }, { w.conv });
        for (int verify = 0; verify < 2; ++verify) {
            const rad_op op =
                rw(b, RAD_OP(b, "ssd_update",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                        RAD_INT("head_dim", P), RAD_INT("d_state", N),
                                        RAD_INT("groups", G),
                                        RAD_STR("mode", verify ? "verify" : "prefill"),
                                        RAD_STR("dtype", "bf16"),
                                        RAD_STR("state_form",
                                                g.max_spec > 0 ? "anchor" : "per_candidate")),
                             RAD_WEIGHTS(alog, dtb, dskip)),
                   { w.conv, w.dt }, { w.y });
            if (verify) op_verify = op;
            else        op_prefill = op;
        }
        op_gate = rw(b, RAD_OP(b, "act_mul",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W),
                                          RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.z, w.y }, { w.core_out });
        op_gnorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * (W / kNormGroup)),
                                           RAD_INT("n", kNormGroup), RAD_F64("eps", g.eps),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { w.core_out }, { w.core_out });
        op_gain = rw(b, RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(gain)),
                     { w.core_out }, { w.core_out });
        RAD_ARCH_TRY(i8_out.declare(b, nm.f("blk.%d.ssm_out_in", l), g.max_tok, W, w.core_out,
                                    { &wt_out }));
        op_out = decl_ktq_proj(b, g.max_tok, g.n_embd, W, g.dtype, wt_out, w.core_out, w.h);
        op_ar = decl_ar(b, g, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });
        if (!op_norm || !op_in_z || !op_in_xbc || !op_in_dt || !op_conv || !op_prefill ||
            !op_verify || !op_gate || !op_gnorm || !op_gain || !op_out ||
            (g.world > 1 && !op_ar) || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer, bool pend_ar = false,
              bool skip_ar = false, bool embed_ar = false) const {
        const auto *st = kv_batch(batch, state), *cv = kv_batch(batch, history);
        if (!st || !cv || !st->state_index || !cv->state_index) {
            rad_step_fail(c, "nemotronh_ktq: Mamba-2 requires recurrent and convolution state indices");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;

        const KtqAq* aqi = nullptr;
        const KtqNtPrep* prepi = nullptr;
        if (embed_ar) {
            RAD_ISSUE_N(c, op_arn_embed, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else if (pend && pend_ar && arn_at(T)) {
            RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else {
            aqi = issue_in_norm_prep(c, T, pend, op_add, op_addnorm, op_norm, aq_in, prep_in,
                                     w.x, w.h, w_norm, &prepi);
        }
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_in_z, T, wt_in_z, w.h, w.z, aqi, prepi);
        issue_ktq_proj(c, op_in_xbc, T, wt_in_xbc, w.h, w.xbc, aqi, prepi);
        RAD_ISSUE_N(c, op_in_dt, T, brows(w.h, T), RAD_W(w_dt), brows(w.dt, T));

        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        if (op_pf_out && T <= pf_out_rows && D > 0 && D <= pf_out_seqs && (S - D) == 0)
            prefetch_beside(c, op_pf_out, wt_out.pf_weight(), 1);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
            if (!seqs) continue;
            const int64_t ck = batch->ckpt_cut;
            if (!verify && D == 0 && seqs == 1 && ck > 0 && ck < T && batch->ckpt_cu) {
                for (int64_t p = 0; p < 2; ++p) {
                    const int64_t n = p == 0 ? ck : T - ck;
                    const RadOperand cu = praw(batch->ckpt_cu + p, RAD_I32, 2);
                    const RadOperand init =
                        praw(p == 0 ? batch->ctx_lens : batch->positions + ck, RAD_I32, 1);
                    RAD_ISSUE_N(c, op_conv, n, brows(w.xbc, T), RAD_W(taps),
                                kv_cache(history, layer), cu, RAD_NONE,
                                praw(cv->state_index, RAD_I32, 1), init, RAD_NONE,
                                RAD_W(bias), brows(w.conv, T));
                    RAD_ISSUE_N(c, op_prefill, n, bcol(w.conv, 0, W, T),
                                bcol(w.conv, W, GN, T), bcol(w.conv, W + GN, GN, T),
                                brows(w.dt, T), RAD_W(alog), RAD_W(dtb), RAD_W(dskip),
                                kv_cache(state, layer),
                                praw2(st->state_index, RAD_I32, 1, pitch), cu, RAD_NONE,
                                init, brows(w.y, T));
                    if (p == 0) {
                        rad_ckpt_snap(c, state, layer);
                        rad_ckpt_snap(c, history, layer);
                    }
                }
                continue;
            }
            const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
            const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
            const RadOperand accepted =
                verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
            RAD_ISSUE_N(c, op_conv, rows, brows(w.xbc, rows), RAD_W(taps),
                        kv_cache(history, layer), cu, RAD_NONE,
                        praw(cv->state_index + seq0, RAD_I32, seqs), init, accepted,
                        RAD_W(bias), brows(w.conv, rows));
            RAD_ISSUE_N(c, verify ? op_verify : op_prefill, rows, bcol(w.conv, 0, W, rows),
                        bcol(w.conv, W, GN, rows), bcol(w.conv, W + GN, GN, rows),
                        brows(w.dt, rows), RAD_W(alog), RAD_W(dtb), RAD_W(dskip),
                        kv_cache(state, layer),
                        praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch), cu, accepted,
                        init, brows(w.y, rows));
        }

        RAD_ISSUE_N(c, op_gate, T, brows(w.z, T), brows(w.y, T), brows(w.core_out, T));
        RAD_ISSUE_N(c, op_gnorm, T * (W / kNormGroup), brows(w.core_out, T), RAD_NONE,
                    brows(w.core_out, T));
        RAD_ISSUE_N(c, op_gain, T, brows(w.core_out, T), RAD_W(gain), brows(w.core_out, T));
        i8_out.issue(c, T);
        issue_ktq_proj(c, op_out, T, wt_out, w.core_out, w.h);
        if (!skip_ar) {
            prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        }
        if (!defer && !skip_ar) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== NoPE GQA Attention (KTQ) ============================== */

struct AttnNoPeKTQ {
    struct Wire {
        rad_buf x = 0;      /* [T, n_embd] */
        rad_buf h = 0;      /* [T, n_embd] */
        rad_buf q = 0;      /* [T, q_dim] */
        rad_buf k = 0;      /* [T, kv_dim] */
        rad_buf v = 0;      /* [T, kv_dim] */
        rad_buf attn = 0;   /* [T, q_dim] */
        KtqAqBuf* aq = nullptr;
        KtqNtPrepBuf* nt_prep = nullptr;
    };

    Geom g{};
    Wire w{};
    int layer = 0;
    rad_kvgroup kv = 0;

    rad_weight w_norm = 0, pf_w = 0;
    KtqDenseWeight wt_q{}, wt_k{}, wt_v{}, wt_o{};
    KtqAq aq_in{};
    KtqNtPrep prep_in{};
    KtqI8In i8_in{}, i8_o{};

    rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_arn_embed = 0, op_q = 0, op_k = 0, op_v = 0;
    rad_op op_attn = 0, op_kv_store = 0, op_o = 0, op_pf = 0, op_ar = 0, op_add = 0;

    bool arn_at(int64_t T) const {
        return op_arn && ar_wire_is_exact(g, T) && !((aq_in.op || aq_in.op_xb) && aq_in.takes(T));
    }
    bool arn_embed_at(int64_t T) const {
        return op_arn_embed && ar_wire_is_exact(g, T) && !((aq_in.op || aq_in.op_xb) && aq_in.takes(T));
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                const Wire& wire, const char* layer_pre, const char* mx_pre,
                bool want_arn = false, bool want_arn_embed = false) {
        g = geom;
        w = wire;
        layer = l;
        kv = group;
        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.norm.weight", layer_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q.weight", l),
                              nm.ckpt("%s.q_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),
                              nm.ckpt("%s.k_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),
                              nm.ckpt("%s.v_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l),
                              nm.ckpt("%s.o_proj.weight", mx_pre)));

        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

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
        {
            const KtqDenseWeight* ex[3] = {};
            int nex = 0;
            if (wt_q.is_ktq) ex[nex++] = &wt_q;
            if (wt_k.is_ktq) ex[nex++] = &wt_k;
            if (wt_v.is_ktq) ex[nex++] = &wt_v;
            if (nex == 3) RAD_ARCH_TRY(ktq_act_same("attn q / k / v", l, { ex[0], ex[1], ex[2] }));
            else if (nex == 2) RAD_ARCH_TRY(ktq_act_same("attn q / k / v", l, { ex[0], ex[1] }));
        }

        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_o, g.world));

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_q, &wt_k, &wt_v }, w.aq, w.x, 0, w_norm, 0));
        if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);
        if (!aq_in.op && w.nt_prep) {
            const bool need_h = !ktq_aq_f16_weight(wt_q) || !ktq_aq_f16_weight(wt_k) ||
                                !ktq_aq_f16_weight(wt_v);
            RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                         { &wt_q, &wt_k, &wt_v }, w.nt_prep, w.x, &aq_in,
                                         "rmsnorm", g.eps, g.wadd, 0, w_norm,
                                         need_h ? w.h : 0));
            if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
            prep_in.declare_plain(b, w.h);
        }
        if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
        if (want_arn_embed) op_arn_embed = decl_ar_rmsnorm(b, g, w_norm, w.x, 0, w.h);
        RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.attn_in", l), g.max_tok, g.n_embd, w.h,
                                   { &wt_q, &wt_k, &wt_v }));

        const KtqNtPrep* prepa = prep_in.op ? &prep_in : nullptr;
        op_q = decl_ktq_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_q, w.h, w.q, &aq_in,
                             KtqAq::plane_of({ &wt_q, &wt_k, &wt_v }, &wt_q), prepa);
        op_k = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k, w.h, w.k, &aq_in,
                             KtqAq::plane_of({ &wt_q, &wt_k, &wt_v }, &wt_k), prepa);
        op_v = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.h, w.v, &aq_in,
                             KtqAq::plane_of({ &wt_q, &wt_k, &wt_v }, &wt_v), prepa);

        op_attn = rw(b, RAD_OP(b, "attn_paged",
                               RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                          RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                          RAD_INT("causal", 1), RAD_INT("window", 0),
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
        RAD_ARCH_TRY(i8_o.declare(b, nm.f("blk.%d.attn_out_in", l), g.max_tok, q_dim, w.attn,
                                  { &wt_o }));
        op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, w.h);
        op_ar = decl_ar(b, g, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });
        if (!op_norm || !op_q || !op_k || !op_v || !op_attn || !op_kv_store || !op_o ||
            (g.world > 1 && !op_ar) || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer, bool pend_ar = false,
              bool skip_ar = false, bool embed_ar = false) const {
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table : nullptr;
        const int32_t* used = kvb ? kvb->seqused : nullptr;
        if (!kvb || !slot || !table || !used) {
            rad_step_fail(c, "nemotronh_ktq: attention requires KV slot mapping, block table, and seqused");
            return;
        }
        const int64_t T = batch->n_tok;

        const KtqAq* aqi = nullptr;
        const KtqNtPrep* prepi = nullptr;
        if (embed_ar) {
            RAD_ISSUE_N(c, op_arn_embed, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else if (pend && pend_ar && arn_at(T)) {
            RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else {
            aqi = issue_in_norm_prep(c, T, pend, op_add, op_addnorm, op_norm, aq_in, prep_in,
                                     w.x, w.h, w_norm, &prepi);
        }
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_q, T, wt_q, w.h, w.q, aqi, prepi);
        issue_ktq_proj(c, op_k, T, wt_k, w.h, w.k, aqi, prepi);
        issue_ktq_proj(c, op_v, T, wt_v, w.h, w.v, aqi, prepi);

        RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb->block_table_pitch),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn, T));

        i8_o.issue(c, T);
        issue_ktq_proj(c, op_o, T, wt_o, w.attn, w.h);
        if (!skip_ar) {
            prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        }
        if (!defer && !skip_ar) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== Latent MoE (KTQ) ============================== */

struct LatentMoeKTQ {
    struct Wire {
        rad_buf x = 0;      /* [T, n_embd] residual stream */
        rad_buf h = 0;      /* [T, n_embd] normed input, then block delta after fc2/join */
        rad_buf lat = 0;    /* [T, latent] fc1 output, then routed gather sum */
        rad_buf sup = 0;    /* [T, sh_w] shared up output */
        rad_buf sff = 0;    /* [T, sh_w] shared relu2 output */
        rad_buf sout = 0;   /* [T, n_embd] shared down output */
        MoeQKTQ::Wire moe{};
        KtqAqBuf* aq = nullptr;
        KtqNtPrepBuf* nt_prep = nullptr;
    };

    Geom g{};
    Wire w{};
    int64_t sh_w = 0;

    rad_weight w_norm = 0, pf_w = 0;
    KtqDenseWeight wt_fc1{}, wt_fc2{}, wt_sh_up{}, wt_sh_dn{};
    KtqAq aq_in{};
    KtqNtPrep prep_in{};
    KtqI8In i8_in{}, i8_fc2{}, i8_sh_dn{};
    MoeQKTQ moe{};

    rad_op op_norm = 0, op_addnorm = 0, op_arn = 0, op_arn_embed = 0, op_fc1 = 0, op_fc2 = 0;
    rad_op op_sh_up = 0, op_sh_act = 0, op_sh_dn = 0, op_join = 0, op_pf = 0, op_ar = 0,
           op_add = 0;

    bool arn_at(int64_t T) const {
        return op_arn && ar_wire_is_exact(g, T) && !((aq_in.op || aq_in.op_xb) && aq_in.takes(T));
    }
    bool arn_embed_at(int64_t T) const {
        return op_arn_embed && ar_wire_is_exact(g, T) && !((aq_in.op || aq_in.op_xb) && aq_in.takes(T));
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& s, int l,
                const Wire& wire, const char* layer_pre, const char* mx_pre, MoeQKTQ::Src& ms,
                int64_t sh_lo, int64_t sh_hi, int64_t sh_width, int64_t sh_tot,
                bool want_arn = false, bool want_arn_embed = false, bool sh_mapped = false) {
        g = geom;
        w = wire;
        sh_w = sh_width;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.norm.weight", layer_pre)));
        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_latent_in.weight", l),
                              nm.ckpt("%s.fc1_latent_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_latent_out.weight", l),
                              nm.ckpt("%s.fc2_latent_proj.weight", mx_pre)));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_latent_in.weight", l), s.latent,
                                      g.n_embd, RAD_SHARD_NONE, grp, 0, nullptr, &wt_fc1,
                                      g.world));
        RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.ffn_latent_out.weight", l), g.n_embd,
                                      s.latent, RAD_SHARD_NONE, grp, 0, nullptr, &wt_fc2,
                                      g.world));

        if (sh_w > 0) {
            if (!sh_mapped) {
                RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_up_shexp.weight", l),
                                      nm.ckpt("%s.shared_experts.up_proj.weight", mx_pre)));
                RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down_shexp.weight", l),
                                      nm.ckpt("%s.shared_experts.down_proj.weight", mx_pre)));
            }
            RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.ffn_up_shexp.weight", l), sh_w,
                                               g.n_embd, RAD_SHARD_ROW, grp, 0, nullptr, &wt_sh_up,
                                               g.world, sh_lo, sh_hi, sh_tot));
            RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.ffn_down_shexp.weight", l), g.n_embd,
                                               sh_w, RAD_SHARD_COL, grp, 0, nullptr, &wt_sh_dn,
                                               g.world, sh_lo, sh_hi, sh_tot));
            if (wt_fc1.is_ktq && wt_sh_up.is_ktq)
                RAD_ARCH_TRY(ktq_act_same("moe ffn_latent_in / ffn_up_shexp", l,
                                          { &wt_fc1, &wt_sh_up }));
        }

        /* Pack {fc1, sh_up} into 2-plane AQ or nt_prep when compatible; otherwise pack {fc1}
         * alone and always write w.h so GlmRouter and a BF16/non-AQ shared expert stay fed. */
        if (sh_w > 0) {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_fc1, &wt_sh_up }, w.aq, w.x, 0,
                                       w_norm, w.h));
        }
        if (!aq_in.any()) {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_fc1 }, w.aq, w.x, 0, w_norm, w.h));
        }
        if (aq_in.any() && ktq_fuse_on(KTQ_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);
        if (sh_w > 0 && !aq_in.op && w.nt_prep && (!aq_in.any() || aq_in.planes == 2)) {
            RAD_ARCH_TRY(prep_in.declare(b, g.max_tok, g.n_embd, g.act_dtype,
                                         { &wt_fc1, &wt_sh_up }, w.nt_prep, w.x, &aq_in,
                                         "rmsnorm", g.eps, g.wadd, 0, w_norm, w.h));
            if (ktq_fuse_on(KTQ_FUSE_ADDNORM)) prep_in.declare_res(b, w.h);
            prep_in.declare_plain(b, w.h);
        }
        if (want_arn) op_arn = decl_ar_rmsnorm(b, g, w_norm, w.h, w.x, w.h);
        if (want_arn_embed) op_arn_embed = decl_ar_rmsnorm(b, g, w_norm, w.x, 0, w.h);

        if (sh_w > 0) {
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ffn_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_fc1, &wt_sh_up }));
            if (i8_in.q8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_in.q8));
            if (i8_in.s8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_in.s8));
        } else {
            RAD_ARCH_TRY(i8_in.declare(b, nm.f("blk.%d.ffn_in", l), g.max_tok, g.n_embd, w.h,
                                       { &wt_fc1 }));
        }

        const bool sh_aq = sh_w > 0 && aq_in.any() && aq_in.planes == 2;
        const KtqAq* fc1_aq = aq_in.any() ? &aq_in : nullptr;
        const KtqNtPrep* prepe = prep_in.op ? &prep_in : nullptr;
        op_fc1 = decl_ktq_proj(b, g.max_tok, s.latent, g.n_embd, g.dtype, wt_fc1, w.h, w.lat,
                               fc1_aq,
                               sh_aq ? KtqAq::plane_of({ &wt_fc1, &wt_sh_up }, &wt_fc1) : 0,
                               prepe);
        if (sh_w > 0) {
            op_sh_up = decl_ktq_proj(b, g.max_tok, sh_w, g.n_embd, g.dtype, wt_sh_up, w.h, w.sup,
                                      sh_aq ? &aq_in : nullptr,
                                      sh_aq ? KtqAq::plane_of({ &wt_fc1, &wt_sh_up }, &wt_sh_up) : 0,
                                      prepe);
        }

        Geom ge = g;
        ge.n_embd = s.latent;
        ge.n_ff_all = s.ff[(size_t)l];
        MoeQKTQ::Wire mw = w.moe;
        mw.h.x = w.lat;
        mw.route = w.h;
        if (sh_w > 0 && g.world >= 2) {
            moe.sh_down_first_lo = 2;
            moe.sh_down_first_hi = 32;
        }
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, /*fold=*/false, /*add_out=*/false));
        /* Prefill fused down + int32 gather into latent (requires int32 gather accumulation for top_k=9). */
        moe.declare_ktqi_down_gather(b);

        /* fc2 writes w.h after sh_up and moe have finished reading w.h. */
        RAD_ARCH_TRY(i8_fc2.declare(b, nm.f("blk.%d.ffn_latent_out_in", l), g.max_tok, s.latent,
                                    w.lat, { &wt_fc2 }));
        op_fc2 = decl_ktq_proj(b, g.max_tok, g.n_embd, s.latent, g.dtype, wt_fc2, w.lat, w.h);

        if (sh_w > 0) {
            op_sh_act = rw(b, RAD_OP(b, "act_mul",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", sh_w),
                                                RAD_STR("act", "relu"), RAD_STR("dtype", g.dtype)),
                                     RAD_NOWEIGHTS),
                           { w.sup, w.sup }, { w.sff });
            RAD_ARCH_TRY(i8_sh_dn.declare(b, nm.f("blk.%d.ffn_down_shexp_in", l), g.max_tok, sh_w,
                                          w.sff, { &wt_sh_dn }));
            if (i8_sh_dn.q8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_sh_dn.q8));
            if (i8_sh_dn.s8) RAD_ARCH_TRY(rad_buf_concurrent(b, i8_sh_dn.s8));
            op_sh_dn = decl_ktq_proj(b, g.max_tok, g.n_embd, sh_w, g.dtype, wt_sh_dn, w.sff,
                                      w.sout);
            op_join = rw(b, RAD_OP(b, "add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_NOWEIGHTS),
                         { w.h, w.sout }, { w.h });
            if (!op_sh_up || !op_sh_act || !op_sh_dn || !op_join) return RAD_E_INVAL;
        }
        op_ar = decl_ar(b, g, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });
        if (!op_norm || !op_fc1 || !op_fc2 || (g.world > 1 && !op_ar) || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    struct SharedSide {
        const LatentMoeKTQ* self = nullptr;
        RadCtx* c = nullptr;
        int64_t T = 0;
        const KtqAq* aqi = nullptr;
        const KtqNtPrep* prepi = nullptr;
        int next = 0;
        void stage(int s) {
            if (s == 0) {
                issue_ktq_proj(c, self->op_sh_up, T, self->wt_sh_up, self->w.h, self->w.sup,
                                (aqi && self->aq_in.planes == 2) ? aqi : nullptr, prepi);
            } else if (s == 1) {
                RAD_ISSUE_N(c, self->op_sh_act, T, brows(self->w.sup, T), brows(self->w.sup, T),
                            brows(self->w.sff, T));
            } else if (s == 2) {
                self->i8_sh_dn.issue(c, T);
                issue_ktq_proj(c, self->op_sh_dn, T, self->wt_sh_dn, self->w.sff, self->w.sout);
            }
        }
        void upto(int k) { while (next <= k && next < 3) stage(next++); }
        void flush() { upto(2); }
        static void at(void* u, int k) { ((SharedSide*)u)->upto(k); }
    };

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer, bool pend_ar = false,
              bool skip_ar = false, bool embed_ar = false) const {
        const int64_t T = batch->n_tok;
        const KtqAq* aqi = nullptr;
        const KtqNtPrep* prepi = nullptr;
        if (embed_ar) {
            RAD_ISSUE_N(c, op_arn_embed, T, brows(w.x, T), RAD_NONE, RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else if (pend && pend_ar && arn_at(T)) {
            RAD_ISSUE_N(c, op_arn, T, brows(w.h, T), brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
            prepi = prep_in.issue_plain(c, T);
        } else {
            aqi = issue_in_norm_prep(c, T, pend, op_add, op_addnorm, op_norm, aq_in, prep_in,
                                     w.x, w.h, w_norm, &prepi);
        }
        i8_in.issue(c, T);
        issue_ktq_proj(c, op_fc1, T, wt_fc1, w.h, w.lat, aqi, prepi);
        if (sh_w > 0) {
            SharedSide sd{ this, c, T, aqi, prepi, 0 };
            const SideOps so{ SharedSide::at, &sd };
            moe.step(c, batch, &so);
            sd.flush();
            i8_fc2.issue(c, T);
            issue_ktq_proj(c, op_fc2, T, wt_fc2, w.lat, w.h);
            RAD_ISSUE_N(c, op_join, T, brows(w.h, T), brows(w.sout, T), brows(w.h, T));
        } else {
            moe.step(c, batch);
            i8_fc2.issue(c, T);
            issue_ktq_proj(c, op_fc2, T, wt_fc2, w.lat, w.h);
        }
        if (!skip_ar) {
            prefetch_beside(c, op_pf, pf_w, prefetch_height(batch));
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        }
        if (!defer && !skip_ar) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

struct Layer {
    Kind kind = kMamba;
    MambaKTQ mamba{};
    AttnNoPeKTQ attn{};
    LatentMoeKTQ moe{};
    HcProject proj{};
};

struct Model {
    Names nm{};
    Geom g{};
    Shape s{};
    std::vector<Layer> layers;

    rad_kvgroup kv_attn = 0, kv_state = 0, kv_conv = 0;
    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0, b_logits_span = 0, b_proj_on = 0;
    KtqAqBuf aq{};
    KtqNtPrepBuf nt_prep{};

    MambaKTQ::Wire mw{};
    AttnNoPeKTQ::Wire aw{};
    LatentMoeKTQ::Wire ew{};
    using MoeClassKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;
    static MoeClassKey moe_class_key(const MoeQKTQ::Config& c, int64_t T) {
        const int64_t custom_rows = (c.rows > 0 && c.rows != T) ? c.rows : 0;
        return { c.n_expert_all, c.n_expert, c.n_ff_exp, c.top_k, custom_rows };
    }
    std::map<MoeClassKey, MoeQKTQ::Wire> classes;

    rad_weight w_tok = 0, w_out_norm = 0;
    const char* bb_pre = "language_model.backbone";
    const char* head_ckpt = "language_model.lm_head.weight";
    KtqDenseWeight wt_head{};
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_final_addnorm = 0,
           op_final_arn = 0, op_final_add = 0, op_gather = 0, op_logits = 0,
           op_logits_span = 0, op_logits_gather = 0;
    int64_t head_span_rows = 0;
    bool defer_add = false;
    bool embed_ar_fused = false;

    Radio radio{};
    MediaRows media{};

    enum { MAX_TAPS = 8 };
    int n_taps = 0;
    int tap_layer[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op op_tap = 0;
    bool have_df = false;
    rad_kvgroup kv_draft = 0;
    Dflash2 df{};
    Dflash2::Wire dfw{};
    LiliCorrKTQ lili{};
    LiliCorrKTQ::Wire lw{};
};

static std::unique_ptr<Model> g_models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> g_probe_model;

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.n_layer = meta->n_layers;
    s.heads = nh_geti(meta, "mamba_num_heads", 0);
    s.head_dim = nh_geti(meta, "mamba_head_dim", 0);
    s.state = nh_geti(meta, "ssm_state_size", 0);
    s.groups = nh_geti(meta, "n_groups", 0);
    s.conv = nh_geti(meta, "conv_kernel", 0);
    s.latent = nh_geti(meta, "moe_latent_size", 0);
    s.ff_shared = nh_geti(meta, "moe_shared_expert_intermediate_size", 0) *
                  nh_geti(meta, "n_shared_experts", 0);
    s.route_scale = nh_getf(meta, "routed_scaling_factor", 0.0);

    bool kinds_ok = true;
    for_each_token(nh_gets(meta, "layers_block_type", ""), [&](const char* t, size_t n) {
        const std::string k(t, n);
        if (k == "mamba") s.kind.push_back(kMamba);
        else if (k == "moe") s.kind.push_back(kMoe);
        else if (k == "attention") s.kind.push_back(kAttn);
        else kinds_ok = false;
        return true;
    });
    if (s.n_layer <= 0) {
        fprintf(stderr, "radiance: nemotronh_ktq: requires positive n_layers (got %lld)\n",
                (long long)s.n_layer);
        return RAD_E_UNSUPPORTED;
    }
    s.experts.assign((size_t)s.n_layer, 0);
    s.ff.assign((size_t)s.n_layer, 0);
    s.top_k.assign((size_t)s.n_layer, 0);
    bool moe_ok = true;
    for (int64_t l = 0; l < (int64_t)s.kind.size() && l < s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        char key[96];
        auto per = [&](const char* field, const char* global) {
            std::snprintf(key, sizeof key, "block_configs.%lld.%s", (long long)l, field);
            return nh_geti(meta, key, nh_geti(meta, global, 0));
        };
        s.experts[(size_t)l] = per("n_routed_experts", "n_routed_experts");
        s.ff[(size_t)l] = per("moe_intermediate_size", "moe_intermediate_size");
        s.top_k[(size_t)l] = per("num_experts_per_tok", "num_experts_per_tok");
        moe_ok = moe_ok && s.experts[(size_t)l] > 0 && s.ff[(size_t)l] > 0 &&
                 s.top_k[(size_t)l] > 0 && s.top_k[(size_t)l] <= s.experts[(size_t)l] &&
                 s.experts[(size_t)l] <= 512 && s.ff[(size_t)l] % RAD_SCALE_GROUP == 0;
    }

    bool unclamped = true;
    {
        std::vector<double> lim;
        for_each_token(nh_gets(meta, "time_step_limit", ""), [&](const char* t, size_t) {
            lim.push_back(std::strtod(t, nullptr));
            return true;
        });
        unclamped = lim.empty() || (lim.size() == 2 && lim[0] <= 0 && std::isinf(lim[1]));
    }
    const char* act = nh_gets(meta, "mlp_hidden_act", nh_gets(meta, "hidden_act", ""));
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a block type per layer (mamba, moe, attention)",
          kinds_ok && (int64_t)s.kind.size() == s.n_layer },
        { "Mamba-2 heads of 64 in groups that divide them",
          s.head_dim == 64 && s.heads > 0 && s.groups > 0 && s.heads % s.groups == 0 },
        { "a Mamba-2 inner width of exact 1024-wide norm groups",
          s.head_dim == 64 && s.heads > 0 && s.groups > 0 &&
              s.groups <= INT64_MAX / MambaKTQ::kNormGroup &&
              (s.heads * s.head_dim) == s.groups * MambaKTQ::kNormGroup },
        { "a state of 128", s.state == 128 },
        { "a 4-tap convolution with bias", s.conv == 4 && nh_geti(meta, "use_conv_bias", 0) != 0 },
        { "no in_proj or out_proj bias",
          nh_geti(meta, "mamba_proj_bias", 0) == 0 && nh_geti(meta, "use_bias", 0) == 0 },
        { "an unclamped dt (time_step_limit (0, inf))", unclamped },
        { "a SiLU Mamba activation",
          !std::strcmp(nh_gets(meta, "mamba_hidden_act", "silu"), "silu") },
        { "relu2 experts", !std::strcmp(act, "relu2") },
        { "routed layers with experts, width and top-k", moe_ok },
        { "a latent of whole 128-column blocks",
          s.latent > 0 && s.latent % RAD_SCALE_GROUP == 0 },
        { "one shared expert of whole 128-column blocks",
          nh_geti(meta, "n_shared_experts", 0) == 1 && s.ff_shared >= 0 &&
          s.ff_shared % RAD_SCALE_GROUP == 0 },
        { "sigmoid scoring",
          !std::strcmp(nh_gets(meta, "scoring_func", ""), "sigmoid") },
        { "ungrouped routing", nh_geti(meta, "n_group", 1) == 1 && nh_geti(meta, "topk_group", 1) == 1 },
        { "a positive routed_scaling_factor", s.route_scale > 0 },
        { "no attention or MLP bias",
          nh_geti(meta, "attention_bias", 0) == 0 && nh_geti(meta, "mlp_bias", 0) == 0 },
        { "no MTP layers", nh_geti(meta, "num_nextn_predict_layers", 0) == 0 },
        { "a residual stream in the activation dtype", nh_geti(meta, "residual_in_fp32", 0) == 0 },
        { "untied embeddings", nh_geti(meta, "tie_word_embeddings", 0) == 0 },
    };
    for (const auto& n : need) {
        if (!n.ok) {
            fprintf(stderr, "radiance: nemotronh_ktq: requires %s\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

static int declare_lilicorr(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                            Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "LiLiCorr", /*kv_repl_ok=*/true));

    auto dc_i = [&](const char* k, long long d) {
        char key[160];
        std::snprintf(key, sizeof key, "draft.dflash_config.%s", k);
        return rad_meta_geti(meta, key, d);
    };
    auto dc_f = [&](const char* k, double d) {
        char key[160];
        std::snprintf(key, sizeof key, "draft.dflash_config.%s", k);
        return rad_meta_getf(meta, key, d);
    };
    const long long trained = rad_meta_geti(meta, "draft.block_size", dc_i("block_size", 0));
    Dflash2::Config dc{};
    dc.lili     = 1;
    dc.prefetch = (dg.world > 1 && !ctx->weight_prefetch_off) ? kPrefetchBytes : 0;
    dc.n_taps   = m.n_taps;
    dc.block  = ctx->max_spec + 1;
    dc.taps   = dc_i("conv_kernel_size", 2);
    dc.group  = dc_i("conv_group_size", 16);
    dc.causal = dc_i("causal", 0) ? 1 : 0;
    if (dc_i("use_swa", 0))
        dc.window = dc_i("swa_window_size", rad_meta_geti(meta, "draft.sliding_window", 0));
    if (trained <= 1 || dc.block != trained) {
        fprintf(stderr, "radiance: nemotronh_ktq: LiLiCorr trained at block_size %lld (%lld "
                        "drafts), requested %d\n", trained, trained - 1, ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (!dc_i("lilicorr_enabled", 0) || !rad_meta_geti(meta, "draft.attention_sink_bias",
                                                         dc_i("attention_sink_bias", 0))) {
        fprintf(stderr, "radiance: nemotronh_ktq: draft dflash_config lacks lilicorr_enabled or "
                        "attention_sink_bias\n");
        return RAD_E_UNSUPPORTED;
    }
    const double escale = dc_f("input_embedding_scale", 1.0);
    if (escale != 1.0) {
        fprintf(stderr, "radiance: nemotronh_ktq: LiLiCorr input_embedding_scale %g is "
                        "unsupported\n", escale);
        return RAD_E_UNSUPPORTED;
    }
    LiliCorrKTQ::Config lc{};
    lc.steps   = dc.steps();
    lc.k       = dc_i("lilicorr_candidate_topk", 8);
    lc.hs      = dc_i("lilicorr_hidden_size", 1024);
    lc.n_head  = dc_i("lilicorr_num_heads", 8);
    lc.n_layer = dc_i("lilicorr_num_layers", 2);
    lc.mlp     = (int64_t)std::llround((double)lc.hs * dc_f("lilicorr_mlp_ratio", 2.0));
    lc.fdim    = dc_i("lilicorr_factor_dim", 1024);
    lc.eps     = dg.eps;
    lc.vec_eps = dc_f("lilicorr_vector_eps", 1e-4);
    lc.scale   = dc_f("lilicorr_logit_scale", 8.0);
    if (lc.k < 2 || lc.k > 64 || (lc.k & (lc.k - 1)) || lc.steps * lc.k > 64 ||
        lc.n_layer < 1 || lc.n_layer > LiliCorrKTQ::MAX_LAYERS ||
        lc.n_head <= 0 || lc.hs <= 0 || lc.mlp <= 0 || lc.fdim <= 0 ||
        lc.hs % lc.n_head || lc.hs / lc.n_head > 128) {
        fprintf(stderr, "radiance: nemotronh_ktq: LiLiCorr lattice (%lld x %lld, %lld heads / "
                        "%lld) is outside lili_attn bounds\n",
                (long long)lc.steps, (long long)lc.k, (long long)lc.n_head, (long long)lc.hs);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &m.kv_draft));

    const int64_t qd = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr = dg.max_seqs * dc.steps();
    const int64_t lr = sr * lc.k;
    const int64_t E = dg.n_embd;
    const uint32_t A = dg.act_dtype;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),    A, { dg.max_tok, E }, RAD_BUF_PERSIST);
    dw.ck      = decl_b(b, nm.f("df_ck"),   A, { dg.max_tok, kvd });
    dw.cv      = decl_b(b, nm.f("df_cv"),   A, { dg.max_tok, kvd });
    dw.x       = decl_b(b, nm.f("df_x"),    A, { qr, E });
    dw.h       = decl_b(b, nm.f("df_h"),    A, { qr, E });
    dw.h2      = decl_b(b, nm.f("df_h2"),   A, { qr, E });
    dw.coef    = decl_b(b, nm.f("df_coef"), A, { qr, dc.coef_dim(E) });
    dw.q       = decl_b(b, nm.f("df_q"),    A, { qr, qd });
    dw.k       = decl_b(b, nm.f("df_k"),    A, { qr, kvd });
    dw.v       = decl_b(b, nm.f("df_v"),    A, { qr, kvd });
    dw.attn    = decl_b(b, nm.f("df_attn"), A, { qr, qd });
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), A, { qr, 2 * dg.n_ff });
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  A, { qr, dg.n_ff });
    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * E) % dqg || E % dqg || qd % dqg || dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: nemotronh_ktq: rotated int8 LiLiCorr requires widths aligned "
                        "to %lld\n", (long long)dqg);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq    = decl_b(b, nm.f("df_srcq"), dqt,     { dg.max_tok, dc.n_taps * E });
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32, { dg.max_tok, dqs(dc.n_taps * E) });
    dw.cq      = decl_b(b, nm.f("df_cq"),   dqt,     { dg.max_tok, E });
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32, { dg.max_tok, dqs(E) });
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  dqt,     { qr, E });
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32, { qr, dqs(E) });
    dw.atq     = decl_b(b, nm.f("df_atq"),  dqt,     { qr, qd });
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32, { qr, dqs(qd) });
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  dqt,     { qr, dg.n_ff });
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32, { qr, dqs(dg.n_ff) });
    dw.sel_h   = decl_b(b, nm.f("df_selh"), A,       { sr, E });
    dw.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, { dg.max_seqs, dc.steps() });
    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.tokens)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.w_tok, "draft",
                              nm.ckpt("%s", m.head_ckpt), dw));

    const bool head_repl = m.wt_head.replicated && dg.world > 1;
    const bool head_span = head_repl && sr <= KTQI_SPAN_MAX_ROWS && m.wt_head.is_ktqi &&
                           dg.n_vocab_all % (128 * dg.world) == 0 &&
                           dg.n_vocab == dg.n_vocab_all / dg.world;
    const int64_t head_vocab = (head_repl && !head_span) ? dg.n_vocab_all : dg.n_vocab;
    const int64_t sw = 2 + 2 * LiliCorrKTQ::row_k(lc.k);

    LiliCorrKTQ::Wire& lw = m.lw;
    lw.sel_h  = dw.sel_h;
    lw.c      = dw.c;
    lw.tokens = dw.tokens;
    lw.logits = decl_b(b, nm.f("lili_logits"), RAD_F32, { sr, head_vocab });
    lw.stats  = decl_b(b, nm.f("lili_stats"),  RAD_F32, { sr, sw });
    if ((!head_repl || head_span) && dg.world > 1)
        lw.sgath = decl_b(b, nm.f("lili_sgath"), RAD_F32, { sr, (int64_t)dg.world * sw });
    lw.pas    = decl_b(b, nm.f("lili_pas"),   A,       { sr, lc.hs });
    lw.cand   = decl_b(b, nm.f("lili_cand"),  RAD_I32, { lr });
    lw.feat   = decl_b(b, nm.f("lili_feat"),  A,       { lr, lc.hs });
    lw.hh     = decl_b(b, nm.f("lili_hh"),    A,       { lr, lc.hs });
    lw.emb    = decl_b(b, nm.f("lili_emb"),   A,       { lr, E });
    lw.y      = decl_b(b, nm.f("lili_y"),     A,       { lr, lc.hs });
    lw.qkv    = decl_b(b, nm.f("lili_qkv"),   A,       { lr, 3 * lc.hs });
    lw.att    = decl_b(b, nm.f("lili_att"),   A,       { lr, lc.hs });
    lw.up     = decl_b(b, nm.f("lili_up"),    A,       { lr, lc.mlp });
    lw.ups    = decl_b(b, nm.f("lili_ups"),   A,       { lr, lc.mlp });
    lw.cat    = decl_b(b, nm.f("lili_cat"),   A,       { lr, 3 * lc.hs });
    lw.fh     = decl_b(b, nm.f("lili_fh"),    A,       { lr, lc.hs });
    lw.fhs    = decl_b(b, nm.f("lili_fhs"),   A,       { lr, lc.hs });
    lw.edges  = decl_b(b, nm.f("lili_edges"), A,       { lr, 2 * lc.fdim });
    lw.anc    = decl_b(b, nm.f("lili_anc"),   A,       { dg.max_seqs, E });
    lw.ast    = decl_b(b, nm.f("lili_ast"),   A,       { dg.max_seqs, lc.hs });
    lw.an     = decl_b(b, nm.f("lili_an"),    A,       { dg.max_seqs, lc.hs });
    lw.aout   = decl_b(b, nm.f("lili_aout"),  A,       { dg.max_seqs, lc.fdim });
    if (!lw.logits || !lw.stats || (!head_repl && dg.world > 1 && !lw.sgath) || !lw.pas ||
        !lw.cand || !lw.feat || !lw.hh || !lw.emb || !lw.y || !lw.qkv || !lw.att || !lw.up ||
        !lw.ups || !lw.cat || !lw.fh || !lw.fhs || !lw.edges || !lw.anc || !lw.ast || !lw.an ||
        !lw.aout)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(m.lili.declare(b, nm, dg, lc, &m.wt_head, m.w_tok, "draft", lw));
    m.have_df = true;

    RadDrafterDecl drf{};
    drf.name           = "lilicorr";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(
        meta, "draft.dflash_config.mask_token_id", rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: nemotronh_ktq: LiLiCorr checkpoint lacks mask_token_id\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    rad_note(b, "LiLiCorr drafter: %lld layers at %d..%d, %lld heads / %lld kv%s x %lld, "
                "ffn %lld, %s window %lld, %d taps; %lld x %lld lattice proposes %lld tokens",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv,
             dg.world > dg.n_head_kv_all ? " (replicated)" : "", (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             m.n_taps, (long long)lc.steps, (long long)lc.k, (long long)dc.steps());
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    *out = RadArchProbe{};
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->control_vector_ok = 1;
    out->ckpt_snap_ok = 1;
    out->ar_slots_bounded = 1;
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (da && std::strstr(da, "LiLiCorr")) {
        const long long bs = rad_meta_geti(
            meta, "draft.block_size", rad_meta_geti(meta, "draft.dflash_config.block_size", 8));
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;
    }
    if (Radio::present(meta)) {
        const double r = rad_meta_getf(meta, "downsample_ratio", 0.0);
        const double inv = r > 0.0 ? 1.0 / r : 0.0;
        const int64_t mg = (std::isfinite(inv) && inv > 0.0 && inv <= 4294967296.0)
            ? (int64_t)std::llround(inv)
            : 0;
        if (mg > 0 && mg <= INT64_MAX / mg) out->enc_merge = mg * mg;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;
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

    KtqActScope act_scope(meta, "nemotronh_ktq");
    Model& m = *holder;
    Geom& g = m.g;
    Shape& s = m.s;
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;

    RAD_ARCH_TRY(read_shape(meta, s));
    const KtqKernelOpts kopts = ktq_kernel_opts_build(
        b, "nemotronh_ktq", (int)s.n_layer,
        { "blk.%d.ssm_in_z.weight", "blk.%d.ssm_in_xbc.weight", "blk.%d.ssm_out.weight",
          "blk.%d.attn_q.weight", "blk.%d.attn_k.weight", "blk.%d.attn_v.weight",
          "blk.%d.attn_output.weight", "blk.%d.ffn_latent_in.weight",
          "blk.%d.ffn_latent_out.weight", "blk.%d.ffn_up_shexp.weight",
          "blk.%d.ffn_down_shexp.weight" },
        [&](const char* pattern, int l) { return nm.f(pattern, l); },
        !ctx->shape_probe && ctx->rank == 0);
    KtqKernelOptsScope kopts_scope(&kopts);
    const int world = ctx->world_size ? ctx->world_size : 1;
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: nemotronh_ktq: --tp %d is unsupported; supports 1, 2 or 4 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if (s.heads % world || s.groups % world ||
        ((s.heads / world) * s.head_dim) % MambaKTQ::kNormGroup) {
        fprintf(stderr, "radiance: nemotronh_ktq: %lld Mamba heads in %lld groups do not split "
                        "over %d ranks in whole %lld-wide norm groups\n",
                (long long)s.heads, (long long)s.groups, world,
                (long long)MambaKTQ::kNormGroup);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 31) {
        fprintf(stderr, "radiance: nemotronh_ktq: Mamba-2 verify stores at most 32 anchor "
                        "states; --num-speculative-tokens is at most 31\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    if (g.n_embd % 128 != 0 || s.latent % 128 != 0 || g.q_dim() % 128 != 0 ||
        g.kv_dim() % 128 != 0) {
        fprintf(stderr, "radiance: nemotronh_ktq: n_embd %lld, latent %lld, q_dim %lld, "
                        "kv_dim %lld must be multiples of 128\n",
                (long long)g.n_embd, (long long)s.latent, (long long)g.q_dim(),
                (long long)g.kv_dim());
        return RAD_E_SHAPE;
    }

    {
        RadEncoding enc{};
        bool is_puzzle = false;
        if (map_copy(b, nm.f("probe.omni_root"),
                     nm.ckpt("language_model.backbone.embeddings.weight")) == RAD_OK &&
            weight_enc(b, nm.f("probe.omni_root"), &enc)) {
            is_puzzle = false;
        } else if (map_copy(b, nm.f("probe.puzzle_root"),
                            nm.ckpt("backbone.embeddings.weight")) == RAD_OK &&
                   weight_enc(b, nm.f("probe.puzzle_root"), &enc)) {
            is_puzzle = true;
        } else {
            const char* mt = rad_meta_gets(meta, "model_type", "");
            is_puzzle = mt && std::strcmp(mt, "nemotron_h_puzzle") == 0;
        }
        m.bb_pre = is_puzzle ? "backbone" : "language_model.backbone";
        m.head_ckpt = is_puzzle ? "lm_head.weight" : "language_model.lm_head.weight";
    }

    /* Probe routed MoE encodings across all kMoe layers; refuse non-KTQ experts. */
    std::vector<MoeQKTQ::Src> msrc((size_t)s.n_layer);
    const bool span_step = ctx->span_pass_step != 0;
    const int64_t moe_rows = span_step ? g.max_tok : std::min<int64_t>(g.max_tok, 2048);
    const bool whole_env = experts_whole_env();
    const bool have_mod4 =
        rad_op_declared(b, "moe_ktq_up_mod4") && rad_op_declared(b, KTQI_OP_MOE_DN4);
    for (int l = 0; l < (int)s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const char* mx = nm.ckpt("%s.layers.%d.mixer", m.bb_pre, l);
        MoeQKTQ::Src& ms = msrc[(size_t)l];
        MoeQKTQ::Config& c = ms.cfg;
        const int64_t ne_all = s.experts[(size_t)l], ff = s.ff[(size_t)l];
        const bool tier_ok = !whole_env && !ctx->expert_file_tier;
        const bool shard_w = world > 1 && ff % (world * 128) == 0 && tier_ok;
        const bool shard_mod4 = !shard_w && world == 4 && ff >= world * 128 && ff % 128 == 0 &&
                                ne_all >= 4 && ne_all % 4 == 0 && tier_ok && have_mod4;
        if (shard_w) {
            const int64_t ne_local = ne_all;
            if (ne_local < 2 || ne_local % 2 != 0) {
                fprintf(stderr, "radiance: nemotronh_ktq: layer %d holds %lld local experts; "
                                "requires an even count >= 2 for parity tables\n",
                        l, (long long)ne_local);
                return RAD_E_UNSUPPORTED;
            }
            c.n_expert = ne_local;
            c.n_expert_all = ne_all;
            c.expert_base = 0;
            c.probed_expert = 0;
            c.n_ff_exp = ff / world;
            c.n_ff_exp_full = ff;
        } else if (shard_mod4) {
            const int64_t eb = ff / RAD_SCALE_GROUP;
            int64_t widest = 0;
            for (int q = 0; q < 4; ++q) {
                int64_t lo = 0, hi = 0;
                slice_of(eb, world, g.rank, q, &lo, &hi);
                c.ff_lo4[q] = lo * RAD_SCALE_GROUP;
                c.ff_hi4[q] = hi * RAD_SCALE_GROUP;
                widest = std::max(widest, c.ff_hi4[q] - c.ff_lo4[q]);
            }
            c.n_expert = ne_all;
            c.n_expert_all = ne_all;
            c.expert_base = 0;
            c.probed_expert = 0;
            c.n_ff_exp = widest;
            c.n_ff_exp_full = ff;
        } else {
            if (ne_all % world != 0) {
                fprintf(stderr, "radiance: nemotronh_ktq: layer %d has %lld experts, not "
                                "divisible by world %d\n", l, (long long)ne_all, world);
                return RAD_E_UNSUPPORTED;
            }
            const int64_t ne_local = ne_all / world;
            if (ne_local < 2 || ne_local % 2 != 0) {
                fprintf(stderr, "radiance: nemotronh_ktq: layer %d holds %lld local experts; "
                                "requires an even count >= 2 for parity tables\n",
                        l, (long long)ne_local);
                return RAD_E_UNSUPPORTED;
            }
            if (ff % 128 != 0) {
                fprintf(stderr, "radiance: nemotronh_ktq: layer %d moe_intermediate_size %lld "
                                "is not a multiple of 128\n", l, (long long)ff);
                return RAD_E_SHAPE;
            }
            c.n_expert = ne_local;
            c.n_expert_all = ne_all;
            c.expert_base = (int64_t)g.rank * ne_local;
            c.probed_expert = c.expert_base;
            c.n_ff_exp = ff;
            c.n_ff_exp_full = ff;
        }
        c.top_k = s.top_k[(size_t)l];
        c.sigmoid_router = 1;
        c.router_fuse = 1;
        c.route_scale = s.route_scale;
        c.norm_topk = nh_geti(meta, "norm_topk_prob", 1) != 0;
        c.ungated = 1;
        c.router_k = g.n_embd;
        c.no_reduce = 1;
        c.rows = moe_rows;
        ms.router = nm.ckpt("%s.gate.weight", mx);
        ms.router_bias = nm.ckpt("%s.gate.e_score_correction_bias", mx);
        ms.experts = nm.ckpt("%s.experts", mx);
        RAD_ARCH_TRY(MoeQKTQ::probe(b, nm, l, ms, &c));
        if (c.expert_bf16 || !c.expert_ktqi) {
            fprintf(stderr, "radiance: nemotronh_ktq: layer %d experts are not KTQ ktqi "
                            "records\n", l);
            return RAD_E_UNSUPPORTED;
        }
    }

    /* Probe shared-expert encodings first so IQ8R (group 256) and W8hForm::Trellis (256-col
     * align) slice ff_shared in sg-column units across TP2 and TP4. */
    int64_t sg = RAD_SCALE_GROUP;
    const bool sh_mapped = s.ff_shared > 0;
    if (sh_mapped) {
        for (int l = 0; l < (int)s.n_layer; ++l) {
            if (s.kind[(size_t)l] != kMoe) continue;
            const char* mx = nm.ckpt("%s.layers.%d.mixer", m.bb_pre, l);
            const char* up = nm.f("blk.%d.ffn_up_shexp.weight", l);
            const char* dn = nm.f("blk.%d.ffn_down_shexp.weight", l);
            RAD_ARCH_TRY(map_copy(b, up, nm.ckpt("%s.shared_experts.up_proj.weight", mx)));
            RAD_ARCH_TRY(map_copy(b, dn, nm.ckpt("%s.shared_experts.down_proj.weight", mx)));
            RadEncoding eu{}, ed{};
            if (rad_weight_encoding(b, up, &eu, nullptr, nullptr) == RAD_OK && ktq_i8_encoding(eu))
                sg = ktq_i8_lcm(sg, ktq_i8_row_align(eu));
            if (rad_weight_encoding(b, dn, &ed, nullptr, nullptr) == RAD_OK && ktq_i8_encoding(ed))
                sg = ktq_i8_lcm(sg, ktq_i8_col_align(ed));
        }
        if (s.ff_shared % sg) {
            fprintf(stderr, "radiance: nemotronh_ktq: shared expert %lld columns are not "
                            "multiples of %lld\n", (long long)s.ff_shared, (long long)sg);
            return RAD_E_SHAPE;
        }
    }
    int64_t sh_lo = 0, sh_hi = 0, sh_w = s.ff_shared / world;
    if (s.ff_shared > 0) {
        const int64_t sb = s.ff_shared / sg;
        if (sb % world) {
            slice_of(sb, world, g.rank, 0, &sh_lo, &sh_hi);
            sh_lo *= sg;
            sh_hi *= sg;
            sh_w = sh_hi - sh_lo;
        }
    }
    const int64_t sh_tot = sh_hi > 0 ? s.ff_shared : 0;

    /* Shared activation buffers, AQ, and nt_prep scratch. */
    const int64_t T = g.max_tok, E = g.n_embd;
    const int64_t H = s.heads / world, W = H * s.head_dim, GN = (s.groups / world) * s.state;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shp) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shp);
    };

    m.b_x = bf("residual", { T, E });
    m.b_h = bf("normed", { T, E });
    m.b_hout = bf("logit_input", { g.max_logit_rows, E });
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf b_row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);

    m.aq.name = nm.f("aq");
    m.aq.rows = T;
    m.aq.width = ktq_aq_row_width({ { E, 3 } });
    m.aq.name_xb = nm.f("aq_xb");
    m.aq.rows_xb = std::min<int64_t>(T, KTQI_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb = ktq_aq_xb_row_width({ { E, 3 } });
    m.aq.name_f16 = nm.f("aq_f16");
    m.aq.rows_f16 = std::min<int64_t>(T, (int64_t)(KTQI_AQ_MIN_ROWS - 1));
    m.aq.width_f16 = ktq_aq_f16_row_width({ { E, 3 } });
    m.aq.allow_f16_weights = true;
    m.nt_prep.name = nm.f("nt_prep");
    m.nt_prep.rows = T;
    m.nt_prep.width = ktq_nt_prep_row_width({ { E, 3 } });

    m.mw.x = m.b_x;
    m.mw.h = m.b_h;
    m.mw.z = bf("ssm_z", { T, W });
    m.mw.xbc = bf("ssm_xbc", { T, W + 2 * GN });
    m.mw.conv = bf("ssm_conv", { T, W + 2 * GN });
    m.mw.dt = bf("ssm_dt", { T, H });
    m.mw.y = bf("ssm_y", { T, W });
    m.mw.core_out = bf("ssm_out", { T, W });
    m.mw.aq = &m.aq;
    m.mw.nt_prep = &m.nt_prep;

    m.aw.x = m.b_x;
    m.aw.h = m.b_h;
    m.aw.q = bf("attn_q", { T, g.q_dim() });
    m.aw.k = bf("attn_k", { T, g.kv_dim() });
    m.aw.v = bf("attn_v", { T, g.kv_dim() });
    m.aw.attn = bf("attn_out", { T, g.q_dim() });
    m.aw.aq = &m.aq;
    m.aw.nt_prep = &m.nt_prep;

    m.ew.x = m.b_x;
    m.ew.h = m.b_h;
    m.ew.lat = bf("latent", { T, s.latent });
    m.ew.aq = &m.aq;
    m.ew.nt_prep = &m.nt_prep;
    if (sh_w > 0) {
        m.ew.sup = bf("shared_up", { T, sh_w });
        m.ew.sff = bf("shared_ff", { T, sh_w });
        m.ew.sout = bf("shared_out", { T, E });
    }
    if (!m.b_x || !m.b_h || !m.b_hout || !m.mw.z || !m.mw.xbc || !m.mw.conv || !m.mw.dt ||
        !m.mw.y || !m.mw.core_out || !m.aw.q || !m.aw.k || !m.aw.v || !m.aw.attn || !m.ew.lat ||
        (sh_w > 0 && (!m.ew.sup || !m.ew.sff || !m.ew.sout)))
        return RAD_E_INVAL;
    if (sh_w > 0) {
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.ew.sup));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.ew.sff));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.ew.sout));
    }

    for (int64_t l = 0; l < s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const MoeQKTQ::Config& c = msrc[(size_t)l].cfg;
        const auto key = Model::moe_class_key(c, T);
        if (m.classes.count(key)) continue;
        const int64_t F = c.n_ff_exp, k = c.top_k, rows = c.rows;
        char tag[64];
        std::snprintf(tag, sizeof tag, "e%lldn%lldf%lldk%lld", (long long)c.n_expert_all,
                      (long long)c.n_expert, (long long)F, (long long)k);
        MoeQKTQ::Wire w{};
        w.logits = decl_b(b, nm.f("%s.router_logits", tag), RAD_F32, { T, c.n_expert_all });
        w.ids    = decl_b(b, nm.f("%s.expert_ids", tag), RAD_I32, { T, k });
        w.ew     = decl_b(b, nm.f("%s.expert_weights", tag), RAD_F32, { T, k });
        w.eoff   = decl_b(b, nm.f("%s.expert_offsets", tag), RAD_I32, { c.n_expert + 1 });
        w.ecnt   = decl_b(b, nm.f("%s.expert_counts", tag), RAD_I32, { c.n_expert },
                          RAD_BUF_PERSIST);
        w.sorted = decl_b(b, nm.f("%s.expert_sorted", tag), RAD_I32, { rows * k });
        w.inv    = decl_b(b, nm.f("%s.expert_inv", tag), RAD_I32, { rows * k });
        w.edn    = decl_b(b, nm.f("%s.expert_down", tag), RAD_BF16, { rows * k, s.latent });
        if (!w.logits || !w.ids || !w.ew || !w.eoff || !w.ecnt || !w.sorted || !w.inv || !w.edn)
            return RAD_E_INVAL;
        m.classes[key] = w;
    }

    /* KV cache groups. */
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL;
        d.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        if (d.dtype == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
        d.n_head_kv = g.n_head_kv;
        d.head_dim = g.head_dim;
        m.kv_attn = rad_decl_kv_group(b, nm.f("kv_attn"), &d);
        g.kv_dtype = rad_dtype_name(d.dtype);
        d = {};
        d.kind = RAD_KV_LINEAR;
        d.dtype = RAD_F32;
        d.n_head_kv = s.heads / world;
        d.state_dim[0] = s.head_dim;
        d.state_dim[1] = s.state;
        m.kv_state = rad_decl_kv_group(b, nm.f("kv_ssm"), &d);
        d = {};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = (s.heads * s.head_dim + 2 * s.groups * s.state) / world;
        d.conv_width = s.conv;
        m.kv_conv = rad_decl_kv_group(b, nm.f("kv_ssm_conv"), &d);
        if (!m.kv_attn || !m.kv_state || !m.kv_conv) return RAD_E_INVAL;
    }

    /* Vocabulary edges: token_embd stays BF16; output.weight accepts BF16 or ktqi (natural/R16). */
    const char* alt_bb = std::strcmp(m.bb_pre, "backbone") == 0 ? "language_model.backbone"
                                                                : "backbone";
    const char* alt_hd = std::strcmp(m.head_ckpt, "lm_head.weight") == 0
                             ? "language_model.lm_head.weight"
                             : "lm_head.weight";
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("token_embd.weight"),
                              nm.ckpt("%s.embeddings.weight", m.bb_pre),
                              nm.ckpt("%s.embeddings.weight", alt_bb)));
    RAD_ARCH_TRY(check_not_ktqi(b, nm.f("token_embd.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("%s", m.head_ckpt),
                              nm.ckpt("%s", alt_hd)));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output_norm.weight"),
                              nm.ckpt("%s.norm_f.weight", m.bb_pre),
                              nm.ckpt("%s.norm_f.weight", alt_bb)));

    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, E },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { E }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    if (!m.w_tok || !m.w_out_norm) return RAD_E_INVAL;

    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("output.weight"), g.n_vocab, E, RAD_SHARD_ROW,
                                  grp_model(), 0, nullptr, &m.wt_head, world));
    if (m.wt_head.is_i8) {
        fprintf(stderr, "radiance: nemotronh_ktq: output.weight is an int8 weight; only trunk "
                        "linears take int8 records (the head writes f32 logits)\n");
        return RAD_E_FORMAT;
    }
    const int64_t head_vocab = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, head_vocab });
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_x });
    m.op_embed_ar = decl_ar(b, g, m.b_x, /*exact=*/true);
    if (!m.op_embed || (world > 1 && !m.op_embed_ar)) return RAD_E_INVAL;

    /* Vision tower (BF16 C-RADIO v4-H) with clean text-only fallback if weights are absent. */
    RAD_ARCH_TRY(m.radio.declare(b, meta, ctx, nm, E, (int)s.n_layer + 64));
    if (m.radio.on) RAD_ARCH_TRY(m.media.declare(b, T, E, m.b_x));

    /* Drafter anchor taps when speculating with LiLiCorr (skip when --spec-ngram sets draft_head_off). */
    if (rad_ctx_draft_head(ctx)) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        if (da && std::strstr(da, "LiLiCorr")) {
            if (ctx->draft_coupling != 0) {
                fprintf(stderr, "radiance: nemotronh_ktq: --draft-coupling on is unsupported; "
                                "LiLiCorr lattice correlator has no coupled walk in stock "
                                "Radiance\n");
                return RAD_E_UNSUPPORTED;
            }
            const char* tids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids",
                                             rad_meta_gets(meta, "draft.target_layer_ids", nullptr));
            m.n_taps = parse_layer_ids(tids, s.n_layer, m.tap_layer, Model::MAX_TAPS);
            if (m.n_taps <= 0) {
                fprintf(stderr, "radiance: nemotronh_ktq: LiLiCorr drafter names no valid "
                                "target_layer_ids\n");
                return RAD_E_UNSUPPORTED;
            }
            m.b_dfsrc = decl_b(b, nm.f("dflash_src"), RAD_BF16, { T, (int64_t)m.n_taps * E });
            m.op_tap = cast_op(b, T, E, "bf16", "bf16", m.b_x, m.b_dfsrc);
            if (!m.b_dfsrc || !m.op_tap) return RAD_E_INVAL;
        }
    }

    m.defer_add = ktq_fuse_on(KTQ_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");
    auto is_tapped = [&](int l) -> bool {
        for (int t = 0; t < m.n_taps; ++t)
            if (m.tap_layer[t] == l) return true;
        return false;
    };
    auto is_steered = [&](int l) -> bool {
        return m.b_proj_on && l < g.n_layer && HcProject::layer_active(ctx->cvec, l);
    };

    m.layers.resize((size_t)s.n_layer);
    MoeQKTQ* prev_moe = nullptr;
    for (int l = 0; l < (int)s.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.kind = s.kind[(size_t)l];
        const bool prev_ok = l > 0 && !is_tapped(l - 1) && !is_steered(l - 1);
        const bool want_arn = m.defer_add && prev_ok;
        const bool want_arn_embed = l == 0 && m.op_embed_ar != 0;
        const char* pre = nm.ckpt("%s.layers.%d", m.bb_pre, l);
        const char* mx = nm.ckpt("%s.mixer", pre);
        if (lay.kind == kMamba) {
            RAD_ARCH_TRY(lay.mamba.declare(b, nm, g, s, l, m.mw, pre, mx, m.kv_state, m.kv_conv,
                                           want_arn, want_arn_embed));
        } else if (lay.kind == kAttn) {
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, l, m.kv_attn, m.aw, pre, mx,
                                          want_arn, want_arn_embed));
        } else {
            LatentMoeKTQ::Wire ew = m.ew;
            const MoeQKTQ::Config& c = msrc[(size_t)l].cfg;
            ew.moe = m.classes[Model::moe_class_key(c, T)];
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, s, l, ew, pre, mx, msrc[(size_t)l],
                                         sh_lo, sh_hi, sh_w, sh_tot, want_arn, want_arn_embed,
                                         sh_mapped));
            if (prev_moe) prev_moe->xp_next = &lay.moe.moe;
            prev_moe = &lay.moe.moe;
        }
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%d.proj", l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, b_row_gates));
    }
    if (!m.layers.empty()) {
        const Layer& l0 = m.layers[0];
        const rad_op arn0 = l0.kind == kMamba ? l0.mamba.op_arn_embed
                          : l0.kind == kAttn  ? l0.attn.op_arn_embed
                                              : l0.moe.op_arn_embed;
        m.embed_ar_fused = arn0 != 0;
    }
    if (sh_w > 0) {
        if (m.aq.buf)      RAD_ARCH_TRY(rad_buf_concurrent(b, m.aq.buf));
        if (m.aq.buf_xb)   RAD_ARCH_TRY(rad_buf_concurrent(b, m.aq.buf_xb));
        if (m.aq.buf_f16)  RAD_ARCH_TRY(rad_buf_concurrent(b, m.aq.buf_f16));
        if (m.nt_prep.buf) RAD_ARCH_TRY(rad_buf_concurrent(b, m.nt_prep.buf));
    }

    /* Skip KTQ weights: ktqi decode streams w_codes via nontemporal loads (KTQR4D_NT=1) that
     * bypass RDNA 4's 64 MB MALL, so temporal prefetch wastes HBM bandwidth and evicts live KV. */
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        for (int l = 0; l < (int)m.layers.size(); ++l) {
            Layer& lay = m.layers[(size_t)l];
            if (lay.kind == kMamba && !lay.mamba.wt_out.is_ktq) {
                const int64_t pf_bytes = lay.mamba.pf_out_bytes();
                if (pf_bytes > 0) {
                    lay.mamba.op_pf_out = decl_prefetch(b, lay.mamba.wt_out.pf_weight(), pf_bytes);
                    lay.mamba.pf_out_rows = kPrefetchStepRows;
                    lay.mamba.pf_out_seqs = kMambaOutPrefetchSeqs;
                }
            }
            const KtqDenseWeight* nx_wt = &m.wt_head;
            if (l + 1 < (int)m.layers.size()) {
                const Layer& nx = m.layers[(size_t)l + 1];
                nx_wt = nx.kind == kMamba ? &nx.mamba.wt_in_z
                      : nx.kind == kAttn  ? &nx.attn.wt_q
                                          : &nx.moe.wt_fc1;
            }
            if (!nx_wt->is_ktq) {
                const rad_weight nx_w = nx_wt->pf_weight();
                const int64_t nx_bytes = nx_wt->pf_bytes(kPrefetchBytes);
                if (lay.kind == kMamba) {
                    lay.mamba.pf_w  = nx_w;
                    lay.mamba.op_pf = decl_prefetch(b, nx_w, nx_bytes);
                } else if (lay.kind == kAttn) {
                    lay.attn.pf_w  = nx_w;
                    lay.attn.op_pf = decl_prefetch(b, nx_w, nx_bytes);
                } else {
                    lay.moe.pf_w  = nx_w;
                    lay.moe.op_pf = decl_prefetch(b, nx_w, nx_bytes);
                }
            }
        }
    }

    /* Final norm, gather, logits. */
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.w_out_norm)),
                         { m.b_x }, { m.b_h });
    m.op_final_addnorm = decl_addnorm(b, g, g.wadd, m.w_out_norm, m.b_x, m.b_h);
    if (m.defer_add && !m.layers.empty() && !is_tapped((int)m.layers.size() - 1) &&
        !is_steered((int)m.layers.size() - 1)) {
        m.op_final_arn = decl_ar_rmsnorm(b, g, m.w_out_norm, m.b_h, m.b_x, m.b_h);
    }
    if (m.defer_add)
        m.op_final_add = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            { m.b_x, m.b_h }, { m.b_x });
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
            if (m.op_logits_span && m.op_logits_gather && rad_op_resolved(b, m.op_logits_span) &&
                rad_op_resolved(b, m.op_logits_gather)) {
                m.head_span_rows = rows;
            } else {
                m.op_logits_span = m.op_logits_gather = 0;
            }
        }
    }

    if (m.n_taps > 0) RAD_ARCH_TRY(declare_lilicorr(b, meta, ctx, m, (int)s.n_layer));

    int64_t n_m = 0, n_e = 0, n_a = 0;
    for (Kind k : s.kind) (k == kMamba ? n_m : k == kMoe ? n_e : n_a) += 1;
    rad_note(b, "Nemotron-H (nemotronh_ktq): TP%d, %lld blocks (%lld Mamba-2, %lld latent MoE, "
                "%lld NoPE attention), vision %s, drafter %s",
             world, (long long)s.n_layer, (long long)n_m, (long long)n_e, (long long)n_a,
             m.radio.on ? "C-RADIO" : "text-only", m.have_df ? "LiLiCorr" : "none");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    const int slot = rad_slot(c);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS || !g_models[slot]) {
        rad_step_fail(c, "nemotronh_ktq: rank or slot out of range or not declared");
        return;
    }
    const Model& m = *g_models[slot];
    const int64_t T = batch->n_tok, E = m.g.n_embd;

    if (batch->enc) {
        m.radio.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        if (!m.have_df) {
            rad_step_fail(c, "nemotronh_ktq: drafter pass requested, and no drafter is declared");
            return;
        }
        if (batch->draft_pass > 0) {
            m.df.step(c, batch);
            m.lili.step(c, batch);
        } else {
            m.df.context(c, batch);
        }
        return;
    }

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_x, T));
    m.media.step(c, batch, m.b_x, T);
    auto layer_arn_at = [&](const Layer& lay) -> bool {
        return lay.kind == kMamba ? lay.mamba.arn_at(T)
             : lay.kind == kAttn  ? lay.attn.arn_at(T)
                                  : lay.moe.arn_at(T);
    };
    auto layer_arn_embed_at = [&](const Layer& lay) -> bool {
        return lay.kind == kMamba ? lay.mamba.arn_embed_at(T)
             : lay.kind == kAttn  ? lay.attn.arn_embed_at(T)
                                  : lay.moe.arn_embed_at(T);
    };
    const bool embed_ar_taken =
        m.embed_ar_fused && !m.layers.empty() && layer_arn_embed_at(m.layers[0]);
    if (m.op_embed_ar && !embed_ar_taken)
        RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);

    bool pend = false;
    bool pend_ar = false;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const bool l0_embed_ar = (li == 0) && embed_ar_taken;
        bool tap = false;
        for (int t = 0; t < m.n_taps; ++t) tap = tap || m.tap_layer[t] == (int)li;
        const bool defer = m.defer_add && !tap && !l.proj.steered();
        bool ar_next = false;
        if (defer) {
            if (li + 1 < m.layers.size()) {
                ar_next = layer_arn_at(m.layers[li + 1]);
            } else if (batch->n_out > 0) {
                ar_next = m.op_final_arn && ar_wire_is_exact(m.g, T);
            }
        }
        if (l.kind == kMamba)
            l.mamba.step(c, batch, pend, defer, pend_ar, ar_next, l0_embed_ar);
        else if (l.kind == kAttn)
            l.attn.step(c, batch, pend, defer, pend_ar, ar_next, l0_embed_ar);
        else
            l.moe.step(c, batch, pend, defer, pend_ar, ar_next, l0_embed_ar);
        pend = defer;
        pend_ar = ar_next;
        l.proj.step(c, batch, 0, T);
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] == (int)li)
                RAD_ISSUE(c, m.op_tap, brows(m.b_x, T), bcol(m.b_dfsrc, (int64_t)t * E, E, T));
        }
    }

    if (batch->n_out > 0) {
        if (pend && pend_ar && m.op_final_arn && ar_wire_is_exact(m.g, T)) {
            RAD_ISSUE_N(c, m.op_final_arn, T, brows(m.b_h, T), brows(m.b_x, T),
                        RAD_W(m.w_out_norm), brows(m.b_h, T));
        } else if (pend && m.op_final_addnorm) {
            RAD_ISSUE(c, m.op_final_addnorm, brows(m.b_x, T), brows(m.b_h, T), RAD_W(m.w_out_norm),
                      brows(m.b_h, T));
        } else {
            if (pend)
                RAD_ISSUE(c, m.op_final_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
            RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_h, T));
        }
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        if (m.op_logits_span && batch->n_out <= m.head_span_rows) {
            issue_ktq_proj(c, m.op_logits_span, batch->n_out, m.wt_head, m.b_hout, m.b_logits_span);
            RAD_ISSUE_N(c, m.op_logits_gather, batch->n_out * (m.g.n_vocab_all / m.g.world),
                        brows(m.b_logits_span, batch->n_out), brows(m.b_logits, batch->n_out));
        } else {
            issue_ktq_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
        }
    }
}

}  /* namespace nemotronh_ktq */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    nemotronh_ktq,
    "nemotronh_ktq",
    "0.2.0",
    "Nemotron-H (nemotron_h_omni/puzzle): Mamba-2, latent relu2 MoE, NoPE attention (KTQ)",
    {"nemotronh", "ktq",  RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"nemotronh", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(nemotronh_ktq)
RAD_ARCH_MULTI_INSTANCE()
#endif
