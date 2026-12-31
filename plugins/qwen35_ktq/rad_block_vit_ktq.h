// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/common/rad_block_vit.h (v2.9.0), modified for an int8 tower.
/* rad_block_vit_ktq.h -- the Qwen-VL vision tower (Qwen3.5 / Qwen3.8) as stock radiance declares it
 * (arch/common/rad_block_vit.h, VisionTower), with each linear served in the form the container stores it:
 *
 *   plain bf16                       stock gemm_nt_bias, as VisionTower declares it (a bf16 container's tower is
 *                                    declared op for op as stock's, so it computes the same bits)
 *   affine int8 (rtn codes=i8        ktq_gemm_nt_w8_bias (ktqi: plugins/ktqi/gemm_w8_bias.h): the codes and the
 *   scale=bf16 group=0 | G)          scale plane on the card, decoded to bf16 inside the GEMM tile; the activation,
 *                                    bias, residual and output stay bf16, so the tower computes what stock's computes
 *                                    over the dequantised weight (the same tile, K order and store as libr4d's)
 *
 * Everything else -- the patch embedding's geometry (a Conv3d [width, C, T, P, P] read as [width, C T P P]; an int8
 * container stores it 2-D), the position table, the layer norms, rotary, attention, the merger, placement
 * (RAD_ACCESS_PER_REQUEST, so --vision-tower-placement ram keeps it off the card), replication over ranks -- is
 * stock's. The deepstack taps of Qwen3-VL are not served (as stock with deepstack off: such a tower is refused). The
 * stem's gate is stock's `gate_weights`: a container without the tower's weights declares nothing.
 */
#ifndef RAD_BLOCK_VIT_KTQ_H
#define RAD_BLOCK_VIT_KTQ_H

#include <arch/rad_arch.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace rad {
namespace arch {

/* One tower linear: plain bf16 (w), or int8 codes (w) and their bf16 scales (s) when `w8`. */
struct VitLinearKtq {
    rad_weight w = 0, s = 0, bias = 0;
    bool       w8 = false;
    int64_t    group = 0;   /* w8: columns a scale, 0 = one scale a row */
};

/* Whether `enc` is the int8 form ktq_gemm_nt_w8_bias reads (affine, codes i8 [1 x 1], a bf16 scale per [1 x 0] or
 * [1 x G] with G % 32, no transform), and its group. */
inline bool vit_ktq_is_w8(const RadEncoding& e, int64_t* group) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 2 || e.transform[0]) return false;
    const RadEncPlane* c = rad_enc_plane(&e, "codes");
    const RadEncPlane* s = rad_enc_plane(&e, "scale");
    if (!c || !s || c->dtype != RAD_I8 || c->kind != RAD_PLANE_TILED || c->block[0] != 1 || c->block[1] != 1)
        return false;
    if (s->dtype != RAD_BF16 || s->kind != RAD_PLANE_TILED || s->block[0] != 1 || s->block[1] < 0 ||
        s->block[1] % 32)
        return false;
    *group = s->block[1];
    return true;
}

struct VisionTowerKtq {
    /* Geometry, from the container's vision_config. */
    int64_t depth = 0, width = 0, heads = 0, ff = 0, patch = 0, temporal = 0, chans = 0;
    int64_t merge = 0, side = 0, n_embd = 0, head_dim = 0, patch_dim = 0, P = 0;
    float   eps = 1e-6f, theta = 10000.0f;
    bool    on = false;
    int     n_w8 = 0;   /* linears served as int8 */

    struct Layer {
        rad_weight   n1w = 0, n1b = 0, n2w = 0, n2b = 0;
        VitLinearKtq qkv, out, up, down;
        rad_op       ln1 = 0, qkv_op = 0, rope = 0, attn = 0, proj = 0, ln2 = 0, up_op = 0, down_op = 0;
    };
    std::vector<Layer> L;
    VitLinearKtq lp, m1, m2;
    rad_weight   w_pos = 0, mn_w = 0, mn_b = 0;
    rad_op       op_patch = 0, op_pos = 0, op_mln = 0, op_m1 = 0, op_m2 = 0;
    rad_buf      b_x = 0, b_h = 0, b_qkv = 0, b_att = 0, b_ff = 0, b_mh = 0, b_mf = 0, b_out = 0;
    char         sec[48] = {};

    static bool present(const RadModelMeta* m) { return rad_meta_geti(m, "vision_config.depth", 0) > 0; }

    int  declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm, int64_t model_embd,
                 int first_group, const char* prefix = "model.visual");
    void step(RadCtx* c, const RadBatch* batch) const;

  private:
    /* A linear's weight (mapped already) and its bias: bf16 as stock, or the int8 views when the container stores
     * the affine int8 form. */
    int decl_linear(RadBuilder* b, Names& nm, const char* wn, const char* bn, const char* bsrc, int64_t N, int64_t K,
                    RadWeightGroup g, VitLinearKtq* l);
    rad_op decl_gemm(RadBuilder* b, const VitLinearKtq& l, int64_t rows, int64_t N, int64_t K, const char* act) const;
    static void issue(RadCtx* c, rad_op op, const VitLinearKtq& l, int64_t n, RadOperand a, RadOperand res,
                      RadOperand y);
};

inline int VisionTowerKtq::decl_linear(RadBuilder* b, Names& nm, const char* wn, const char* bn, const char* bsrc,
                                       int64_t N, int64_t K, RadWeightGroup g, VitLinearKtq* l) {
    const int ACC = RAD_ACCESS_PER_REQUEST;
    RadEncoding enc{};
    int64_t grp = 0;
    l->w8 = weight_enc(b, wn, &enc) && vit_ktq_is_w8(enc, &grp);
    if (l->w8) {
        if (K % 16) {
            std::fprintf(stderr, "radiance: vision tower weight '%s' is int8 with %lld inputs; "
                                 "ktq_gemm_nt_w8_bias takes K in 16s\n", wn, (long long)K);
            return RAD_E_SHAPE;
        }
        l->group = grp;
        const int64_t G = grp ? (K + grp - 1) / grp : 1;
        l->w = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, ACC, RAD_SHARD_NONE, g);
        l->s = decl_view(b, nm.f("%s.scale", wn), wn, "scale", RAD_BF16, { N, G }, ACC, RAD_SHARD_NONE, g);
        if (!l->w || !l->s) return RAD_E_INVAL;
        ++n_w8;
    } else {
        l->w = decl_w(b, wn, RAD_BF16, { N, K }, ACC, RAD_SHARD_NONE, g);
        if (!l->w) return RAD_E_INVAL;
    }
    if (map_copy(b, bn, bsrc) < 0) return RAD_E_INVAL;
    l->bias = decl_w(b, bn, RAD_BF16, { N }, ACC, RAD_SHARD_NONE, g);
    return l->bias ? RAD_OK : RAD_E_INVAL;
}

inline rad_op VisionTowerKtq::decl_gemm(RadBuilder* b, const VitLinearKtq& l, int64_t rows, int64_t N, int64_t K,
                                        const char* act) const {
    if (!l.w8)
        return RAD_OP(b, "gemm_nt_bias",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                 RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                      RAD_WEIGHTS(l.w, l.bias));
    return RAD_OP(b, "ktq_gemm_nt_w8_bias",
                  RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", l.group),
                             RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                  RAD_WEIGHTS(l.w, l.s, l.bias));
}

inline void VisionTowerKtq::issue(RadCtx* c, rad_op op, const VitLinearKtq& l, int64_t n, RadOperand a,
                                  RadOperand res, RadOperand y) {
    if (l.w8) RAD_ISSUE_N(c, op, n, a, RAD_W(l.w), RAD_W(l.s), RAD_W(l.bias), res, y);
    else      RAD_ISSUE_N(c, op, n, a, RAD_W(l.w), RAD_W(l.bias), res, y);
}

inline int VisionTowerKtq::declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                                   int64_t model_embd, int first_group, const char* prefix) {
    on = false;
    n_w8 = 0;
    if (!present(m) || ctx->max_enc_patches <= 0) return RAD_OK;

    /* Whether the stem is there: its map first, then its encoding, which convert answers from the checkpoint and
     * load from the container alike. A map left behind is inert. */
    if (map_copy(b, nm.f("v.patch.weight"), nm.ckpt("%s.patch_embed.proj.weight", prefix)) < 0) return RAD_E_INVAL;
    {
        RadEncoding enc;
        if (rad_weight_encoding(b, nm.f("v.patch.weight"), &enc, nullptr, nullptr) != RAD_OK) {
            std::fprintf(stderr, "radiance: vision_config names a tower the checkpoint does not ship; declaring "
                                 "without it\n");
            return RAD_OK;
        }
    }

    depth    = rad_meta_geti(m, "vision_config.depth", 0);
    width    = rad_meta_geti(m, "vision_config.hidden_size", 0);
    heads    = rad_meta_geti(m, "vision_config.num_heads", 0);
    ff       = rad_meta_geti(m, "vision_config.intermediate_size", 0);
    patch    = rad_meta_geti(m, "vision_config.patch_size", 0);
    temporal = rad_meta_geti(m, "vision_config.temporal_patch_size", 0);
    chans    = rad_meta_geti(m, "vision_config.in_channels", 3);
    merge    = rad_meta_geti(m, "vision_config.spatial_merge_size", 0);
    n_embd   = rad_meta_geti(m, "vision_config.out_hidden_size", 0);
    const int64_t npos = rad_meta_geti(m, "vision_config.num_position_embeddings", 0);
    theta    = (float)rad_meta_getf(m, "vision_config.rope_parameters.rope_theta",
                                    rad_meta_getf(m, "vision_config.rope_theta", 10000.0));
    side = (int64_t)std::llround(std::sqrt((double)npos));
    if (depth <= 0 || width <= 0 || heads <= 0 || ff <= 0 || patch <= 0 || temporal <= 0 || merge <= 0 ||
        n_embd <= 0 || side <= 0 || side * side != npos || width % heads) {
        std::fprintf(stderr, "radiance: the container's vision_config is incomplete or inconsistent (depth %lld, "
                             "hidden %lld, heads %lld, ff %lld, patch %lld, merge %lld, positions %lld)\n",
                     (long long)depth, (long long)width, (long long)heads, (long long)ff, (long long)patch,
                     (long long)merge, (long long)npos);
        return RAD_E_INVAL;
    }
    if (n_embd != model_embd) {
        std::fprintf(stderr, "radiance: the vision tower emits %lld-wide rows and the model embeds %lld-wide tokens\n",
                     (long long)n_embd, (long long)model_embd);
        return RAD_E_INVAL;
    }
    const char* ds = rad_meta_gets(m, "vision_config.deepstack_visual_indexes", "");
    for (const char* q = ds; q && *q; ++q)
        if (*q >= '0' && *q <= '9') {
            std::fprintf(stderr, "radiance: this vision tower has deepstack taps (%s), which this plugin does not "
                                 "serve\n", ds);
            return RAD_E_UNSUPPORTED;
        }
    const char* act = rad_meta_gets(m, "vision_config.hidden_act", "gelu_pytorch_tanh");
    if (std::strcmp(act, "gelu_pytorch_tanh") && std::strcmp(act, "gelu")) {
        std::fprintf(stderr, "radiance: vision_config.hidden_act '%s' is not served\n", act);
        return RAD_E_UNSUPPORTED;
    }
    const char* mlp_act = std::strcmp(act, "gelu") ? "gelu_tanh" : "gelu";
    head_dim  = width / heads;
    patch_dim = chans * temporal * patch * patch;
    if (head_dim % 4) return RAD_E_SHAPE;
    std::snprintf(sec, sizeof sec, "%lld %lld", (long long)(head_dim / 4), (long long)(head_dim / 4));

    const int64_t mm = merge * merge;
    P = ctx->max_enc_patches;
    const int64_t max_seg = P;
    if (ctx->shape_probe) {
        const int64_t r = std::min<int64_t>(P, ctx->max_tok);
        P = std::max<int64_t>(mm, r / mm * mm);
    }
    if (P % mm) return RAD_E_SHAPE;
    const int64_t R = P / mm;
    const int ACC = RAD_ACCESS_PER_REQUEST;

    /* ---- weights, replicated. Model-level groups for the stem and merger; one group per block from
     * `first_group` on, so a tower block is its own movement unit. */
    auto bw = [&](const char* dn, const char* src, std::initializer_list<int64_t> shp, RadWeightGroup g) -> rad_weight {
        if (map_copy(b, dn, src) < 0) return 0;
        return decl_w(b, dn, RAD_BF16, shp, ACC, RAD_SHARD_NONE, g);
    };
    auto lin = [&](const char* wn, const char* wsrc, const char* bn, const char* bsrc, int64_t N, int64_t K,
                   RadWeightGroup g, VitLinearKtq* l) -> int {
        if (wsrc && map_copy(b, wn, wsrc) < 0) return RAD_E_INVAL;
        return decl_linear(b, nm, wn, bn, bsrc, N, K, g, l);
    };
    /* The stem's map was made above. */
    RAD_ARCH_TRY(lin(nm.f("v.patch.weight"), nullptr, nm.f("v.patch.bias"),
                     nm.ckpt("%s.patch_embed.proj.bias", prefix), width, patch_dim, grp_model(), &lp));
    w_pos = bw(nm.f("v.pos.weight"), nm.ckpt("%s.pos_embed.weight", prefix), { npos, width }, grp_model());
    L.assign((size_t)depth, Layer{});
    for (int64_t i = 0; i < depth; ++i) {
        Layer& l = L[(size_t)i];
        const RadWeightGroup g = grp_layer(first_group + (int)i);
        const int li = (int)i;
        l.n1w = bw(nm.f("v.blk.%d.norm1.weight", li), nm.ckpt("%s.blocks.%d.norm1.weight", prefix, li), { width }, g);
        l.n1b = bw(nm.f("v.blk.%d.norm1.bias", li),   nm.ckpt("%s.blocks.%d.norm1.bias", prefix, li),   { width }, g);
        RAD_ARCH_TRY(lin(nm.f("v.blk.%d.qkv.weight", li), nm.ckpt("%s.blocks.%d.attn.qkv.weight", prefix, li),
                         nm.f("v.blk.%d.qkv.bias", li), nm.ckpt("%s.blocks.%d.attn.qkv.bias", prefix, li),
                         3 * width, width, g, &l.qkv));
        RAD_ARCH_TRY(lin(nm.f("v.blk.%d.proj.weight", li), nm.ckpt("%s.blocks.%d.attn.proj.weight", prefix, li),
                         nm.f("v.blk.%d.proj.bias", li), nm.ckpt("%s.blocks.%d.attn.proj.bias", prefix, li),
                         width, width, g, &l.out));
        l.n2w = bw(nm.f("v.blk.%d.norm2.weight", li), nm.ckpt("%s.blocks.%d.norm2.weight", prefix, li), { width }, g);
        l.n2b = bw(nm.f("v.blk.%d.norm2.bias", li),   nm.ckpt("%s.blocks.%d.norm2.bias", prefix, li),   { width }, g);
        RAD_ARCH_TRY(lin(nm.f("v.blk.%d.fc1.weight", li), nm.ckpt("%s.blocks.%d.mlp.linear_fc1.weight", prefix, li),
                         nm.f("v.blk.%d.fc1.bias", li), nm.ckpt("%s.blocks.%d.mlp.linear_fc1.bias", prefix, li),
                         ff, width, g, &l.up));
        RAD_ARCH_TRY(lin(nm.f("v.blk.%d.fc2.weight", li), nm.ckpt("%s.blocks.%d.mlp.linear_fc2.weight", prefix, li),
                         nm.f("v.blk.%d.fc2.bias", li), nm.ckpt("%s.blocks.%d.mlp.linear_fc2.bias", prefix, li),
                         width, ff, g, &l.down));
        if (!l.n1w || !l.n1b || !l.n2w || !l.n2b) return RAD_E_INVAL;
    }
    mn_w = bw(nm.f("v.merger.norm.weight"), nm.ckpt("%s.merger.norm.weight", prefix), { width }, grp_model());
    mn_b = bw(nm.f("v.merger.norm.bias"),   nm.ckpt("%s.merger.norm.bias", prefix),   { width }, grp_model());
    RAD_ARCH_TRY(lin(nm.f("v.merger.fc1.weight"), nm.ckpt("%s.merger.linear_fc1.weight", prefix),
                     nm.f("v.merger.fc1.bias"), nm.ckpt("%s.merger.linear_fc1.bias", prefix), mm * width, mm * width,
                     grp_model(), &m1));
    RAD_ARCH_TRY(lin(nm.f("v.merger.fc2.weight"), nm.ckpt("%s.merger.linear_fc2.weight", prefix),
                     nm.f("v.merger.fc2.bias"), nm.ckpt("%s.merger.linear_fc2.bias", prefix), n_embd, mm * width,
                     grp_model(), &m2));
    if (!w_pos || !mn_w || !mn_b) return RAD_E_INVAL;
    /* The int8 GEMM is ktqi's: refuse an int8 tower clearly when the kernel library is not loaded. */
    if (n_w8 > 0 && !rad_op_declared(b, "ktq_gemm_nt_w8_bias")) {
        std::fprintf(stderr, "radiance: the container's vision tower is int8 (%d linears) and no kernel library "
                             "serves ktq_gemm_nt_w8_bias -- load ktqi\n", n_w8);
        return RAD_E_UNSUPPORTED;
    }

    /* ---- activations. `mh`, the merger's input, is declared at the merged width: the norm writes P rows of
     * `width` and the first merger layer reads the same bytes as P/mm rows of mm * width. */
    b_x   = decl_b(b, nm.f("v.x"),   RAD_BF16, { P, width });
    b_h   = decl_b(b, nm.f("v.h"),   RAD_BF16, { P, width });
    b_qkv = decl_b(b, nm.f("v.qkv"), RAD_BF16, { P, 3 * width });
    b_att = decl_b(b, nm.f("v.att"), RAD_BF16, { P, width });
    b_ff  = decl_b(b, nm.f("v.ff"),  RAD_BF16, { P, ff });
    b_mh  = decl_b(b, nm.f("v.mh"),  RAD_BF16, { R, mm * width });
    b_mf  = decl_b(b, nm.f("v.mf"),  RAD_BF16, { R, mm * width });
    b_out = decl_b(b, nm.f("v.out"), RAD_BF16, { R, n_embd });
    if (!b_x || !b_h || !b_qkv || !b_att || !b_ff || !b_mh || !b_mf || !b_out) return RAD_E_INVAL;

    auto lnorm = [&](int64_t rows, rad_weight w, rad_weight bias) -> rad_op {
        return RAD_OP(b, "layernorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width), RAD_F64("eps", eps),
                                 RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w, bias));
    };

    op_patch = rw(b, decl_gemm(b, lp, P, width, patch_dim, "none"), {}, { b_x });
    op_pos = rw(b, RAD_OP(b, "grid_embed",
                          RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width), RAD_INT("side", side),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w_pos)),
                { b_x }, { b_x });
    for (Layer& l : L) {
        l.ln1    = rw(b, lnorm(P, l.n1w, l.n1b), { b_x }, { b_h });
        l.qkv_op = rw(b, decl_gemm(b, l.qkv, P, 3 * width, width, "none"), { b_h }, { b_qkv });
        l.rope   = rw(b, RAD_OP(b, "rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim),
                                           RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                                           RAD_F64("theta", theta), RAD_F64("scale", 1.0), RAD_STR("mode", "axial"),
                                           RAD_INT("rotary_dim", head_dim), RAD_STR("sections", sec)),
                                RAD_NOWEIGHTS),
                      { b_qkv }, { b_qkv });
        l.attn   = rw(b, RAD_OP(b, "attn_dense",
                                RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim), RAD_INT("gqa", 1),
                                           RAD_INT("causal", 0), RAD_STR("dtype", "bf16"),
                                           RAD_F64("scale", 1.0 / std::sqrt((double)head_dim)),
                                           RAD_INT("max_seqlen", max_seg)),
                                RAD_NOWEIGHTS),
                      { b_qkv }, { b_att });
        l.proj    = rw(b, decl_gemm(b, l.out, P, width, width, "none"), { b_att, b_x }, { b_x });
        l.ln2     = rw(b, lnorm(P, l.n2w, l.n2b), { b_x }, { b_h });
        l.up_op   = rw(b, decl_gemm(b, l.up, P, ff, width, mlp_act), { b_h }, { b_ff });
        l.down_op = rw(b, decl_gemm(b, l.down, P, width, ff, "none"), { b_ff, b_x }, { b_x });
    }
    op_mln = rw(b, lnorm(P, mn_w, mn_b), { b_x }, { b_mh });
    op_m1  = rw(b, decl_gemm(b, m1, R, mm * width, mm * width, "gelu"), { b_mh }, { b_mf });
    op_m2  = rw(b, decl_gemm(b, m2, R, n_embd, mm * width, "none"), { b_mf }, { b_out });

    if (!ctx->shape_probe) {
        RadEncoderDecl e{};
        e.name        = "vision";
        e.modalities  = RAD_MM_IMAGE | RAD_MM_VIDEO;
        e.patch_dim   = patch_dim;
        e.merge       = mm;
        e.max_patches = P;
        e.n_embd      = n_embd;
        e.out         = b_out;
        RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        rad_note(b, "vision tower: %lld blocks of %lld (%lld heads x %lld), ff %lld, patch %lld x %lld x %lld, "
                    "merge %lld; %lld patches a pass -> %lld rows of %lld; %d of %lld linears int8",
                 (long long)depth, (long long)width, (long long)heads, (long long)head_dim, (long long)ff,
                 (long long)temporal, (long long)patch, (long long)patch, (long long)merge, (long long)P,
                 (long long)R, (long long)n_embd, n_w8, (long long)(4 * depth + 3));
    }
    on = true;
    return RAD_OK;
}

inline void VisionTowerKtq::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t Pn = batch->enc_n_patch, S = batch->enc_n_seg;
    const int64_t mm = merge * merge, Rn = Pn / mm;
    if (!on || Pn <= 0 || Pn > P || Pn % mm || S <= 0) {
        rad_step_fail(c, "an encoder pass this program's vision tower cannot serve: no tower, or more patches than "
                         "it was declared for, or not whole merged rows");
        return;
    }
    const RadOperand pix = praw2(batch->enc_pixels, RAD_BF16, Pn, patch_dim);
    const RadOperand rc  = praw2(batch->enc_coord, RAD_I32, 2, Pn);
    const RadOperand crd = praw2(batch->enc_coord, RAD_I32, 4, Pn);
    const RadOperand cu  = praw(batch->enc_cu, RAD_I32, S + 1);

    issue(c, op_patch, lp, Pn, pix, RAD_NONE, brows(b_x, Pn));
    RAD_ISSUE_N(c, op_pos, Pn, brows(b_x, Pn), RAD_W(w_pos), crd);
    for (const Layer& l : L) {
        RAD_ISSUE_N(c, l.ln1, Pn, brows(b_x, Pn), RAD_W(l.n1w), RAD_W(l.n1b), brows(b_h, Pn));
        issue(c, l.qkv_op, l.qkv, Pn, brows(b_h, Pn), RAD_NONE, brows(b_qkv, Pn));
        RAD_ISSUE_N(c, l.rope, Pn, brows(b_qkv, Pn), rc);
        RAD_ISSUE_N(c, l.attn, Pn, bcol(b_qkv, 0, width, Pn), bcol(b_qkv, width, width, Pn),
                    bcol(b_qkv, 2 * width, width, Pn), cu, brows(b_att, Pn));
        issue(c, l.proj, l.out, Pn, brows(b_att, Pn), brows(b_x, Pn), brows(b_x, Pn));
        RAD_ISSUE_N(c, l.ln2, Pn, brows(b_x, Pn), RAD_W(l.n2w), RAD_W(l.n2b), brows(b_h, Pn));
        issue(c, l.up_op, l.up, Pn, brows(b_h, Pn), RAD_NONE, brows(b_ff, Pn));
        issue(c, l.down_op, l.down, Pn, brows(b_ff, Pn), brows(b_x, Pn), brows(b_x, Pn));
    }
    RAD_ISSUE_N(c, op_mln, Pn, brows(b_x, Pn), RAD_W(mn_w), RAD_W(mn_b), brows(b_mh, Rn));
    issue(c, op_m1, m1, Rn, brows(b_mh, Rn), RAD_NONE, brows(b_mf, Rn));
    issue(c, op_m2, m2, Rn, brows(b_mf, Rn), RAD_NONE, brows(b_out, Rn));
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_VIT_KTQ_H */
