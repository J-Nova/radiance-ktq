/* exl3_arch_m1_test.cpp -- host unit tests for common/exl3_arch contracts:
 *   1. decl_exl3_weight_span with RAD_SHARD_COL (TP4 uneven spans, stacked suh.1, and 128-col alignment refusals).
 *   2. MoeQEXL3 with ungated && expert_exl3i (probe, declare with src.norm == nullptr, moe_exl3_up + moe_exl3_down,
 *      step issues, and stacked up refusal). */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include <arch/rad_arch.h>
#include "exl3i_encoding.h"
#include "exl3_dense_op.h"
#include "rad_block_moe_q_exl3.h"

#include <cassert>
#include <cstdio>
#include <string>

static void test_decl_exl3_weight_span_col() {
    std::printf("[TEST] Checking decl_exl3_weight_span RAD_SHARD_COL spans and refusals...\n");
    RadEncoding enc_dn{}, enc_gu{};
    assert(exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 2688, 5376, &enc_dn) == RAD_OK);
    assert(exl3i_encoding_make(48, EXL3I_CB_MAD, 1, 256, 5376, &enc_gu) == RAD_OK);

    auto make_builder = [&]() {
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_down_shexp.weight", enc_dn });
        b.encs.push_back({ "blk.0.ffn_gate_up_shexp.weight", enc_gu });
        return b;
    };

    /* TP4 uneven 5376-col split: rank 0 [0, 1408), rank 2 [2816, 4096) */
    {
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1408, 5376) == RAD_OK);
        assert(w.is_exl3i && !w.w_suh1);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.span_set && rc.span_lo == 0 && rc.span_hi == exl3i_row_words(1408, 64));
        assert(rc.d.shard == RAD_SHARD_COL && rc.d.shape[0] == 2688 / 16 && rc.d.shape[1] == exl3i_row_words(1408, 64));
        assert(rs.span_set && rs.span_lo == 0 && rs.span_hi == 1408 && rs.d.shard == RAD_SHARD_COL);
        assert(!rv.span_set && rv.d.shard == RAD_SHARD_NONE && rv.d.shape[0] == 2688);
    }
    {
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1280,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 2816, 4096, 5376) == RAD_OK);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.span_set && rc.span_lo == exl3i_row_words(2816, 64) && rc.span_hi == exl3i_row_words(4096, 64));
        assert(rs.span_set && rs.span_lo == 2816 && rs.span_hi == 4096);
        assert(!rv.span_set);
    }
    {   /* stacked weight: suh.1 gets the same column span */
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_gate_up_shexp.weight", 256, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 1408, 2816, 5376) == RAD_OK);
        assert(w.w_suh1 != 0);
        const RecWeight& rs1 = b.weights[w.w_suh1 - 1];
        assert(rs1.span_set && rs1.span_lo == 1408 && rs1.span_hi == 2816 && rs1.d.shard == RAD_SHARD_COL);
    }
    {   /* refusals: unaligned lo, unaligned width, n_parts > 0, span != cols */
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 64, 1472, 5376) == RAD_E_SHAPE);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1344,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1344, 5376) == RAD_E_SHAPE);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 2, parts,
                                                &w, 4, 0, 1408, 5376) == RAD_E_INVAL);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1280,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1408, 5376) == RAD_E_INVAL);
    }
    std::printf("  -> OK\n");
}

static void test_decl_exl3_weight_span_row_parts() {
    std::printf("[TEST] Checking decl_exl3_weight_span RAD_SHARD_ROW with n_parts and BF16 fallback...\n");
    RadEncoding enc_gu{}, enc_odd{};
    assert(exl3i_encoding_make(64, EXL3I_CB_MAD, 1, 1536, 2560, &enc_gu) == RAD_OK);
    assert(exl3i_encoding_make(64, EXL3I_CB_MAD, 1, 1520, 2560, &enc_odd) == RAD_OK);

    auto make_builder = [&](bool with_exl3) {
        RadBuilder b{};
        if (with_exl3) {
            b.encs.push_back({ "blk.2.ffn_gate_up_shexp.weight", enc_gu });
            b.encs.push_back({ "blk.3.ffn_gate_up_shexp.weight", enc_odd });
        }
        return b;
    };

    /* TP4 uneven 768-per-part split on stacked exl3i: rank 0 [0, 256), rank 3 [640, 768) */
    {
        RadBuilder b = make_builder(true);
        rad::exl3::Exl3DenseWeight w{};
        const int64_t parts[2] = { 256, 256 };
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts,
                                                &w, 4, 0, 256, 768) == RAD_OK);
        assert(w.is_exl3i && w.w_suh1 != 0);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rs1 = b.weights[w.w_suh1 - 1];
        assert(rc.d.shard == RAD_SHARD_ROW && rc.d.n_row_parts == 2 && rc.n_part_spans == 2);
        assert(rc.part_lo[0] == 0 && rc.part_hi[0] == 16 && rc.part_total[0] == 48);
        assert(rc.part_lo[1] == 0 && rc.part_hi[1] == 16 && rc.part_total[1] == 48);
        assert(rv.d.shard == RAD_SHARD_ROW && rv.d.n_row_parts == 2 && rv.n_part_spans == 2);
        assert(rv.part_lo[0] == 0 && rv.part_hi[0] == 256 && rv.part_total[0] == 768);
        assert(rv.part_lo[1] == 0 && rv.part_hi[1] == 256 && rv.part_total[1] == 768);
        assert(rs.d.shard == RAD_SHARD_NONE && rs.n_part_spans == 0);
        assert(rs1.d.shard == RAD_SHARD_NONE && rs1.n_part_spans == 0);
    }
    {
        RadBuilder b = make_builder(true);
        rad::exl3::Exl3DenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 256, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts,
                                                &w, 4, 640, 768, 768) == RAD_OK);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.n_part_spans == 2);
        assert(rc.part_lo[0] == 40 && rc.part_hi[0] == 48 && rc.part_total[0] == 48);
        assert(rc.part_lo[1] == 40 && rc.part_hi[1] == 48 && rc.part_total[1] == 48);
        assert(rv.n_part_spans == 2);
        assert(rv.part_lo[0] == 640 && rv.part_hi[0] == 768 && rv.part_total[0] == 768);
        assert(rv.part_lo[1] == 640 && rv.part_hi[1] == 768 && rv.part_total[1] == 768);
    }
    {   /* BF16 fallback with n_parts = 2 records part spans on w_bf16 */
        RadBuilder b = make_builder(false);
        rad::exl3::Exl3DenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 256, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts,
                                                &w, 4, 640, 768, 768) == RAD_OK);
        assert(!w.is_exl3 && w.w_bf16 != 0);
        const RecWeight& rb = b.weights[w.w_bf16 - 1];
        assert(rb.d.shard == RAD_SHARD_ROW && rb.d.n_row_parts == 2 && rb.n_part_spans == 2);
        assert(rb.part_lo[0] == 640 && rb.part_hi[0] == 768 && rb.part_total[0] == 768);
        assert(rb.part_lo[1] == 640 && rb.part_hi[1] == 768 && rb.part_total[1] == 768);
    }
    {   /* refusals: RAD_SHARD_COL + n_parts, mismatched parts, unaligned lo/total, n_parts > MAX */
        RadBuilder b = make_builder(true);
        rad::exl3::Exl3DenseWeight w{};
        const int64_t parts_256[2] = { 256, 256 };
        const int64_t parts_bad[2] = { 256, 128 };
        int64_t parts_many[RAD_MAX_ROW_PARTS + 1] = {};
        for (int i = 0; i <= RAD_MAX_ROW_PARTS; ++i) parts_many[i] = 128;

        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_COL, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 4, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 384, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_bad,
                                                &w, 4, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 256, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 4, 0, 256, 768) == RAD_E_INVAL);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2), 2, parts_256,
                                                &w, 4, 8, 264, 768) == RAD_E_SHAPE);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.3.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(3), 2, parts_256,
                                                &w, 4, 0, 256, 760) == RAD_E_SHAPE);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.2.ffn_gate_up_shexp.weight", 512, 2560,
                                                RAD_SHARD_ROW, rad::arch::grp_layer(2),
                                                RAD_MAX_ROW_PARTS + 1, parts_many,
                                                &w, 4, 0, 128, 768) == RAD_E_INVAL);
    }
    std::printf("  -> OK\n");
}

static void test_moe_exl3i_ungated() {
    std::printf("[TEST] Checking MoeQEXL3 ungated relu2 (moe_exl3_up + moe_exl3_down)...\n");
    using rad::arch::Geom;
    using rad::arch::Names;
    using rad::exl3::MoeQEXL3;

    auto setup_builder = [](int up_stacked) {
        RadBuilder b{};
        RadEncoding enc_up{}, enc_dn{};
        assert(exl3i_encoding_make(64, EXL3I_CB_MAD, up_stacked, 256, 1024, &enc_up) == RAD_OK);
        assert(exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 1024, 256, &enc_dn) == RAD_OK);
        for (int e = 0; e < 8; ++e) {
            const std::string up_name = "blk.0.ffn_up_exps." + std::to_string(e) + ".weight";
            const std::string dn_name = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ up_name, enc_up });
            b.encs.push_back({ dn_name, enc_dn });
            b.shapes[up_name] = { 256, 1024 };
            b.shapes[dn_name] = { 1024, 256 };
        }
        return b;
    };

    auto make_geom_and_src = [](Geom* g, MoeQEXL3::Src* src) {
        *g = Geom{};
        g->n_embd = 1024;
        g->max_tok = 16;
        g->dtype = "bf16";
        g->w_bf16 = false;   /* verify ext_in allows act_bf16() even when w_bf16 is false */
        *src = MoeQEXL3::Src{};
        src->cfg.n_expert = 8;
        src->cfg.n_expert_all = 8;
        src->cfg.top_k = 4;
        src->cfg.n_ff_exp = 256;
        src->cfg.ungated = 1;
        src->cfg.sigmoid_router = 1;
        src->cfg.router_k = 2688;
        src->cfg.no_reduce = 1;
        src->cfg.rows = 16;
        src->norm = nullptr;
        src->shared = nullptr;
        src->router = "blk.0.ffn_gate_inp.weight";
        src->router_bias = "blk.0.exp_probs_b.bias";
        src->experts = "blk.0.experts";
    };

    auto make_wire = [](RadBuilder* b, const Geom& g, const MoeQEXL3::Config& c) {
        MoeQEXL3::Wire w{};
        w.x = rad::arch::decl_b(b, "x", RAD_BF16, { g.max_tok, g.n_embd });
        w.h.x = rad::arch::decl_b(b, "hx", RAD_BF16, { g.max_tok, g.n_embd });
        w.route = rad::arch::decl_b(b, "route", RAD_BF16, { g.max_tok, c.router_k });
        w.logits = rad::arch::decl_b(b, "logits", RAD_BF16, { g.max_tok, c.n_expert_all });
        w.ids = rad::arch::decl_b(b, "ids", RAD_I32, { g.max_tok, c.top_k });
        w.ew = rad::arch::decl_b(b, "ew", RAD_F32, { g.max_tok, c.top_k });
        w.eoff = rad::arch::decl_b(b, "eoff", RAD_I32, { c.n_expert + 1 });
        w.ecnt = rad::arch::decl_b(b, "ecnt", RAD_I32, { c.n_expert });
        w.sorted = rad::arch::decl_b(b, "sorted", RAD_I32, { c.rows * c.top_k });
        w.edn = rad::arch::decl_b(b, "edn", RAD_BF16, { c.rows * c.top_k, g.n_embd });
        return w;
    };

    {   /* valid ungated exl3i probe + declare + step */
        RadBuilder b = setup_builder(0);
        Names nm;
        Geom g{};
        MoeQEXL3::Src src{};
        make_geom_and_src(&g, &src);
        assert(MoeQEXL3::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_exl3i == 1);
        bool saw_up_map = false;
        for (const auto& mp : b.maps)
            if (mp.declared == "blk.0.ffn_up_exps.0.weight") saw_up_map = true;
        assert(saw_up_map);
        MoeQEXL3::Wire w = make_wire(&b, g, src.cfg);
        MoeQEXL3 moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);

        const RecOp *up_op = nullptr, *dn_op = nullptr;
        for (const auto& op : b.ops) {
            if (op.op == EXL3I_OP_MOE_UP) up_op = &op;
            if (op.op == EXL3I_OP_MOE_DN) dn_op = &op;
            assert(op.op != EXL3I_OP_MOE_GU);
        }
        assert(up_op && dn_op);
        assert((int)up_op->w.size() == 4 * 8);
        assert((int)dn_op->w.size() == 3 * 8);
        bool saw_act = false, saw_N = false, saw_K = false, saw_hrot = false;
        for (const auto& pr : up_op->p) {
            if (pr.key == "act" && pr.sval == "relu2") saw_act = true;
            if (pr.key == "N" && pr.ival == 256) saw_N = true;
            if (pr.key == "K" && pr.ival == 1024) saw_K = true;
            if (pr.key == "h_rot" && pr.ival == 1) saw_hrot = true;
        }
        assert(saw_act && saw_N && saw_K && saw_hrot);

        RadCtx c{};
        int32_t toks[4] = {0}, out[1] = {0}, cu[3] = {0, 4, 4};
        RadBatch batch{};
        batch.n_tok = 4; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks; batch.out_ids = out; batch.cu_seqlens = cu;
        moe.step(&c, &batch);
        bool issued_up = false, issued_dn = false;
        for (const auto& is : c.issues) {
            const RecOp* d = b.op_of(is.op);
            if (!d) continue;
            if (d->op == EXL3I_OP_MOE_UP) issued_up = true;
            if (d->op == EXL3I_OP_MOE_DN) issued_dn = true;
        }
        assert(issued_up && issued_dn);
    }
    {   /* stacked up weight refused */
        RadBuilder b = setup_builder(1);
        Names nm;
        Geom g{};
        MoeQEXL3::Src src{};
        make_geom_and_src(&g, &src);
        assert(MoeQEXL3::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeQEXL3::Wire w = make_wire(&b, g, src.cfg);
        MoeQEXL3 moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_DTYPE);
    }
    std::printf("  -> OK\n");
}

int main() {
    test_decl_exl3_weight_span_col();
    test_decl_exl3_weight_span_row_parts();
    test_moe_exl3i_ungated();
    std::printf("PASS\n");
    return 0;
}
