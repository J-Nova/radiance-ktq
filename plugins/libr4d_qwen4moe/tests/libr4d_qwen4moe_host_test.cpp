// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* libr4d_qwen4moe_host_test.cpp -- host unit tests for libr4d_qwen4moe schemas, kernel rows,
 * priorities, chaining/collective/concurrency flags, and shape hooks (builds without ROCm). */
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_test.h"

#include <cstdint>
#include <cstring>

extern "C" {
uint32_t             rad_plugin_abi_version(void);
uint64_t             rad_plugin_abi_layout(void);
const RadPluginInfo* rad_plugin_info(void);
int                  rad_kernel_schema_count(void);
const RadOpSchema*   rad_kernel_schema_at(int);
int                  rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int);
int                  rad_kernel_concurrent(int);
int                  rad_kernel_chain(int);
int                  rad_kernel_collective(int);

int     r4d_rad_qsa_score_h16(const RadArgs*, RadStream)              { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_hc_read_scratch(const RadArgs*)                       { return 0; }
int     r4d_rad_gather_hc_write(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_read(const RadArgs*, RadStream)       { return RAD_E_UNSUPPORTED; }
int     r4d_rad_q4_ar_init(const RadParam*, int, int, int, void**)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_q4_ar_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void    r4d_rad_q4_ar_fini(void*)                                     {}
int     r4d_rad_ar_hc_write_read(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_gather_hc_write_read(const RadArgs*, RadStream)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_router_topk_f32(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_router_topk_scatter_f32(const RadArgs*, RadStream)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_router_gemm_topk_scatter_f32_init(const RadParam*, int, int, int, void**) {
    return RAD_E_UNSUPPORTED;
}
void    r4d_rad_router_gemm_topk_scatter_f32_fini(void*)              {}
int     r4d_rad_router_gemm_topk_scatter_f32(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
int     r4d_rad_hc_enter_f32(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int     r4d_rad_hc_write_f32(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_hc_read_f32_scratch(const RadArgs*)                   { return 0; }
int     r4d_rad_hc_read_f32(const RadArgs*, RadStream)                { return RAD_E_UNSUPPORTED; }
int     r4d_rad_hc_write_read_f32(const RadArgs*, RadStream)          { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_f32(const RadArgs*, RadStream)        { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_read_f32(const RadArgs*, RadStream)   { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_hc_write_read_f32(const RadArgs*, RadStream)       { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_gather_hc_write_read_f32(const RadArgs*, RadStream){ return RAD_E_UNSUPPORTED; }
int     r4d_rad_ple_gate_f32(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int     r4d_rad_add_f32_bf16(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_rows_f32(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
}

namespace {

RadParam p_int(const char* k, long long v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

const RadKernelInfo* find_kernel(const char* name, int* idx_out = nullptr) {
    const int n = rad_kernel_count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) {
            if (idx_out) *idx_out = i;
            return k;
        }
    }
    return nullptr;
}

const RadOpSchema* find_schema(const char* op) {
    const int n = rad_kernel_schema_count();
    for (int i = 0; i < n; ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

}  /* namespace */

TEST(exports_match_abi_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_qwen4moe") == 0);
    CHECK(std::strcmp(info->build_target, "gfx1201") == 0);

    CHECK_EQ(rad_kernel_schema_count(), 19);

    const RadOpSchema* qs = find_schema("qsa_score");
    REQUIRE(qs != nullptr);
    CHECK_EQ(qs->n_params, 7);
    CHECK_EQ(qs->n_operands, 7);

    /* Stock v2.13.0 ops must not be shadowed by libr4d_qwen4moe. */
    CHECK(find_schema("dflash_conv_had_quant_i8g") == nullptr);
    CHECK(find_schema("dflash_conv_add_rmsnorm") == nullptr);
    CHECK(find_schema("qsa_work_bkey_tail") == nullptr);
    CHECK(find_schema("hc_enter") == nullptr);
    CHECK(find_schema("hc_write") == nullptr);
    CHECK(find_schema("hc_read") == nullptr);
    CHECK(find_schema("hc_write_read") == nullptr);
    CHECK(find_schema("router_topk") == nullptr);
    CHECK(find_schema("router_topk_scatter") == nullptr);
    CHECK(find_schema("router_gemm_topk_scatter") == nullptr);
    CHECK(find_schema("ple_gate") == nullptr);
    CHECK(find_schema("add") == nullptr);
    CHECK(find_schema("gather_rows") == nullptr);

    CHECK(find_schema("gather_hc_write") != nullptr);
    CHECK(find_schema("gather_hc_write_read") != nullptr);
    CHECK(find_schema("ar_hc_write_read") != nullptr);
    CHECK(find_schema("ar_gather_hc_write_read") != nullptr);
    const RadOpSchema* rt = find_schema("router_topk_f32");
    REQUIRE(rt != nullptr);
    CHECK_EQ(rt->n_params, 5);
    CHECK_EQ(rt->n_operands, 3);

    const RadOpSchema* rts = find_schema("router_topk_scatter_f32");
    REQUIRE(rts != nullptr);
    CHECK_EQ(rts->n_params, 8);
    CHECK_EQ(rts->n_operands, 6);

    const RadOpSchema* rgts = find_schema("router_gemm_topk_scatter_f32");
    REQUIRE(rgts != nullptr);
    CHECK_EQ(rgts->n_params, 9);
    CHECK_EQ(rgts->n_operands, 10);

    CHECK(find_schema("hc_enter_f32") != nullptr);
    CHECK(find_schema("hc_write_f32") != nullptr);
    CHECK(find_schema("hc_read_f32") != nullptr);
    CHECK(find_schema("hc_write_read_f32") != nullptr);
    CHECK(find_schema("gather_hc_write_f32") != nullptr);
    CHECK(find_schema("gather_hc_write_read_f32") != nullptr);
    CHECK(find_schema("ar_hc_write_read_f32") != nullptr);
    CHECK(find_schema("ar_gather_hc_write_read_f32") != nullptr);
    CHECK(find_schema("ple_gate_f32") != nullptr);
    CHECK(find_schema("add_f32_bf16") != nullptr);
    CHECK(find_schema("gather_rows_f32") != nullptr);
}

TEST(all_kernel_rows_have_level2_chaining_and_proper_flags) {
    CHECK_EQ(rad_kernel_count(), 23);
    for (int i = 0; i < rad_kernel_count(); ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        REQUIRE(k != nullptr);
        CHECK_EQ(k->domain, (int)RAD_DOMAIN_DEVICE);
        CHECK(k->launch != nullptr);
        CHECK(k->opd_shape != nullptr);
        CHECK_EQ(rad_kernel_chain(i), 2);
        const int exp_prio = (std::strcmp(k->name, "qsa_score_bf16_h16") == 0)
                                 ? (int)R4D_PRIO_QWEN4 : (int)R4D_PRIO_ONLY;
        CHECK_EQ(k->priority, exp_prio);
        const bool is_ar      = (std::strncmp(k->name, "ar_", 3) == 0);
        const bool is_gwr     = (std::strncmp(k->name, "gather_hc_write_read", 20) == 0);
        const bool is_rgts    = (std::strcmp(k->name, "router_gemm_topk_scatter_f32") == 0);
        const bool is_hcr_f32 = (std::strcmp(k->name, "hc_read_f32") == 0) ||
                                (std::strcmp(k->name, "hc_write_read_f32") == 0);
        CHECK_EQ(rad_kernel_collective(i), is_ar ? 1 : 0);
        CHECK_EQ(rad_kernel_concurrent(i), (is_ar || is_gwr || is_rgts || is_hcr_f32) ? 0 : 1);
        if (is_ar || is_rgts) {
            CHECK(k->init != nullptr);
            CHECK(k->fini != nullptr);
        } else {
            CHECK(k->init == nullptr);
            CHECK(k->fini == nullptr);
        }
    }

    const RadKernelInfo* q16 = find_kernel("qsa_score_bf16_h16");
    REQUIRE(q16 != nullptr);
    int64_t h_lo = -1, h_hi = -1, blk_lo = -1;
    for (int i = 0; i < q16->n_constraints; ++i) {
        const RadConstraint& c = q16->constraints[i];
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_GE) h_lo = c.ival;
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_LE) h_hi = c.ival;
        if (std::strcmp(c.key, "blocks") == 0 && c.op == RAD_C_GE) blk_lo = c.ival;
    }
    CHECK_EQ(h_lo, 9LL);
    CHECK_EQ(h_hi, 16LL);
    CHECK_EQ(blk_lo, 1LL);

    const RadKernelInfo* gwr = find_kernel("gather_hc_write_read_bf16");
    REQUIRE(gwr != nullptr);
    CHECK(gwr->scratch != nullptr);
    const RadKernelInfo* gw = find_kernel("gather_hc_write_bf16");
    REQUIRE(gw != nullptr);
    CHECK(gw->scratch == nullptr);

    const RadKernelInfo* hcr_f = find_kernel("hc_read_f32");
    REQUIRE(hcr_f != nullptr);
    CHECK(hcr_f->scratch != nullptr);
    const RadKernelInfo* hcwr_f = find_kernel("hc_write_read_f32");
    REQUIRE(hcwr_f != nullptr);
    CHECK(hcwr_f->scratch != nullptr);
    const RadKernelInfo* hce_f = find_kernel("hc_enter_f32");
    REQUIRE(hce_f != nullptr);
    CHECK(hce_f->scratch == nullptr);
    const RadKernelInfo* ple_f = find_kernel("ple_gate_f32");
    REQUIRE(ple_f != nullptr);
    CHECK(ple_f->scratch == nullptr);
}

TEST(opd_shapes_cover_all_ops) {
    RadOpdDesc d{};

    /* 1. qsa_score */
    RadParam p_qsa[] = {
        p_int("M", 4), p_int("n", 256), p_int("heads", 16), p_int("blocks", 512),
        p_int("seqs", 1), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_qsa_score(p_qsa, 6, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 4096LL);
    CHECK_EQ(r4d_shape_qsa_score(p_qsa, 6, 5, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 512LL);
    CHECK_EQ(r4d_shape_qsa_score(p_qsa, 6, 6, &d), RAD_OK);
    CHECK((d.flags & RAD_OPD_F_ABSENT) != 0);

    /* 2. TP1/TP2 HyperConn junctions */
    RadParam p_r[] = {
        p_int("M", 4), p_int("n", 2048), p_int("hc", 4), p_int("lowrank", 320),
        p_int("inject", 1), p_int("group", 128), p_int("rotate", 1), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_ar_hc_write_read(p_r, 8, 7, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 2048LL);

    RadParam p_g[] = {
        p_int("M", 4), p_int("n", 2048), p_int("hc", 4), p_int("top_k", 8),
        p_int("lowrank", 320), p_int("inject", 1), p_int("group", 0), p_int("rotate", 0),
        p_str("dtype", "bf16"), p_str("act", "sigmoid"),
    };
    CHECK_EQ(r4d_shape_gather_hc_write(p_g, 10, 0, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 32LL);
    CHECK_EQ(d.shape[1], 2048LL);
    CHECK_EQ(r4d_shape_gather_hc_write_read(p_g, 10, 12, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 2048LL);

    /* 3. F32 router ops */
    RadParam p_rt[] = {
        p_int("M", 16), p_int("n_expert", 256), p_int("top_k", 8), p_int("norm", 1),
        p_str("dtype", "f32"),
    };
    CHECK_EQ(r4d_shape_router_topk_f32(p_rt, 5, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 16LL);
    CHECK_EQ(d.shape[1], 256LL);
    CHECK_EQ(r4d_shape_router_topk_f32(p_rt, 5, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.shape[1], 8LL);
    CHECK_EQ(r4d_shape_router_topk_f32(p_rt, 5, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[1], 8LL);

    RadParam p_rt_bad[] = {
        p_int("M", 16), p_int("n_expert", 256), p_int("top_k", 8), p_int("norm", 1),
        p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_router_topk_f32(p_rt_bad, 5, 0, &d), RAD_E_UNSUPPORTED);

    RadParam p_rts[] = {
        p_int("M", 8), p_int("n_expert", 256), p_int("n_local", 128), p_int("top_k", 8),
        p_int("norm", 1), p_str("dtype", "f32"),
    };
    CHECK_EQ(r4d_shape_router_topk_scatter_f32(p_rts, 6, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(r4d_shape_router_topk_scatter_f32(p_rts, 6, 3, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.shape[0], 64LL);
    CHECK_EQ(r4d_shape_router_topk_scatter_f32(p_rts, 6, 4, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 129LL);
    CHECK_EQ(r4d_shape_router_topk_scatter_f32(p_rts, 6, 5, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 128LL);

    RadParam p_rg[] = {
        p_int("M", 8), p_int("K", 2048), p_int("n_expert", 256), p_int("n_local", 256),
        p_int("top_k", 8), p_int("norm", 1), p_str("dtype", "f32"),
    };
    CHECK_EQ(r4d_shape_router_gemm_topk_scatter_f32(p_rg, 7, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 8LL);
    CHECK_EQ(d.shape[1], 2048LL);
    CHECK_EQ(r4d_shape_router_gemm_topk_scatter_f32(p_rg, 7, 3, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[1], 256LL);
    CHECK_EQ(r4d_shape_router_gemm_topk_scatter_f32(p_rg, 7, 5, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[1], 8LL);
    CHECK_EQ(r4d_shape_router_gemm_topk_scatter_f32(p_rg, 7, 9, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 8LL);
    CHECK_EQ(d.shape[1], 1LL);

    /* 4. F32 residual HyperConn, junctions, PLE, add, gather_rows */
    RadParam p_hf[] = {
        p_int("M", 4), p_int("n", 2048), p_int("hc", 4), p_int("lowrank", 320),
        p_int("inject", 1), p_int("group", 128), p_int("rotate", 1), p_str("dtype", "f32"),
    };
    CHECK_EQ(r4d_shape_hc_enter_f32(p_hf, 8, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(r4d_shape_hc_enter_f32(p_hf, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[1], 8192LL);

    CHECK_EQ(r4d_shape_hc_write_f32(p_hf, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[1], 4LL);

    CHECK_EQ(r4d_shape_hc_read_f32(p_hf, 8, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(r4d_shape_hc_read_f32(p_hf, 8, 5, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(r4d_shape_hc_read_f32(p_hf, 8, 6, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);

    CHECK_EQ(r4d_shape_hc_write_read_f32(p_hf, 8, 11, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[1], 4LL);

    CHECK_EQ(r4d_shape_ar_hc_write_read_f32(p_hf, 8, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(r4d_shape_ar_hc_write_read_f32(p_hf, 8, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);

    RadParam p_gf[] = {
        p_int("M", 4), p_int("n", 2048), p_int("hc", 4), p_int("top_k", 8),
        p_int("lowrank", 320), p_int("inject", 1), p_int("group", 0), p_int("rotate", 0),
        p_str("dtype", "f32"), p_str("act", "sigmoid"),
    };
    CHECK_EQ(r4d_shape_gather_hc_write_f32(p_gf, 10, 7, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[1], 8192LL);
    CHECK_EQ(r4d_shape_gather_hc_write_read_f32(p_gf, 10, 12, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(r4d_shape_gather_hc_write_read_f32(p_gf, 10, 13, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);

    CHECK_EQ(r4d_shape_ple_gate_f32(p_hf, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(r4d_shape_ple_gate_f32(p_hf, 8, 6, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);

    RadParam p_add[] = { p_int("M", 8), p_int("n", 8192), p_str("dtype", "f32") };
    CHECK_EQ(r4d_shape_add_f32_bf16(p_add, 3, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(r4d_shape_add_f32_bf16(p_add, 3, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(r4d_shape_add_f32_bf16(p_add, 3, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);

    RadParam p_gr_f32[] = {
        p_int("M", 4), p_int("n", 8192), p_str("dtype", "f32"), p_str("out_dtype", "f32"),
    };
    CHECK_EQ(r4d_shape_gather_rows_f32(p_gr_f32, 4, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    RadParam p_gr_bf16[] = {
        p_int("M", 4), p_int("n", 8192), p_str("dtype", "f32"), p_str("out_dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_gather_rows_f32(p_gr_bf16, 4, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
}

RAD_TEST_MAIN()
