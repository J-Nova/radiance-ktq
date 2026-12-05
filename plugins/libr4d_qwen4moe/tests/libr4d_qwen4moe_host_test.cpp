// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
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
int     r4d_rad_dflash_conv_had_quant_i8g(const RadArgs*, RadStream)  { return RAD_E_UNSUPPORTED; }
int     r4d_rad_dflash_conv_add_rmsnorm(const RadArgs*, RadStream)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_qsa_work_bkey_tail(const RadArgs*, RadStream)         { return RAD_E_UNSUPPORTED; }
int     r4d_rad_hc_write(const RadArgs*, RadStream)                   { return RAD_E_UNSUPPORTED; }
int     r4d_rad_hc_read(const RadArgs*, RadStream)                    { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_hc_read_scratch(const RadArgs*)                       { return 0; }
int     r4d_rad_hc_write_read(const RadArgs*, RadStream)              { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_read(const RadArgs*, RadStream)       { return RAD_E_UNSUPPORTED; }
int     r4d_rad_q4_ar_init(const RadParam*, int, int, int, void**)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_q4_ar_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void    r4d_rad_q4_ar_fini(void*)                                     {}
int     r4d_rad_ar_hc_write_read(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_gather_hc_write_read(const RadArgs*, RadStream)    { return RAD_E_UNSUPPORTED; }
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

int find_kernel_idx(const char* name) {
    int idx = -1;
    (void)find_kernel(name, &idx);
    return idx;
}

}  /* namespace */

TEST(exports_match_abi_48_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_version(), 48u);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_qwen4moe") == 0);
    CHECK(std::strcmp(info->build_target, "gfx1201") == 0);

    CHECK_EQ(rad_kernel_schema_count(), 11);

    const RadOpSchema* qs = find_schema("qsa_score");
    REQUIRE(qs != nullptr);
    CHECK_EQ(qs->n_params, 6);
    CHECK_EQ(qs->n_operands, 6);

    const RadOpSchema* dfcq = find_schema("dflash_conv_had_quant_i8g");
    REQUIRE(dfcq != nullptr);
    CHECK_EQ(dfcq->n_params, 8);
    CHECK_EQ(dfcq->n_operands, 5);

    const RadOpSchema* dfcan = find_schema("dflash_conv_add_rmsnorm");
    REQUIRE(dfcan != nullptr);
    CHECK_EQ(dfcan->n_params, 10);
    CHECK_EQ(dfcan->n_operands, 6);

    const RadOpSchema* qbt = find_schema("qsa_work_bkey_tail");
    REQUIRE(qbt != nullptr);
    CHECK_EQ(qbt->n_params, 19);
    CHECK_EQ(qbt->n_operands, 12);

    CHECK(find_schema("hc_write") != nullptr);
    const RadOpSchema* hcr = find_schema("hc_read");
    REQUIRE(hcr != nullptr);
    CHECK_EQ(hcr->n_params, 11);
    CHECK_EQ(hcr->n_operands, 11);
    CHECK_EQ(hcr->operands[4].optional, 1);
    CHECK_EQ(hcr->operands[6].optional, 1);
    const RadOpSchema* hwr = find_schema("hc_write_read");
    REQUIRE(hwr != nullptr);
    CHECK_EQ(hwr->n_params, 11);
    CHECK_EQ(hwr->n_operands, 12);
    CHECK(std::strcmp(hwr->operands[0].name, "h") == 0);
    CHECK_EQ(hwr->operands[0].role, (int)RAD_OPD_INOUT);
    CHECK_EQ(hwr->operands[4].optional, 1);
    CHECK(std::strcmp(hwr->operands[5].name, "x") == 0);
    CHECK_EQ(hwr->operands[5].role, (int)RAD_OPD_INOUT);
    CHECK_EQ(hwr->operands[6].optional, 1);
    CHECK(std::strcmp(hwr->operands[11].name, "inj_prev") == 0);
    CHECK_EQ(hwr->operands[11].role, (int)RAD_OPD_IN);
    CHECK_EQ(hwr->operands[11].optional, 0);
    CHECK(find_schema("gather_hc_write") != nullptr);
    CHECK(find_schema("gather_hc_write_read") != nullptr);
    CHECK(find_schema("ar_hc_write_read") != nullptr);
    CHECK(find_schema("ar_gather_hc_write_read") != nullptr);
}

TEST(all_kernel_rows_have_level2_chaining_and_proper_flags) {
    CHECK_EQ(rad_kernel_count(), 13);
    for (int i = 0; i < rad_kernel_count(); ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        REQUIRE(k != nullptr);
        CHECK_EQ(k->domain, (int)RAD_DOMAIN_DEVICE);
        CHECK(k->launch != nullptr);
        CHECK(k->opd_shape != nullptr);
        CHECK_EQ(rad_kernel_chain(i), 2);
        const bool is_ar = (std::strncmp(k->name, "ar_", 3) == 0);
        CHECK_EQ(rad_kernel_collective(i), is_ar ? 1 : 0);
        CHECK_EQ(rad_kernel_concurrent(i), is_ar ? 0 : 1);
        if (is_ar) {
            CHECK(k->init != nullptr);
            CHECK(k->fini != nullptr);
        } else {
            CHECK(k->init == nullptr);
            CHECK(k->fini == nullptr);
        }
    }

    const char* delta_names[4] = {
        "qsa_score_bf16_h16",
        "dflash_conv_had_quant_i8g_bf16",
        "dflash_conv_add_rmsnorm_bf16",
        "qsa_work_bkey_tail_bf16",
    };
    const char* delta_ops[4] = {
        "qsa_score",
        "dflash_conv_had_quant_i8g",
        "dflash_conv_add_rmsnorm",
        "qsa_work_bkey_tail",
    };
    for (int i = 0; i < 4; ++i) {
        const int idx = find_kernel_idx(delta_names[i]);
        REQUIRE(idx >= 0);
        const RadKernelInfo* k = rad_kernel_at(idx);
        REQUIRE(k != nullptr);
        CHECK(std::strcmp(k->op, delta_ops[i]) == 0);
        CHECK_EQ(k->priority, (int)R4D_PRIO_ONLY);
    }

    const RadKernelInfo* q16 = find_kernel("qsa_score_bf16_h16");
    REQUIRE(q16 != nullptr);
    int64_t h_lo = -1, h_hi = -1;
    for (int i = 0; i < q16->n_constraints; ++i) {
        const RadConstraint& c = q16->constraints[i];
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_GE) h_lo = c.ival;
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_LE) h_hi = c.ival;
    }
    CHECK_EQ(h_lo, 9LL);
    CHECK_EQ(h_hi, 16LL);
}

TEST(chained_hc_rows_outrank_stock_on_decode_verify_band) {
    for (const char* name : { "hc_write_bf16_chain", "hc_read_bf16_chain" }) {
        const RadKernelInfo* k = find_kernel(name);
        REQUIRE(k != nullptr);
        CHECK_EQ(k->priority, (int)R4D_PRIO_HC_CHAIN);
        CHECK(k->priority > (int)R4D_PRIO_ONLY);
        int64_t m_hi = -1;
        for (int i = 0; i < k->n_constraints; ++i) {
            if (std::strcmp(k->constraints[i].key, "M") == 0 &&
                k->constraints[i].op == RAD_C_LE)
                m_hi = k->constraints[i].ival;
        }
        CHECK_EQ(m_hi, 64LL);
    }
    const RadKernelInfo* hcr = find_kernel("hc_read_bf16_chain");
    REQUIRE(hcr != nullptr);
    CHECK(hcr->scratch != nullptr);
    const RadKernelInfo* hcw = find_kernel("hc_write_bf16_chain");
    REQUIRE(hcw != nullptr);
    CHECK(hcw->scratch == nullptr);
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

    /* 2. dflash_conv_had_quant_i8g */
    RadParam p_dfcq[] = {
        p_int("T", 8), p_int("hidden_size", 2048), p_int("taps", 2), p_int("group_size", 16),
        p_int("NG", 128), p_int("block_size", 8), p_int("group", 128), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_dflash_conv_had_quant_i8g(p_dfcq, 8, 3, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I8);
    CHECK_EQ(d.shape[0], 8LL);
    CHECK_EQ(d.shape[1], 2048LL);
    CHECK_EQ(r4d_shape_dflash_conv_had_quant_i8g(p_dfcq, 8, 4, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 8LL);
    CHECK_EQ(d.shape[1], 16LL);

    /* 3. dflash_conv_add_rmsnorm */
    RadParam p_dfcan[] = {
        p_int("T", 8), p_int("hidden_size", 2048), p_int("taps", 2), p_int("group_size", 16),
        p_int("NG", 128), p_int("block_size", 8), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_dflash_conv_add_rmsnorm(p_dfcan, 7, 4, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 2048LL);
    CHECK_EQ(r4d_shape_dflash_conv_add_rmsnorm(p_dfcan, 7, 5, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 8LL);
    CHECK_EQ(d.shape[1], 2048LL);

    /* 4. qsa_work_bkey_tail (neox and imrope) */
    RadParam p_qbt_neox[] = {
        p_int("M", 8), p_int("n", 128), p_int("ratio", 4), p_int("ring", 11),
        p_int("seqs", 2), p_int("work", 4), p_str("dtype", "bf16"), p_str("mode", "neox"),
    };
    CHECK_EQ(r4d_shape_qsa_work_bkey_tail(p_qbt_neox, 8, 7, &d), RAD_OK);
    CHECK((d.flags & RAD_OPD_F_ABSENT) != 0);
    CHECK_EQ(r4d_shape_qsa_work_bkey_tail(p_qbt_neox, 8, 9, &d), RAD_OK);
    CHECK_EQ(d.rank, 1u);
    CHECK_EQ(d.shape[0], 4LL);

    RadParam p_qbt_imrope[] = {
        p_int("M", 8), p_int("n", 128), p_int("ratio", 4), p_int("ring", 11),
        p_int("seqs", 2), p_int("work", 4), p_str("dtype", "bf16"), p_str("mode", "imrope"),
    };
    CHECK_EQ(r4d_shape_qsa_work_bkey_tail(p_qbt_imrope, 8, 7, &d), RAD_OK);
    CHECK((d.flags & RAD_OPD_F_ABSENT) == 0);
    CHECK_EQ(d.shape[0], 3LL);
    CHECK_EQ(d.shape[1], 8LL);
    CHECK_EQ(r4d_shape_qsa_work_bkey_tail(p_qbt_imrope, 8, 9, &d), RAD_OK);
    CHECK_EQ(d.rank, 2u);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 3LL);

    /* 5. HyperConn write, read, and TP1/TP2 junctions */
    RadParam p_w[] = {
        p_int("M", 8), p_int("n", 2048), p_int("hc", 4), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_hc_write(p_w, 4, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 8LL);
    CHECK_EQ(d.shape[1], 8192LL);

    RadParam p_r[] = {
        p_int("M", 4), p_int("n", 2048), p_int("hc", 4), p_int("lowrank", 320),
        p_int("inject", 1), p_int("group", 128), p_int("rotate", 1), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_hc_read(p_r, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 8192LL);
    CHECK_EQ(r4d_shape_hc_read(p_r, 8, 5, &d), RAD_OK);
    CHECK_EQ(d.shape[1], 2048LL);
    CHECK_EQ(r4d_shape_hc_read(p_r, 8, 10, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[1], 16LL);

    CHECK_EQ(r4d_shape_hc_write_read(p_r, 8, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 8192LL);
    CHECK_EQ(r4d_shape_hc_write_read(p_r, 8, 5, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[1], 2048LL);
    CHECK_EQ(r4d_shape_hc_write_read(p_r, 8, 11, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 4LL);
    CHECK_EQ(r4d_shape_hc_write_read(p_r, 8, 12, &d), RAD_E_SHAPE);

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
}

RAD_TEST_MAIN()
