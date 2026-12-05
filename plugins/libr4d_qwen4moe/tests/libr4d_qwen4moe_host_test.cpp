// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_qwen4moe_host_test.cpp -- host unit tests for libr4d_qwen4moe schemas, kernel rows,
 * chaining levels, and shape hooks (builds and runs without ROCm). */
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
int                  r4d_rad_qsa_score_h16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int                  r4d_rad_dflash_conv_had_quant_i8g(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
int                  r4d_rad_dflash_conv_add_rmsnorm(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
int                  r4d_rad_qsa_work_bkey_tail(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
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

const RadOpSchema* find_schema(const char* op) {
    const int n = rad_kernel_schema_count();
    for (int i = 0; i < n; ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

int find_kernel_idx(const char* name) {
    const int n = rad_kernel_count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return i;
    }
    return -1;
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
    CHECK_EQ(rad_kernel_schema_count(), 4);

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
}

TEST(kernel_rows_cover_all_four_with_level2_chaining) {
    CHECK_EQ(rad_kernel_count(), 4);
    const char* names[4] = {
        "qsa_score_bf16_h16",
        "dflash_conv_had_quant_i8g_bf16",
        "dflash_conv_add_rmsnorm_bf16",
        "qsa_work_bkey_tail_bf16",
    };
    const char* ops[4] = {
        "qsa_score",
        "dflash_conv_had_quant_i8g",
        "dflash_conv_add_rmsnorm",
        "qsa_work_bkey_tail",
    };
    for (int i = 0; i < 4; ++i) {
        const int idx = find_kernel_idx(names[i]);
        REQUIRE(idx >= 0);
        const RadKernelInfo* k = rad_kernel_at(idx);
        REQUIRE(k != nullptr);
        CHECK(std::strcmp(k->op, ops[i]) == 0);
        CHECK_EQ(k->domain, (int)RAD_DOMAIN_DEVICE);
        CHECK_EQ(k->priority, (int)R4D_PRIO_ONLY);
        CHECK(k->launch != nullptr);
        CHECK(k->opd_shape != nullptr);
        CHECK_EQ(rad_kernel_concurrent(idx), 1);
        CHECK_EQ(rad_kernel_collective(idx), 0);
        CHECK_EQ(rad_kernel_chain(idx), 2);
    }

    const RadKernelInfo* q16 = rad_kernel_at(find_kernel_idx("qsa_score_bf16_h16"));
    int64_t h_lo = -1, h_hi = -1;
    for (int i = 0; i < q16->n_constraints; ++i) {
        const RadConstraint& c = q16->constraints[i];
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_GE) h_lo = c.ival;
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_LE) h_hi = c.ival;
    }
    CHECK_EQ(h_lo, 9LL);
    CHECK_EQ(h_hi, 16LL);
}

TEST(opd_shapes_cover_all_four_ops) {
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
}

RAD_TEST_MAIN()
