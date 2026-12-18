// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_qwen4_prefill_host_test.cpp -- host unit tests for libr4d_qwen4_prefill schema,
 * kernel row, priority, constraints, and shape hook. */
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

int     r4d_rad_attn_qsa_pair_ghq_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_attn_qsa_pair_ghq_i8_scratch(const RadArgs*)    { return 0; }
}

namespace {

RadParam p_int(const char* k, long long v) {
    RadParam p{};
    p.key = k; p.kind = RAD_P_INT; p.ival = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key = k; p.kind = RAD_P_STR; p.sval = s;
    return p;
}

const RadKernelInfo* find_kernel(const char* name) {
    for (int i = 0; i < rad_kernel_count(); ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

const RadOpSchema* find_schema(const char* op) {
    for (int i = 0; i < rad_kernel_schema_count(); ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

}  /* namespace */

TEST(exports_and_schema_match_abi) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());

    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_qwen4_prefill") == 0);
    CHECK(std::strcmp(info->build_target, "gfx1201") == 0);

    CHECK_EQ(rad_kernel_schema_count(), 1);
    const RadOpSchema* sa = find_schema("attn_paged_gate_had_quant");
    REQUIRE(sa != nullptr);
    CHECK_EQ(sa->n_params, 14);
    CHECK_EQ(sa->n_operands, 11);
}

TEST(kernel_row_priority_and_flags) {
    CHECK_EQ(rad_kernel_count(), 2);
    const char* names[2] = {
        "attn_qsa_pair_ghq_h256_gqa8_bs4_i8",
        "attn_qsa_quad_ghq_h256_gqa4_bs4_i8",
    };
    for (int i = 0; i < 2; ++i) {
        const RadKernelInfo* ka = find_kernel(names[i]);
        REQUIRE(ka != nullptr);
        CHECK(std::strcmp(ka->op, "attn_paged_gate_had_quant") == 0);
        CHECK_EQ(ka->domain, (int)RAD_DOMAIN_DEVICE);
        CHECK_EQ(ka->priority, (int)R4D_PRIO_QWEN4_PREFILL);
        CHECK(ka->launch != nullptr);
        CHECK(ka->scratch != nullptr);
        CHECK(ka->opd_shape != nullptr);
        CHECK(ka->replaces != nullptr);
        CHECK_EQ(rad_kernel_concurrent(i), 1);
        CHECK_EQ(rad_kernel_chain(i), 2);
        CHECK_EQ(rad_kernel_collective(i), 0);
    }
    CHECK_EQ(rad_kernel_chain(-1), 0);
    CHECK_EQ(rad_kernel_chain(2), 0);
}

TEST(fuse_hook_describes_attn_paged_and_gate_had_quant) {
    const RadKernelInfo* ka = find_kernel("attn_qsa_pair_ghq_h256_gqa8_bs4_i8");
    REQUIRE(ka != nullptr && ka->replaces != nullptr);

    RadParam pa[] = {
        p_int("q_len", 1), p_int("head_dim", 256), p_int("gqa", 8), p_int("block_size", 4),
        p_int("causal", 1), p_int("window", 0), p_str("q_dtype", "bf16"), p_str("kv_dtype", "i8"),
        p_int("n_head", 8), p_int("max_seqs", 4), p_int("max_ctx", 4096), p_int("group", 128),
        p_str("act", "sigmoid"),
    };
    const int np = (int)(sizeof(pa) / sizeof(pa[0]));
    /* Omit optional k_descale (4) and cu_seqlens (6); keep v_descale (5) present. */
    const uint64_t mask = RAD_FUSE_PRESENT_ALL & ~((1ull << 4) | (1ull << 6));

    RadFuseStep s0{};
    CHECK_EQ(ka->replaces(pa, np, mask, 0, &s0), RAD_OK);
    CHECK(s0.op != nullptr && std::strcmp(s0.op, "attn_paged") == 0);
    CHECK_EQ(s0.n_from, 8);
    CHECK_EQ(s0.from[4], (int16_t)RAD_FUSE_NONE);
    CHECK_EQ(s0.from[5], (int16_t)5);
    CHECK_EQ(s0.from[6], (int16_t)RAD_FUSE_NONE);
    CHECK_EQ(s0.from[7], (int16_t)7);

    RadFuseStep s1{};
    CHECK_EQ(ka->replaces(pa, np, mask, 1, &s1), RAD_OK);
    CHECK(s1.op != nullptr && std::strcmp(s1.op, "gate_had_quant_i8g") == 0);
    CHECK_EQ(rad_param_geti(s1.p, s1.n_p, "M", 0), 32LL);
    CHECK_EQ(rad_param_geti(s1.p, s1.n_p, "n", 0), 256LL);
    CHECK_EQ(rad_param_geti(s1.p, s1.n_p, "group", 0), 128LL);
    CHECK_EQ(s1.n_from, 5);
    CHECK_EQ(s1.from[0], (int16_t)8);
    CHECK_EQ(s1.from[1], (int16_t)7);
    CHECK_EQ(s1.from[4], (int16_t)7);

    RadFuseStep s2{};
    CHECK_EQ(ka->replaces(pa, np, mask, 2, &s2), RAD_E_NOTFOUND);
}

TEST(opd_shape_works) {
    RadOpdDesc d{};
    RadParam pa[] = {
        p_int("q_len", 1), p_int("head_dim", 256), p_int("gqa", 8), p_int("block_size", 4),
        p_int("n_head", 16), p_int("max_seqs", 64), p_int("max_ctx", 2048), p_int("group", 128),
        p_str("q_dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_attn_qsa_ghq(pa, 9, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 64LL);
    CHECK_EQ(d.shape[1], 16LL);
    CHECK_EQ(d.shape[2], 256LL);
    CHECK_EQ(r4d_shape_attn_qsa_ghq(pa, 9, 9, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I8);
    CHECK_EQ(d.shape[0], 1024LL);
    CHECK_EQ(d.shape[1], 256LL);

    /* TP4 shape (gqa=4, n_head=4, kv_heads=1) */
    RadParam p4[] = {
        p_int("q_len", 1), p_int("head_dim", 256), p_int("gqa", 4), p_int("block_size", 4),
        p_int("n_head", 4), p_int("max_seqs", 64), p_int("max_ctx", 2048), p_int("group", 128),
        p_str("q_dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_attn_qsa_ghq(p4, 9, 0, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 64LL);
    CHECK_EQ(d.shape[1], 4LL);
    CHECK_EQ(d.shape[2], 256LL);
    CHECK_EQ(r4d_shape_attn_qsa_ghq(p4, 9, 1, &d), RAD_OK);
    CHECK_EQ(d.shape[1], 1LL);
    CHECK_EQ(r4d_shape_attn_qsa_ghq(p4, 9, 9, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 256LL);
    CHECK_EQ(d.shape[1], 256LL);
}

RAD_TEST_MAIN()
