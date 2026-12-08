// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_bailing_host_test.cpp -- host unit tests for libr4d_bailing schemas, kernel rows,
 * shape hooks, and KFD topology check (builds and runs without ROCm). */
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_test.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

/* ABI exports from r4d_rows.cpp (no ROCm dependency). */
extern "C" {
uint32_t             rad_plugin_abi_version(void);
uint64_t             rad_plugin_abi_layout(void);
const RadPluginInfo* rad_plugin_info(void);
int                  rad_plugin_open(void);
int                  rad_kernel_schema_count(void);
const RadOpSchema*   rad_kernel_schema_at(int);
int                  rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int);
int                  rad_kernel_concurrent(int);
int                  rad_kernel_chain(int);
int                  rad_kernel_collective(int);
}

/* Minimal host link stubs for HIP launch symbols referenced by r4d_rows.cpp. */
extern "C" {
int r4d_rad_mla_expand_paged_wmma(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_mla_expand_rows_wmma(const RadArgs*, RadStream)  { return RAD_E_UNSUPPORTED; }
}

namespace {

const RadOpSchema* find_schema(const char* op) {
    const int n = rad_kernel_schema_count();
    for (int i = 0; i < n; ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

const RadKernelInfo* find_kernel(const char* name) {
    const int n = rad_kernel_count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

const RadConstraint* find_constraint(const RadKernelInfo* k, const char* key, int op) {
    if (!k) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0 &&
            k->constraints[i].op == op) {
            return &k->constraints[i];
        }
    }
    return nullptr;
}

RadParam p_int(const char* k, long long v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

} /* namespace */

TEST(exports_match_abi_48_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_version(), 48u);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_bailing") == 0);
    CHECK(std::strcmp(info->build_target, "gfx1201") == 0);
    CHECK(rad_kernel_schema_at(-1) == nullptr);
    CHECK(rad_kernel_schema_at(rad_kernel_schema_count()) == nullptr);
    CHECK(rad_kernel_at(-1) == nullptr);
    CHECK(rad_kernel_at(rad_kernel_count()) == nullptr);
}

TEST(kfd_topology_line_parser_handles_cpu_gfx12_and_non_gfx12) {
    namespace fs = std::filesystem;

    /* Missing directory stays loaded (host tools and build checks). */
    CHECK_EQ(r4d_bailing_check_kfd_topology(radtest::tmp_path("no-such-kfd-dir").c_str()), RAD_OK);

    /* CPU-only node with non-numeric tokens must not desync fgets+sscanf. */
    const std::string cpu_dir = radtest::make_tmp_dir("kfd-cpu");
    fs::create_directories(cpu_dir + "/0");
    radtest::write_file(cpu_dir + "/0/properties",
                        "cpu_cores_count 32\n"
                        "vendor_name AuthenticAMD extra_token\n"
                        "gfx_target_version 0\n");
    CHECK_EQ(r4d_bailing_check_kfd_topology(cpu_dir.c_str()), RAD_OK);

    /* Non-gfx12 GPU node (e.g. gfx1100 = 110000) is refused. */
    const std::string gfx11_dir = radtest::make_tmp_dir("kfd-gfx11");
    fs::create_directories(gfx11_dir + "/0");
    fs::create_directories(gfx11_dir + "/1");
    radtest::write_file(gfx11_dir + "/0/properties", "gfx_target_version 0\n");
    radtest::write_file(gfx11_dir + "/1/properties",
                        "marketing_name Radeon RX 7900\n"
                        "gfx_target_version 110000\n");
    CHECK_EQ(r4d_bailing_check_kfd_topology(gfx11_dir.c_str()), RAD_E_UNSUPPORTED);

    /* Mixed host with gfx11 + gfx1201 stays loaded. */
    const std::string gfx12_dir = radtest::make_tmp_dir("kfd-gfx12");
    fs::create_directories(gfx12_dir + "/0");
    fs::create_directories(gfx12_dir + "/1");
    fs::create_directories(gfx12_dir + "/2");
    radtest::write_file(gfx12_dir + "/0/properties", "gfx_target_version 0\n");
    radtest::write_file(gfx12_dir + "/1/properties", "gfx_target_version 110000\n");
    radtest::write_file(gfx12_dir + "/2/properties",
                        "name_with_spaces foo bar baz\n"
                        "gfx_target_version 120001\n");
    CHECK_EQ(r4d_bailing_check_kfd_topology(gfx12_dir.c_str()), RAD_OK);
}

TEST(schemas_match_stock_mla_expand_contracts) {
    CHECK_EQ(rad_kernel_schema_count(), 2);

    const RadOpSchema* ep = find_schema("mla_expand_paged");
    const RadOpSchema* er = find_schema("mla_expand_rows");
    REQUIRE(ep != nullptr && er != nullptr);

    /* mla_expand_paged: 9 params, 7 operands. */
    CHECK_EQ(ep->n_params, 9);
    CHECK_EQ(ep->n_operands, 7);
    const char* ep_pkeys[9] = {
        "M", "heads", "latent_dim", "rope_dim", "block_size",
        "n_seq", "slots", "offset", "dtype",
    };
    for (int i = 0; i < 9; ++i) {
        CHECK(std::strcmp(ep->params[i].key, ep_pkeys[i]) == 0);
        CHECK_EQ(ep->params[i].role, 0);
    }
    CHECK_EQ(ep->params[7].required, (int)RAD_OPTIONAL);
    CHECK_EQ(ep->params[8].type, (int)RAD_P_STR);
    CHECK_EQ(ep->params[8].required, (int)RAD_REQUIRED);

    const char* ep_onames[7] = {
        "kv", "block_table", "seqused", "kv_b", "out", "offset", "extent",
    };
    const int ep_oroles[7] = {
        RAD_OPD_IN, RAD_OPD_IN, RAD_OPD_IN, RAD_OPD_WEIGHT, RAD_OPD_OUT, RAD_OPD_IN, RAD_OPD_OUT,
    };
    for (int i = 0; i < 7; ++i) {
        CHECK(std::strcmp(ep->operands[i].name, ep_onames[i]) == 0);
        CHECK_EQ(ep->operands[i].role, ep_oroles[i]);
        CHECK_EQ(ep->operands[i].optional, 0);
    }

    /* mla_expand_rows: 8 params, 5 operands. */
    CHECK_EQ(er->n_params, 8);
    CHECK_EQ(er->n_operands, 5);
    const char* er_pkeys[8] = {
        "M", "heads", "latent_dim", "rope_dim", "block_size", "n_seq", "slots", "dtype",
    };
    for (int i = 0; i < 8; ++i) {
        CHECK(std::strcmp(er->params[i].key, er_pkeys[i]) == 0);
        CHECK_EQ(er->params[i].required, (int)RAD_REQUIRED);
        CHECK_EQ(er->params[i].role, 0);
    }
    CHECK_EQ(er->params[7].type, (int)RAD_P_STR);

    const char* er_onames[5] = { "x", "kv_b", "cu", "out", "pages" };
    const int er_oroles[5]   = {
        RAD_OPD_IN, RAD_OPD_WEIGHT, RAD_OPD_IN, RAD_OPD_OUT, RAD_OPD_OUT,
    };
    const int er_oopt[5]     = { 0, 0, 0, 0, 1 };
    for (int i = 0; i < 5; ++i) {
        CHECK(std::strcmp(er->operands[i].name, er_onames[i]) == 0);
        CHECK_EQ(er->operands[i].role, er_oroles[i]);
        CHECK_EQ(er->operands[i].optional, er_oopt[i]);
    }
}

TEST(kernel_rows_priority_and_constraints_are_valid) {
    CHECK_EQ(rad_kernel_count(), 2);

    const RadKernelInfo* kp = find_kernel("mla_expand_paged_wmma_bf16");
    const RadKernelInfo* kr = find_kernel("mla_expand_rows_wmma_bf16");
    REQUIRE(kp != nullptr && kr != nullptr);

    CHECK(std::strcmp(kp->op, "mla_expand_paged") == 0);
    CHECK(std::strcmp(kr->op, "mla_expand_rows") == 0);
    CHECK_EQ(kp->domain, (int)RAD_DOMAIN_DEVICE);
    CHECK_EQ(kr->domain, (int)RAD_DOMAIN_DEVICE);
    CHECK_EQ(kp->priority, 250);
    CHECK_EQ(kr->priority, 250);
    CHECK(kp->launch != nullptr && kp->opd_shape != nullptr);
    CHECK(kr->launch != nullptr && kr->opd_shape != nullptr);

    CHECK_EQ(rad_kernel_concurrent(0), 1);
    CHECK_EQ(rad_kernel_concurrent(1), 1);
    CHECK_EQ(rad_kernel_concurrent(2), 0);
    CHECK_EQ(rad_kernel_chain(0), 0);
    CHECK_EQ(rad_kernel_chain(1), 0);
    CHECK_EQ(rad_kernel_collective(0), 0);
    CHECK_EQ(rad_kernel_collective(1), 0);

    REQUIRE(find_constraint(kp, "latent_dim", RAD_C_EQ) != nullptr);
    CHECK_EQ(find_constraint(kp, "latent_dim", RAD_C_EQ)->ival, 512LL);
    REQUIRE(find_constraint(kp, "rope_dim", RAD_C_EQ) != nullptr);
    CHECK_EQ(find_constraint(kp, "rope_dim", RAD_C_EQ)->ival, 64LL);
    REQUIRE(find_constraint(kp, "block_size", RAD_C_LE) != nullptr);
    CHECK_EQ(find_constraint(kp, "block_size", RAD_C_LE)->ival, 256LL);
    REQUIRE(find_constraint(kp, "dtype", RAD_C_IN) != nullptr);
    CHECK(std::strcmp(find_constraint(kp, "dtype", RAD_C_IN)->sval, "bf16") == 0);

    REQUIRE(find_constraint(kr, "latent_dim", RAD_C_EQ) != nullptr);
    CHECK_EQ(find_constraint(kr, "latent_dim", RAD_C_EQ)->ival, 512LL);
    REQUIRE(find_constraint(kr, "rope_dim", RAD_C_EQ) != nullptr);
    CHECK_EQ(find_constraint(kr, "rope_dim", RAD_C_EQ)->ival, 64LL);
    REQUIRE(find_constraint(kr, "heads", RAD_C_LE) != nullptr);
    CHECK_EQ(find_constraint(kr, "heads", RAD_C_LE)->ival, 64LL);
}

TEST(shape_hooks_match_stock_libr4d_shapes) {
    /* mla_expand_paged: M=2048, heads=16, L=512, R=64, bs=16, off=2048, ns=2. */
    RadParam ep[] = {
        p_int("M", 2048), p_int("heads", 16), p_int("latent_dim", 512), p_int("rope_dim", 64),
        p_int("block_size", 16), p_int("offset", 2048), p_int("n_seq", 2), p_str("dtype", "bf16"),
    };
    RadOpdDesc d{};
    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.rank, 4u);
    CHECK_EQ(d.shape[0], 256LL); /* (2048 + 2048 + 15) / 16 */
    CHECK_EQ(d.shape[1], 1LL);
    CHECK_EQ(d.shape[2], 16LL);
    CHECK_EQ(d.shape[3], 576LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.rank, 2u);
    CHECK_EQ(d.shape[0], 2LL);
    CHECK_EQ(d.shape[1], 256LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 2, &d), RAD_OK);
    CHECK_EQ(d.rank, 1u);
    CHECK_EQ(d.shape[0], 2LL);
    CHECK_EQ(d.idx_const, 4096LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 3, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.rank, 2u);
    CHECK_EQ(d.shape[0], 4096LL); /* 16 * 256 */
    CHECK_EQ(d.shape[1], 512LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 4, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.rank, 4u);
    CHECK_EQ(d.shape[0], 256LL); /* 2 * (2048 / 16) */
    CHECK_EQ(d.shape[1], 16LL);
    CHECK_EQ(d.shape[2], 16LL);
    CHECK_EQ(d.shape[3], 512LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 5, &d), RAD_OK);
    CHECK_EQ(d.rank, 1u);
    CHECK_EQ(d.shape[0], 2LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 6, &d), RAD_OK);
    CHECK_EQ(d.rank, 1u);
    CHECK_EQ(d.shape[0], 2LL);
    CHECK_EQ(d.idx_const, 2048LL);

    CHECK_EQ(r4d_shape_mla_expand_paged(ep, 8, 7, &d), RAD_E_SHAPE);

    RadParam ep_bad[] = {
        p_int("M", 16), p_int("heads", 16), p_int("latent_dim", 512), p_int("rope_dim", 64),
        p_int("block_size", 16), p_int("offset", -1), p_int("n_seq", 1),
    };
    CHECK_EQ(r4d_shape_mla_expand_paged(ep_bad, 7, 0, &d), RAD_E_UNSUPPORTED);

    /* mla_expand_rows: M=100, heads=16, L=512, R=64, bs=16, ns=3. */
    RadParam er[] = {
        p_int("M", 100), p_int("heads", 16), p_int("latent_dim", 512), p_int("rope_dim", 64),
        p_int("block_size", 16), p_int("n_seq", 3), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_mla_expand_rows(er, 7, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.rank, 2u);
    CHECK_EQ(d.shape[0], 100LL);
    CHECK_EQ(d.shape[1], 576LL);

    CHECK_EQ(r4d_shape_mla_expand_rows(er, 7, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.rank, 1u);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.flags, (uint32_t)RAD_OPD_F_IDX_CU);

    CHECK_EQ(r4d_shape_mla_expand_rows(er, 7, 3, &d), RAD_OK);
    CHECK_EQ(d.rank, 4u);
    CHECK_EQ(d.shape[0], 21LL); /* 3 * ceil(100 / 16) = 3 * 7 */
    CHECK_EQ(d.shape[1], 16LL);
    CHECK_EQ(d.shape[2], 16LL);
    CHECK_EQ(d.shape[3], 512LL);

    CHECK_EQ(r4d_shape_mla_expand_rows(er, 7, 4, &d), RAD_OK);
    CHECK_EQ(d.rank, 2u);
    CHECK_EQ(d.shape[0], 3LL);
    CHECK_EQ(d.shape[1], 21LL);

    CHECK_EQ(r4d_shape_mla_expand_rows(er, 7, 5, &d), RAD_E_SHAPE);
}

RAD_TEST_MAIN()
