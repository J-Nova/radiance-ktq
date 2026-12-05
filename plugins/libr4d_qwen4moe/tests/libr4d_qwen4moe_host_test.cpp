/* libr4d_qwen4moe_host_test.cpp -- host unit tests for libr4d_qwen4moe schema, kernel row,
 * chaining level, and shape hook (builds and runs without ROCm). */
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
    CHECK_EQ(rad_kernel_schema_count(), 1);
    const RadOpSchema* qs = rad_kernel_schema_at(0);
    REQUIRE(qs != nullptr);
    CHECK(std::strcmp(qs->op, "qsa_score") == 0);
    CHECK_EQ(qs->n_params, 6);
    CHECK_EQ(qs->n_operands, 6);
}

TEST(kernel_row_covers_qsa_h16_with_level2_chaining) {
    CHECK_EQ(rad_kernel_count(), 1);
    const RadKernelInfo* q16 = rad_kernel_at(0);
    REQUIRE(q16 != nullptr);
    CHECK(std::strcmp(q16->name, "qsa_score_bf16_h16") == 0);
    CHECK(std::strcmp(q16->op, "qsa_score") == 0);
    CHECK_EQ(q16->domain, (int)RAD_DOMAIN_DEVICE);
    CHECK_EQ(q16->priority, (int)R4D_PRIO_ONLY);
    CHECK(q16->launch != nullptr);
    CHECK(q16->opd_shape != nullptr);
    CHECK_EQ(rad_kernel_concurrent(0), 1);
    CHECK_EQ(rad_kernel_collective(0), 0);
    CHECK_EQ(rad_kernel_chain(0), 2);
    int64_t h_lo = -1, h_hi = -1;
    for (int i = 0; i < q16->n_constraints; ++i) {
        const RadConstraint& c = q16->constraints[i];
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_GE) h_lo = c.ival;
        if (std::strcmp(c.key, "heads") == 0 && c.op == RAD_C_LE) h_hi = c.ival;
    }
    CHECK_EQ(h_lo, 9LL);
    CHECK_EQ(h_hi, 16LL);
}

TEST(opd_shape_covers_qsa_score_h16) {
    RadOpdDesc d{};
    RadParam p_qsa[] = {
        p_int("M", 4), p_int("n", 256), p_int("heads", 16), p_int("blocks", 512),
        p_int("seqs", 1), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_qsa_score(p_qsa, 6, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 4096LL); /* 16 * 256 */
    CHECK_EQ(r4d_shape_qsa_score(p_qsa, 6, 5, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 512LL);
}

RAD_TEST_MAIN()
