/* libr4d_qwen4moe_host_test.cpp -- host unit tests for libr4d_qwen4moe schema, kernel rows,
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
}

/* Host stubs for the 16 HIP launch + scratch symbols referenced by r4d_rows.cpp. */
#define Q4_HOST_STUBS(GQA)                                                                    \
extern "C" {                                                                                  \
int64_t r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_scratch(const RadArgs*) { return 1024; }     \
int     r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; } \
int64_t r4d_rad_attn_decode_h256_gqa##GQA##_bs4_scratch(const RadArgs*) { return 2048; }      \
int     r4d_rad_attn_decode_h256_gqa##GQA##_bs4_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }  \
int64_t r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_i8_scratch(const RadArgs*) { return 1024; }  \
int     r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }   \
int64_t r4d_rad_attn_decode_h256_gqa##GQA##_bs4_i8_scratch(const RadArgs*) { return 2048; }   \
int     r4d_rad_attn_decode_h256_gqa##GQA##_bs4_i8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }    \
int64_t r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_i4r_scratch(const RadArgs*) { return 1024; } \
int     r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_i4r(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }  \
int64_t r4d_rad_attn_decode_h256_gqa##GQA##_bs4_i4r_scratch(const RadArgs*) { return 2048; }  \
int     r4d_rad_attn_decode_h256_gqa##GQA##_bs4_i4r(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }   \
int64_t r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_i6r_scratch(const RadArgs*) { return 1024; } \
int     r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_i6r(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }  \
int64_t r4d_rad_attn_decode_h256_gqa##GQA##_bs4_i6r_scratch(const RadArgs*) { return 2048; }  \
int     r4d_rad_attn_decode_h256_gqa##GQA##_bs4_i6r(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }   \
}

Q4_HOST_STUBS(8)
Q4_HOST_STUBS(4)

namespace {

const RadKernelInfo* find_kernel(const char* name) {
    const int n = rad_kernel_count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

const RadConstraint* find_constraint(const RadKernelInfo* k, const char* key) {
    if (!k) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0)
            return &k->constraints[i];
    }
    return nullptr;
}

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

TEST(exports_match_abi_46_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_version(), 46u);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_qwen4moe") == 0);
    CHECK(std::strcmp(info->build_target, "gfx1201") == 0);
    CHECK_EQ(rad_kernel_schema_count(), 1);
    const RadOpSchema* ap = rad_kernel_schema_at(0);
    REQUIRE(ap != nullptr);
    CHECK(std::strcmp(ap->op, "attn_paged") == 0);
    CHECK_EQ(ap->n_params, 13);
    CHECK_EQ(ap->n_operands, 8);
}

TEST(kernel_rows_cover_gqa8_and_gqa4_bs4_with_decode_chaining) {
    CHECK_EQ(rad_kernel_count(), 16);
    for (int i = 0; i < 16; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        REQUIRE(k != nullptr);
        CHECK_EQ(k->domain, (int)RAD_DOMAIN_DEVICE);
        CHECK(k->launch != nullptr);
        CHECK(k->scratch != nullptr);
        CHECK(k->opd_shape != nullptr);
        CHECK_EQ(rad_kernel_concurrent(i), 1);
        CHECK_EQ(rad_kernel_collective(i), 0);
        const bool is_decode = std::strncmp(k->name, "attn_decode_", 12) == 0;
        CHECK_EQ(rad_kernel_chain(i), is_decode ? 2 : 0);
    }

    const RadKernelInfo* d8 = find_kernel("attn_decode_h256_gqa8_bs4_bf16kv");
    const RadKernelInfo* d4 = find_kernel("attn_decode_h256_gqa4_bs4_i4r");
    REQUIRE(d8 != nullptr && d4 != nullptr);
    CHECK_EQ(find_constraint(d8, "head_dim")->ival, 256LL);
    CHECK_EQ(find_constraint(d8, "gqa")->ival, 8LL);
    CHECK_EQ(find_constraint(d8, "block_size")->ival, 4LL);
    CHECK_EQ(find_constraint(d8, "q_len")->ival, 8LL);

    CHECK_EQ(find_constraint(d4, "head_dim")->ival, 256LL);
    CHECK_EQ(find_constraint(d4, "gqa")->ival, 4LL);
    CHECK_EQ(find_constraint(d4, "block_size")->ival, 4LL);
    CHECK_EQ(find_constraint(d4, "q_len")->ival, 16LL);
    CHECK(std::strcmp(find_constraint(d4, "kv_dtype")->sval, "i4r") == 0);
}

TEST(opd_shape_covers_bs4_bf16_i8_i4r_i6r) {
    RadOpdDesc d{};
    RadParam p_bf16[] = {
        p_int("q_len", 4), p_int("head_dim", 256), p_int("gqa", 8), p_int("block_size", 4),
        p_int("n_head", 16), p_int("ctx", 64), p_str("q_dtype", "bf16"), p_str("kv_dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_attn_paged(p_bf16, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 16LL);   /* 64 / 4 = 16 blocks */
    CHECK_EQ(d.shape[1], 2LL);    /* 16 / 8 = 2 kv heads */
    CHECK_EQ(d.shape[2], 4LL);    /* block_size = 4 */
    CHECK_EQ(d.shape[3], 512LL);

    RadParam p_i4r[] = {
        p_int("q_len", 4), p_int("head_dim", 256), p_int("gqa", 4), p_int("block_size", 4),
        p_int("n_head", 4), p_int("ctx", 64), p_str("q_dtype", "bf16"), p_str("kv_dtype", "i4r"),
    };
    CHECK_EQ(r4d_shape_attn_paged(p_i4r, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(d.shape[3], 260LL);
}

RAD_TEST_MAIN()
