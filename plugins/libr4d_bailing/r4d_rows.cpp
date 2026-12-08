// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 48 exports for libr4d_bailing.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), so host unit tests and schema checks build without ROCm.
 * Declares only the two decompressed MLA prefill expansion ops implemented by this plugin,
 * matching stock abi/rad_op_schemas.h for zero rad-schemas disagreements.
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_STR(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }

#define C_EQ(k, v) { (k), RAD_C_EQ, (long long)(v), nullptr }
#define C_GE(k, v) { (k), RAD_C_GE, (long long)(v), nullptr }
#define C_LE(k, v) { (k), RAD_C_LE, (long long)(v), nullptr }
#define C_IN(k, s) { (k), RAD_C_IN, 0, (s) }

/* ==================================================================================== schemas */

/* Exact mla_expand_paged schema matching stock Radiance abi/rad_op_schemas.h. */
static const RadParamSpec pMlaExpandPaged[] = {
    P_INT("M"),
    P_INT("heads"),
    P_INT("latent_dim"),
    P_INT("rope_dim"),
    P_INT("block_size"),
    P_INT("n_seq"),
    P_INT("slots"),
    P_INTO("offset"),
    P_STR("dtype"),
};
static const RadOperandSpec oMlaExpandPaged[] = {
    { "kv",          RAD_OPD_IN,     0 },
    { "block_table", RAD_OPD_IN,     0 },
    { "seqused",     RAD_OPD_IN,     0 },
    { "kv_b",        RAD_OPD_WEIGHT, 0 },
    { "out",         RAD_OPD_OUT,    0 },
    { "offset",      RAD_OPD_IN,     0 },
    { "extent",      RAD_OPD_OUT,    0 },
};

/* Exact mla_expand_rows schema matching stock Radiance abi/rad_op_schemas.h. */
static const RadParamSpec pMlaExpandRows[] = {
    P_INT("M"),
    P_INT("heads"),
    P_INT("latent_dim"),
    P_INT("rope_dim"),
    P_INT("block_size"),
    P_INT("n_seq"),
    P_INT("slots"),
    P_STR("dtype"),
};
static const RadOperandSpec oMlaExpandRows[] = {
    { "x",     RAD_OPD_IN,     0 },
    { "kv_b",  RAD_OPD_WEIGHT, 0 },
    { "cu",    RAD_OPD_IN,     0 },
    { "out",   RAD_OPD_OUT,    0 },
    { "pages", RAD_OPD_OUT,    1 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("mla_expand_paged", pMlaExpandPaged, oMlaExpandPaged,
           "A block of the latent cache rows through the sequence page table, expanded by kv_b "
           "into the decompressed prefill scratch page, page first ([pages, heads, block_size, "
           "512], one slot per sequence): K = [K_nope 128 | rope 64 | 0 64], V = [V 128 | 0 128]; "
           "dead rows expand to zero and per-sequence block extent is written."),
    SCHEMA("mla_expand_rows", pMlaExpandRows, oMlaExpandRows,
           "The batch rows in the arch row buffer (normed latent | rotated key) expanded by kv_b "
           "into the decompressed prefill scratch page, page first, each sequence into its own "
           "slot: K = [K_nope 128 | rope 64 | 0 64], V = [V 128 | 0 128]; optional identity pages "
           "table is written."),
};

/* ==================================================================================== kernels */

static const RadConstraint cMlaExpandPaged[] = {
    C_GE("M", 1),
    C_LE("M", 65535),
    C_GE("heads", 1),
    C_LE("heads", 64),
    C_EQ("latent_dim", 512),
    C_EQ("rope_dim", 64),
    C_GE("block_size", 1),
    C_LE("block_size", 256),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cMlaExpandRows[] = {
    C_GE("M", 1),
    C_LE("M", 65535),
    C_GE("heads", 1),
    C_LE("heads", 64),
    C_EQ("latent_dim", 512),
    C_EQ("rope_dim", 64),
    C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    { "mla_expand_paged_wmma_bf16", "mla_expand_paged", "attn",
      "RDNA4 BF16 WMMA latent cache block expansion through kv_b with fused RoPE copy and zero pads",
      "latent_dim=512, rope_dim=64, heads<=64, block_size<=256, M=1..65535; one page table per seq",
      "bf16 cache, weights and output; fp32 WMMA accumulation",
      RAD_DOMAIN_DEVICE, R4D_PRIO_BAILING_WMMA,
      ROW(cMlaExpandPaged), NOTUNE,
      nullptr, nullptr, r4d_rad_mla_expand_paged_wmma, nullptr, nullptr, nullptr,
      r4d_shape_mla_expand_paged, nullptr, nullptr, 0 },
    { "mla_expand_rows_wmma_bf16", "mla_expand_rows", "attn",
      "RDNA4 BF16 WMMA row buffer expansion through kv_b with fused RoPE copy and zero pads",
      "latent_dim=512, rope_dim=64, heads<=64, M=1..65535; optional scratch identity pages table",
      "bf16 rows, weights and output; fp32 WMMA accumulation",
      RAD_DOMAIN_DEVICE, R4D_PRIO_BAILING_WMMA,
      ROW(cMlaExpandRows), NOTUNE,
      nullptr, nullptr, r4d_rad_mla_expand_rows_wmma, nullptr, nullptr, nullptr,
      r4d_shape_mla_expand_rows, nullptr, nullptr, 0 },
};

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_bailing",
    "0.1.0",
    "RDNA4 (gfx1201) BF16 WMMA MLA prefill expansion kernel library for Bailing / Ling models",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* Check KFD topology under `root` using line-oriented fgets + sscanf.
 * Stay loaded when no KFD GPU node exists (host tools and build checks) or when at least one
 * gfx12 GPU node is present; refuse only when KFD lists GPUs and none is gfx12. */
extern "C" int r4d_bailing_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0;
    int gfx12 = 0;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        const int n = std::snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        if (n <= 0 || (size_t)n >= sizeof path) continue;
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            char key[64];
            unsigned long long v = 0;
            if (std::sscanf(line, "%63s %llu", key, &v) != 2) continue;
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue; /* 0: CPU node */
            card = 1;
            if (v >= 120000ull && v < 130000ull) gfx12 = 1;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_plugin_open(void) {
    return r4d_bailing_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kSchemas[i];
}

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0]));
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}

extern "C" int rad_kernel_concurrent(int i) {
    return (i >= 0 && i < rad_kernel_count()) ? 1 : 0;
}

/* Both ops are prefill-only and unchained (no r4dchain device entry points). */
extern "C" int rad_kernel_chain(int) {
    return 0;
}

extern "C" int rad_kernel_collective(int) {
    return 0;
}
