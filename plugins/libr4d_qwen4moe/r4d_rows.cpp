// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_rows.cpp -- op schema, kernel row, and ABI 47 exports for libr4d_qwen4moe.
 *
 * Minimal delta kernel library providing 16-head QSA indexer block scoring (`qsa_score_bf16_h16`)
 * for Qwen4 dense models (`indexer_n_heads` 9..16). Stock Radiance v2.5.0 `libr4d.so` natively
 * serves Qwen4-35B-A3B QSA (`head_dim 256`, `block_size 4`, `gqa 4/8`) and DFlash2
 * (`head_dim 128`, `gqa 8`, `block_size 16`, sliding window) paged attention.
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }

#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* ==================================================================================== schema */

static const RadParamSpec pQsaScore[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("heads"),
    P_INT("blocks"),
    P_INT("seqs"),
    P_STR("dtype"),
};
static const RadOperandSpec oQsaScore[] = {
    { "q",     RAD_OPD_IN,  0 },
    { "bk",    RAD_OPD_IN,  0 },
    { "bt",    RAD_OPD_IN,  0 },
    { "cu",    RAD_OPD_IN,  0 },
    { "nc",    RAD_OPD_IN,  0 },
    { "score", RAD_OPD_OUT, 0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("qsa_score", pQsaScore, oQsaScore,
           "QSA indexer block score: sum over heads of relu(q . bk) / sqrt(n)"),
};

/* ==================================================================================== kernels */

static const RadConstraint cQsaScoreH16[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256),
    C_GE("heads", 9), C_LE("heads", 16),
    C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    { "qsa_score_bf16_h16", "qsa_score", "attn",
      "QSA indexer block score for 9..16 query heads: relu per (block, head), summed over heads, over 1/sqrt(n)",
      "n a multiple of 32 up to 256, 9..16 heads, any block count and any M",
      "bf16 queries and block keys, i32 page-id table, f32 scores; absent entries score -inf",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cQsaScoreH16), NOTUNE,
      nullptr, nullptr, r4d_rad_qsa_score_h16, nullptr, nullptr, nullptr,
      r4d_shape_qsa_score },
};

/* Dispatch log globals referenced by r4d_emit.h (disabled at runtime unless set by a test). */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_n   = 0;
int          r4d_dispatch_cap = 0;

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_qwen4moe",
    "0.2.0",
    "RDNA4 (gfx1201) Qwen4 delta kernel: 16-head QSA indexer score (qsa_score_bf16_h16)",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* Stay loaded when no KFD GPU node exists (host tools and build checks) or when at least one
 * gfx12 GPU node is present; refuse only when KFD lists GPUs and none is gfx12. */
extern "C" int rad_plugin_open(void) {
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") || v == 0) continue;
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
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

extern "C" int rad_kernel_chain(int i) {
    if (i < 0 || i >= rad_kernel_count()) return 0;
    if (std::strcmp(kKernels[i].name, "qsa_score_bf16_h16") == 0) return 2;
    return 0;
}

extern "C" int rad_kernel_collective(int) {
    return 0;
}
