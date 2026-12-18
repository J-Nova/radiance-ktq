// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_rows.cpp -- op schema, kernel row, and ABI 49 exports for libr4d_qwen4_prefill.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), so host unit tests and schema checks build without ROCm.
 * Declares the exact stock ABI 49 schema for attn_paged_gate_had_quant (matching
 * abi/rad_op_schemas.h for zero rad-schemas disagreements).
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED, 0 }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* ==================================================================================== schemas */

/* Exact attn_paged_gate_had_quant schema matching stock abi/rad_op_schemas.h (kRadSp_16 / kRadSo_19). */
static const RadParamSpec pAttnPagedGhq[] = {
    P_INT("q_len"),
    P_INT("head_dim"),
    P_INT("gqa"),
    P_INT("block_size"),
    P_INT("causal"),
    P_INT("window"),
    P_STR("q_dtype"),
    P_STR("kv_dtype"),
    P_F64O("scale"),
    P_INTO("max_ctx"),
    P_INTO("n_head"),
    { "max_seqs", RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_CAPACITY },
    P_INT("group"),
    P_STR("act"),
};
static const RadOperandSpec oAttnPagedGhq[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "out",         RAD_OPD_OUT, 0 },
    { "gate",        RAD_OPD_IN,  0 },
    { "q8",          RAD_OPD_OUT, 0 },
    { "q8_scale",    RAD_OPD_OUT, 0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("attn_paged_gate_had_quant", pAttnPagedGhq, oAttnPagedGhq,
           "attn_paged_gate_quant with gate_had_quant_i8g as the quantiser: int8 codes of the "
           "gated bf16 product behind a `group`-wide Hadamard, for an out projection stored "
           "rotated (dtype i8a8h); `out` holds the unrotated product."),
};

/* ==================================================================================== fusion */

namespace {

struct FuseStepBuilder {
    RadFuseStep* s;
    bool         ok = true;

    FuseStepBuilder(RadFuseStep* out, const char* op) : s(out) {
        *s = RadFuseStep{};
        s->op = op;
    }

    FuseStepBuilder& mirror(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        s->p[s->n_p++] = *f;
        return *this;
    }

    FuseStepBuilder& mirror_opt(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f) return *this;
        return mirror(p, n_p, key);
    }

    FuseStepBuilder& pint(const char* key, long long v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_INT;
        q.ival = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    FuseStepBuilder& pstr(const char* key, const char* v) {
        if (!v || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_STR;
        q.sval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    int wire(std::initializer_list<int> from) {
        if (!ok) return RAD_E_UNSUPPORTED;
        if (from.size() > RAD_MAX_FUSE_OPD) return RAD_E_INVAL;
        for (int v : from) s->from[s->n_from++] = (int16_t)v;
        return RAD_OK;
    }
};

}  /* namespace */

extern "C" int r4d_fuse_attn_paged_gate_had_quant(const RadParam* p, int n_p, uint64_t present,
                                                  int step, RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    auto opt = [present](int i) -> int {
        return RAD_FUSE_HAS(present, i) ? i : (int)RAD_FUSE_NONE;
    };
    const long long q_len = rad_param_getdim(p, n_p, "q_len", 0);
    const long long nh    = rad_param_getdim(p, n_p, "n_head", 0);
    const long long hd    = rad_param_getdim(p, n_p, "head_dim", 0);
    const long long seqs  = rad_param_getdim(p, n_p, "max_seqs", 1);
    if (q_len <= 0 || nh <= 0 || hd <= 0 || seqs <= 0) return RAD_E_UNSUPPORTED;
    switch (step) {
    case 0: {
        FuseStepBuilder s(out, "attn_paged");
        s.mirror(p, n_p, "q_len").mirror(p, n_p, "head_dim").mirror(p, n_p, "gqa")
         .mirror(p, n_p, "block_size").mirror(p, n_p, "causal").mirror(p, n_p, "window")
         .mirror(p, n_p, "q_dtype").mirror(p, n_p, "kv_dtype").mirror_opt(p, n_p, "scale")
         .mirror_opt(p, n_p, "max_ctx").mirror_opt(p, n_p, "n_head")
         .mirror_opt(p, n_p, "max_seqs");
        return s.wire({ 0, 1, 2, 3, opt(4), opt(5), opt(6), 7 });
    }
    case 1: {
        FuseStepBuilder s(out, "gate_had_quant_i8g");
        s.pint("M", seqs * q_len * nh).pint("n", hd)
         .mirror(p, n_p, "group").pstr("dtype", "bf16").mirror(p, n_p, "act");
        return s.wire({ 8, 7, 9, 10, 7 });
    }
    default:
        return RAD_E_NOTFOUND;
    }
}

/* ==================================================================================== kernels */

static const RadConstraint cAttnQsaPairGhQ[] = {
    C_EQ("window", 0),
    C_EQ("head_dim", 256),
    C_EQ("gqa", 8),
    C_EQ("block_size", 4),
    C_GE("causal", 0),
    C_EQ("q_len", 1),
    C_IN("q_dtype", "bf16"),
    C_IN("kv_dtype", "i8"),
    C_EQ("group", 128),
    C_IN("act", "sigmoid"),
};

static const RadConstraint cAttnQsaQuadGhQ[] = {
    C_EQ("window", 0),
    C_EQ("head_dim", 256),
    C_EQ("gqa", 4),
    C_EQ("block_size", 4),
    C_GE("causal", 0),
    C_EQ("q_len", 1),
    C_IN("q_dtype", "bf16"),
    C_IN("kv_dtype", "i8"),
    C_EQ("group", 128),
    C_IN("act", "sigmoid"),
};

static const RadKernelInfo kKernels[] = {
    { "attn_qsa_pair_ghq_h256_gqa8_bs4_i8", "attn_paged_gate_had_quant", "attn",
      "Zero-LDS BQ=2 paired-row sparse QSA prefill attention with symmetric lockstep block-table "
      "merge, load_tr_b128 int8 V, and fused sigmoid gate + FWHT128 + int8 quant epilogue "
      "(split-KV fallback for num_seqs < 32)",
      "head_dim=256, gqa=8, block_size=4, q_len=1, window=0, kv_dtype=i8, group=128, act=sigmoid",
      "bf16 query/gate/out, i8 KV cache (516 B/tok), int8 rotated codes with f32 group scales",
      RAD_DOMAIN_DEVICE, R4D_PRIO_QWEN4_PREFILL,
      ROW(cAttnQsaPairGhQ), NOTUNE,
      nullptr, nullptr, r4d_rad_attn_qsa_pair_ghq_i8, r4d_rad_attn_qsa_pair_ghq_i8_scratch,
      nullptr, nullptr, r4d_shape_attn_qsa_ghq, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0 },
    { "attn_qsa_quad_ghq_h256_gqa4_bs4_i8", "attn_paged_gate_had_quant", "attn",
      "Zero-LDS BQ=4 quad-row sparse QSA prefill attention for TP4 (gqa=4) with 4-way register-"
      "cached lockstep block-table merge, load_tr_b128 int8 V, and fused sigmoid gate + FWHT128 "
      "+ int8 quant epilogue (split-KV fallback for num_seqs < 32)",
      "head_dim=256, gqa=4, block_size=4, q_len=1, window=0, kv_dtype=i8, group=128, act=sigmoid",
      "bf16 query/gate/out, i8 KV cache (516 B/tok), int8 rotated codes with f32 group scales",
      RAD_DOMAIN_DEVICE, R4D_PRIO_QWEN4_PREFILL,
      ROW(cAttnQsaQuadGhQ), NOTUNE,
      nullptr, nullptr, r4d_rad_attn_qsa_pair_ghq_i8, r4d_rad_attn_qsa_pair_ghq_i8_scratch,
      nullptr, nullptr, r4d_shape_attn_qsa_ghq, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0 },
};

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_qwen4_prefill",
    "0.1.0",
    "RDNA4 (gfx1201) Qwen4 prefill kernel library: zero-LDS BQ=2/BQ=4 sparse QSA attention",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int r4d_qwen4_prefill_check_kfd_topology(const char* root) {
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
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue;
            card = 1;
            if (v >= 120000ull && v < 130000ull) gfx12 = 1;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_plugin_open(void) {
    return r4d_qwen4_prefill_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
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

/* Split-KV decode and combine chain with full scalar-cache acquire (2); prefill (>= 32 seqs)
 * launches plain kernels without r4dchain in their symbol name so AQL keeps the barrier bit. */
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (const char* skip = std::getenv("RADIANCE_R4D_CHAIN_SKIP")) {
        const size_t n = std::strlen(k->name);
        for (const char* p = skip; (p = std::strstr(p, k->name)) != nullptr; p += n)
            if ((p == skip || p[-1] == ',') && (p[n] == ',' || p[n] == '\0')) return 0;
    }
    return 2;
}

extern "C" int rad_kernel_collective(int) {
    return 0;
}
