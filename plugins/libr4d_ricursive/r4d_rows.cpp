// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode, keptn42, and the radiance contributors
// Derived from StillDeadcode/radiance kernels/libr4d and arch/common (v2.9.0), modified for KTQ.
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 48 exports for libr4d_ricursive.
 *
 * This file is pure host C++ and includes only r4d_plugin.h and rad_abi_layout.h (no r4d.h or
 * <hip/hip_runtime.h>), so host unit tests and schema checks compile without ROCm. Only the five
 * ops implemented by this plugin are declared here to keep schema alignment exact against libref.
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
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL }
#define P_INTD(k)  { (k), RAD_P_INT, RAD_DERIVED }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* ==================================================================================== schemas */

/* Exact attn_paged / attn_paged_qrow schema matching stock libref and libr4d. */
static const RadParamSpec pAttnPaged[] = {
    P_INT("q_len"),
    P_INT("head_dim"),
    P_INT("gqa"),
    P_INTD("block_size"),
    P_INT("causal"),
    P_INT("window"),
    P_STR("q_dtype"),
    P_STR("kv_dtype"),
    P_F64O("scale"),
    P_INTO("max_ctx"),
    P_INTO("n_head"),
    P_INTO("max_seqs"),
    P_INTO("prefill_fp8"),
};
static const RadOperandSpec oAttnPaged[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "out",         RAD_OPD_OUT, 0 },
};

/* Exact dflash_conv schema matching stock libref and libr4d. */
static const RadParamSpec pDflashConv[] = {
    P_INT("T"),
    P_INT("hidden_size"),
    P_INT("taps"),
    P_INT("group_size"),
    P_INT("NG"),
    P_INT("block_size"),
    P_STR("dtype"),
};
static const RadOperandSpec oDflashConv[] = {
    { "x",     RAD_OPD_IN,     0 },
    { "delta", RAD_OPD_IN,     0 },
    { "base",  RAD_OPD_WEIGHT, 0 },
    { "out",   RAD_OPD_OUT,    0 },
};

/* Value-residual blend: out = bf16(lerp(float(valres), float(normed), sigmoid(float(lambda[0])))). */
static const RadParamSpec pValresLerp[] = {
    P_INT("M"),
    P_INT("hidden"),
    P_STR("dtype"),
};
static const RadOperandSpec oValresLerp[] = {
    { "valres", RAD_OPD_IN,     0 },
    { "normed", RAD_OPD_IN,     0 },
    { "lambda", RAD_OPD_WEIGHT, 0 },
    { "out",    RAD_OPD_OUT,    0 },
};

/* Exact swiglu_clamped schema matching stock libref and libr4d. */
static const RadParamSpec pSwigluClamped[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("limit"),
    P_STR("dtype"),
};
static const RadOperandSpec oGateUp[] = {
    { "gate_up", RAD_OPD_IN,  0 },
    { "y",       RAD_OPD_OUT, 0 },
};

/* Exact dflash_conv_had_quant_i8g schema matching libr4d_qwen4moe. */
static const RadParamSpec pDflashConvHadQuantI8g[] = {
    P_INT("T"),
    P_INT("hidden_size"),
    P_INT("taps"),
    P_INT("group_size"),
    P_INT("NG"),
    P_INT("block_size"),
    P_INT("group"),
    P_STR("dtype"),
};
static const RadOperandSpec oDflashConvHadQuantI8g[] = {
    { "x",     RAD_OPD_IN,     0 },
    { "delta", RAD_OPD_IN,     0 },
    { "base",  RAD_OPD_WEIGHT, 0 },
    { "q",     RAD_OPD_OUT,    0 },
    { "scale", RAD_OPD_OUT,    0 },
};

/* Exact dflash_conv_add_rmsnorm schema matching libr4d_qwen4moe. */
static const RadParamSpec pDflashConvAddRmsNorm[] = {
    P_INT("T"),
    P_INT("hidden_size"),
    P_INT("taps"),
    P_INT("group_size"),
    P_INT("NG"),
    P_INT("block_size"),
    P_F64("eps"),
    P_STR("dtype"),
    P_F64O("wadd"),
    P_F64O("mult"),
};
static const RadOperandSpec oDflashConvAddRmsNorm[] = {
    { "src",   RAD_OPD_IN,     0 },
    { "delta", RAD_OPD_IN,     0 },
    { "base",  RAD_OPD_WEIGHT, 0 },
    { "x",     RAD_OPD_INOUT,  0 },
    { "w",     RAD_OPD_WEIGHT, 0 },
    { "y",     RAD_OPD_OUT,    0 },
};

/* Fused DFlash2 grouped dynamic depthwise conv + per-128 E4M3 quantization. */
static const RadParamSpec pDflashConvQuantFp8[] = {
    P_INT("T"),
    P_INT("hidden_size"),
    P_INT("taps"),
    P_INT("group_size"),
    P_INT("NG"),
    P_INT("block_size"),
    P_INT("group"),
    P_STR("dtype"),
};
static const RadOperandSpec oDflashConvQuantFp8[] = {
    { "x",     RAD_OPD_IN,     0 },
    { "delta", RAD_OPD_IN,     0 },
    { "base",  RAD_OPD_WEIGHT, 0 },
    { "q",     RAD_OPD_OUT,    0 },
    { "scale", RAD_OPD_OUT,    0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("attn_paged", pAttnPaged, oAttnPaged,
           "paged attention, varlen, causal or non-causal, optional sliding window"),
    SCHEMA("attn_paged_qrow", pAttnPaged, oAttnPaged,
           "attn_paged with q read at its own row pitch inside a fused qkv projection"),
    SCHEMA("dflash_conv", pDflashConv, oDflashConv,
           "DFlash2 grouped dynamic depthwise convolution, coefficient add and taps in one pass"),
    SCHEMA("valres_lerp", pValresLerp, oValresLerp,
           "value-residual linear interpolation blended by sigmoid of scalar lambda"),
    SCHEMA("swiglu_clamped", pSwigluClamped, oGateUp,
           "silu(min(gate,limit))*clamp(up,-limit,limit); gate is the first half."),
    SCHEMA("dflash_conv_had_quant_i8g", pDflashConvHadQuantI8g, oDflashConvHadQuantI8g,
           "Fused DFlash2 grouped dynamic depthwise conv (BF16 rounded) + 128-wide FWHT + "
           "symmetric int8 per-group quantization (group 128 or 256). Byte-identical to "
           "dflash_conv followed by had_quant_act_i8g."),
    SCHEMA("dflash_conv_add_rmsnorm", pDflashConvAddRmsNorm, oDflashConvAddRmsNorm,
           "Fused DFlash2 grouped dynamic depthwise conv (BF16 rounded) + in-place residual "
           "add x = bf16(x + h2) + RMSNorm y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult). "
           "Byte-identical to dflash_conv followed by add_rmsnorm; src, x, and y must not alias."),
    SCHEMA("dflash_conv_quant_fp8", pDflashConvQuantFp8, oDflashConvQuantFp8,
           "Fused DFlash2 grouped dynamic depthwise conv (BF16 rounded) + per-128 E4M3 "
           "activation quantization with f32 scale. Byte-identical to dflash_conv followed by "
           "quant_act_fp8."),
};

/* ==================================================================================== kernels */

static const RadConstraint cWinH128G10Bf16[] = {
    C_EQ("head_dim", 128), C_EQ("gqa", 10), C_EQ("block_size", 16), C_GE("causal", 0),
    C_GE("window", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

static const RadConstraint cWinH128G10I8[] = {
    C_EQ("head_dim", 128), C_EQ("gqa", 10), C_EQ("block_size", 16), C_GE("causal", 0),
    C_GE("window", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

static const RadConstraint cDflashConvT4[] = {
    C_EQ("taps", 4), C_EQ("group_size", 16), C_DIV("hidden_size", 128), C_IN("dtype", "bf16"),
};

static const RadConstraint cValresLerp[] = {
    C_GE("M", 1), C_GE("hidden", 1), C_IN("dtype", "bf16"),
};

static const RadConstraint cSwigluClamped[] = {
    C_IN("dtype", "bf16"),
};

static const RadConstraint cDflashConvHadQuantI8gT4[] = {
    C_DIV("hidden_size", 128), C_GE("hidden_size", 128),
    C_EQ("taps", 4), C_EQ("group_size", 16),
    C_DIV("group", 128), C_GE("group", 128), C_LE("group", 256),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cDflashConvAddRmsNormT4[] = {
    C_DIV("hidden_size", 32), C_GE("hidden_size", 32),
    C_EQ("taps", 4), C_EQ("group_size", 16),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cDflashConvQuantFp8T4[] = {
    C_DIV("hidden_size", 128), C_GE("hidden_size", 128),
    C_EQ("taps", 4), C_EQ("group_size", 16),
    C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    { "attn_window_h128_gqa10_bf16kv", "attn_paged", "attn",
      "paged attention, any window, causal or not; split-KV with merge or WMMA prefill",
      "head_dim 128, 10 queries per kv head, paged block 16, any q_len, varlen",
      "bf16 query, bf16 kv cache, bf16 out, f32 partials",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW,
      ROW(cWinH128G10Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_attn_window_h128_gqa10_bf16,
      r4d_rad_attn_window_h128_gqa10_scratch,
      nullptr, nullptr, r4d_shape_attn_paged },
    { "attn_window_h128_gqa10_i8kv", "attn_paged", "attn",
      "paged attention, any window, causal or not; split-KV with merge or WMMA prefill",
      "head_dim 128, 10 queries per kv head, paged block 16, any q_len, varlen",
      "bf16 query, int8 (f16 K/V scales per token and head) kv cache, bf16 out, f32 partials",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW,
      ROW(cWinH128G10I8), NOTUNE,
      nullptr, nullptr, r4d_rad_attn_window_h128_gqa10_i8,
      r4d_rad_attn_window_h128_gqa10_scratch,
      nullptr, nullptr, r4d_shape_attn_paged },
    { "attn_qrow_h128_gqa10_bf16kv", "attn_paged_qrow", "attn",
      "paged attention reading q at its own row pitch, any window, causal or not",
      "head_dim 128, 10 queries per kv head, paged block 16, any q_len, varlen",
      "bf16 query (any row pitch), bf16 kv cache, bf16 out, f32 partials",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cWinH128G10Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_attn_window_h128_gqa10_bf16,
      r4d_rad_attn_window_h128_gqa10_scratch,
      nullptr, nullptr, nullptr },
    { "attn_qrow_h128_gqa10_i8kv", "attn_paged_qrow", "attn",
      "paged attention reading q at its own row pitch, any window, causal or not",
      "head_dim 128, 10 queries per kv head, paged block 16, any q_len, varlen",
      "bf16 query (any row pitch), int8 (f16 K/V scales per token and head) kv cache, bf16 out, f32 partials",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cWinH128G10I8), NOTUNE,
      nullptr, nullptr, r4d_rad_attn_window_h128_gqa10_i8,
      r4d_rad_attn_window_h128_gqa10_scratch,
      nullptr, nullptr, nullptr },
    { "dflash_conv_t4_g16_bf16", "dflash_conv", "dflash",
      "DFlash2 grouped dynamic depthwise conv: coefficient add, 4 taps, and block-position mask",
      "taps 4, group_size 16, hidden_size divisible by 128, block_size power of two; delta pitch 2*taps*NG",
      "bf16 x / delta / base / out, fp32 accumulate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDflashConvT4), NOTUNE,
      nullptr, nullptr, r4d_rad_dflash_conv_t4,
      nullptr,
      nullptr, nullptr, r4d_shape_dflash_conv },
    { "valres_lerp_bf16", "valres_lerp", "elem",
      "value-residual linear interpolation: lerp(valres, normed, sigmoid(lambda[0]))",
      "M >= 1, hidden >= 1, bf16 activations, scalar bf16 or f32 lambda weight",
      "bf16 valres / normed / out, bf16 or f32 lambda, fp32 accumulate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cValresLerp), NOTUNE,
      nullptr, nullptr, r4d_rad_valres_lerp,
      nullptr,
      nullptr, nullptr, r4d_shape_valres_lerp },
    { "swiglu_clamped_bf16", "swiglu_clamped", "elem",
      "asymmetrically clipped SwiGLU (chained at M <= 64, vectorized vec8 fast path)",
      "positive finite limit; pitched rows",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cSwigluClamped), NOTUNE,
      nullptr, nullptr, r4d_rad_swiglu_clamped,
      nullptr,
      nullptr, nullptr, r4d_shape_swiglu_clamped },
    { "dflash_conv_had_quant_i8g_t4_g16_bf16", "dflash_conv_had_quant_i8g", "dflash",
      "Fused DFlash2 4-tap prepare conv + 128-wide FWHT + symmetric int8 activation quantization",
      "hidden_size multiple of 128, taps 4, group_size 16, quant group 128 or 256",
      "bf16 x/delta/base in, int8 codes and f32 per-group scales out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDflashConvHadQuantI8gT4), NOTUNE,
      nullptr, nullptr, r4d_rad_dflash_conv_had_quant_i8g,
      nullptr,
      nullptr, nullptr, r4d_shape_dflash_conv_had_quant_i8g },
    { "dflash_conv_add_rmsnorm_t4_g16_bf16", "dflash_conv_add_rmsnorm", "dflash",
      "Fused DFlash2 4-tap finish conv + in-place residual add + RMSNorm",
      "hidden_size multiple of 32, taps 4, group_size 16, disjoint src/x/y",
      "bf16 src/delta/base in, bf16 x inout, f32/bf16 w in, bf16 y out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDflashConvAddRmsNormT4), NOTUNE,
      nullptr, nullptr, r4d_rad_dflash_conv_add_rmsnorm,
      nullptr,
      nullptr, nullptr, r4d_shape_dflash_conv_add_rmsnorm },
    { "dflash_conv_quant_fp8_t4_g16_bf16", "dflash_conv_quant_fp8", "dflash",
      "Fused DFlash2 4-tap prepare conv + per-128 E4M3 activation quantization",
      "hidden_size multiple of 128, taps 4, group_size 16, quant group 128",
      "bf16 x/delta/base in, E4M3 codes and f32 per-128 scales out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDflashConvQuantFp8T4), NOTUNE,
      nullptr, nullptr, r4d_rad_dflash_conv_quant_fp8,
      nullptr,
      nullptr, nullptr, r4d_shape_dflash_conv_quant_fp8 },
};

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_ricursive",
    "0.1.0",
    "RDNA4 (gfx1201) kernel library for Ricursive models: h128_gqa10 paged and windowed "
    "attention, 4-tap DFlash2 grouped depthwise conv, value-residual lerp, and chained clamped SwiGLU",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* Stay loaded when no KFD GPU node exists (host tools and build checks) or when at least one
 * gfx12 GPU node is present; refuse only when KFD lists GPUs and none is gfx12. */
extern "C" int r4d_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char line[256];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            char key[64];
            unsigned long long v = 0;
            if (std::sscanf(line, "%63s %llu", key, &v) != 2) continue;
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue;
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_plugin_open(void) {
    return r4d_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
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
    return (i >= 0 && i < rad_kernel_count()) ? 2 : 0;
}

extern "C" int rad_kernel_collective(int) {
    return 0;
}
