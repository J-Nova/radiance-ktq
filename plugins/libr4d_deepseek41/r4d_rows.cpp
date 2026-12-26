// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 53 exports for libr4d_deepseek41.
 *
 * Pure host C++ (no <hip/hip_runtime.h>). Every overridden stock op reproduces the exact stock
 * ABI 53 schema from abi/rad_op_schemas.h (0 rad-schemas disagreements). */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED, 0 }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL, 0 }

#define C_EQ(k, v)   { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_GE(k, v)   { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)   { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v)  { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)   { (k), RAD_C_IN,  0, (s) }
#define C_P2P        C_EQ("device.p2p", 1)
#define C_NOP2P      C_EQ("device.p2p", 0)

/* ============================================================================ op schemas */

/* 9 stock ABI 53 schemas (exact match to abi/rad_op_schemas.h). */
static const RadParamSpec pAllReduce[] = {
    P_INT("world_size"), P_INT("numel"), P_STR("dtype"), P_INT("exact"),
    P_INTO("min_bytes"), P_INTO("hops"), P_INTO("overlap"),
};
static const RadOperandSpec oAllReduce[] = {
    { "x", RAD_OPD_INOUT, 0 },
    { "y", RAD_OPD_OUT,   1 },
};

static const RadParamSpec pAllGather[] = {
    P_INT("world_size"), P_INT("numel"), P_STR("dtype"), P_INTO("row"),
};
static const RadOperandSpec oAllGather[] = {
    { "x", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pArMhcPcn[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("eps"), P_INT("world_size"),
    P_STR("dtype"), P_INTO("wire"), P_F64O("wadd"), P_F64O("mult"),
};
static const RadOperandSpec oArMhcPcn[] = {
    { "x",    RAD_OPD_INOUT,  0 },
    { "h",    RAD_OPD_IN,     0 },
    { "post", RAD_OPD_IN,     0 },
    { "comb", RAD_OPD_IN,     0 },
    { "out",  RAD_OPD_OUT,    0 },
    { "pre",  RAD_OPD_IN,     0 },
    { "xc",   RAD_OPD_OUT,    0 },
    { "w",    RAD_OPD_WEIGHT, 0 },
    { "y",    RAD_OPD_OUT,    0 },
};

static const RadParamSpec pDsparkWalk[] = {
    P_INT("M"), P_INT("step"), P_INT("steps"), P_INT("rank"), P_INT("n_vocab"),
    P_INT("N"), P_INT("vocab_off"), P_INT("world"), P_INTO("anchor_stride"),
    P_STR("dtype"), P_INTO("form"), P_INTO("succ_sharded"),
};
static const RadOperandSpec oDsparkWalk[] = {
    { "logits", RAD_OPD_IN,     0 },
    { "anchor", RAD_OPD_IN,     0 },
    { "prev",   RAD_OPD_IN,     1 },
    { "pred",   RAD_OPD_WEIGHT, 0 },
    { "succ",   RAD_OPD_WEIGHT, 0 },
    { "keys",   RAD_OPD_INOUT,  1 },
    { "tokens", RAD_OPD_OUT,    0 },
    { "mm_r",   RAD_OPD_WEIGHT, 1 },
    { "mm_t",   RAD_OPD_WEIGHT, 1 },
};

static const RadParamSpec pMoeGemmQ[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_INT("n_expert"), P_INT("top_k"), P_INT("group"),
    P_STR("a_order"), P_STR("dtype"), P_INTO("N_odd"), P_INTO("K_odd"), P_INTO("parts"),
    P_INTO("a_group"), P_INTO("dot_wide"), P_INTO("no_zero_tail"),
};
static const RadOperandSpec oMoeGemmQ[] = {
    { "a",             RAD_OPD_IN,     0 },
    { "a_scale",       RAD_OPD_IN,     1 },
    { "w",             RAD_OPD_WTAB,   0 },
    { "w_scale",       RAD_OPD_WTAB,   0 },
    { "sorted_tok",    RAD_OPD_IN,     0 },
    { "expert_offset", RAD_OPD_IN,     0 },
    { "w_odd",         RAD_OPD_WTAB,   0 },
    { "w_odd_scale",   RAD_OPD_WTAB,   0 },
    { "y",             RAD_OPD_OUT,    0 },
    { "split",         RAD_OPD_IN,     1 },
};

static const RadParamSpec pSwigluClampedQuant[] = {
    P_INT("M"), P_INT("n"), P_F64("limit"), P_INT("group"), P_STR("dtype"),
};
static const RadOperandSpec oSwigluClampedQuant[] = {
    { "gate_up",  RAD_OPD_IN,  0 },
    { "q",        RAD_OPD_OUT, 0 },
    { "scale",    RAD_OPD_OUT, 0 },
    { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pIndexScore[] = {
    P_INT("M"), P_INT("heads"), P_INT("dim"), P_INT("ratio"), P_INT("width"),
    P_F64("wscale"), P_STR("dtype"), P_INTO("row_part"), P_STRO("key_format"),
};
static const RadOperandSpec oIndexScore[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "w",           RAD_OPD_IN,  0 },
    { "index_cache", RAD_OPD_IN,  0 },
    { "bt",          RAD_OPD_IN,  0 },
    { "positions",   RAD_OPD_IN,  0 },
    { "cu_seqlens",  RAD_OPD_IN,  0 },
    { "score",       RAD_OPD_OUT, 0 },
};

static const RadParamSpec pIndexTopk[] = {
    P_INT("M"), P_INT("width"), P_INT("topk"), P_INT("ratio"), P_INTO("block"),
};
static const RadOperandSpec oIndexTopk[] = {
    { "score",     RAD_OPD_IN,  0 },
    { "keep",      RAD_OPD_IN,  1 },
    { "positions", RAD_OPD_IN,  0 },
    { "sel",       RAD_OPD_OUT, 0 },
};

static const RadParamSpec pRopeRowsRt[] = {
    P_INT("M"), P_INT("n_head"), P_INT("head_dim"), P_INT("rot"), P_INT("off"),
    P_STR("mode"), P_INT("inverse"), P_INT("block"), P_STR("format"), P_STR("scale"),
    P_STR("dtype"),
};
static const RadOperandSpec oRopeRowsRt[] = {
    { "x",         RAD_OPD_INOUT, 0 },
    { "cos_sin",   RAD_OPD_IN,    0 },
    { "positions", RAD_OPD_IN,    0 },
};

/* 4 OOT fused schemas declared by deepseek41_ktq. */
static const RadParamSpec pArGatherMhcPcn[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("eps"), P_INT("top_k"), P_INT("world_size"),
    P_STR("dtype"), P_STRO("act"), P_INTO("wire"), P_INTO("tail_min"), P_F64O("wadd"), P_F64O("mult"),
};
static const RadOperandSpec oArGatherMhcPcn[] = {
    { "x_exp",  RAD_OPD_IN,     0 },
    { "ew",     RAD_OPD_IN,     0 },
    { "sorted", RAD_OPD_IN,     0 },
    { "sh",     RAD_OPD_IN,     1 },
    { "sg",     RAD_OPD_IN,     1 },
    { "x",      RAD_OPD_OUT,    0 },
    { "h",      RAD_OPD_IN,     0 },
    { "post",   RAD_OPD_IN,     0 },
    { "comb",   RAD_OPD_IN,     0 },
    { "out",    RAD_OPD_OUT,    0 },
    { "pre",    RAD_OPD_IN,     0 },
    { "xc",     RAD_OPD_OUT,    0 },
    { "w",      RAD_OPD_WEIGHT, 0 },
    { "y",      RAD_OPD_OUT,    0 },
};

static const RadParamSpec pRouterScoredScatter[] = {
    P_INT("M"), P_INT("n_expert"), P_INTO("n_local"), P_INT("top_k"), P_INT("norm"),
    P_F64("route_scale"), P_STR("dtype"), P_INTO("expert_base"), P_STR("score"), P_STRO("protect"),
};
static const RadOperandSpec oRouterScoredScatter[] = {
    { "logits",        RAD_OPD_IN,     0 },
    { "bias",          RAD_OPD_WEIGHT, 0 },
    { "ids",           RAD_OPD_OUT,    0 },
    { "weights",       RAD_OPD_OUT,    0 },
    { "sorted_tok",    RAD_OPD_OUT,    0 },
    { "expert_offset", RAD_OPD_OUT,    0 },
    { "expert_count",  RAD_OPD_OUT,    0 },
    { "gate",          RAD_OPD_OUT,    1 },
    { "inverse",       RAD_OPD_OUT,    1 },
};

static const RadParamSpec pGemmNtGgmlPair[] = {
    P_INT("M"), P_INT("N"), P_INT("N2"), P_INT("K"), P_STR("type"), P_STR("dtype"),
};
static const RadOperandSpec oGemmNtGgmlPair[] = {
    { "x",  RAD_OPD_IN,     0 },
    { "wa", RAD_OPD_WEIGHT, 0 },
    { "wb", RAD_OPD_WEIGHT, 0 },
    { "ya", RAD_OPD_OUT,    0 },
    { "yb", RAD_OPD_OUT,    0 },
};

static const RadParamSpec pNormRopeRtKvStore[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("n_head"), P_INT("head_dim"),
    P_INT("rot"), P_INT("off"), P_STR("mode"), P_INT("inverse"), P_INT("block"),
    P_STR("format"), P_STR("scale"), P_STR("dtype"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("wadd"), P_F64O("mult"),
};
static const RadOperandSpec oNormRopeRtKvStore[] = {
    { "x",            RAD_OPD_IN,     0 },
    { "w",            RAD_OPD_WEIGHT, 0 },
    { "cos_sin",      RAD_OPD_IN,     0 },
    { "positions",    RAD_OPD_IN,     0 },
    { "slot_mapping", RAD_OPD_IN,     0 },
    { "kv_cache",     RAD_OPD_INOUT,  0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("all_reduce",                          pAllReduce,           oAllReduce,           "8-rank chained exact all-reduce"),
    SCHEMA("all_gather",                          pAllGather,           oAllGather,           "8-rank chained all-gather"),
    SCHEMA("ar_mhc_post_collapse_rmsnorm",        pArMhcPcn,            oArMhcPcn,            "8-rank chained exact AR + mHC post + collapse + rmsnorm"),
    SCHEMA("dspark_walk_step",                    pDsparkWalk,          oDsparkWalk,          "chained DSpark full-vocab Markov walk step"),
    SCHEMA("moe_gemm_q",                          pMoeGemmQ,            oMoeGemmQ,            "chained persistent direct-dot MXFP4 MoE decode"),
    SCHEMA("swiglu_clamped_quant_fp8",            pSwigluClampedQuant,  oSwigluClampedQuant,  "chained clamped SwiGLU + per-128 FP8 quant"),
    SCHEMA("index_score",                         pIndexScore,          oIndexScore,          "chained streamed 8-key FP8 index score"),
    SCHEMA("index_topk",                          pIndexTopk,           oIndexTopk,           "chained register-held top-512 radix select"),
    SCHEMA("rope_rows_roundtrip",                 pRopeRowsRt,          oRopeRowsRt,          "vectorized uint4 prefill GPT-J RoPE + roundtrip"),
    SCHEMA("ar_gather_mhc_post_collapse_rmsnorm", pArGatherMhcPcn,      oArGatherMhcPcn,      "8-rank chained MoE gather + AR + mHC post + collapse + rmsnorm"),
    SCHEMA("router_scored_topk_scatter",          pRouterScoredScatter, oRouterScoredScatter, "chained scored top-k routing + stable scatter"),
    SCHEMA("gemm_nt_ggml_pair",                   pGemmNtGgmlPair,      oGemmNtGgmlPair,      "chained Q8_0 paired BF16-WMMA GEMM"),
    SCHEMA("rmsnorm_rope_roundtrip_kv_store",     pNormRopeRtKvStore,   oNormRopeRtKvStore,   "chained rmsnorm + RoPE + roundtrip + paged BF16 kv_store"),
};

/* ============================================================================ constraints
 * Note: RAD_C_IN value lists are space-separated in ABI 53. Never place RAD_C_DIV or a >1 lower
 * bound on dynamic ranged parameters (such as `numel`) so band selection at the upper bound never
 * rejects smaller or odd runtime issue sizes. */

static const RadConstraint cAr8B16P2p[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16"), C_P2P,
};
static const RadConstraint cAr8B16Host[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16"), C_NOP2P,
};
static const RadConstraint cAr8F32P2p[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "fp32 f32"), C_P2P,
};
static const RadConstraint cAr8F32Host[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "fp32 f32"), C_NOP2P,
};

static const RadConstraint cAg8B16P2p[] = {
    C_EQ("world_size", 8), C_IN("dtype", "bf16 fp16 f16 i16 u16"), C_P2P,
};
static const RadConstraint cAg8B16Host[] = {
    C_EQ("world_size", 8), C_IN("dtype", "bf16 fp16 f16 i16 u16"), C_NOP2P,
};
static const RadConstraint cAg8B32P2p[] = {
    C_EQ("world_size", 8), C_IN("dtype", "f32 fp32 i32 u32"), C_P2P,
};
static const RadConstraint cAg8B32Host[] = {
    C_EQ("world_size", 8), C_IN("dtype", "f32 fp32 i32 u32"), C_NOP2P,
};
static const RadConstraint cAg8B8P2p[] = {
    C_EQ("world_size", 8), C_IN("dtype", "i8 u8 fp8_e4m3 fp8_e5m2"), C_P2P,
};
static const RadConstraint cAg8B8Host[] = {
    C_EQ("world_size", 8), C_IN("dtype", "i8 u8 fp8_e4m3 fp8_e5m2"), C_NOP2P,
};

static const RadConstraint cAr8MhcPcnP2p[] = {
    C_EQ("world_size", 8), C_EQ("wire", 0), C_IN("dtype", "bf16"),
    C_GE("M", 1), C_LE("M", 64), C_GE("n", 16), C_LE("n", 16384), C_DIV("n", 16),
    C_GE("hc", 2), C_LE("hc", 8), C_P2P,
};
static const RadConstraint cAr8MhcPcnHost[] = {
    C_EQ("world_size", 8), C_EQ("wire", 0), C_IN("dtype", "bf16"),
    C_GE("M", 1), C_LE("M", 64), C_GE("n", 16), C_LE("n", 16384), C_DIV("n", 16),
    C_GE("hc", 2), C_LE("hc", 8), C_NOP2P,
};

static const RadConstraint cAr8GatherMhcPcnP2p[] = {
    C_EQ("world_size", 8), C_EQ("wire", 0), C_IN("dtype", "bf16"),
    C_GE("M", 1), C_LE("M", 64), C_GE("n", 16), C_LE("n", 16384), C_DIV("n", 16),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("top_k", 1), C_LE("top_k", 32), C_P2P,
};
static const RadConstraint cAr8GatherMhcPcnHost[] = {
    C_EQ("world_size", 8), C_EQ("wire", 0), C_IN("dtype", "bf16"),
    C_GE("M", 1), C_LE("M", 64), C_GE("n", 16), C_LE("n", 16384), C_DIV("n", 16),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("top_k", 1), C_LE("top_k", 32), C_NOP2P,
};

static const RadConstraint cRouterScoredScatter[] = {
    C_GE("M", 1), C_LE("M", 64), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 16), C_IN("dtype", "f32"),
    C_IN("score", "sqrtsoftplus sigmoid softmax"),
};

static const RadConstraint cGemmGgmlPairQ8[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("N", 16), C_DIV("N", 16),
    C_GE("N2", 16), C_DIV("N2", 16), C_GE("K", 256), C_DIV("K", 128),
    C_IN("type", "q8_0"), C_IN("dtype", "bf16"),
};

static const RadConstraint cNormRopeRtKvStoreFp8[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("n", 32), C_LE("n", 16384),
    C_IN("mode", "gptj neox"), C_IN("format", "fp8_e4m3"),
    C_IN("scale", "ue8m0 f32"), C_IN("dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cNormRopeRtKvStoreFp4[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("n", 32), C_LE("n", 16384),
    C_IN("mode", "gptj neox"), C_IN("format", "fp4_e2m1"),
    C_IN("scale", "ue8m0 e4m3"), C_IN("dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

static const RadConstraint cIndexScoreFp8[] = {
    C_GE("M", 1), C_LE("M", 48), C_EQ("heads", 32), C_EQ("dim", 128),
    C_GE("ratio", 1), C_LE("ratio", 2), C_IN("dtype", "bf16"),
    C_IN("key_format", "e4m3_ue8m0_32"),
};

static const RadConstraint cIndexTopk512[] = {
    C_GE("M", 1), C_LE("M", 48), C_EQ("topk", 512), C_GE("ratio", 1), C_LE("ratio", 2),
};

static const RadConstraint cDsparkWalk[] = {
    C_GE("M", 1), C_GE("steps", 1), C_GE("step", 0), C_GE("rank", 32), C_LE("rank", 512),
    C_DIV("rank", 32), C_GE("n_vocab", 1), C_GE("N", 0), C_GE("vocab_off", 0),
    C_GE("world", 1), C_LE("world", 64), C_IN("dtype", "f32"),
};

static const RadConstraint cMoeMxfp4Decode[] = {
    C_GE("M", 1), C_LE("M", 48), C_GE("N", 1),
    C_GE("K", 128), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_EQ("group", 128),
    C_IN("a_order", "token sorted"), C_IN("dtype", "mxfp4a8"),
};

static const RadConstraint cSwigluClampedQuant[] = {
    C_GE("M", 1), C_GE("n", 4), C_DIV("n", 4),
    C_EQ("group", 128), C_IN("dtype", "bf16"),
};

static const RadConstraint cRopeRtPrefillFp8[] = {
    C_GE("M", 64), C_EQ("block", 32), C_DIV("head_dim", 2), C_DIV("off", 2), C_IN("mode", "gptj"),
    C_IN("format", "fp8_e4m3"), C_IN("scale", "ue8m0 f32"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRopeRtPrefillFp4[] = {
    C_GE("M", 64), C_EQ("block", 32), C_DIV("head_dim", 2), C_DIV("off", 2), C_IN("mode", "gptj"),
    C_IN("format", "fp4_e2m1"), C_IN("scale", "ue8m0 e4m3"),
    C_IN("dtype", "bf16"),
};

/* ============================================================================ kernel rows */

static const RadKernelInfo kRows[] = {
    /* 0-3: 8-rank chained exact all_reduce (P2P + host twins). */
    { "ds41_ar8_exact_b16", "all_reduce", "ar",
      "8-rank chained exact P2P all-reduce (1-shot and ring-pipelined 2-shot)",
      "world_size=8, exact=1, bf16/fp16, any numel >= 1, P2P", "fp32 ascending rank fold",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAr8B16P2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_exact,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_reduce, nullptr, nullptr, 0 },
    { "ds41_ar8_exact_b16_host", "all_reduce", "ar",
      "8-rank chained exact host-mailbox all-reduce (1-shot and ring-pipelined 2-shot)",
      "world_size=8, exact=1, bf16/fp16, any numel >= 1, host mailbox", "fp32 ascending rank fold",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAr8B16Host), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_exact,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_reduce, nullptr, nullptr, 0 },
    { "ds41_ar8_exact_f32", "all_reduce", "ar",
      "8-rank chained exact P2P fp32 all-reduce",
      "world_size=8, exact=1, fp32, any numel >= 1, P2P", "fp32 ascending rank fold",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAr8F32P2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_exact,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_reduce, nullptr, nullptr, 0 },
    { "ds41_ar8_exact_f32_host", "all_reduce", "ar",
      "8-rank chained exact host-mailbox fp32 all-reduce",
      "world_size=8, exact=1, fp32, any numel >= 1, host mailbox", "fp32 ascending rank fold",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAr8F32Host), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_exact,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_reduce, nullptr, nullptr, 0 },

    /* 4-9: 8-rank chained all_gather (P2P + host twins across 16-bit, 32-bit, 8-bit). */
    { "ds41_ag8_b16", "all_gather", "ar",
      "8-rank chained P2P all-gather (16-bit elements)",
      "world_size=8, bf16/fp16/i16/u16, any numel >= 1, P2P", "exact placement",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAg8B16P2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ag8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_gather, nullptr, nullptr, 0 },
    { "ds41_ag8_b16_host", "all_gather", "ar",
      "8-rank chained host-mailbox all-gather (16-bit elements)",
      "world_size=8, bf16/fp16/i16/u16, any numel >= 1, host mailbox", "exact placement",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAg8B16Host), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ag8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_gather, nullptr, nullptr, 0 },
    { "ds41_ag8_b32", "all_gather", "ar",
      "8-rank chained P2P all-gather (32-bit elements)",
      "world_size=8, f32/fp32/i32/u32, any numel >= 1, P2P", "exact placement",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAg8B32P2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ag8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_gather, nullptr, nullptr, 0 },
    { "ds41_ag8_b32_host", "all_gather", "ar",
      "8-rank chained host-mailbox all-gather (32-bit elements)",
      "world_size=8, f32/fp32/i32/u32, any numel >= 1, host mailbox", "exact placement",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAg8B32Host), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ag8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_gather, nullptr, nullptr, 0 },
    { "ds41_ag8_b8", "all_gather", "ar",
      "8-rank chained P2P all-gather (8-bit elements)",
      "world_size=8, i8/u8/fp8_e4m3/fp8_e5m2, any numel >= 1, P2P", "exact placement",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAg8B8P2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ag8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_gather, nullptr, nullptr, 0 },
    { "ds41_ag8_b8_host", "all_gather", "ar",
      "8-rank chained host-mailbox all-gather (8-bit elements)",
      "world_size=8, i8/u8/fp8_e4m3/fp8_e5m2, any numel >= 1, host mailbox", "exact placement",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAg8B8Host), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ag8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_all_gather, nullptr, nullptr, 0 },

    /* 10-11: 8-rank chained ar_mhc_post_collapse_rmsnorm (P2P + host). */
    { "ds41_ar8_mhc_pcn", "ar_mhc_post_collapse_rmsnorm", "ar",
      "8-rank chained exact P2P AR + mHC post + collapse + rmsnorm",
      "world_size=8, wire=0, bf16, M<=64, n%16==0, hc<=8, P2P", "bit-exact standalone match",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAr8MhcPcnP2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_mhc_pcn,
      nullptr, nullptr, nullptr, r4d_shape_ds41_ar_mhc_pcn, nullptr, nullptr, 0 },
    { "ds41_ar8_mhc_pcn_host", "ar_mhc_post_collapse_rmsnorm", "ar",
      "8-rank chained exact host-mailbox AR + mHC post + collapse + rmsnorm",
      "world_size=8, wire=0, bf16, M<=64, n%16==0, hc<=8, host mailbox", "bit-exact standalone match",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAr8MhcPcnHost), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_mhc_pcn,
      nullptr, nullptr, nullptr, r4d_shape_ds41_ar_mhc_pcn, nullptr, nullptr, 0 },

    /* 12-13: 8-rank chained ar_gather_mhc_post_collapse_rmsnorm (P2P + host). */
    { "ds41_ar8_gather_mhc_pcn", "ar_gather_mhc_post_collapse_rmsnorm", "ar",
      "8-rank chained MoE gather + exact P2P AR + mHC post + collapse + rmsnorm",
      "world_size=8, wire=0, bf16, M<=64, n%16==0, hc<=8, top_k<=32, P2P", "bit-exact standalone match",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cAr8GatherMhcPcnP2p), NOTUNE,
      r4d_rad_ds41_ar8_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_gather_mhc_pcn,
      nullptr, nullptr, nullptr, r4d_shape_ds41_ar_gather_mhc_pcn, nullptr, nullptr, 0 },
    { "ds41_ar8_gather_mhc_pcn_host", "ar_gather_mhc_post_collapse_rmsnorm", "ar",
      "8-rank chained MoE gather + exact host-mailbox AR + mHC post + collapse + rmsnorm",
      "world_size=8, wire=0, bf16, M<=64, n%16==0, hc<=8, top_k<=32, host mailbox", "bit-exact standalone match",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41 - 10, ROW(cAr8GatherMhcPcnHost), NOTUNE,
      r4d_rad_ds41_ar8_host_init, r4d_rad_ds41_ar8_fini, r4d_rad_ds41_ar8_gather_mhc_pcn,
      nullptr, nullptr, nullptr, r4d_shape_ds41_ar_gather_mhc_pcn, nullptr, nullptr, 0 },

    /* 14: Chained router_scored_topk_scatter. */
    { "ds41_router_scored_topk_scatter", "router_scored_topk_scatter", "moe",
      "chained single-WG scored top-k routing + stable counting sort + optional gate fill",
      "M<=64, n_expert<=512, top_k<=16, f32, sqrtsoftplus/sigmoid/softmax", "exact float-float + double fallback",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cRouterScoredScatter), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_router_scored_topk_scatter,
      nullptr, nullptr, nullptr, r4d_shape_ds41_router_scored_topk_scatter, nullptr, nullptr, 0 },

    /* 15: Chained Q8_0 paired BF16-WMMA GEMM (q_a + kv_g fused). */
    { "ds41_gemm_nt_ggml_pair_q8_0", "gemm_nt_ggml_pair", "gemm",
      "chained Q8_0 paired BF16-WMMA GEMM (q_a + kv_g)",
      "M<=48, N%16==0, N2%16==0, K>=256, K%128==0, type=q8_0, bf16", "bit-exact with q8w_kernel",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cGemmGgmlPairQ8), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_gemm_nt_ggml_pair,
      nullptr, r4d_ds41_ggml_pair_layout, r4d_ds41_ggml_pair_relayout,
      r4d_shape_ds41_gemm_nt_ggml_pair, r4d_ds41_ggml_pair_unrelayout, nullptr, 0 },

    /* 16-17: Chained rmsnorm_rope_roundtrip_kv_store (valid FP8 and FP4 format-scale pairs). */
    { "ds41_rmsnorm_rope_rt_kv_store", "rmsnorm_rope_roundtrip_kv_store", "attn",
      "chained rmsnorm + RoPE + FP8 roundtrip + paged BF16 kv_store",
      "M<=48, n<=16384, gptj/neox, fp8_e4m3 (ue8m0/f32), bf16 kv cache",
      "bit-exact with norm_rope_rt + kv_store",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cNormRopeRtKvStoreFp8), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_rmsnorm_rope_rt_kv_store,
      nullptr, nullptr, nullptr, r4d_shape_ds41_rmsnorm_rope_rt_kv_store, nullptr, nullptr, 0 },
    { "ds41_rmsnorm_rope_rt_kv_store_fp4", "rmsnorm_rope_roundtrip_kv_store", "attn",
      "chained rmsnorm + RoPE + FP4 roundtrip + paged BF16 kv_store",
      "M<=48, n<=16384, gptj/neox, fp4_e2m1 (ue8m0/e4m3), bf16 kv cache",
      "bit-exact with norm_rope_rt + kv_store",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cNormRopeRtKvStoreFp4), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_rmsnorm_rope_rt_kv_store,
      nullptr, nullptr, nullptr, r4d_shape_ds41_rmsnorm_rope_rt_kv_store, nullptr, nullptr, 0 },

    /* 18: Chained streamed 8-key FP8 index_score. */
    { "ds41_index_score_fp8_fast", "index_score", "attn",
      "chained streamed 8-key FP8 index_score (H=32, D=128, M<=48)",
      "M<=48, heads=32, dim=128, ratio=1..2, key_format=e4m3_ue8m0_32", "bit-exact with stock scalar kernel",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cIndexScoreFp8), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_index_score_fp8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_index_score, nullptr, nullptr, 0 },

    /* 19: Chained register-held top-512 index_topk. */
    { "ds41_index_topk_512_fast", "index_topk", "select",
      "chained register-held top-512 radix select with clean C<=2048 and C>131072 paths",
      "M<=48, topk=512, ratio=1..2", "bit-exact stable top-512",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cIndexTopk512), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_index_topk_512,
      r4d_rad_ds41_index_topk_scratch, nullptr, nullptr, r4d_shape_ds41_index_topk, nullptr, nullptr, 0 },

    /* 20: Chained DSpark full-vocabulary Markov walk step. */
    { "ds41_dspark_walk_step_chained", "dspark_walk_step", "dflash",
      "chained DSpark full-vocabulary Markov walk step (form 0 and LDS form 1)",
      "rank in [32,512] div 32, f32 logits, bf16 pred/succ", "bit-exact with stock dspark_walk_step",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cDsparkWalk), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_dspark_walk_step,
      nullptr, nullptr, nullptr, r4d_shape_ds41_dspark_walk_step, nullptr, nullptr, 0 },

    /* 21: Chained persistent direct-dot MXFP4 MoE decode. */
    { "ds41_moe_mxfp4_decode", "moe_gemm_q", "moe",
      "chained persistent ballot-compacted direct-dot MXFP4 MoE decode",
      "M<=48, mxfp4a8, group=128, a_group=128|32, parts=1|2, n_expert<=512", "exact E2M1xE4M3 fdot2 + E8M0",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cMoeMxfp4Decode), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_moe_mxfp4_decode,
      nullptr, r4d_ds41_layout_moe_mxfp4, nullptr, r4d_shape_ds41_moe_gemm_q, nullptr, nullptr, 0 },

    /* 22: Chained clamped SwiGLU + FP8 quant. */
    { "ds41_swiglu_clamped_quant_fp8", "swiglu_clamped_quant_fp8", "moe",
      "chained clamped SwiGLU + per-128 FP8 quantizer",
      "group=128, n%4==0, bf16", "bit-exact with libgeneric swiglu_clamped_quant_fp8",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cSwigluClampedQuant), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_swiglu_clamped_quant_fp8,
      nullptr, nullptr, nullptr, r4d_shape_ds41_swiglu_clamped_quant_fp8, nullptr, nullptr, 0 },

    /* 23-24: Vectorized prefill rope_rows_roundtrip (valid FP8 and FP4 format-scale pairs). */
    { "ds41_rope_rt_prefill", "rope_rows_roundtrip", "attn",
      "vectorized uint4 prefill GPT-J RoPE + block-32 FP8 roundtrip",
      "M>=64, block=32, gptj, fp8_e4m3 (ue8m0/f32), bf16",
      "bit-exact with stock rope_rows_roundtrip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cRopeRtPrefillFp8), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_rope_rt_prefill,
      nullptr, nullptr, nullptr, r4d_shape_ds41_rope_rt, nullptr, nullptr, 0 },
    { "ds41_rope_rt_prefill_fp4", "rope_rows_roundtrip", "attn",
      "vectorized uint4 prefill GPT-J RoPE + block-32 FP4 roundtrip",
      "M>=64, block=32, gptj, fp4_e2m1 (ue8m0/e4m3), bf16",
      "bit-exact with stock rope_rows_roundtrip",
      RAD_DOMAIN_DEVICE, R4D_PRIO_DS41, ROW(cRopeRtPrefillFp4), NOTUNE,
      nullptr, nullptr, r4d_rad_ds41_rope_rt_prefill,
      nullptr, nullptr, nullptr, r4d_shape_ds41_rope_rt, nullptr, nullptr, 0 },
};

static const int kNumRows = (int)(sizeof(kRows) / sizeof(kRows[0]));
static const int kNumCollectiveRows = 14; /* rows 0..13 are 8-rank collectives */
static const int kNumChainedRows    = 23; /* rows 23..24 are prefill-only (M >= 64), stay plain */

const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

/* ============================================================================ KFD gfx12 gate */

extern "C" int r4d_ds41_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0, gfx12 = 0;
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
    if (card && !gfx12) {
        std::fprintf(stderr,
                     "libr4d_deepseek41: requires AMD RDNA4 (gfx12xx); refusing to load\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ============================================================================ ABI 53 exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_deepseek41",
    "0.1.0",
    "RDNA4 (gfx1201) DeepSeek-V4.1 TP8 collective, DSpark, sparse, and prefill kernel library",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int rad_plugin_open(void) {
    return r4d_ds41_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kSchemas[i];
}

extern "C" int rad_kernel_count(void) { return kNumRows; }

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= kNumRows) return nullptr;
    return &kRows[i];
}

extern "C" int rad_kernel_concurrent(int i) {
    if (i < 0 || i >= kNumRows) return 0;
    return i >= kNumCollectiveRows ? 1 : 0;
}

extern "C" int rad_kernel_chain(int i) {
    if (i < 0 || i >= kNumChainedRows) return 0;
    if (const char* skip = std::getenv("RADIANCE_R4D_CHAIN_SKIP")) {
        const char* name = kRows[i].name;
        const size_t n = std::strlen(name);
        for (const char* p = skip; (p = std::strstr(p, name)) != nullptr; p += n)
            if ((p == skip || p[-1] == ',') && (p[n] == ',' || p[n] == '\0')) return 0;
    }
    return 2;
}

extern "C" int rad_kernel_collective(int i) {
    /* All 14 collective rows implement ABI 53 early link-gate release over P2P (RAD_LINK_ENDED)
     * and fall back to RAD_OK through the host mailbox so the engine holds the gate. */
    return (i >= 0 && i < kNumCollectiveRows) ? 2 : 0;
}
