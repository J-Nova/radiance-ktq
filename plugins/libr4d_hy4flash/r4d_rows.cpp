// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_rows.cpp -- libr4d_hy4flash delta row table and op schemas (Plugin ABI 52).
 *
 * Stock Radiance v2.11.0 libr4d.so, libgeneric.so, and libavx.so natively serve all stock
 * Hy4-flash trunk, MLA, Engram, iHC, DFly2, indexer, vision, and disk-backed embed_lookup_q ops.
 * This pure OOT delta plugin declares only the 12 ops / 16 base device rows (+ 3 synthesized
 * host-mailbox collective twins = 19 total rows) not served by stock v2.11.0 on gfx1201, with
 * zero band overlap against stock libr4d.so, libgeneric.so, and libavx.so.
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a)   (a), (int)(sizeof(a) / sizeof((a)[0]))
#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)

#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE                nullptr, 0, nullptr

/* ==================================================================================== schemas */

static const RadParamSpec pDsaScore[] = {
    P_INT("M"), P_INT("n"), P_INT("heads"), P_INT("blocks"), P_INT("seqs"),
    P_STR("dtype"), P_INTO("row_part"),
};
static const RadOperandSpec oDsaScore[] = {
    { "q",       RAD_OPD_IN,  0 },
    { "q_scale", RAD_OPD_IN,  0 },
    { "gate",    RAD_OPD_IN,  0 },
    { "k",       RAD_OPD_IN,  0 },
    { "k_scale", RAD_OPD_IN,  1 },
    { "bt",      RAD_OPD_IN,  0 },
    { "cu",      RAD_OPD_IN,  0 },
    { "nc",      RAD_OPD_IN,  0 },
    { "score",   RAD_OPD_OUT, 0 },
    { "cu_part", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pMnDtype[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"),
};

static const RadOperandSpec oQuantActFp8[] = {
    { "x",     RAD_OPD_IN,  0 },
    { "q",     RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pMlaRowFront[] = {
    P_INT("M"), P_INT("latent"), P_INT("rope_dim"), P_F64("eps"), P_F64("theta"),
    P_F64O("scale"), P_STRO("mode"), P_STRO("sections"), P_INT("block_size"), P_STR("dtype"),
};
static const RadOperandSpec oMlaRowFront[] = {
    { "row",          RAD_OPD_INOUT,  0 },
    { "w",            RAD_OPD_WEIGHT, 0 },
    { "positions",    RAD_OPD_IN,     0 },
    { "slot_mapping", RAD_OPD_IN,     0 },
    { "kv_cache",     RAD_OPD_INOUT,  0 },
};

static const RadParamSpec pMoeGatherQ8[] = {
    P_INT("M"), P_INT("n"), P_INT("top_k"), P_STR("dtype"), P_INT("group"),
};
static const RadOperandSpec oMoeGatherInvQ8[] = {
    { "y_expert", RAD_OPD_IN,  0 },
    { "expert_w", RAD_OPD_IN,  0 },
    { "inverse",  RAD_OPD_IN,  0 },
    { "q8",       RAD_OPD_OUT, 0 },
    { "q8_scale", RAD_OPD_OUT, 0 },
    { "y",        RAD_OPD_OUT, 0 },
};

static const RadParamSpec pRowTopk[] = {
    P_INT("M"), P_INT("N"), P_INT("R"), P_INTO("vocab_off"), P_STR("dtype"),
};
static const RadOperandSpec oRowTopk[] = {
    { "x",     RAD_OPD_IN,  0 },
    { "idx",   RAD_OPD_OUT, 0 },
    { "val",   RAD_OPD_OUT, 0 },
    { "pairs", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pQuantActFp8Ue8m0[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"), P_INTO("ue8m0"),
};

static const RadParamSpec pDequant[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"),
};
static const RadOperandSpec oDequant[] = {
    { "q",     RAD_OPD_IN,  0 },
    { "scale", RAD_OPD_IN,  0 },
    { "y",     RAD_OPD_OUT, 0 },
};

static const RadParamSpec pHadQuantActFp8[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"),
};

static const RadParamSpec pHy4KvStore[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head_kv"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale"), P_INTO("rope_dim"),
};
static const RadOperandSpec oKvStore[] = {
    { "k",            RAD_OPD_IN,    0 },
    { "v",            RAD_OPD_IN,    0 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "kv_cache",     RAD_OPD_INOUT, 0 },
};
static const RadOperandSpec oKvStoreStreamed[] = {
    { "k",            RAD_OPD_IN,    0 },
    { "v",            RAD_OPD_IN,    0 },
    { "slot_mapping", RAD_OPD_IN,    0 },
    { "kv_cache",     RAD_OPD_INOUT, 0 },
    { "res",          RAD_OPD_IN,    0 },
    { "host",         RAD_OPD_INOUT, 0 },
};

static const RadParamSpec pHy4QsaSelect[] = {
    P_INT("M"), P_INT("blocks"), P_INT("topk"), P_INT("ratio"), P_INT("seqs"),
    P_INTO("signed"), P_INTO("own"),
};
static const RadOperandSpec oQsaSelect[] = {
    { "score",   RAD_OPD_IN,  0 },
    { "bt",      RAD_OPD_IN,  0 },
    { "nc",      RAD_OPD_IN,  0 },
    { "pos",     RAD_OPD_IN,  0 },
    { "cu",      RAD_OPD_IN,  0 },
    { "sel",     RAD_OPD_OUT, 0 },
    { "nsel",    RAD_OPD_OUT, 0 },
    { "seqused", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pArIhcJunction[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("rows"), P_F64("eps"), P_F64O("ihc_eps"),
    P_F64O("hc_eps"), P_F64O("post_mag"), P_INTO("tail"), P_INT("world_size"), P_STR("dtype"),
    P_INTO("group"), P_INTO("overlap"),
};
static const RadOperandSpec oIhcJunction[] = {
    { "a",      RAD_OPD_INOUT,  0 },
    { "b",      RAD_OPD_IN,     1 },
    { "w_post", RAD_OPD_WEIGHT, 0 },
    { "post",   RAD_OPD_INOUT,  0 },
    { "h",      RAD_OPD_INOUT,  0 },
    { "fn",     RAD_OPD_WEIGHT, 1 },
    { "scale",  RAD_OPD_WEIGHT, 1 },
    { "base",   RAD_OPD_WEIGHT, 1 },
    { "w_next", RAD_OPD_WEIGHT, 1 },
    { "xn",     RAD_OPD_OUT,    1 },
    { "y",      RAD_OPD_OUT,    1 },
    { "x",      RAD_OPD_OUT,    1 },
    { "xq",     RAD_OPD_OUT,    1 },
    { "xs",     RAD_OPD_OUT,    1 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("dsa_score", pDsaScore, oDsaScore,
           "Per-head ReLU of FP8 or INT8 dot products, then signed head gates and scales; invalid history is -inf."),
    SCHEMA("dsa_query_i8", pMnDtype, oQuantActFp8,
           "dsa_query in INT8 form: normalized Hadamard in f32, symmetric int8 codes at an f32 scale max(amax, 1e-4) / 127 per query head row."),
    SCHEMA("hy4_kv_store", pHy4KvStore, oKvStore,
           "Hy4-flash int8 latent KV store with rope_dim."),
    SCHEMA("hy4_kv_store_streamed", pHy4KvStore, oKvStoreStreamed,
           "Hy4-flash streamed int8 latent KV store with rope_dim."),
    SCHEMA("hy4_qsa_select", pHy4QsaSelect, oQsaSelect,
           "Hy4-flash sparse indexer page select with optional own-block append."),
    SCHEMA("mla_row_norm_rope_store", pMlaRowFront, oMlaRowFront,
           "Fused MLA latent row norm, rotary embedding, and paged KV cache store."),
    SCHEMA("moe_gather_inv_i8g", pMoeGatherQ8, oMoeGatherInvQ8,
           "moe_gather_inv that also writes rotated int8 codes q8 and scales q8_scale for the summed row."),
    SCHEMA("cast_row_topk", pRowTopk, oRowTopk,
           "row_topk over an f32 plane rounded to bf16 on read without materializing a bf16 buffer."),
    SCHEMA("dequant", pDequant, oDequant,
           "Dequantize E4M3 or int8 codes times their per-(row, group) f32 scale into bf16."),
    SCHEMA("quant_act_fp8", pQuantActFp8Ue8m0, oQuantActFp8,
           "Symmetric E4M3 quantization per group of contiguous elements into row-major codes and f32 scales."),
    SCHEMA("had_quant_act_fp8", pHadQuantActFp8, oQuantActFp8,
           "128-wide Hadamard rotation along K followed by per-(row, 128) symmetric E4M3 quantization."),
    SCHEMA("ar_rmsnorm_ihc_junction", pArIhcJunction, oIhcJunction,
           "Exact all-reduce of a (after optional add of b) fused with rmsnorm_ihc_junction."),
};

/* ================================================================================ constraints */

static const RadConstraint cDsaScore16[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128), C_EQ("heads", 16),
    C_GE("blocks", 1), C_GE("seqs", 1), C_IN("dtype", "fp8_e4m3"),
};
static const RadConstraint cDsaScoreI8[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128), C_EQ("heads", 32),
    C_GE("blocks", 1), C_GE("seqs", 1), C_IN("dtype", "int8"),
};
static const RadConstraint cDsaScoreI816[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128), C_EQ("heads", 16),
    C_GE("blocks", 1), C_GE("seqs", 1), C_IN("dtype", "int8"),
};
static const RadConstraint cDsaQuery[] = {
    C_GE("M", 1), C_LE("M", 2147483644), C_EQ("n", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cKvStoreI8[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 1024), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cKvStoreStreamedI8[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 1024), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQsaSelect[] = {
    C_GE("blocks", 1), C_GE("topk", 1), C_GE("ratio", 1),
};
static const RadConstraint cMlaRowFront[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("latent", 8), C_GE("rope_dim", 2),
    C_GE("block_size", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeGatherQ8[] = {
    C_GE("M", 1), C_DIV("n", 256), C_EQ("top_k", 16), C_IN("group", "128 256"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cCastRowTopK[] = {
    C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "f32"),
};
static const RadConstraint cDequantFp8[] = {
    C_GE("group", 1), C_IN("dtype", "bf16"),
};
/* Disjoint from stock libr4d.so quant_act_fp8 (group == 128) and quant_act_fp8_g32
 * (group == 32): serves all other multiples of 4 below 128 (such as Engram HD = 16 or 64). */
static const RadConstraint cQuantActFp8Grp[] = {
    C_DIV("n", 4),
    C_IN("group", "4 8 12 16 20 24 28 36 40 44 48 52 56 60 64 68 72 76 80 84 88 92 96 100 104 108 112 116 120 124"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cHadQuantActFp8[] = {
    C_DIV("n", R4D_FP8_BLOCK), C_EQ("group", R4D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cArIhcJunction2[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P,
};
static const RadConstraint cArIhcJunction4[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cArIhcJunction4Lane[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("overlap", 1), C_P2P,
};

/* =================================================================================== tunables */

static const int64_t kMoeGatherForm[] = { 0, 1, 2, 3 };
static const RadTunable tMoeGather[] = {
    { "form", kMoeGatherForm, NELEM(kMoeGatherForm), 0,
      "1 a column a thread, 2 a wave a token, 3 sixteen slots; 0 = the launcher rule" },
};

static const int64_t kArIhcNblocks[] = { 0 };
static const int64_t kArNthreads[]   = { 256, 512, 1024 };
static const int64_t kArDrain[]      = { 1, 3 };
static const int64_t kArAcq[]        = { 0, 1 };
static const RadTunable tArIhc[] = {
    { "nblocks",  kArIhcNblocks, NELEM(kArIhcNblocks), 0,    "one block per row; 0 = M" },
    { "nthreads", kArNthreads,   NELEM(kArNthreads),   1024, "unused: norm width sets block size" },
    { "drain",    kArDrain,      NELEM(kArDrain),      3,    "store-drain wait before flag: 3 = s_wait_storecnt, 1 = vmcnt" },
    { "acq",      kArAcq,        NELEM(kArAcq),        0,    "acquire fence after flag read" },
};

static const int64_t kTopkNch[] = { 0, 1024, 2048, 4096 };
static const int64_t kTopkPt1[] = { 2, 4, 8, 16 };
static const RadTunable tTopk[] = {
    { "nch", kTopkNch, NELEM(kTopkNch), 0, "requested chunk width in columns; 0 = derive from R and N" },
    { "pt1", kTopkPt1, NELEM(kTopkPt1), 8, "stage-1 partial depth in waves" },
};

/* ================================================================================= kernel table */

static const RadKernelInfo kKernels[] = {
    { "dsa_score_fp8_h16", "dsa_score", "attn",
      "16-head FP8 WMMA index scoring over paged keys (Hy4-flash)",
      "n=128, heads=16; ragged sequences and pitched tensors",
      "E4M3 codes, f32 scales and gates",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaScore16), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_score, nullptr, nullptr, nullptr,
      r4d_shape_dsa_score },
    { "dsa_score_i8", "dsa_score", "attn",
      "32-head INT8 WMMA index scoring over paged keys",
      "n=128, heads=32; ragged sequences and pitched tensors",
      "int8 codes, f32 scales and gates",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaScoreI8), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_score, nullptr, nullptr, nullptr,
      r4d_shape_dsa_score },
    { "dsa_score_i8_h16", "dsa_score", "attn",
      "16-head INT8 WMMA index scoring over paged keys (Hy4-flash)",
      "n=128, heads=16; ragged sequences and pitched tensors",
      "int8 codes (iu8 WMMA, int32 sums), f32 scales and gates",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaScoreI816), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_score, nullptr, nullptr, nullptr,
      r4d_shape_dsa_score },
    { "dsa_query_i8", "dsa_query_i8", "attn",
      "normalized index queries as int8 in wave-local registers",
      "n=128; flattened heads and pitched rows",
      "bf16 input, int8 codes and f32 scale amax / 127",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaQuery), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_query_i8, nullptr, nullptr, nullptr,
      r4d_shape_dsa_query_i8 },
    { "hy4_kv_store_i8", "hy4_kv_store", "attn",
      "Hy4-flash int8 latent KV store with rope_dim",
      "kv_dtype i8, head_dim multiple of 4, <= 1024",
      "bf16 k / v, int8 rotated latent cache, i32 slot mapping",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cKvStoreI8), NOTUNE,
      nullptr, nullptr, r4d_rad_kv_store_i8, nullptr, nullptr, nullptr,
      r4d_shape_kv_store },
    { "hy4_kv_store_streamed_i8", "hy4_kv_store_streamed", "attn",
      "Hy4-flash streamed int8 latent KV store with rope_dim",
      "kv_dtype i8, head_dim multiple of 4, <= 1024",
      "bf16 k / v, int8 mirror and ring, i32 slot mapping and residency map",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cKvStoreStreamedI8), NOTUNE,
      nullptr, nullptr, r4d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
      r4d_shape_kv_store_streamed },
    { "hy4_qsa_select_bf16", "hy4_qsa_select", "attn",
      "Hy4-flash sparse indexer page select with own-block append",
      "blocks > 0, topk > 0, ratio > 0, seqs > 0",
      "f32 scores, i32 block table, n_ctx, pos, cu -> i32 sel, nsel, seqused",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cQsaSelect), NOTUNE,
      nullptr, nullptr, r4d_rad_qsa_select, nullptr, nullptr, nullptr,
      r4d_shape_qsa_select },
    { "mla_row_norm_rope_store_bf16", "mla_row_norm_rope_store", "attn",
      "latent cache row norm, rotary, and paged store, one workgroup per token",
      "latent and rope_dim even, M 1..65535, single-head cache; plain or imrope positions",
      "bf16 row and cache (or i8 latent cache), f32 or bf16 gain, i32 positions and slots",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cMlaRowFront), NOTUNE,
      nullptr, nullptr, r4d_rad_mla_row_norm_rope_store, nullptr, nullptr, nullptr,
      nullptr },
    { "moe_gather_inv_i8g", "moe_gather_inv_i8g", "moe",
      "moe_gather_inv with fused rotated int8 codes and scales for the summed row",
      "n a multiple of 256, top_k = 16, group 128 or 256, four-byte-aligned codes",
      "bf16 in, f32 or bf16 routing weights, int8 codes + f32 scales + bf16 sum out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cMoeGatherQ8), ROW(tMoeGather), nullptr,
      nullptr, nullptr, r4d_rad_moe_gather_inv_i8g, nullptr, nullptr, nullptr,
      r4d_shape_moe_gather_inv_i8g },
    { "cast_rowtopk_f32", "cast_row_topk", "select",
      "row_topk over an f32 matrix rounded to bf16 on read in one or two launches",
      "any M, N multiple of 8, R 1..32; one launch at R <= 16, two above",
      "f32 in, bf16-rounded f32 values + i32 columns out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cCastRowTopK), ROW(tTopk), nullptr,
      nullptr, nullptr, r4d_rad_cast_rowtopk, r4d_rad_rowtopk_scratch, nullptr, nullptr,
      r4d_shape_row_topk },
    { "dequant_fp8_bf16", "dequant", "quant",
      "E4M3 or int8 codes times their per-(row, group) f32 scale into bf16",
      "contiguous flat rows of n; group from param or scale extent when 0",
      "E4M3 or int8 codes and f32 scale in, bf16 out rounded once to nearest even",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDequantFp8), NOTUNE,
      nullptr, nullptr, r4d_rad_dequant_fp8, nullptr, nullptr, nullptr,
      r4d_shape_dequant_fp8 },
    { "quant_act_fp8_grp", "quant_act_fp8", "quant",
      "per-(row, group) symmetric E4M3 quantization at non-stock groups under 128",
      "contiguous flat rows of n; n multiple of 4, group multiple of 4 in 4..124 excluding 32",
      "bf16 in, row-major E4M3 out, f32 scale per (row, group)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cQuantActFp8Grp), NOTUNE,
      nullptr, nullptr, r4d_rad_quant_act_fp8_grp, nullptr, nullptr, nullptr,
      r4d_shape_quant_act_fp8_grp },
    { "had_quant_act_fp8", "had_quant_act_fp8", "quant",
      "128-wide Hadamard along K followed by per-(row, 128) symmetric E4M3 quantization",
      "n a multiple of 128 and group 128",
      "bf16 in, row-major E4M3 out, f32 scale amax/448 per (row, 128)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cHadQuantActFp8), NOTUNE,
      nullptr, nullptr, r4d_rad_had_quant_act_fp8, nullptr, nullptr, nullptr,
      r4d_shape_quant_act_fp8 },
    { "ar_rmsnorm_ihc_junction", "ar_rmsnorm_ihc_junction", "norm",
      "two-rank exact all-reduce over P2P IPC scratch fused with rmsnorm_ihc_junction",
      "2 ranks, peer-accessible; a unpitched; hc 2..8, rows 2..16, n multiple of 8",
      "bf16 activations, f32 gains and tables; byte-identical to exact all_reduce + rmsnorm_ihc_junction",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArIhcJunction2), ROW(tArIhc), nullptr,
      r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_ihc_junction, nullptr, nullptr, nullptr,
      r4d_shape_rmsnorm_ihc_junction, nullptr, r4d_fuse_ar_rmsnorm_ihc_junction },
    { "ar_rmsnorm_ihc_junction_4rank", "ar_rmsnorm_ihc_junction", "norm",
      "four-rank exact one-shot all-reduce over P2P IPC scratch fused with rmsnorm_ihc_junction",
      "4 ranks, all peer-accessible; a unpitched; hc 2..8, rows 2..16, n multiple of 8",
      "bf16 activations, f32 gains and tables; byte-identical to four-rank all_reduce + rmsnorm_ihc_junction",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArIhcJunction4), ROW(tArIhc), nullptr,
      r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_ihc_junction_4rank, nullptr, nullptr, nullptr,
      r4d_shape_rmsnorm_ihc_junction, nullptr, r4d_fuse_ar_rmsnorm_ihc_junction },
    { "ar_rmsnorm_ihc_junction_4rank_lane", "ar_rmsnorm_ihc_junction", "norm",
      "four-rank exact one-shot all-reduce over P2P IPC scratch beside compute fused with rmsnorm_ihc_junction",
      "4 ranks, all peer-accessible, overlap 1; a unpitched; hc 2..8, rows 2..16, n multiple of 8",
      "bf16 activations, f32 gains and tables; byte-identical to four-rank all_reduce + rmsnorm_ihc_junction",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY + 1,
      ROW(cArIhcJunction4Lane), ROW(tArIhc), nullptr,
      r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_ihc_junction_4rank, nullptr, nullptr, nullptr,
      r4d_shape_rmsnorm_ihc_junction, nullptr, r4d_fuse_ar_rmsnorm_ihc_junction },
};

/* =================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_hy4flash",
    "0.6.0",
    "RDNA 4 (gfx1201) OOT delta kernel library for Hy4-flash: 16-head/INT8 DSA indexer, "
    "Hy4 i8 latent KV store and QSA select, MLA row front, moe_gather_inv_i8g, cast_row_topk, "
    "Engram dequant/small-group FP8 quant, had_quant_act_fp8, and 2/4-rank AR iHC junctions",
    "gfx1201",
};

const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

extern "C" int r4d_record_dispatches(const void** fns, int cap) {
    const int n = r4d_dispatch_n;
    r4d_dispatch_log = fns;
    r4d_dispatch_cap = fns ? cap : 0;
    r4d_dispatch_n   = 0;
    return n;
}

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

/* ================================================================================= host twins */

namespace {

struct HostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn host_init_for(RadInitFn f) {
    if (f == r4d_rad_ar_ln_init)      return r4d_rad_ar_ln_host_init;
    if (f == r4d_rad_ar_hc_wide_init) return r4d_rad_ar_hc_wide_host_init;
    return nullptr;
}

std::string replaced(std::string s, const char* from, const char* to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, std::strlen(from), to);
    return s;
}

const std::vector<HostTwin>& host_twins() {
    static const std::vector<HostTwin> v = [] {
        std::vector<HostTwin> t;
        for (const RadKernelInfo& k : kKernels) {
            const RadInitFn init = host_init_for(k.init);
            if (!init) continue;
            HostTwin h;
            h.c.assign(k.constraints, k.constraints + k.n_constraints);
            int p2p = 0;
            for (RadConstraint& c : h.c)
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.name = std::string(k.name) + "_host";
            h.computes = k.computes;
            if (h.computes.find("over P2P IPC scratch") != std::string::npos)
                h.computes = replaced(h.computes, "over P2P IPC scratch",
                                      "through a pinned host-memory mailbox");
            else
                h.computes += ", exchanged through a pinned host-memory mailbox";
            h.shape = replaced(replaced(k.shape, "all peer-accessible", "no peer access needed"),
                               "peer-accessible", "no peer access needed");
            t.push_back(std::move(h));
        }
        for (HostTwin& h : t) {
            h.info.name          = h.name.c_str();
            h.info.computes      = h.computes.c_str();
            h.info.shape         = h.shape.c_str();
            h.info.constraints   = h.c.data();
            h.info.n_constraints = (int)h.c.size();
        }
        return t;
    }();
    return v;
}

}  /* namespace */

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    const int n = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < n) return &kKernels[(size_t)i];
    return &host_twins()[(size_t)(i - n)].info;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    if (k->name && std::strncmp(k->name, "ar_", 3) == 0) return 0;
    return 1;
}

extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->name) return 0;
    static const char* const kChained[] = {
        "hy4_kv_store_i8",
        "hy4_kv_store_streamed_i8",
        "hy4_qsa_select_bf16",
        "mla_row_norm_rope_store_bf16",
        "moe_gather_inv_i8g",
        "cast_rowtopk_f32",
        "dequant_fp8_bf16",
        "quant_act_fp8_grp",
        "had_quant_act_fp8",
        "ar_rmsnorm_ihc_junction",
        "ar_rmsnorm_ihc_junction_4rank",
        "ar_rmsnorm_ihc_junction_4rank_lane",
        "ar_rmsnorm_ihc_junction_host",
        "ar_rmsnorm_ihc_junction_4rank_host",
        "ar_rmsnorm_ihc_junction_4rank_lane_host",
    };
    for (const char* p : kChained)
        if (std::strcmp(k->name, p) == 0) return 2;
    return 0;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    const bool coll = host_init_for(k->init) != nullptr ||
                      k->init == r4d_rad_ar_ln_host_init ||
                      k->init == r4d_rad_ar_hc_wide_host_init;
    return coll ? 1 : 0;
}

/* ========================================================================= tuned config access */

static int64_t tune_i(const RadArgs* a, const RadTunable* tab, int n, const char* key) {
    long long v = 0;
    if (rad_args_geti(a, key, &v)) return (int64_t)v;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(tab[i].key, key)) return tab[i].deflt;
    return 0;
}
#define TUNE(a, tab, key) ((int)tune_i((a), (tab), NELEM(tab), (key)))

static constexpr long long kArFenceFromElems = 131072;

extern "C" void r4d_cfg_ar(const RadArgs* a, R4dArCfg* out) {
    out->nblocks  = TUNE(a, tArIhc, "nblocks");
    out->nthreads = TUNE(a, tArIhc, "nthreads");
    out->drain    = TUNE(a, tArIhc, "drain");
    out->acq      = TUNE(a, tArIhc, "acq");
    out->pub      = 1;
    if (a && a->t && a->n_t > 0 && rad_tensor_numel(&a->t[0]) >= kArFenceFromElems &&
        r4d_geti_or(a, "world_size", a->world_size) == 4)
        out->drain = 1;
}

extern "C" void r4d_cfg_topk(const RadArgs* a, R4dTopkCfg* out) {
    out->rc  = 0;
    out->nch = TUNE(a, tTopk, "nch");
    out->pt1 = TUNE(a, tTopk, "pt1");
}
