// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash, StillDeadcode/radiance (v2.13.0),
// and Pearcenator/RadianceTP4-Lab, modified for KTQ.
/* r4d_rows.cpp -- libr4d_hy4flash row table and op schemas (Plugin ABI 53).
 *
 * Exposes 21 op schemas and 24 base device rows (+ 2 synthesized host-mailbox collective twins =
 * 26 total rows): pure OOT delta bands at R4D_PRIO_ONLY (50) and upgraded RDNA 4 Hy4/Hy4.1-flash
 * overrides (MLA sink/KV, DFly2.1, TP4 AR iHC junction) at R4D_PRIO_HY4 (600), with zero
 * rad-schemas disagreements against stock Radiance v2.13.0.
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
/* Every stock op schema below matches Radiance v2.13.0 abi/rad_op_schemas.h verbatim (0 disagree). */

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
    P_STRO("kv_dtype"),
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

static const RadParamSpec pMlaAttnPagedSink[] = {
    P_INT("M"), P_INT("heads"), P_INT("latent_dim"), P_INT("rope_dim"), P_INT("block_size"),
    P_INT("window"), P_F64("scale"), P_STR("dtype"), P_INTO("stable"), P_F64O("rope_theta"),
    P_F64O("rope_scale"), P_STRO("rope_mode"), P_STRO("rope_sections"), P_STRO("kv_dtype"),
    P_STRO("kv_rot"),
};
static const RadOperandSpec oMlaAttnPagedSink[] = {
    { "q",           RAD_OPD_IN,     0 },
    { "q_rope",      RAD_OPD_IN,     0 },
    { "kv",          RAD_OPD_IN,     0 },
    { "block_table", RAD_OPD_IN,     0 },
    { "seqused",     RAD_OPD_IN,     0 },
    { "cu_seqlens",  RAD_OPD_IN,     0 },
    { "sinks",       RAD_OPD_WEIGHT, 0 },
    { "out",         RAD_OPD_OUT,    0 },
    { "rope_pos",    RAD_OPD_IN,     1 },
};

static const RadParamSpec pMlaAttnSelSink[] = {
    P_INT("M"), P_INT("heads"), P_INT("latent_dim"), P_INT("rope_dim"), P_INT("blocks"),
    P_INT("block_size"), P_F64("scale"), P_STR("dtype"), P_INTO("stable"), P_F64O("rope_theta"),
    P_F64O("rope_scale"), P_STRO("rope_mode"), P_STRO("rope_sections"), P_STRO("kv_dtype"),
    P_STRO("kv_rot"),
};
static const RadOperandSpec oMlaAttnSelSink[] = {
    { "q",        RAD_OPD_IN,     0 },
    { "q_rope",   RAD_OPD_IN,     0 },
    { "kv",       RAD_OPD_IN,     0 },
    { "bt",       RAD_OPD_IN,     0 },
    { "length",   RAD_OPD_IN,     0 },
    { "sinks",    RAD_OPD_WEIGHT, 0 },
    { "out",      RAD_OPD_OUT,    0 },
    { "rope_pos", RAD_OPD_IN,     1 },
};

static const RadParamSpec pMlaProjectKv[] = {
    P_INT("M"), P_INT("heads"), P_INT("k_dim"), P_INT("v_dim"), P_INT("latent_dim"),
    P_STR("mode"), P_STR("dtype"), P_STRO("kv_rot"),
};
static const RadOperandSpec oMlaProjectKv[] = {
    { "a", RAD_OPD_IN,     0 },
    { "b", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT,    0 },
};

static const RadParamSpec pMlaExpandGate[] = {
    P_INT("M"), P_INT("heads"), P_INT("k_dim"), P_INT("v_dim"), P_INT("latent_dim"),
    P_STR("dtype"), P_STRO("kv_rot"),
};
static const RadOperandSpec oMlaExpandGate[] = {
    { "x", RAD_OPD_IN,     0 },
    { "w", RAD_OPD_WEIGHT, 0 },
    { "g", RAD_OPD_IN,     0 },
    { "y", RAD_OPD_OUT,    0 },
};

static const RadParamSpec pMlaExpandGateQuant[] = {
    P_INT("M"), P_INT("heads"), P_INT("k_dim"), P_INT("v_dim"), P_INT("latent_dim"),
    P_INT("group"), P_STR("dtype"),
};
static const RadOperandSpec oMlaExpandGateQuant[] = {
    { "x",        RAD_OPD_IN,     0 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "g",        RAD_OPD_IN,     0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
};

static const RadParamSpec pDflySel[] = {
    P_INT("M"), P_INT("blocks_in"), P_INT("blocks"), P_INT("ratio"), P_INT("seqs"),
};
static const RadOperandSpec oDflySel[] = {
    { "sel",   RAD_OPD_IN,  0 },
    { "nsel",  RAD_OPD_IN,  0 },
    { "src",   RAD_OPD_IN,  0 },
    { "bt",    RAD_OPD_IN,  0 },
    { "pos",   RAD_OPD_IN,  0 },
    { "cu",    RAD_OPD_IN,  0 },
    { "out",   RAD_OPD_OUT, 0 },
    { "len",   RAD_OPD_OUT, 0 },
    { "count", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pQSplitRope[] = {
    P_INT("M"), P_INT("n_head"), P_INT("nope_dim"), P_INT("rotary_dim"),
    P_F64("theta"), P_F64("scale"), P_STR("mode"), P_STRO("sections"),
    P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude"),
    P_F64O("llama3_factor"), P_F64O("llama3_low"), P_F64O("llama3_high"), P_F64O("llama3_orig"),
};
static const RadOperandSpec oQSplitRope[] = {
    { "q",      RAD_OPD_IN,  0 },
    { "pos",    RAD_OPD_IN,  0 },
    { "q_nope", RAD_OPD_OUT, 0 },
    { "q_rope", RAD_OPD_OUT, 0 },
};

static const RadOperandSpec oSiluMulSplit[] = {
    { "gate", RAD_OPD_IN,  0 },
    { "up",   RAD_OPD_IN,  0 },
    { "y",    RAD_OPD_OUT, 0 },
};

static const RadParamSpec pLogitsGemmK128[] = {
    P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"), P_INT("R"), P_INTO("vocab_off"), P_STR("dtype"),
};
static const RadOperandSpec oLogitsGemmK128[] = {
    { "x",           RAD_OPD_IN,     0 },
    { "lm_head",     RAD_OPD_WEIGHT, 0 },
    { "scale",       RAD_OPD_WEIGHT, 0 },
    { "base_logits", RAD_OPD_IN,     0 },
    { "idx",         RAD_OPD_OUT,    0 },
    { "val",         RAD_OPD_OUT,    0 },
    { "pairs",       RAD_OPD_OUT,    1 },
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
    SCHEMA("mla_attn_paged_sink", pMlaAttnPagedSink, oMlaAttnPagedSink,
           "Absorbed MLA paged latent attention with sliding window, sink, and optional fused RoPE."),
    SCHEMA("mla_attn_sel_sink", pMlaAttnSelSink, oMlaAttnSelSink,
           "Absorbed MLA selected-page latent attention with sink and optional fused RoPE."),
    SCHEMA("mla_project_kv", pMlaProjectKv, oMlaProjectKv,
           "Per-head MLA query absorption or value expansion through shared kv_b."),
    SCHEMA("mla_expand_gate", pMlaExpandGate, oMlaExpandGate,
           "MLA latent expansion followed by sigmoid gate multiplication in one launch."),
    SCHEMA("mla_expand_gate_had_quant_i8g", pMlaExpandGateQuant, oMlaExpandGateQuant,
           "MLA latent expansion, sigmoid gate, and 128-wide Hadamard int8 activation quantization."),
    SCHEMA("dfly_sel", pDflySel, oDflySel,
           "DFly2/DFly2.1 draft row page table and visible length assembly."),
    SCHEMA("q_split_rope", pQSplitRope, oQSplitRope,
           "Split q [M, H*(nope_dim+rotary_dim)] into q_nope and rotary-applied q_rope in one launch."),
    SCHEMA("silu_mul_split", pMnDtype, oSiluMulSplit,
           "silu(gate) * up over separate [M, n] gate and up planes, bit-exact with silu_mul."),
    SCHEMA("logits_gemm_k128_scale_add_topk", pLogitsGemmK128, oLogitsGemmK128,
           "Fused DFly2.1 logit correction head: scale x, K=128 dot, add base_logits, bf16 round, and top-R."),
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
    C_GE("M", 1), C_LE("M", 128), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cMlaAttnPagedSink[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 8), C_LE("heads", 64), C_DIV("heads", 8),
    C_IN("block_size", "1 2 4 8 16 32 64 128 256"), C_GE("window", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaAttnSelSink[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 8), C_LE("heads", 64), C_DIV("heads", 8), C_GE("blocks", 1),
    C_IN("block_size", "1 2 4 8 16 32 64 128 256"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaProjectKv[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_IN("mode", "absorb expand"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaExpandGate[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaExpandGateQuant[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_EQ("group", R4D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cDflySel[] = {
    C_GE("M", 1), C_GE("blocks_in", 1), C_GE("blocks", 1), C_GE("ratio", 1), C_GE("seqs", 1),
};
static const RadConstraint cQSplitRope[] = {
    C_GE("M", 1), C_GE("n_head", 1), C_LE("n_head", 65535),
    C_GE("nope_dim", 1), C_GE("rotary_dim", 2), C_DIV("rotary_dim", 2),
    C_IN("mode", "gptj imrope_gptj"),
};
static const RadConstraint cSiluMulSplit[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cLogitsGemmK128[] = {
    C_GE("M", 1), C_EQ("n_embd", 128), C_GE("n_vocab", 1),
    C_GE("R", 1), C_LE("R", 8), C_IN("dtype", "bf16"),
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

static const int64_t kMlaKvMb[]    = { 0, 1, 2, 4, 8 };
static const int64_t kMlaKvStage[] = { 0, 1 };
static const RadTunable tMlaKv[] = {
    { "mb",    kMlaKvMb,    NELEM(kMlaKvMb),    0, "16-token tiles per kv_b fragment; 0 = by M" },
    { "stage", kMlaKvStage, NELEM(kMlaKvStage), 0, "expand at four token tiles: 0 = LDS staged, 1 = direct" },
};

static const int64_t kMlaSinkHg[] = { 0, 1, 2, 4 };
static const int64_t kMlaSinkKb[] = { 1, 2 };
static const RadTunable tMlaSink[] = {
    { "hg", kMlaSinkHg, NELEM(kMlaSinkHg), 0, "sixteen-head groups per workgroup; 0 = auto" },
    { "kb", kMlaSinkKb, NELEM(kMlaSinkKb), 1, "key buffers in LDS: 1 = <32 KiB 2 WG/CU default, 2 = double-buffered" },
};

/* ================================================================================= kernel table */

static const RadKernelInfo kKernels[] = {
    { "dsa_score_fp8_h16", "dsa_score", "attn",
      "16-head FP8 WMMA index scoring over paged keys (Hy4-flash, 16x128 tiled prefill)",
      "n=128, heads=16; ragged sequences and pitched tensors",
      "E4M3 codes, f32 scales and gates",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaScore16), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_score, nullptr, nullptr, nullptr,
      r4d_shape_dsa_score },
    { "dsa_score_i8", "dsa_score", "attn",
      "32-head INT8 WMMA index scoring over paged keys (16x128 tiled prefill)",
      "n=128, heads=32; ragged sequences and pitched tensors",
      "int8 codes, f32 scales and gates",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDsaScoreI8), NOTUNE,
      nullptr, nullptr, r4d_rad_dsa_score, nullptr, nullptr, nullptr,
      r4d_shape_dsa_score },
    { "dsa_score_i8_h16", "dsa_score", "attn",
      "16-head INT8 WMMA index scoring over paged keys (Hy4-flash, 16x128 tiled prefill)",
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
    { "mla_attn_paged_sink_bf16", "mla_attn_paged_sink", "attn",
      "absorbed latent attention with window, sink, <32 KiB BQ=2 prefill and KB=1 decode LDS",
      "latent_dim=512, rope_dim=64, heads 8..64 multiple of 8, block_size power of two <=256",
      "bf16 Q/rotary/cache/output (or i8/fp8 latent cache), f32 sinks and softmax",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cMlaAttnPagedSink), ROW(tMlaSink), nullptr,
      nullptr, nullptr, r4d_rad_mla_attn_paged_sink, r4d_rad_mla_attn_paged_sink_scratch, nullptr, nullptr,
      r4d_shape_mla_attn_paged_sink },
    { "mla_attn_sel_sink_bf16", "mla_attn_sel_sink", "attn",
      "absorbed selected-page latent attention with sink, fused RoPE, and <32 KiB KB=1 LDS",
      "latent_dim=512, rope_dim=64, heads 8..64 multiple of 8, block_size power of two <=256",
      "bf16 Q/rotary/cache/output (or i8/fp8 latent cache), f32 sinks and softmax",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cMlaAttnSelSink), ROW(tMlaSink), nullptr,
      nullptr, nullptr, r4d_rad_mla_attn_sel_sink, r4d_rad_mla_attn_sel_sink_scratch, nullptr, nullptr,
      r4d_shape_mla_attn_sel_sink },
    { "mla_project_kv_bf16", "mla_project_kv", "attn",
      "0-spill rotated MB=1/MB=4 absorbed MLA per-head query/value projections",
      "heads 1..64, k_dim 192, v_dim 256, latent_dim 512, M 1..65535",
      "bf16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cMlaProjectKv), ROW(tMlaKv), nullptr,
      nullptr, nullptr, r4d_rad_mla_project_kv, nullptr, nullptr, nullptr,
      r4d_shape_mla_project_kv },
    { "mla_expand_gate_bf16", "mla_expand_gate", "attn",
      "16 KiB LDS-staged MLA latent expansion fused with sigmoid gate multiplication",
      "heads 1..64, k_dim 192, v_dim 256, latent_dim 512, M 1..65535",
      "bf16",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cMlaExpandGate), ROW(tMlaKv), nullptr,
      nullptr, nullptr, r4d_rad_mla_expand_gate, nullptr, nullptr, nullptr,
      r4d_shape_mla_expand_gate },
    { "mla_expand_gate_had_quant_i8g", "mla_expand_gate_had_quant_i8g", "attn",
      "MLA latent expansion fused with sigmoid gate and 128-wide Hadamard int8 activation quant",
      "heads 1..64, k_dim 192, v_dim 256, latent_dim 512, group 128, M 1..65535",
      "bf16 in, int8 codes + f32 scale per (row, 128), optional bf16 product",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cMlaExpandGateQuant), NOTUNE,
      nullptr, nullptr, r4d_rad_mla_expand_gate_had_quant_i8g, nullptr, nullptr, nullptr,
      r4d_shape_mla_expand_gate_had_quant_i8g },
    { "dfly_sel_i32", "dfly_sel", "attn",
      "32-thread warp-shuffle DFly2/DFly2.1 draft row page table and length assembly",
      "M >= 1, blocks_in >= 1, blocks >= blocks_in + 2, ratio >= 1, seqs >= 1",
      "i32 page tables, lengths, and optional counts",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cDflySel), NOTUNE,
      nullptr, nullptr, r4d_rad_dfly_sel, nullptr, nullptr, nullptr,
      r4d_shape_dfly_sel },
    { "q_split_rope_bf16", "q_split_rope", "attn",
      "split q_b [M, H*(N+RO)] into q_nope [M, H*N] and rotary q_rope [M, H*RO] in one launch",
      "any M, H 1..65535, N >= 1, even RO >= 2; gptj or imrope_gptj",
      "bf16 in and out; i32/u32 pos [M] or [3, M]",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cQSplitRope), NOTUNE,
      nullptr, nullptr, r4d_rad_q_split_rope, nullptr, nullptr, nullptr,
      r4d_shape_q_split_rope },
    { "silu_mul_split_bf16", "silu_mul_split", "elem",
      "vectorized uint4 silu(gate) * up over separate [M, n] gate and up bf16 planes",
      "M >= 1, n >= 1",
      "bf16 gate, up, and y; bit-identical to silu_mul",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cSiluMulSplit), NOTUNE,
      nullptr, nullptr, r4d_rad_silu_mul_split, nullptr, nullptr, nullptr,
      r4d_shape_silu_mul_split },
    { "logits_gemm_k128_scale_add_topk_bf16", "logits_gemm_k128_scale_add_topk", "vocab",
      "DFly2.1 fused lc_slot_scale + K=128 lc_out GEMM + base_logits add + bf16 round + top-R",
      "M >= 1 (chained <= 64), n_embd == 128, 1 <= R <= 8",
      "bf16 x/lm_head, f32/bf16 scale[0], f32 base_logits -> i32 idx, f32 val, optional f32 pairs",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cLogitsGemmK128), NOTUNE,
      nullptr, nullptr, r4d_rad_logits_gemm_k128_scale_add_topk,
      r4d_rad_logits_gemm_k128_scale_add_topk_scratch, nullptr, nullptr,
      r4d_shape_logits_gemm_k128_scale_add_topk },
    { "ar_rmsnorm_ihc_junction_4rank", "ar_rmsnorm_ihc_junction", "norm",
      "four-rank exact one-shot all-reduce over P2P IPC scratch fused with rmsnorm_ihc_junction",
      "4 ranks, all peer-accessible; M 1..128; a unpitched; hc 2, 4 or 8, rows 2..16, n multiple of 8",
      "bf16 activations, f32 gains and tables; byte-identical to exact all_reduce + rmsnorm_ihc_junction",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HY4,
      ROW(cArIhcJunction4), ROW(tArIhc), nullptr,
      r4d_rad_ar_hc_wide_init, r4d_rad_ar_fini, r4d_rad_ar_rmsnorm_ihc_junction_4rank, nullptr, nullptr, nullptr,
      r4d_shape_rmsnorm_ihc_junction, nullptr, r4d_fuse_ar_rmsnorm_ihc_junction },
};

/* =================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_hy4flash",
    "0.7.9",
    "RDNA 4 (gfx1201) kernel library for Hy4-flash and Hy4.1-flash: 16x128 tiled FP8/INT8 DSA "
    "indexer, <32 KiB MLA paged/selected sink attention, 0-spill rotated MLA KV project/expand, "
    "DFly2.1 dfly_sel/q_split_rope/silu_mul_split/logits_gemm_k128_scale_add_topk, i8 latent KV, "
    "moe_gather_inv_i8g, cast_row_topk, Engram FP8 quant/dequant, and TP2/TP4 AR iHC junctions",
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
        "dsa_score_fp8_h16",
        "dsa_score_i8",
        "dsa_score_i8_h16",
        "dsa_query_i8",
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
        "ar_rmsnorm_ihc_junction_host",
        "mla_attn_paged_sink_bf16",
        "mla_attn_sel_sink_bf16",
        "mla_project_kv_bf16",
        "mla_expand_gate_bf16",
        "mla_expand_gate_had_quant_i8g",
        "dfly_sel_i32",
        "q_split_rope_bf16",
        "silu_mul_split_bf16",
        "logits_gemm_k128_scale_add_topk_bf16",
        "ar_rmsnorm_ihc_junction_4rank",
        "ar_rmsnorm_ihc_junction_4rank_host",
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
    if (!coll) return 0;
    if (k->launch == r4d_rad_ar_rmsnorm_ihc_junction_4rank &&
        k->init == r4d_rad_ar_hc_wide_init)
        return 2;
    return 1;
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

extern "C" void r4d_cfg_ar(const RadArgs* a, R4dArCfg* out) {
    out->nblocks  = TUNE(a, tArIhc, "nblocks");
    out->nthreads = TUNE(a, tArIhc, "nthreads");
    out->drain    = TUNE(a, tArIhc, "drain");
    out->acq      = TUNE(a, tArIhc, "acq");
    out->pub      = 1;
    long long explicit_drain = 0;
    if (r4d_geti_or(a, "world_size", a ? a->world_size : 0) == 4 &&
        !rad_args_geti(a, "drain", &explicit_drain))
        out->drain = 1;
}

extern "C" void r4d_cfg_topk(const RadArgs* a, R4dTopkCfg* out) {
    out->rc  = 0;
    out->nch = TUNE(a, tTopk, "nch");
    out->pt1 = TUNE(a, tTopk, "pt1");
}
