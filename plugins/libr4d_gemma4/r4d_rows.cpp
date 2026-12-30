// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 53 exports for libr4d_gemma4.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), so host claim tests and schema checks build without ROCm.
 * Exports chained RDNA 4 (gfx1201) delta kernels accelerating Gemma 4 Dense (31B, 12B, E4B, E2B)
 * and 26B-A4B MoE:
 *   - ar_sandwich_rmsnorm:       TP2/TP4 pure-BF16 AR + [post-norm + add + scalar] + pre-norm (0 q8/s8)
 *   - g4_ar_sandwich_rmsnorm_rot: TP2/TP4 AR + sandwich RMSNorm + 1..4 plane suh + FWHT128 f16 rotation
 *   - ar_rmsnorm_quant_i8:       TP4 M=1..4 wide chained AR + sandwich norm + per-row int8 quant
 *   - g4_sandwich_rmsnorm:       single-card pure-BF16 sandwich RMSNorm into bf16 y (0 q8/s8)
 *   - rmsnorm_quant_i8:          TP1 chained sandwich norm + per-row int8 quant (M=1..64)
 *   - logits_gemm:               chained int8 lm_head (M=1..2 MVM + M=3..64 chained WMMA + M>64 WMMA + 2048-wave cliff guard)
 *   - cast:                      chained vectorized bf16->bf16 copy (replaces SDMA blit for M<=64)
 *   - q_norm_rope:               chained 1-D per-head Q RMSNorm + NeoX / proportional RoPE (h128/256/512)
 *   - attn_paged[_qrow|_tree]:  chained 0-spill WMMA split-KV (h256 NS=2 DQ=128 gqa=4/8 window>=1 and
 *                                h512 NS=4 DQ=128 gqa=2/4/8/16 decode/verify/tree)
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_INTD(k) { (k), RAD_P_INT, RAD_DERIVED,  0 }
#define P_F64(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define P_F64O(k) { (k), RAD_P_F64, RAD_OPTIONAL, 0 }
#define P_STR(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }
#define P_STRO(k) { (k), RAD_P_STR, RAD_OPTIONAL, 0 }

#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)

/* ==================================================================================== schemas */
/* Every stock op schema below matches Radiance v2.13.0 abi/rad_op_schemas.h verbatim (0 rad-schemas disagree). */

/* kRadSp_9 + kRadSo_292 */
static const RadParamSpec pArSandwichRmsNorm[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_INT("world_size"),
    P_STR("dtype"),
    P_F64O("wadd"),
};
static const RadOperandSpec oArSandwichRmsNorm[] = {
    { "x",        RAD_OPD_INOUT,  0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "y",        RAD_OPD_OUT,    0 },
    { "w_post",   RAD_OPD_WEIGHT, 1 },
    { "scalar",   RAD_OPD_WEIGHT, 1 },
};

static const RadParamSpec pG4ArSandwichRmsNormRot[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("planes"),
    P_F64("eps"),
    P_INT("world_size"),
    P_STR("dtype"),
    P_F64O("wadd"),
};
static const RadOperandSpec oG4ArSandwichRmsNormRot[] = {
    { "x",        RAD_OPD_INOUT,  0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "s0",       RAD_OPD_WEIGHT, 0 },
    { "s1",       RAD_OPD_WEIGHT, 1 },
    { "s2",       RAD_OPD_WEIGHT, 1 },
    { "s3",       RAD_OPD_WEIGHT, 1 },
    { "aq_out",   RAD_OPD_OUT,    0 },
    { "y",        RAD_OPD_OUT,    1 },
    { "w_post",   RAD_OPD_WEIGHT, 1 },
    { "scalar",   RAD_OPD_WEIGHT, 1 },
};

/* kRadSp_10 + kRadSo_12 */
static const RadParamSpec pArRmsNormQuantI8[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_INT("world_size"),
    P_STR("dtype"),
    P_F64O("wadd"),
    P_INTO("sp"),
};
static const RadOperandSpec oArRmsNormQuantI8[] = {
    { "x",        RAD_OPD_INOUT,  0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
    { "w_post",   RAD_OPD_WEIGHT, 1 },
    { "scalar",   RAD_OPD_WEIGHT, 1 },
};

static const RadOperandSpec oG4SandwichRmsNorm[] = {
    { "x",        RAD_OPD_IN,     0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "y",        RAD_OPD_OUT,    0 },
    { "w_post",   RAD_OPD_WEIGHT, 1 },
    { "scalar",   RAD_OPD_WEIGHT, 1 },
};

/* kRadSp_185 + kRadSo_206 */
static const RadParamSpec pRmsNormQuantI8[] = {
    P_INT("M"),
    P_INT("n"),
    P_F64("eps"),
    P_STR("dtype"),
    P_F64O("wadd"),
};
static const RadOperandSpec oRmsNormQuantI8[] = {
    { "x",        RAD_OPD_IN,     0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
    { "w_post",   RAD_OPD_WEIGHT, 1 },
    { "scalar",   RAD_OPD_WEIGHT, 1 },
};

/* kRadSp_260 + kRadSo_294 */
static const RadParamSpec pQNormRope[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_INT("n_head"),
    P_F64("theta"),
    P_F64("eps"),
    P_F64O("scale"),
    P_STRO("mode"),
    P_INTO("rotary_dim"),
    P_STRO("ladder"),
    P_F64O("wadd"),
    P_STR("dtype"),
};
static const RadOperandSpec oQNormRope[] = {
    { "q",         RAD_OPD_INOUT,  0 },
    { "positions", RAD_OPD_IN,     0 },
    { "q_w",       RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pG4RopeTable[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_F64("theta"),
    P_F64O("scale"),
    P_INTO("rotary_dim"),
    P_STRO("ladder"),
};
static const RadOperandSpec oG4RopeTable[] = {
    { "positions", RAD_OPD_IN,  0 },
    { "cos_sin",   RAD_OPD_OUT, 0 },
};

static const RadParamSpec pG4QkvNormRopeKv[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_INT("n_head"),
    P_INT("n_head_kv"),
    P_F64("eps"),
    P_INTO("rotary_dim"),
    P_STRO("ladder"),
    P_F64O("wadd"),
    P_INTO("v_from_k"),
    P_STR("dtype"),
    P_INTO("v_norm"),
    P_INT("block_size"),
    P_STR("kv_dtype"),
};
static const RadOperandSpec oG4QkvNormRopeKv[] = {
    { "q",            RAD_OPD_INOUT,  0 },
    { "k",            RAD_OPD_IN,     0 },
    { "v",            RAD_OPD_IN,     1 },
    { "cos_sin",      RAD_OPD_IN,     0 },
    { "q_w",          RAD_OPD_WEIGHT, 0 },
    { "k_w",          RAD_OPD_WEIGHT, 0 },
    { "slot_mapping", RAD_OPD_IN,     0 },
    { "kv_cache",     RAD_OPD_INOUT,  0 },
};

/* kRadSp_172 + kRadSo_190 (verbatim match to Radiance v2.13.0 abi/rad_op_schemas.h) */
static const RadParamSpec pQkvNormRopeKvStore[] = {
    P_INT("M"),
    P_INT("head_dim"),
    P_INT("n_head"),
    P_INT("n_head_kv"),
    P_F64("theta"),
    P_F64("eps"),
    P_F64O("scale"),
    P_STRO("mode"),
    P_INTO("rotary_dim"),
    P_STRO("ladder"),
    P_F64O("wadd"),
    P_F64O("q_mult"),
    P_INTO("v_from_k"),
    P_STR("dtype"),
    P_INTO("v_norm"),
    P_INT("block_size"),
    P_STR("kv_dtype"),
    P_F64O("k_scale"),
    P_F64O("v_scale"),
    P_F64O("yarn_factor"),
    P_F64O("yarn_low"),
    P_F64O("yarn_high"),
    P_F64O("yarn_magnitude"),
};
static const RadOperandSpec oQkvNormRopeKvStore[] = {
    { "q",            RAD_OPD_INOUT,  0 },
    { "k",            RAD_OPD_INOUT,  0 },
    { "v",            RAD_OPD_INOUT,  0 },
    { "positions",    RAD_OPD_IN,     1 },
    { "q_w",          RAD_OPD_WEIGHT, 1 },
    { "k_w",          RAD_OPD_WEIGHT, 1 },
    { "slot_mapping", RAD_OPD_IN,     0 },
    { "kv_cache",     RAD_OPD_INOUT,  0 },
};

/* kRadSp_129 + kRadSo_142 */
static const RadParamSpec pLogitsGemm[] = {
    P_INT("M"),
    P_INT("n_vocab"),
    P_INT("n_embd"),
    P_STR("dtype"),
};
static const RadOperandSpec oLogitsGemm[] = {
    { "x",       RAD_OPD_IN,     0 },
    { "lm_head", RAD_OPD_WEIGHT, 0 },
    { "logits",  RAD_OPD_OUT,    0 },
};

static const RadParamSpec pGemmNt[] = {
    P_INT("M"),
    P_INT("N"),
    P_INT("K"),
    P_STR("dtype"),
};
static const RadOperandSpec oGemmNt[] = {
    { "a", RAD_OPD_IN,     0 },
    { "b", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT,    0 },
};

static const RadParamSpec pGeluMul[] = {
    P_INT("M"),
    P_INT("n"),
    P_STR("dtype"),
};
static const RadOperandSpec oGeluMul[] = {
    { "gate_up", RAD_OPD_IN,  0 },
    { "y",       RAD_OPD_OUT, 0 },
};

/* kRadSp_25 + kRadSo_2 */
static const RadParamSpec pCast[] = {
    P_INT("M"),
    P_INT("n"),
    P_STR("from"),
    P_STR("to"),
};
static const RadOperandSpec oCast[] = {
    { "x", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

/* kRadSp_15 + kRadSo_18 */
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

/* kRadSp_15 + kRadSo_293 */
static const RadOperandSpec oAttnQrowTree[] = {
    { "q",           RAD_OPD_IN,  0 },
    { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 },
    { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 },
    { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 },
    { "out",         RAD_OPD_OUT, 0 },
    { "spec_parent", RAD_OPD_IN,  0 },
};

static const RadOperandSpec oAttnPagedRot[] = {
    { "q",           RAD_OPD_IN,     0 },
    { "kv_cache",    RAD_OPD_IN,     0 },
    { "block_table", RAD_OPD_IN,     0 },
    { "seqused",     RAD_OPD_IN,     0 },
    { "k_descale",   RAD_OPD_IN,     1 },
    { "v_descale",   RAD_OPD_IN,     1 },
    { "cu_seqlens",  RAD_OPD_IN,     1 },
    { "out",         RAD_OPD_OUT,    1 },
    { "suh",         RAD_OPD_WEIGHT, 0 },
    { "aq_out",      RAD_OPD_OUT,    0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("ar_sandwich_rmsnorm", pArSandwichRmsNorm, oArSandwichRmsNorm,
           "Exact all-reduce of x with optional post-norm, residual add, scalar multiply, "
           "and RMSNorm into bf16 y in one launch."),
    SCHEMA("g4_ar_sandwich_rmsnorm_rot", pG4ArSandwichRmsNormRot, oG4ArSandwichRmsNormRot,
           "Exact all-reduce of x with optional post-norm, residual add, scalar multiply, "
           "pre-RMSNorm, and 1..4 plane suh + FWHT128 FP16 rotation in one launch."),
    SCHEMA("ar_rmsnorm_quant_i8", pArRmsNormQuantI8, oArRmsNormQuantI8,
           "Two- or four-rank exact all-reduce of x fused with sandwich RMSNorm and per-row "
           "w4a8 fragment-order int8 activation quantiser."),
    SCHEMA("g4_sandwich_rmsnorm", pRmsNormQuantI8, oG4SandwichRmsNorm,
           "Single-card pure-BF16 sandwich RMSNorm ([post-norm + residual add + scalar] + "
           "pre-RMSNorm into bf16 y) with zero dead q8/s8 writes."),
    SCHEMA("rmsnorm_quant_i8", pRmsNormQuantI8, oRmsNormQuantI8,
           "Sandwich RMSNorm and per-row w4a8 fragment-order int8 activation quantiser in one "
           "pass, with optional bf16 norm output."),
    SCHEMA("q_norm_rope", pQNormRope, oQNormRope,
           "Per-head Q RMSNorm and NeoX or proportional rotary embedding in place (bf16)."),
    SCHEMA("g4_rope_table", pG4RopeTable, oG4RopeTable,
           "Per-step NeoX or proportional RoPE cos/sin table [M, 2*nfreq] f32."),
    SCHEMA("g4_qkv_norm_rope_kv", pG4QkvNormRopeKv, oG4QkvNormRopeKv,
           "Per-head Q/K/V RMSNorm, precomputed-table RoPE, and paged KV store writing Q and kv_cache only."),
    SCHEMA("qkv_norm_rope_kv_store", pQkvNormRopeKvStore, oQkvNormRopeKvStore,
           "qkv_norm_rope, then kv_store of the finished k and v heads into the paged cache, in one launch."),
    SCHEMA("logits_gemm", pLogitsGemm, oLogitsGemm,
           "logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T into f32 logits."),
    SCHEMA("gemm_nt", pGemmNt, oGemmNt,
           "y[M, N] = a[M, K] @ b[N, K]^T in bf16."),
    SCHEMA("gelu_mul", pGeluMul, oGeluMul,
           "GeGLU tanh approximation y[M, n] = gelu_tanh(gate_up[:, :n]) * gate_up[:, n:] in bf16."),
    SCHEMA("cast", pCast, oCast,
           "Copy or convert y = x across row-pitched or inner-strided 2D tensors."),
    SCHEMA("attn_paged", pAttnPaged, oAttnPaged,
           "Paged attention over kv_cache[num_blocks, kv_heads, block_size, 2*head_dim] with "
           "f32 online softmax, causal and sliding-window masking."),
    SCHEMA("attn_paged_qrow", pAttnPaged, oAttnPaged,
           "Paged attention with q read at its own row pitch (column slice of a wider row)."),
    SCHEMA("attn_paged_qrow_tree", pAttnPaged, oAttnQrowTree,
           "Paged attention over a speculative tree verify with q at its own row pitch."),
    SCHEMA("g4_attn_paged_rot", pAttnPaged, oAttnPagedRot,
           "Prefill paged attention fused with register-only suh + FWHT128 FP16 rotation "
           "for o_proj (optional BF16 out)."),
};

/* ==================================================================================== kernels */

static const RadConstraint cArSandwich2[] = {
    C_GE("M", 1), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720),
    C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};
static const RadConstraint cArSandwich4[] = {
    C_GE("M", 1), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720),
    C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cArSandwichRot2[] = {
    C_GE("M", 1), C_DIV("n", 128), C_GE("n", 128), C_LE("n", 30720),
    C_GE("planes", 1), C_LE("planes", 4),
    C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};
static const RadConstraint cArSandwichRot4[] = {
    C_GE("M", 1), C_DIV("n", 128), C_GE("n", 128), C_LE("n", 30720),
    C_GE("planes", 1), C_LE("planes", 4),
    C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cArQuantI84[] = {
    C_GE("M", 1), C_LE("M", 4), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720),
    C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
static const RadConstraint cRmsNormQuantI8[] = {
    C_GE("M", 1), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cLogitsGemmI8[] = {
    C_GE("M", 1), C_DIV("n_embd", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cLogitsGemmBf16[] = {
    C_GE("M", 1), C_LE("M", 16), C_DIV("n_embd", 128), C_GE("n_embd", 128), C_LE("n_embd", 24576),
    C_DIV("n_vocab", 8), C_GE("n_vocab", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmBf16Mvm[] = {
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128), C_GE("K", 128), C_LE("K", 24576),
    C_DIV("N", 8), C_GE("N", 8), C_LE("N", 1024), C_IN("dtype", "bf16"),
};
static const RadConstraint cGeluMulBf16[] = {
    C_GE("M", 1), C_GE("n", 1), C_LE("n", 65536), C_IN("dtype", "bf16"),
};
static const RadConstraint cCastBf16[] = {
    C_GE("M", 1), C_LE("M", 64), C_GE("n", 1), C_LE("n", 16384),
    C_IN("from", "bf16"), C_IN("to", "bf16"),
};
static const RadConstraint cQNormRopeH128[] = {
    C_GE("M", 1), C_EQ("head_dim", 128), C_GE("n_head", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cQNormRopeH256[] = {
    C_GE("M", 1), C_EQ("head_dim", 256), C_GE("n_head", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cQNormRopeH512[] = {
    C_GE("M", 1), C_EQ("head_dim", 512), C_GE("n_head", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cG4RopeTable[] = {
    C_GE("M", 1), C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128),
};
static const RadConstraint cG4QkvH256[] = {
    C_GE("M", 1), C_EQ("head_dim", 256), C_GE("n_head", 0), C_GE("n_head_kv", 1),
    C_IN("dtype", "bf16"), C_GE("block_size", 1), C_IN("kv_dtype", "bf16,i8"),
};
static const RadConstraint cG4QkvH512[] = {
    C_GE("M", 1), C_EQ("head_dim", 512), C_GE("n_head", 0), C_GE("n_head_kv", 1),
    C_IN("dtype", "bf16"), C_GE("block_size", 1), C_IN("kv_dtype", "bf16,i8"),
};

/* h256 windowed WMMA split-KV decode/verify + 32-wave R=256 FlashAttention prefill (31B/12B gqa=2, E4B gqa=4, E2B gqa=8; window=0 stays on stock). */
static const RadConstraint cAttnH256Gqa2WinBf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 256), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH256Gqa2WinI8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 256), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH256Gqa4WinBf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 256), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH256Gqa4WinI8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 256), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH256Gqa8WinBf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 256), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH256Gqa8WinI8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 256), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

/* h256 windowed WMMA split-KV tree verify (q_len 1..64, causal=1, window>=1). */
static const RadConstraint cAttnH256Gqa2WinTreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 256), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH256Gqa2WinTreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 256), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH256Gqa4WinTreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 256), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH256Gqa4WinTreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 256), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH256Gqa8WinTreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 256), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH256Gqa8WinTreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 256), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

/* h512 WMMA split-KV decode/verify + 32-wave R=128 FlashAttention prefill (gqa=2/4/8/16, bf16 & i8 KV). */
static const RadConstraint cAttnH512Gqa16Bf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa16I8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH512Gqa8Bf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa8I8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH512Gqa4Bf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa4I8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH512Gqa2Bf16[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa2I8[] = {
    C_GE("q_len", 1), C_EQ("head_dim", 512), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

/* h512 WMMA split-KV speculative tree verify (q_len 1..64, causal=1, window>=0). */
static const RadConstraint cAttnH512Gqa16TreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa16TreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH512Gqa8TreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa8TreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH512Gqa4TreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa4TreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnH512Gqa2TreeBf16[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnH512Gqa2TreeI8[] = {
    C_GE("q_len", 1), C_LE("q_len", 64), C_EQ("head_dim", 512), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

/* Prefill-only (q_len >= 129) paged attention fused with register-only suh + FWHT128 FP16 rotation. */
static const RadConstraint cAttnRotH256Gqa2WinBf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 256), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH256Gqa2WinI8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 256), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnRotH256Gqa4WinBf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 256), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH256Gqa4WinI8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 256), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnRotH256Gqa8WinBf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 256), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH256Gqa8WinI8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 256), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 1),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnRotH512Gqa2Bf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH512Gqa2I8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 2),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnRotH512Gqa4Bf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH512Gqa4I8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 4),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnRotH512Gqa8Bf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH512Gqa8I8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 8),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnRotH512Gqa16Bf16[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnRotH512Gqa16I8[] = {
    C_GE("q_len", 129), C_EQ("head_dim", 512), C_EQ("gqa", 16),
    C_EQ("block_size", 16), C_EQ("causal", 1), C_GE("window", 0),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};

static const RadKernelInfo kKernels[] = {
    /* 0..4: Collective AR + sandwich norm / quant (auto-paired with _host twins below) */
    { "g4_ar_sandwich_rmsnorm_2rank_bf16", "ar_sandwich_rmsnorm", "ar",
      "Chained TP2 collective AR + [post-norm + residual add + scalar] + pre-RMSNorm into bf16 y",
      "world_size=2, M >= 1 (chained M <= 64), n % 16 == 0 (16..30720), bf16",
      "Pure-BF16 junction (zero dead q8/s8 writes), exact 256-lane sumsq across thr=256/512",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cArSandwich2), NOTUNE,
      r4d_rad_g4_ar_init, r4d_rad_g4_ar_fini,
      r4d_rad_g4_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr,
      r4d_shape_g4_ar_sandwich_rmsnorm, nullptr, nullptr, 0 },
    { "g4_ar_sandwich_rmsnorm_4rank_bf16", "ar_sandwich_rmsnorm", "ar",
      "Chained TP4 collective AR + [post-norm + residual add + scalar] + pre-RMSNorm into bf16 y",
      "world_size=4, M >= 1 (chained M <= 64), n % 16 == 0 (16..30720), bf16",
      "One-shot M<=4 / two-shot 1.5x wire M>=5, ascending-rank fold, zero dead q8/s8 writes",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cArSandwich4), NOTUNE,
      r4d_rad_g4_ar_init, r4d_rad_g4_ar_fini,
      r4d_rad_g4_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr,
      r4d_shape_g4_ar_sandwich_rmsnorm, nullptr, nullptr, 0 },
    { "g4_ar_sandwich_rmsnorm_rot_2rank_bf16", "g4_ar_sandwich_rmsnorm_rot", "ar",
      "Chained TP2 collective AR + [post-norm + residual add + scalar] + pre-RMSNorm + suh FWHT128 f16",
      "world_size=2, M >= 1, n % 128 == 0 (128..30720), planes 1..4, bf16 -> f16",
      "Single-read register-staged AR + sandwich norm + multi-plane suh+FWHT128 f16 rotation",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cArSandwichRot2), NOTUNE,
      r4d_rad_g4_ar_init, r4d_rad_g4_ar_fini,
      r4d_rad_g4_ar_sandwich_rmsnorm_rot, nullptr,
      r4d_rad_g4_layout_suh, r4d_rad_g4_relayout_suh,
      r4d_shape_g4_ar_sandwich_rmsnorm_rot, r4d_rad_g4_unrelayout_suh, nullptr, 0 },
    { "g4_ar_sandwich_rmsnorm_rot_4rank_bf16", "g4_ar_sandwich_rmsnorm_rot", "ar",
      "Chained TP4 collective AR + [post-norm + residual add + scalar] + pre-RMSNorm + suh FWHT128 f16",
      "world_size=4, M >= 1, n % 128 == 0 (128..30720), planes 1..4, bf16 -> f16",
      "One-shot M<=4 / two-shot 1.5x wire M>=5 + sandwich norm + multi-plane suh+FWHT128 f16 rotation",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cArSandwichRot4), NOTUNE,
      r4d_rad_g4_ar_init, r4d_rad_g4_ar_fini,
      r4d_rad_g4_ar_sandwich_rmsnorm_rot, nullptr,
      r4d_rad_g4_layout_suh, r4d_rad_g4_relayout_suh,
      r4d_shape_g4_ar_sandwich_rmsnorm_rot, r4d_rad_g4_unrelayout_suh, nullptr, 0 },
    { "g4_ar_rmsnorm_quant_i8_4rank_bf16", "ar_rmsnorm_quant_i8", "ar",
      "Chained TP4 collective AR + sandwich RMSNorm + per-row w4a8 int8 quant (M=1..4)",
      "world_size=4, M 1..4, n % 16 == 0 (16..30720), bf16",
      "Chained one-shot 4-rank junction closing TP4 M=1..4 wide chain breaks",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_AR4,
      ROW(cArQuantI84), NOTUNE,
      r4d_rad_g4_ar_init, r4d_rad_g4_ar_fini,
      r4d_rad_g4_ar_rmsnorm_quant_i8_4rank, nullptr, nullptr, nullptr,
      r4d_shape_g4_ar_rmsnorm_quant_i8, nullptr, nullptr, 0 },

    /* 5..6: Standalone chained pure-BF16 sandwich RMSNorm + w4a8 int8 quant */
    { "g4_sandwich_rmsnorm_bf16", "g4_sandwich_rmsnorm", "norm",
      "Chained single-read pure-BF16 sandwich RMSNorm ([post-norm + add + scalar] + pre-RMSNorm)",
      "M >= 1 (chained M <= 128), n % 16 == 0 (16..30720), bf16",
      "Eliminates dead q8/s8 writes and duplicate HBM reads in prefill overlap and wht6 verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cRmsNormQuantI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_sandwich_rmsnorm, nullptr, nullptr, nullptr,
      r4d_shape_g4_sandwich_rmsnorm, nullptr, nullptr, 0 },
    { "g4_rmsnorm_quant_i8_bf16", "rmsnorm_quant_i8", "norm",
      "Chained Wave32 sandwich RMSNorm + per-row w4a8 fragment-order int8 quantiser",
      "M >= 1 (chained M <= 64), n % 16 == 0 (16..30720), bf16",
      "Bit-identical to libgeneric rmsnorm_quant_i8; eliminates TP1 and j_last chain breaks",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cRmsNormQuantI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_rmsnorm_quant_i8, nullptr, nullptr, nullptr,
      r4d_shape_g4_rmsnorm_quant_i8, nullptr, nullptr, 0 },

    /* 7: Chained int8 lm_head logits_gemm with 2048-wave cliff guard */
    { "g4_logits_gemm_i8", "logits_gemm", "vocab",
      "Chained int8 lm_head logits_gemm (M=1..2 MVM, M>=3 WMMA, 2048-wave cliff guard)",
      "M >= 1 (chained M <= 64), n_embd % 128 == 0, bf16 x, r4d.i8lm.r128 weight, f32 logits",
      "Chains M=1..2 MVM and M=3..64 WMMA under RADIANCE_CHAIN_UNBOUNDED with cliff guard",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_LOGITS,
      ROW(cLogitsGemmI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_logits_gemm_i8, nullptr,
      r4d_rad_g4_layout_i8_logits, r4d_rad_g4_relayout_i8_logits,
      r4d_shape_g4_logits_gemm, r4d_rad_g4_unrelayout_i8_logits, nullptr, 0 },
    { "g4_logits_gemm_bf16", "logits_gemm", "vocab",
      "Chained Wave32 BF16 lm_head logits_gemm (M=1..16, adaptive NR=1/2/4, LDS-staged x)",
      "M 1..16, n_embd % 128 == 0 (128..24576), n_vocab % 8 == 0, bf16 x & weight, f32 logits",
      "Eliminates unchained logits_gemm_bf16 AQL chain drains on n_embd=1024 Assistant head",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_LOGITS,
      ROW(cLogitsGemmBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_logits_gemm_bf16, nullptr, nullptr, nullptr,
      r4d_shape_g4_logits_gemm_bf16, nullptr, nullptr, 0 },
    { "g4_gemm_bf16_mvm", "gemm_nt", "gemm",
      "Chained Wave32 BF16 skinny MVM (M=1..16, adaptive NR=1/2/4, LDS-staged A, v_dot2_f32_bf16)",
      "M 1..16, K % 128 == 0 (128..24576), N % 8 == 0 (8..1024), bf16 -> bf16",
      "Launches 1024 waves across all 64 CUs at N=1024 without 15/16 WMMA dummy-row waste",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cGemmBf16Mvm), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_gemm_bf16, nullptr, nullptr, nullptr,
      r4d_shape_g4_gemm_bf16, nullptr, nullptr, 0 },
    { "g4_gelu_mul_bf16", "gelu_mul", "elem",
      "Chained vectorized bf16x2 GeGLU (tanh approximation) activation multiply",
      "M >= 1 (chained M <= 64), n 1..65536, bf16 -> bf16",
      "Eliminates unchained libgeneric gelu_mul AQL chain drains across Assistant head layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cGeluMulBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_gelu_mul_bf16, nullptr, nullptr, nullptr,
      r4d_shape_g4_gelu_mul_bf16, nullptr, nullptr, 0 },

    /* 8: Chained vectorized bf16->bf16 copy (replaces SDMA blit for M <= 64) */
    { "g4_cast_bf16_bf16", "cast", "elem",
      "Chained coalesced vectorized bf16->bf16 2D row/inner-strided copy",
      "M 1..64, n 1..16384, bf16 -> bf16",
      "Eliminates hipMemcpy2DAsync SDMA chain drains in MTP head and DFlash taps",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cCastBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_cast_bf16, nullptr, nullptr, nullptr,
      r4d_shape_g4_cast_bf16, nullptr, nullptr, 0 },

    /* 9..11: Chained 1-D per-head Q RMSNorm + NeoX / proportional RoPE */
    { "g4_q_norm_rope_h128_bf16", "q_norm_rope", "attn",
      "Chained 1-D per-head Q RMSNorm + NeoX / proportional RoPE in place (head_dim=128)",
      "M >= 1 (chained M <= 64), head_dim=128, neox, rotary/head ladder, bf16",
      "Exact match to stock q_norm_rope with 1-D grid and 256-lane sumsq",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cQNormRopeH128), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_q_norm_rope, nullptr, nullptr, nullptr,
      r4d_shape_g4_q_norm_rope, nullptr, nullptr, 0 },
    { "g4_q_norm_rope_h256_bf16", "q_norm_rope", "attn",
      "Chained 1-D per-head Q RMSNorm + NeoX / proportional RoPE in place (head_dim=256)",
      "M >= 1 (chained M <= 64), head_dim=256, neox, rotary/head ladder, bf16",
      "Exact match to stock q_norm_rope with 1-D grid and 256-lane sumsq",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cQNormRopeH256), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_q_norm_rope, nullptr, nullptr, nullptr,
      r4d_shape_g4_q_norm_rope, nullptr, nullptr, 0 },
    { "g4_q_norm_rope_h512_bf16", "q_norm_rope", "attn",
      "Chained 1-D per-head Q RMSNorm + NeoX / proportional RoPE in place (head_dim=512)",
      "M >= 1 (chained M <= 64), head_dim=512, neox, rotary/head ladder, bf16",
      "Exact match to stock q_norm_rope with 1-D grid and 256-lane sumsq",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cQNormRopeH512), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_q_norm_rope, nullptr, nullptr, nullptr,
      r4d_shape_g4_q_norm_rope, nullptr, nullptr, 0 },

    /* Per-step RoPE table and vectorized wave-packed Q/K/V norm + RoPE + paged KV store */
    { "g4_rope_table_f32", "g4_rope_table", "attn",
      "Chained per-step NeoX / proportional RoPE cos/sin table generator",
      "M >= 1, head_dim in {128, 256, 512}, rotary/head ladder, i32 -> f32",
      "Computes cos/sin once per step per attention class instead of per head and layer",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cG4RopeTable), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_rope_table, nullptr, nullptr, nullptr,
      r4d_shape_g4_rope_table, nullptr, nullptr, 0 },
    { "g4_qkv_norm_rope_kv_h256", "g4_qkv_norm_rope_kv", "attn",
      "Chained wave-packed Q/K/V RMSNorm + precomputed RoPE + paged KV store (head_dim=256)",
      "M >= 1, head_dim=256, bf16, kv_dtype in {bf16, i8}",
      "Vectorized 1-wave/head RDNA 4 prologue using precomputed cos/sin and skipping dead k/v writes",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cG4QkvH256), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_qkv_norm_rope_kv, nullptr, nullptr, nullptr,
      r4d_shape_g4_qkv_norm_rope_kv, nullptr, nullptr, 0 },
    { "g4_qkv_norm_rope_kv_h512", "g4_qkv_norm_rope_kv", "attn",
      "Chained wave-packed Q/K/V RMSNorm + precomputed RoPE + paged KV store (head_dim=512)",
      "M >= 1, head_dim=512, bf16, kv_dtype in {bf16, i8}, proportional head ladder and v_from_k",
      "Vectorized 1-wave/head RDNA 4 prologue reusing raw K in registers for v_from_k with zero k/v writeback",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cG4QkvH512), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_qkv_norm_rope_kv, nullptr, nullptr, nullptr,
      r4d_shape_g4_qkv_norm_rope_kv, nullptr, nullptr, 0 },
    { "g4_qkv_norm_rope_kv_store_h256", "qkv_norm_rope_kv_store", "attn",
      "Chained wave-packed stock qkv_norm_rope_kv_store (head_dim=256)",
      "M >= 1, head_dim=256, bf16, kv_dtype in {bf16, i8}",
      "Replaces unvectorized libgeneric qkv_norm_rope_kv_store on RDNA 4 with 1-wave/head coalesced loads/stores",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cG4QkvH256), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
      r4d_shape_g4_qkv_norm_rope_kv_store, nullptr, nullptr, 0 },
    { "g4_qkv_norm_rope_kv_store_h512", "qkv_norm_rope_kv_store", "attn",
      "Chained wave-packed stock qkv_norm_rope_kv_store (head_dim=512)",
      "M >= 1, head_dim=512, bf16, kv_dtype in {bf16, i8}",
      "Replaces unvectorized libgeneric qkv_norm_rope_kv_store on RDNA 4 with 1-wave/head coalesced loads/stores",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4,
      ROW(cG4QkvH512), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
      r4d_shape_g4_qkv_norm_rope_kv_store, nullptr, nullptr, 0 },

    /* h256 windowed WMMA split-KV + 32-wave R=256 FlashAttention prefill (gqa=2/4/8, window>=1) */
    { "g4_attn_paged_h256_gqa2w_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV + R=256 FlashAttention windowed causal attention (h256, gqa=2, bf16 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len >= 1, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA and 32-wave R=256 FlashAttention for 31B/12B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa2WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa2_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h256_gqa2w_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV + R=256 FlashAttention windowed causal attention (h256, gqa=2, i8 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len >= 1, i8 KV",
      "NS=2 DQ=128 split-KV WMMA and 32-wave R=256 FlashAttention for 31B/12B SWA layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa2WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa2_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h256_gqa2w_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV + R=256 FlashAttention windowed causal qrow attention (h256, gqa=2, bf16 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len >= 1, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA and 32-wave R=256 FlashAttention with pitched q for 31B/12B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa2WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa2_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h256_gqa2w_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV + R=256 FlashAttention windowed causal qrow attention (h256, gqa=2, i8 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len >= 1, i8 KV",
      "NS=2 DQ=128 split-KV WMMA and 32-wave R=256 FlashAttention with pitched q for 31B/12B SWA layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa2WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa2_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h256_gqa4w_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV windowed causal attention (h256, gqa=4, bf16 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len 1..16, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_window on E4B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa4WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa4_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h256_gqa4w_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV windowed causal attention (h256, gqa=4, i8 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len 1..16, i8 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_window on E4B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa4WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa4_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h256_gqa4w_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV windowed causal qrow attention (h256, gqa=4, bf16 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len 1..16, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA with pitched q for E4B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa4WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa4_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h256_gqa4w_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV windowed causal qrow attention (h256, gqa=4, i8 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len 1..16, i8 KV",
      "NS=2 DQ=128 split-KV WMMA with pitched q for E4B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa4WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa4_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h256_gqa8w_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV windowed causal attention (h256, gqa=8, bf16 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..8, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_window on E2B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa8WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa8_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h256_gqa8w_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV windowed causal attention (h256, gqa=8, i8 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..8, i8 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_window on E2B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa8WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa8_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h256_gqa8w_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV windowed causal qrow attention (h256, gqa=8, bf16 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..8, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA with pitched q for E2B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa8WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa8_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h256_gqa8w_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV windowed causal qrow attention (h256, gqa=8, i8 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..8, i8 KV",
      "NS=2 DQ=128 split-KV WMMA with pitched q for E2B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa8WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h256_gqa8_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },

    /* 20..31: Chained 0-spill WMMA split-KV h512 decode/verify (12B TP1 gqa=16 + 31B/E4B/E2B global) */
    { "g4_attn_qrow_h512_gqa16_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV causal qrow attention (head_dim=512, gqa=16, bf16 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA eliminating 12B TP1 global-layer chain drains on attn_paged_qrow",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa16_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa16_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV causal qrow attention (head_dim=512, gqa=16, i8 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA eliminating 12B TP1 global-layer chain drains on attn_paged_qrow (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa16_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa16_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV causal paged attention (head_dim=512, gqa=16, bf16 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=16 paged decode/verify for 12B TP1",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa16_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa16_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV causal paged attention (head_dim=512, gqa=16, i8 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=16 paged decode/verify for 12B TP1 (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa16_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa8_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV causal qrow attention (head_dim=512, gqa=8, bf16 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA replacing 2-WG scalar attn_window on Gemma 4 31B global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa8_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa8_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV causal qrow attention (head_dim=512, gqa=8, i8 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA replacing 2-WG scalar attn_window on Gemma 4 31B global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa8_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa8_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV causal paged attention (head_dim=512, gqa=8, bf16 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=8 paged decode/verify for E2B global and 12B/31B",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa8_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa8_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV causal paged attention (head_dim=512, gqa=8, i8 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=8 paged decode/verify for E2B global and 12B/31B (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa8_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa4_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV causal qrow attention (head_dim=512, gqa=4, bf16 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=4 qrow decode/verify for E4B global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa4Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa4_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa4_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV causal qrow attention (head_dim=512, gqa=4, i8 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=4 qrow decode/verify for E4B global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa4I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa4_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa4_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV causal paged attention (head_dim=512, gqa=4, bf16 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA h512 gqa=4 paged decode/verify for E4B global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa4Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa4_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa4_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV + R=128 FlashAttention (head_dim=512, gqa=4, i8 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len >= 1, i8 KV",
      "NS=4 DQ=128 split-KV decode/verify and MT_Q=2 R=128 prefill for E4B/31B-TP4 global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa4I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa4_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa2_bf16", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV + R=128 FlashAttention qrow (head_dim=512, gqa=2, bf16 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len >= 1, bf16 KV",
      "NS=4 DQ=128 split-KV decode/verify and MT_Q=2 R=128 prefill for E4B-TP4 / 31B-TP8 global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa2Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa2_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_qrow_h512_gqa2_i8", "attn_paged_qrow", "attn",
      "Chained 0-spill WMMA split-KV + R=128 FlashAttention qrow (head_dim=512, gqa=2, i8 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len >= 1, i8 KV",
      "NS=4 DQ=128 split-KV decode/verify and MT_Q=2 R=128 prefill for E4B-TP4 / 31B-TP8 global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa2I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa2_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa2_bf16", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV + R=128 FlashAttention paged (head_dim=512, gqa=2, bf16 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len >= 1, bf16 KV",
      "NS=4 DQ=128 split-KV decode/verify and MT_Q=2 R=128 prefill for E4B-TP4 / 31B-TP8 global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa2Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa2_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },
    { "g4_attn_paged_h512_gqa2_i8", "attn_paged", "attn",
      "Chained 0-spill WMMA split-KV + R=128 FlashAttention paged (head_dim=512, gqa=2, i8 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len >= 1, i8 KV",
      "NS=4 DQ=128 split-KV decode/verify and MT_Q=2 R=128 prefill for E4B-TP4 / 31B-TP8 global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa2I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_h512_gqa2_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged, nullptr, nullptr, 0 },

    /* Chained 0-spill WMMA split-KV speculative tree verify (h256 gqa=2/4/8 window>=1 + h512) */
    { "g4_attn_qrow_tree_h256_gqa2w_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV windowed tree attention (h256, gqa=2, bf16 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len 1..64, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_qrow_tree on 31B/12B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa2WinTreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h256_gqa2_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h256_gqa2w_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV windowed tree attention (h256, gqa=2, i8 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len 1..64, i8 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_qrow_tree on 31B/12B SWA layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa2WinTreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h256_gqa2_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h256_gqa4w_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV windowed tree attention (h256, gqa=4, bf16 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len 1..64, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_qrow_tree on E4B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa4WinTreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h256_gqa4_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h256_gqa4w_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV windowed tree attention (h256, gqa=4, i8 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len 1..64, i8 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_qrow_tree on E4B SWA layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa4WinTreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h256_gqa4_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h256_gqa8w_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV windowed tree attention (h256, gqa=8, bf16 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..64, bf16 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_qrow_tree on E2B SWA layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa8WinTreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h256_gqa8_bf16,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h256_gqa8w_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV windowed tree attention (h256, gqa=8, i8 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len 1..64, i8 KV",
      "NS=2 DQ=128 split-KV WMMA replacing unchained scalar attn_qrow_tree on E2B SWA layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnH256Gqa8WinTreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h256_gqa8_i8,
      r4d_rad_g4_attn_h256_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa16_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=16, bf16 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA for 12B TP1 global tree verify",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa16TreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa16_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa16_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=16, i8 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA for 12B TP1 global tree verify (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa16TreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa16_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa8_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=8, bf16 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA replacing scalar attn_qrow_tree on 31B/E2B global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa8TreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa8_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa8_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=8, i8 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA replacing scalar attn_qrow_tree on 31B/E2B global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa8TreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa8_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa4_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=4, bf16 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA replacing scalar attn_qrow_tree on E4B/31B-TP4 global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa4TreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa4_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa4_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=4, i8 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA replacing scalar attn_qrow_tree on E4B/31B-TP4 global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa4TreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa4_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa2_bf16", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=2, bf16 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len 1..64, bf16 KV",
      "NS=4 DQ=128 split-KV WMMA replacing scalar attn_qrow_tree on E4B-TP4/31B-TP8 global layers",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa2TreeBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa2_bf16,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },
    { "g4_attn_qrow_tree_h512_gqa2_i8", "attn_paged_qrow_tree", "attn",
      "Chained 0-spill WMMA split-KV tree attention (head_dim=512, gqa=2, i8 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len 1..64, i8 KV",
      "NS=4 DQ=128 split-KV WMMA replacing scalar attn_qrow_tree on E4B-TP4/31B-TP8 global layers (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnH512Gqa2TreeI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_tree_h512_gqa2_i8,
      r4d_rad_g4_attn_h512_scratch, nullptr, nullptr,
      r4d_shape_g4_attn_paged_tree, nullptr, nullptr, 0 },

    /* Prefill-only paged attention fused with zero-LDS register-only suh + FWHT128 FP16 rotation. */
    { "g4_attn_paged_rot_h256_gqa2w_bf16", "g4_attn_paged_rot", "attn",
      "R=256 FlashAttention windowed prefill fused with register-only suh + FWHT128 f16 rotation (h256, gqa=2, bf16 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnRotH256Gqa2WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h256_gqa2_bf16,
      r4d_rad_g4_attn_h256_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h256_gqa2w_i8", "g4_attn_paged_rot", "attn",
      "R=256 FlashAttention windowed prefill fused with register-only suh + FWHT128 f16 rotation (h256, gqa=2, i8 KV)",
      "head_dim=256, gqa=2, block_size=16, causal=1, window >= 1, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnRotH256Gqa2WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h256_gqa2_i8,
      r4d_rad_g4_attn_h256_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h256_gqa4w_bf16", "g4_attn_paged_rot", "attn",
      "R=256 FlashAttention windowed prefill fused with register-only suh + FWHT128 f16 rotation (h256, gqa=4, bf16 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnRotH256Gqa4WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h256_gqa4_bf16,
      r4d_rad_g4_attn_h256_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h256_gqa4w_i8", "g4_attn_paged_rot", "attn",
      "R=256 FlashAttention windowed prefill fused with register-only suh + FWHT128 f16 rotation (h256, gqa=4, i8 KV)",
      "head_dim=256, gqa=4, block_size=16, causal=1, window >= 1, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnRotH256Gqa4WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h256_gqa4_i8,
      r4d_rad_g4_attn_h256_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h256_gqa8w_bf16", "g4_attn_paged_rot", "attn",
      "R=256 FlashAttention windowed prefill fused with register-only suh + FWHT128 f16 rotation (h256, gqa=8, bf16 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnRotH256Gqa8WinBf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h256_gqa8_bf16,
      r4d_rad_g4_attn_h256_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h256_gqa8w_i8", "g4_attn_paged_rot", "attn",
      "R=256 FlashAttention windowed prefill fused with register-only suh + FWHT128 f16 rotation (h256, gqa=8, i8 KV)",
      "head_dim=256, gqa=8, block_size=16, causal=1, window >= 1, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_DEC,
      ROW(cAttnRotH256Gqa8WinI8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h256_gqa8_i8,
      r4d_rad_g4_attn_h256_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa2_bf16", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=2, bf16 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa2Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa2_bf16,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa2_i8", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=2, i8 KV)",
      "head_dim=512, gqa=2, block_size=16, causal=1, window >= 0, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa2I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa2_i8,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa4_bf16", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=4, bf16 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa4Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa4_bf16,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa4_i8", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=4, i8 KV)",
      "head_dim=512, gqa=4, block_size=16, causal=1, window >= 0, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa4I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa4_i8,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa8_bf16", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=8, bf16 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa8Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa8_bf16,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa8_i8", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=8, i8 KV)",
      "head_dim=512, gqa=8, block_size=16, causal=1, window >= 0, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa8I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa8_i8,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa16_bf16", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=16, bf16 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len >= 129, bf16 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa16Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa16_bf16,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
    { "g4_attn_paged_rot_h512_gqa16_i8", "g4_attn_paged_rot", "attn",
      "R=128 FlashAttention prefill fused with register-only suh + FWHT128 f16 rotation (h512, gqa=16, i8 KV)",
      "head_dim=512, gqa=16, block_size=16, causal=1, window >= 0, q_len >= 129, i8 KV -> f16",
      "Eliminates standalone ktqi_nt_prep and BF16 attn round-trip before o_proj (i8 KV)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_G4_ATTN_H512,
      ROW(cAttnRotH512Gqa16I8), NOTUNE,
      nullptr, nullptr, r4d_rad_g4_attn_rot_h512_gqa16_i8,
      r4d_rad_g4_attn_h512_scratch,
      r4d_rad_g4_layout_attn_suh, r4d_rad_g4_relayout_attn_suh,
      r4d_shape_g4_attn_paged_rot, r4d_rad_g4_unrelayout_attn_suh, nullptr, 0 },
};

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_gemma4",
    "0.1.0",
    "RDNA4 (gfx1201) OOT delta kernel library for Gemma 4 Dense",
    "gfx1201",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int r4d_gemma4_check_kfd_topology(const char* root) {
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
    if (card && !gfx12) {
        std::fprintf(stderr, "libr4d_gemma4: requires AMD RDNA4 (gfx12xx); refusing to load\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

extern "C" int rad_plugin_open(void) {
    return r4d_gemma4_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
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
    if (f == r4d_rad_g4_ar_init) return r4d_rad_g4_ar_host_init;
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
            for (RadConstraint& c : h.c) {
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.name = std::string(k.name) + "_host";
            h.computes = k.computes;
            if (h.computes.find("TP2 collective AR") != std::string::npos)
                h.computes = replaced(h.computes, "TP2 collective AR", "TP2 host-mailbox AR");
            else if (h.computes.find("TP4 collective AR") != std::string::npos)
                h.computes = replaced(h.computes, "TP4 collective AR", "TP4 host-mailbox AR");
            else
                h.computes += ", exchanged through a pinned host-memory mailbox";
            h.shape = std::string(k.shape) + ", no peer access needed";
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

bool is_collective_kernel(const RadKernelInfo* k) {
    return k && (k->init == r4d_rad_g4_ar_init || k->init == r4d_rad_g4_ar_host_init);
}

}  /* namespace */

/* Dispatch log globals referenced by common/r4d/r4d_emit.h. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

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
    return is_collective_kernel(k) ? 0 : 1;
}

extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (std::strcmp(k->op, "g4_attn_paged_rot") == 0) return 0;
    return 2;
}

extern "C" int rad_kernel_collective(int i) {
    /* Return 2: every P2P launch releases the engine's DMA link gate early via r4d_ar_link_landed
     * right after peer arrival (before the trailing norm/quant passes) and returns RAD_LINK_ENDED;
     * _host twins leave the gate untouched and return RAD_OK (ABI 53 rad_abi.h). */
    return is_collective_kernel(rad_kernel_at(i)) ? 2 : 0;
}
