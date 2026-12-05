// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 48 exports for libr4d_qwen4moe.
 *
 * RDNA4 (gfx1201) delta kernel library for Qwen4-35B-A3B and Qwen4 dense on Radiance v2.6.0:
 *   - qsa_score_bf16_h16:              16-head QSA indexer block score (heads 9..16)
 *   - dflash_conv_had_quant_i8g_bf16:  fused DFlash2 prepare conv + FWHT128 + i8g quant
 *   - dflash_conv_add_rmsnorm_bf16:    fused DFlash2 finish conv + residual add + RMSNorm
 *   - qsa_work_bkey_tail_bf16:         fused Qwen4 QSA work + block_key + bounded tail store
 *   - hc_write_bf16_chain / hc_read_bf16_chain:
 *       chained 100% lossless BF16 HyperConn rows outranking stock unchained BF16 HC on M <= 64
 *   - hc_write_read_bf16 / gather_hc_write_bf16 / gather_hc_write_read_bf16:
 *       chained TP1 100% lossless BF16 HyperConn junctions
 *   - ar_hc_write_read_bf16[_host] / ar_gather_hc_write_read_bf16[_host]:
 *       chained TP2 exact-wire 100% lossless BF16 HyperConn junctions (P2P + host mailbox)
 *
 * All exported kernels provide level-2 kernel chaining (rad_kernel_chain == 2).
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
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)
#define C_NOP2P     C_EQ(RAD_FACT_P2P, 0)

/* ==================================================================================== schemas */

static const RadParamSpec pQsaScore[] = {
    P_INT("M"), P_INT("n"), P_INT("heads"), P_INT("blocks"), P_INT("seqs"), P_STR("dtype"),
};
static const RadOperandSpec oQsaScore[] = {
    { "q",     RAD_OPD_IN,  0 },
    { "bk",    RAD_OPD_IN,  0 },
    { "bt",    RAD_OPD_IN,  0 },
    { "cu",    RAD_OPD_IN,  0 },
    { "nc",    RAD_OPD_IN,  0 },
    { "score", RAD_OPD_OUT, 0 },
};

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

static const RadParamSpec pQsaWorkBkeyTail[] = {
    P_INT("M"),
    P_INT("n"),
    P_INT("ratio"),
    P_INT("ring"),
    P_INT("seqs"),
    P_INT("rotary_dim"),
    P_F64("eps"),
    P_F64("theta"),
    P_F64O("scale"),
    P_F64O("wadd"),
    P_INTO("block_size"),
    P_STR("dtype"),
    P_STRO("mode"),
    P_STRO("sections"),
    P_F64O("yarn_factor"),
    P_F64O("yarn_low"),
    P_F64O("yarn_high"),
    P_F64O("yarn_magnitude"),
    { "work", RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_CAPACITY },
};
static const RadOperandSpec oQsaWorkBkeyTail[] = {
    { "k",     RAD_OPD_IN,     0 },
    { "pos",   RAD_OPD_IN,     0 },
    { "cu",    RAD_OPD_IN,     0 },
    { "state", RAD_OPD_INOUT,  0 },
    { "sidx",  RAD_OPD_IN,     0 },
    { "bt",    RAD_OPD_IN,     0 },
    { "w",     RAD_OPD_WEIGHT, 0 },
    { "rope",  RAD_OPD_IN,     1 },
    { "page",  RAD_OPD_OUT,    0 },
    { "bpos",  RAD_OPD_OUT,    0 },
    { "nc",    RAD_OPD_OUT,    0 },
    { "cache", RAD_OPD_INOUT,  1 },
};

static const RadParamSpec pHcWrite[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_STR("dtype"),
};
static const RadOperandSpec oHcWrite[] = {
    { "y",   RAD_OPD_IN, 0 },
    { "inj", RAD_OPD_IN, 0 },
    { "h",   RAD_OPD_INOUT, 0 },
};

static const RadParamSpec pHcRead[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("lowrank"), P_F64("eps"), P_STR("dtype"),
    P_F64O("wadd"), P_INTO("inject"), P_INTO("group"), P_INTO("rotate"), P_STRO("mix"),
};
static const RadOperandSpec oHcRead[] = {
    { "h",        RAD_OPD_IN,     0 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "mix_down", RAD_OPD_WEIGHT, 0 },
    { "mix_up",   RAD_OPD_WEIGHT, 0 },
    { "inject_w", RAD_OPD_WEIGHT, 1 },
    { "x",        RAD_OPD_OUT,    0 },
    { "inj",      RAD_OPD_OUT,    1 },
    { "q",        RAD_OPD_OUT,    1 },
    { "scale",    RAD_OPD_OUT,    1 },
    { "rq",       RAD_OPD_OUT,    1 },
    { "rscale",   RAD_OPD_OUT,    1 },
};

/* Exact match to stock Radiance v2.6.0 hc_write_read (kRadSp_102 + kRadSo_295, 12 operands). */
static const RadParamSpec pHcWriteRead[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("lowrank"), P_F64("eps"), P_STR("dtype"),
    P_F64O("wadd"), P_INTO("inject"), P_INTO("group"), P_INTO("rotate"), P_STRO("mix"),
};
static const RadOperandSpec oHcWriteRead[] = {
    { "h",        RAD_OPD_INOUT,  0 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "mix_down", RAD_OPD_WEIGHT, 0 },
    { "mix_up",   RAD_OPD_WEIGHT, 0 },
    { "inject_w", RAD_OPD_WEIGHT, 1 },
    { "x",        RAD_OPD_INOUT,  0 },
    { "inj",      RAD_OPD_OUT,    1 },
    { "q",        RAD_OPD_OUT,    1 },
    { "scale",    RAD_OPD_OUT,    1 },
    { "rq",       RAD_OPD_OUT,    1 },
    { "rscale",   RAD_OPD_OUT,    1 },
    { "inj_prev", RAD_OPD_IN,     0 },
};

static const RadParamSpec pGatherHcWrite[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("top_k"), P_STR("dtype"), P_STRO("act"),
};
static const RadOperandSpec oGatherHcWrite[] = {
    { "y_expert",    RAD_OPD_IN,    0 },
    { "expert_w",    RAD_OPD_IN,    0 },
    { "sorted_tok",  RAD_OPD_IN,    0 },
    { "shared",      RAD_OPD_IN,    1 },
    { "shared_gate", RAD_OPD_IN,    1 },
    { "y",           RAD_OPD_OUT,   0 },
    { "inj",         RAD_OPD_IN,    0 },
    { "h",           RAD_OPD_INOUT, 0 },
};

static const RadParamSpec pGatherHcWriteRead[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("top_k"), P_INT("lowrank"), P_F64("eps"),
    P_STR("dtype"), P_STRO("act"), P_F64O("wadd"), P_INTO("inject"), P_INTO("group"),
    P_INTO("rotate"), P_STRO("mix"),
};
static const RadOperandSpec oGatherHcWriteRead[] = {
    { "y_expert",    RAD_OPD_IN,     0 },
    { "expert_w",    RAD_OPD_IN,     0 },
    { "sorted_tok",  RAD_OPD_IN,     0 },
    { "shared",      RAD_OPD_IN,     1 },
    { "shared_gate", RAD_OPD_IN,     1 },
    { "y",           RAD_OPD_OUT,    1 },
    { "inj_in",      RAD_OPD_IN,     0 },
    { "h",           RAD_OPD_INOUT,  0 },
    { "w",           RAD_OPD_WEIGHT, 0 },
    { "mix_down",    RAD_OPD_WEIGHT, 0 },
    { "mix_up",      RAD_OPD_WEIGHT, 0 },
    { "inject_w",    RAD_OPD_WEIGHT, 1 },
    { "x",           RAD_OPD_OUT,    0 },
    { "inj",         RAD_OPD_OUT,    1 },
    { "q",           RAD_OPD_OUT,    1 },
    { "scale",       RAD_OPD_OUT,    1 },
    { "rq",          RAD_OPD_OUT,    1 },
    { "rscale",      RAD_OPD_OUT,    1 },
};

static const RadParamSpec pArHcWriteRead[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("lowrank"), P_INT("world_size"), P_F64("eps"),
    P_STR("dtype"), P_INTO("wire"), P_F64O("wadd"), P_INTO("inject"), P_INTO("group"),
    P_INTO("rotate"), P_STRO("mix"),
};
static const RadOperandSpec oArHcWriteRead[] = {
    { "y",        RAD_OPD_INOUT,  0 },
    { "inj_in",   RAD_OPD_IN,     0 },
    { "h",        RAD_OPD_INOUT,  0 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "mix_down", RAD_OPD_WEIGHT, 0 },
    { "mix_up",   RAD_OPD_WEIGHT, 0 },
    { "inject_w", RAD_OPD_WEIGHT, 1 },
    { "x",        RAD_OPD_OUT,    0 },
    { "inj",      RAD_OPD_OUT,    1 },
    { "q",        RAD_OPD_OUT,    1 },
    { "scale",    RAD_OPD_OUT,    1 },
    { "rq",       RAD_OPD_OUT,    1 },
    { "rscale",   RAD_OPD_OUT,    1 },
};

static const RadParamSpec pArGatherHcWriteRead[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("top_k"), P_INT("lowrank"), P_INT("world_size"),
    P_F64("eps"), P_STR("dtype"), P_STRO("act"), P_INTO("wire"), P_F64O("wadd"), P_INTO("inject"),
    P_INTO("group"), P_INTO("rotate"), P_STRO("mix"),
};
static const RadOperandSpec oArGatherHcWriteRead[] = {
    { "y_expert",    RAD_OPD_IN,     0 },
    { "expert_w",    RAD_OPD_IN,     0 },
    { "sorted_tok",  RAD_OPD_IN,     0 },
    { "shared",      RAD_OPD_IN,     1 },
    { "shared_gate", RAD_OPD_IN,     1 },
    { "y",           RAD_OPD_INOUT,  0 },
    { "inj_in",      RAD_OPD_IN,     0 },
    { "h",           RAD_OPD_INOUT,  0 },
    { "w",           RAD_OPD_WEIGHT, 0 },
    { "mix_down",    RAD_OPD_WEIGHT, 0 },
    { "mix_up",      RAD_OPD_WEIGHT, 0 },
    { "inject_w",    RAD_OPD_WEIGHT, 1 },
    { "x",           RAD_OPD_OUT,    0 },
    { "inj",         RAD_OPD_OUT,    1 },
    { "q",           RAD_OPD_OUT,    1 },
    { "scale",       RAD_OPD_OUT,    1 },
    { "rq",          RAD_OPD_OUT,    1 },
    { "rscale",      RAD_OPD_OUT,    1 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("qsa_score", pQsaScore, oQsaScore,
           "QSA indexer block score: sum over heads of relu(q . bk) / sqrt(n)"),
    SCHEMA("dflash_conv_had_quant_i8g", pDflashConvHadQuantI8g, oDflashConvHadQuantI8g,
           "Fused DFlash2 grouped dynamic depthwise conv (BF16 rounded) + 128-wide FWHT + "
           "symmetric int8 per-group quantization (group 128 or 256). Byte-identical to "
           "dflash_conv followed by had_quant_act_i8g."),
    SCHEMA("dflash_conv_add_rmsnorm", pDflashConvAddRmsNorm, oDflashConvAddRmsNorm,
           "Fused DFlash2 grouped dynamic depthwise conv (BF16 rounded) + in-place residual "
           "add x = bf16(x + h2) + RMSNorm y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult). "
           "Byte-identical to dflash_conv followed by add_rmsnorm; src, x, and y must not alias."),
    SCHEMA("qsa_work_bkey_tail", pQsaWorkBkeyTail, oQsaWorkBkeyTail,
           "Fused Qwen4 QSA key side: qsa_work + qsa_block_key (mean -> BF16, RMSNorm with "
           "w + wadd -> BF16, NeoX/M-RoPE/IM-RoPE with optional YaRN) + bounded qsa_tail_store "
           "for sequences with t1 - t0 <= ring - ratio + 1."),
    SCHEMA("hc_write", pHcWrite, oHcWrite,
           "HyperConn write half: h[s] += inj[s] * y in place over hc streams"),
    SCHEMA("hc_read", pHcRead, oHcRead,
           "HyperConn read half: grouped RMSNorm, low-rank BF16 mixer, stream mean, optional inject and quant"),
    SCHEMA("hc_write_read", pHcWriteRead, oHcWriteRead,
           "Fused BF16 HyperConn write-read junction: hc_write -> BF16 round+store h -> next hc_read"),
    SCHEMA("gather_hc_write", pGatherHcWrite, oGatherHcWrite,
           "TP1 fused MoE gather (+ optional shared arm) and HyperConn write into h"),
    SCHEMA("gather_hc_write_read", pGatherHcWriteRead, oGatherHcWriteRead,
           "TP1 fused MoE gather -> hc_write -> BF16 round+store h -> next hc_read"),
    SCHEMA("ar_hc_write_read", pArHcWriteRead, oArHcWriteRead,
           "TP2 exact-wire fused all-reduce -> hc_write -> BF16 round+store h -> next hc_read"),
    SCHEMA("ar_gather_hc_write_read", pArGatherHcWriteRead, oArGatherHcWriteRead,
           "TP2 exact-wire fused MoE gather -> all-reduce -> hc_write -> BF16 round+store h -> next hc_read"),
};

/* ==================================================================================== kernels */

static const RadConstraint cQsaScoreH16[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256),
    C_GE("heads", 9), C_LE("heads", 16),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cDflashConvHadQuantI8g[] = {
    C_DIV("hidden_size", 128), C_GE("hidden_size", 128),
    C_GE("taps", 2), C_LE("taps", 4),
    C_DIV("group_size", 4), C_GE("group_size", 4), C_LE("group_size", 128),
    C_DIV("group", 128), C_GE("group", 128), C_LE("group", 256),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cDflashConvAddRmsNorm[] = {
    C_DIV("hidden_size", 32), C_GE("hidden_size", 32),
    C_GE("taps", 2), C_LE("taps", 4),
    C_GE("group_size", 1), C_LE("group_size", 256),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cQsaWorkBkeyTail[] = {
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 256),
    C_GE("ratio", 4), C_LE("ratio", 4),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cHcWriteChain[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_GE("n", 1), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cHcReadChain[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
};

static const RadConstraint cGatherHcWrite[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cGatherHcWriteRead[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_GE("lowrank", 1),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
};

static const RadConstraint cArHcWriteReadP2p[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
    C_P2P,
};

static const RadConstraint cArHcWriteReadHost[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
    C_NOP2P,
};

static const RadConstraint cArGatherHcWriteReadP2p[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
    C_P2P,
};

static const RadConstraint cArGatherHcWriteReadHost[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
    C_NOP2P,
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
    { "dflash_conv_had_quant_i8g_bf16", "dflash_conv_had_quant_i8g", "dflash",
      "Fused DFlash2 prepare conv + 128-wide FWHT + symmetric int8 activation quantization",
      "hidden_size multiple of 128, taps 2 or 4, pow2 group_size 4..128, quant group 128 or 256",
      "bf16 x/delta/base in, int8 codes and f32 per-group scales out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDflashConvHadQuantI8g), NOTUNE,
      nullptr, nullptr, r4d_rad_dflash_conv_had_quant_i8g, nullptr, nullptr, nullptr,
      r4d_shape_dflash_conv_had_quant_i8g },
    { "dflash_conv_add_rmsnorm_bf16", "dflash_conv_add_rmsnorm", "dflash",
      "Fused DFlash2 finish conv + in-place residual add + RMSNorm",
      "hidden_size multiple of 32, taps 2 or 4, pow2 group_size 1..256, disjoint src/x/y",
      "bf16 src/delta/base in, bf16 x inout, f32/bf16 w in, bf16 y out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cDflashConvAddRmsNorm), NOTUNE,
      nullptr, nullptr, r4d_rad_dflash_conv_add_rmsnorm, nullptr, nullptr, nullptr,
      r4d_shape_dflash_conv_add_rmsnorm },
    { "qsa_work_bkey_tail_bf16", "qsa_work_bkey_tail", "attn",
      "Fused Qwen4 QSA indexer key side: work list, mean/RMSNorm/RoPE block key, and bounded tail store",
      "n 128 or 256, ratio 4, even rotary_dim <= n, mode neox/mrope/imrope, optional YaRN",
      "bf16 raw keys and tail state, f32/bf16 k_norm gain, i32 tables, bf16 block-key cache",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cQsaWorkBkeyTail), NOTUNE,
      nullptr, nullptr, r4d_rad_qsa_work_bkey_tail, nullptr, nullptr, nullptr,
      r4d_shape_qsa_work_bkey_tail },

    { "hc_write_bf16_chain", "hc_write", "norm",
      "Chained BF16 HyperConn write: h[s] += inj[s] * y in place across hc streams",
      "M <= 64, n up to 16384, hc 2..8",
      "bf16 y, inj, and h; f32 product/add with BF16 round",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HC_CHAIN,
      ROW(cHcWriteChain), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_write, nullptr, nullptr, nullptr,
      r4d_shape_hc_write },

    { "hc_read_bf16_chain", "hc_read", "norm",
      "Chained 100% BF16 HyperConn read: grouped RMSNorm, BF16 low-rank mixer, stream mean, optional inject and quant",
      "M <= 64, n multiple of 128 up to 7552, hc 2..8, mix=bf16",
      "bf16 h and mixing weights, f32 norm gain, bf16 x and inj, optional fp8/i8 plain and rotated codes",
      RAD_DOMAIN_DEVICE, R4D_PRIO_HC_CHAIN,
      ROW(cHcReadChain), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_read, r4d_rad_hc_read_scratch, nullptr, nullptr,
      r4d_shape_hc_read },

    { "hc_write_read_bf16", "hc_write_read", "norm",
      "Chained TP1 fused BF16 HyperConn write-read junction: hc_write -> BF16 round+store h -> next hc_read",
      "M <= 64, n multiple of 128 up to 7552, hc 2..8, mix=bf16",
      "bf16 residual stream, mixing weights, inputs and outputs; f32 norm gain; optional fp8/i8 codes",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cHcReadChain), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_write_read, r4d_rad_hc_read_scratch, nullptr, nullptr,
      r4d_shape_hc_write_read },

    { "gather_hc_write_bf16", "gather_hc_write", "norm",
      "Chained TP1 fused MoE gather (+ optional sigmoid shared arm) and HyperConn write",
      "M <= 64, n multiple of 8 up to 16384, hc 2..8, top_k 1..64",
      "bf16 expert outputs, shared arm, y, inj, h; bf16 or f32 expert weights; i32 sorted_tok",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cGatherHcWrite), NOTUNE,
      nullptr, nullptr, r4d_rad_gather_hc_write, nullptr, nullptr, nullptr,
      r4d_shape_gather_hc_write },

    { "gather_hc_write_read_bf16", "gather_hc_write_read", "norm",
      "Chained TP1 fused MoE gather -> hc_write -> BF16 round+store h -> next hc_read",
      "M <= 64, n multiple of 128 up to 7552, hc 2..8, top_k 1..64, mix=bf16",
      "bf16 experts, shared arm, residual stream, mixing weights, and outputs; f32 norm gain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cGatherHcWriteRead), NOTUNE,
      nullptr, nullptr, r4d_rad_gather_hc_write_read, r4d_rad_hc_read_scratch, nullptr, nullptr,
      r4d_shape_gather_hc_write_read },

    { "ar_hc_write_read_bf16", "ar_hc_write_read", "norm",
      "Chained TP2 exact-wire P2P fused all-reduce -> hc_write -> BF16 round+store h -> next hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, mix=bf16, P2P on",
      "bf16 partial y, residual stream, mixing weights, and outputs; f32 norm gain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArHcWriteReadP2p), NOTUNE,
      r4d_rad_q4_ar_init, r4d_rad_q4_ar_fini, r4d_rad_ar_hc_write_read, r4d_rad_hc_read_scratch,
      nullptr, nullptr, r4d_shape_ar_hc_write_read },

    { "ar_hc_write_read_bf16_host", "ar_hc_write_read", "norm",
      "Chained TP2 exact-wire host-mailbox fused all-reduce -> hc_write -> BF16 round+store h -> next hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, mix=bf16, P2P off",
      "bf16 partial y, residual stream, mixing weights, and outputs; f32 norm gain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArHcWriteReadHost), NOTUNE,
      r4d_rad_q4_ar_host_init, r4d_rad_q4_ar_fini, r4d_rad_ar_hc_write_read,
      r4d_rad_hc_read_scratch, nullptr, nullptr, r4d_shape_ar_hc_write_read },

    { "ar_gather_hc_write_read_bf16", "ar_gather_hc_write_read", "norm",
      "Chained TP2 exact-wire P2P fused MoE gather -> all-reduce -> hc_write -> BF16 round+store h -> next hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, top_k 1..64, mix=bf16, P2P on",
      "bf16 experts, shared arm, residual stream, mixing weights, and outputs; f32 norm gain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArGatherHcWriteReadP2p), NOTUNE,
      r4d_rad_q4_ar_init, r4d_rad_q4_ar_fini, r4d_rad_ar_gather_hc_write_read,
      r4d_rad_hc_read_scratch, nullptr, nullptr, r4d_shape_gather_hc_write_read },

    { "ar_gather_hc_write_read_bf16_host", "ar_gather_hc_write_read", "norm",
      "Chained TP2 exact-wire host-mailbox fused MoE gather -> all-reduce -> hc_write -> BF16 round+store h -> next hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, top_k 1..64, mix=bf16, P2P off",
      "bf16 experts, shared arm, residual stream, mixing weights, and outputs; f32 norm gain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArGatherHcWriteReadHost), NOTUNE,
      r4d_rad_q4_ar_host_init, r4d_rad_q4_ar_fini, r4d_rad_ar_gather_hc_write_read,
      r4d_rad_hc_read_scratch, nullptr, nullptr, r4d_shape_gather_hc_write_read },
};

/* Dispatch log globals referenced by r4d_emit.h (disabled at runtime unless set by a test). */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_n   = 0;
int          r4d_dispatch_cap = 0;

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_qwen4moe",
    "0.3.0",
    "RDNA4 (gfx1201) Qwen4 kernels: QSA score h16, QSA work/bkey/tail, DFlash2 fused conv, and chained BF16 HC junctions",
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
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return (std::strncmp(k->name, "ar_", 3) == 0) ? 0 : 1;
}

extern "C" int rad_kernel_chain(int i) {
    return (i >= 0 && i < rad_kernel_count()) ? 2 : 0;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    return (k->init == r4d_rad_q4_ar_init || k->init == r4d_rad_q4_ar_host_init) ? 1 : 0;
}
