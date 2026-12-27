// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 53 exports for libr4d_qwen4moe.
 *
 * RDNA 4 (gfx1201) delta kernel library for Qwen4-35B-A3B and Qwen 4 dense on Radiance v2.13.0.
 * Stock Radiance v2.13.0 libr4d.so serves QSA (h256/bs4/gqa4&8), DFlash2 fused convs,
 * qsa_work_bkey_tail, LDS-staged qsa_score_bf16_h16, and chained BF16 HyperConn (hc_write,
 * hc_read, hc_write_read). This plugin exports:
 *   - qsa_score_bf16_h16:              Wave32 WMMA 16-head QSA indexer block score (heads 9..16)
 *   - gather_hc_write_bf16 / gather_hc_write_read_bf16:
 *       chained TP1 100% lossless BF16 HyperConn MoE-gather junctions
 *   - ar_hc_write_read_bf16[_host] / ar_gather_hc_write_read_bf16[_host]:
 *       chained TP2 exact-wire 100% lossless BF16 HyperConn junctions (P2P + host mailbox)
 *   - router_topk_f32 / router_topk_scatter_f32 / router_gemm_topk_scatter_f32:
 *       chained f32-logit MoE router selection, scatter, and fused router GEMM + shared gate
 *   - hc_{enter,write,read,write_read}_f32, gather_hc_write[_read]_f32,
 *     ar_[gather_]hc_write_read_f32[_host], ple_gate_f32, add_f32_bf16, gather_rows_f32:
 *       opt-in f32-residual HyperConn, PLE, and row-gather kernels (zero stock shadowing)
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
    P_INTO("ratio"),
};
static const RadOperandSpec oQsaScore[] = {
    { "q",     RAD_OPD_IN,  0 },
    { "bk",    RAD_OPD_IN,  0 },
    { "bt",    RAD_OPD_IN,  0 },
    { "cu",    RAD_OPD_IN,  0 },
    { "nc",    RAD_OPD_IN,  0 },
    { "score", RAD_OPD_OUT, 0 },
    { "pos",   RAD_OPD_IN,  1 },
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

static const RadParamSpec pRouterTopKF32[] = {
    P_INT("M"), P_INT("n_expert"), P_INT("top_k"), P_INT("norm"), P_STR("dtype"),
};
static const RadOperandSpec oRouterTopKF32[] = {
    { "logits",     RAD_OPD_IN,  0 },
    { "expert_ids", RAD_OPD_OUT, 0 },
    { "expert_w",   RAD_OPD_OUT, 0 },
};

static const RadParamSpec pRouterTopKScatterF32[] = {
    P_INT("M"), P_INT("n_expert"), P_INTO("n_local"), P_INT("top_k"), P_INT("norm"),
    P_STR("dtype"), P_INTO("expert_base"), P_STRO("protect"),
};
static const RadOperandSpec oRouterTopKScatterF32[] = {
    { "logits",        RAD_OPD_IN,  0 },
    { "expert_ids",    RAD_OPD_OUT, 0 },
    { "expert_w",      RAD_OPD_OUT, 0 },
    { "sorted_tok",    RAD_OPD_OUT, 0 },
    { "expert_offset", RAD_OPD_OUT, 0 },
    { "expert_count",  RAD_OPD_OUT, 0 },
};

static const RadParamSpec pRouterGemmTopkScatterF32[] = {
    P_INT("M"), P_INT("K"), P_INT("n_expert"), P_INTO("n_local"), P_INT("top_k"), P_INT("norm"),
    P_STR("dtype"), P_INTO("expert_base"), P_STRO("protect"),
};
static const RadOperandSpec oRouterGemmTopkScatterF32[] = {
    { "a",             RAD_OPD_IN,     0 },
    { "b",             RAD_OPD_WEIGHT, 0 },
    { "gate_b",        RAD_OPD_WEIGHT, 1 },
    { "logits",        RAD_OPD_OUT,    0 },
    { "expert_ids",    RAD_OPD_OUT,    0 },
    { "expert_w",      RAD_OPD_OUT,    0 },
    { "sorted_tok",    RAD_OPD_OUT,    0 },
    { "expert_offset", RAD_OPD_OUT,    0 },
    { "expert_count",  RAD_OPD_OUT,    0 },
    { "gate",          RAD_OPD_OUT,    1 },
};

static const RadParamSpec pHcPlainF32[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_STR("dtype"),
};
static const RadOperandSpec oHcEnterF32[] = {
    { "x", RAD_OPD_IN,  0 },
    { "h", RAD_OPD_OUT, 0 },
};
static const RadOperandSpec oHcWriteF32[] = {
    { "y",   RAD_OPD_IN,    0 },
    { "inj", RAD_OPD_IN,    0 },
    { "h",   RAD_OPD_INOUT, 0 },
};

static const RadParamSpec pHcReadF32[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_INT("lowrank"), P_F64("eps"), P_STR("dtype"),
    P_F64O("wadd"), P_INTO("inject"), P_INTO("group"), P_INTO("rotate"), P_STRO("mix"),
};
static const RadOperandSpec oHcReadF32[] = {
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
static const RadOperandSpec oHcWriteReadF32[] = {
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

static const RadParamSpec pPleGateF32[] = {
    P_INT("M"), P_INT("n"), P_INT("hc"), P_F64("eps"), P_STR("dtype"),
    P_F64O("wadd"), P_F64O("gate_eps"),
};
static const RadOperandSpec oPleGateF32[] = {
    { "k",       RAD_OPD_IN,     0 },
    { "q",       RAD_OPD_IN,     0 },
    { "v",       RAD_OPD_IN,     0 },
    { "w_key",   RAD_OPD_WEIGHT, 0 },
    { "w_query", RAD_OPD_WEIGHT, 0 },
    { "w_conv",  RAD_OPD_WEIGHT, 0 },
    { "gv",      RAD_OPD_OUT,    0 },
    { "gvn",     RAD_OPD_OUT,    0 },
};

static const RadParamSpec pAddF32Bf16[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"),
};
static const RadOperandSpec oAddF32Bf16[] = {
    { "a", RAD_OPD_IN,  0 },
    { "b", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pGatherRowsF32[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"), P_STRO("out_dtype"),
};
static const RadOperandSpec oGatherRowsF32[] = {
    { "x",   RAD_OPD_IN,  0 },
    { "idx", RAD_OPD_IN,  0 },
    { "y",   RAD_OPD_OUT, 0 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("qsa_score", pQsaScore, oQsaScore,
           "QSA indexer block score: sum over heads of relu(q . bk) / sqrt(n)"),
    SCHEMA("gather_hc_write", pGatherHcWrite, oGatherHcWrite,
           "TP1 fused MoE gather (+ optional shared arm) and HyperConn write into h"),
    SCHEMA("gather_hc_write_read", pGatherHcWriteRead, oGatherHcWriteRead,
           "TP1 fused MoE gather -> hc_write -> BF16 round+store h -> next hc_read"),
    SCHEMA("ar_hc_write_read", pArHcWriteRead, oArHcWriteRead,
           "TP2 exact-wire fused all-reduce -> hc_write -> BF16 round+store h -> next hc_read"),
    SCHEMA("ar_gather_hc_write_read", pArGatherHcWriteRead, oArGatherHcWriteRead,
           "TP2 exact-wire fused MoE gather -> all-reduce -> hc_write -> BF16 round+store h -> next hc_read"),
    SCHEMA("router_topk_f32", pRouterTopKF32, oRouterTopKF32,
           "Softmax over f32 router logits and exact top-k selection (ties to lower id) into i32 ids and bf16 weights"),
    SCHEMA("router_topk_scatter_f32", pRouterTopKScatterF32, oRouterTopKScatterF32,
           "Fused f32-logit router top-k selection and stable single-workgroup counting sort (M*top_k <= 1024)"),
    SCHEMA("router_gemm_topk_scatter_f32", pRouterGemmTopkScatterF32, oRouterGemmTopkScatterF32,
           "Fused bf16 router GEMM (+ optional bf16 shared gate), f32-logit top-k selection, and stable counting sort"),
    SCHEMA("hc_enter_f32", pHcPlainF32, oHcEnterF32,
           "Broadcast bf16 embedding x into hc parallel f32 HyperConn streams h"),
    SCHEMA("hc_write_f32", pHcPlainF32, oHcWriteF32,
           "Update f32 HyperConn streams h[s] += f32(inj[s]) * bf16(y) with no BF16 narrowing of h"),
    SCHEMA("hc_read_f32", pHcReadF32, oHcReadF32,
           "HyperConn grouped RMSNorm + low-rank gate over f32 stream h (f32 N/d/g/inj, bf16 x)"),
    SCHEMA("hc_write_read_f32", pHcReadF32, oHcWriteReadF32,
           "TP1 fused f32 hc_write -> f32 hc_read (2-launch aw at M <= 8)"),
    SCHEMA("gather_hc_write_f32", pGatherHcWrite, oGatherHcWrite,
           "TP1 fused MoE gather (+ optional shared arm) and f32 HyperConn write into f32 h"),
    SCHEMA("gather_hc_write_read_f32", pGatherHcWriteRead, oGatherHcWriteRead,
           "TP1 fused MoE gather -> f32 hc_write -> f32 hc_read"),
    SCHEMA("ar_hc_write_read_f32", pArHcWriteRead, oArHcWriteRead,
           "TP2 exact-wire BF16 all-reduce -> f32 hc_write -> f32 hc_read"),
    SCHEMA("ar_gather_hc_write_read_f32", pArGatherHcWriteRead, oArGatherHcWriteRead,
           "TP2 exact-wire MoE gather -> BF16 all-reduce -> f32 hc_write -> f32 hc_read"),
    SCHEMA("ple_gate_f32", pPleGateF32, oPleGateF32,
           "PLE dot-product gate with un-narrowed f32 residual stream q and bf16 k/v/gv/gvn"),
    SCHEMA("add_f32_bf16", pAddF32Bf16, oAddF32Bf16,
           "Elementwise f32 stream add: y = f32(a) + bf16_to_f32(b)"),
    SCHEMA("gather_rows_f32", pGatherRowsF32, oGatherRowsF32,
           "Gather rows from f32 tensor x by i32 idx into f32 or bf16 y (out_dtype)"),
};

/* ==================================================================================== kernels */

static const RadConstraint cQsaScoreH16[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256),
    C_GE("heads", 9), C_LE("heads", 16),
    C_GE("blocks", 1),
    C_IN("dtype", "bf16"),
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

static const RadConstraint cRouterTopKF32[] = {
    C_GE("M", 1), C_LE("M", 65535),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "f32"),
};

static const RadConstraint cRouterTopKScatterF32[] = {
    C_GE("M", 1), C_LE("M", 1024),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "f32"),
};

static const RadConstraint cRouterGemmTopkScatterF32[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_GE("K", 16), C_DIV("K", 16),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "f32"),
};

static const RadConstraint cHcPlainF32[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "f32"),
};

static const RadConstraint cHcReadF32[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
};

static const RadConstraint cHcWriteReadF32[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
};

static const RadConstraint cGatherHcWriteF32[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_IN("dtype", "f32"),
};

static const RadConstraint cGatherHcWriteReadF32[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_GE("lowrank", 1),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
};

static const RadConstraint cArHcWriteReadF32P2p[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
    C_P2P,
};

static const RadConstraint cArHcWriteReadF32Host[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
    C_NOP2P,
};

static const RadConstraint cArGatherHcWriteReadF32P2p[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
    C_P2P,
};

static const RadConstraint cArGatherHcWriteReadF32Host[] = {
    C_GE("M", 1), C_LE("M", 64),
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 7552),
    C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_GE("lowrank", 1),
    C_EQ("world_size", 2),
    C_EQ("wire", 0),
    C_LE("group", 128),
    C_LE("inject", 1),
    C_IN("dtype", "f32"),
    C_IN("mix", "bf16"),
    C_NOP2P,
};

static const RadConstraint cPleGateF32[] = {
    C_GE("M", 1),
    C_GE("n", 1), C_LE("n", 4096),
    C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "f32"),
};

static const RadConstraint cAddF32Bf16[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "f32"),
};

static const RadConstraint cGatherRowsF32[] = {
    C_GE("M", 1),
    C_GE("n", 1),
    C_IN("dtype", "f32"),
};

static const RadKernelInfo kKernels[] = {
    { "qsa_score_bf16_h16", "qsa_score", "attn",
      "QSA indexer block score for 9..16 query heads: relu per (block, head), summed over heads, over 1/sqrt(n)",
      "n a multiple of 32 up to 256, 9..16 heads, any block count and any M",
      "bf16 queries and block keys, i32 page-id table, f32 scores; absent entries score -inf",
      RAD_DOMAIN_DEVICE, R4D_PRIO_QWEN4,
      ROW(cQsaScoreH16), NOTUNE,
      nullptr, nullptr, r4d_rad_qsa_score_h16, nullptr, nullptr, nullptr,
      r4d_shape_qsa_score },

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

    { "router_topk_f32", "router_topk_f32", "moe",
      "Chained softmax top-k selection over f32 router logits (ties to lower expert id)",
      "M <= 65535, n_expert 1..512, top_k 1..min(n_expert, 32), dtype=f32",
      "f32 logits in; i32 expert_ids and bf16 routing weights out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cRouterTopKF32), NOTUNE,
      nullptr, nullptr, r4d_rad_router_topk_f32, nullptr, nullptr, nullptr,
      r4d_shape_router_topk_f32 },

    { "router_topk_scatter_f32", "router_topk_scatter_f32", "moe",
      "Chained fused f32-logit router top-k and stable single-workgroup counting sort",
      "M <= 1024 and M*top_k <= 1024, n_expert 1..512, top_k 1..min(n_expert, 32), dtype=f32",
      "f32 logits in; i32 ids, sorted slots, offsets and counts and bf16 routing weights out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cRouterTopKScatterF32), NOTUNE,
      nullptr, nullptr, r4d_rad_router_topk_scatter_f32, nullptr, nullptr, nullptr,
      r4d_shape_router_topk_scatter_f32 },

    { "router_gemm_topk_scatter_f32", "router_gemm_topk_scatter_f32", "moe",
      "Chained fused bf16 router GEMM (+ optional bf16 shared gate), f32-logit top-k, and stable counting sort",
      "M <= 64 and M*top_k <= 1024, K multiple of 16, n_expert 1..512, top_k 1..min(n_expert, 32), dtype=f32",
      "bf16 activations and weights, f32 accumulate and logits, bf16 weights and optional gate, i32 ids/sort out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cRouterGemmTopkScatterF32), NOTUNE,
      r4d_rad_router_gemm_topk_scatter_f32_init, r4d_rad_router_gemm_topk_scatter_f32_fini,
      r4d_rad_router_gemm_topk_scatter_f32, nullptr, nullptr, nullptr,
      r4d_shape_router_gemm_topk_scatter_f32 },

    { "hc_enter_f32", "hc_enter_f32", "norm",
      "Chained broadcast of bf16 embedding into hc parallel f32 HyperConn residual streams",
      "any M >= 1, any n >= 1, hc 2..8",
      "bf16 x in; f32 h out",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cHcPlainF32), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_enter_f32, nullptr, nullptr, nullptr,
      r4d_shape_hc_enter_f32 },

    { "hc_write_f32", "hc_write_f32", "norm",
      "Chained f32 HyperConn write h[s] += inj[s] * y with no BF16 narrowing of h",
      "any M >= 1, any n >= 1, hc 2..8",
      "bf16 y, f32 inj, f32 h",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cHcPlainF32), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_write_f32, nullptr, nullptr, nullptr,
      r4d_shape_hc_write_f32 },

    { "hc_read_f32", "hc_read_f32", "norm",
      "Chained f32-residual HyperConn read: fast LDS M=1 + Form-G M=2..8 decode + deterministic tiled prefill",
      "any M >= 1, any n >= 1 (multiple of 128 if group=128), hc 2..8, mix=bf16",
      "f32 h, norm gain, and inj; bf16 mixing/inject weights and x; optional i8/e4m3 q/rq",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cHcReadF32), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_read_f32, r4d_rad_hc_read_f32_scratch, nullptr, nullptr,
      r4d_shape_hc_read_f32 },

    { "hc_write_read_f32", "hc_write_read_f32", "norm",
      "Chained TP1 fused f32 hc_write -> f32 hc_read (2-launch aw at M=1, Form-G at M=2..8)",
      "M <= 64, n multiple of 128 up to 7552, hc 2..8, mix=bf16",
      "f32 h and inj/inj_prev; bf16 y/x and mixing/inject weights; f32 norm gain",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cHcWriteReadF32), NOTUNE,
      nullptr, nullptr, r4d_rad_hc_write_read_f32, r4d_rad_hc_read_f32_scratch, nullptr, nullptr,
      r4d_shape_hc_write_read_f32 },

    { "gather_hc_write_f32", "gather_hc_write_f32", "norm",
      "Chained TP1 fused MoE gather (+ optional sigmoid shared arm) and f32 HyperConn write",
      "M <= 64, n multiple of 8 up to 16384, hc 2..8, top_k 1..64",
      "bf16 expert outputs, shared arm, y; bf16 or f32 expert weights; i32 sorted_tok; f32 inj and h",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cGatherHcWriteF32), NOTUNE,
      nullptr, nullptr, r4d_rad_gather_hc_write_f32, nullptr, nullptr, nullptr,
      r4d_shape_gather_hc_write_f32 },

    { "gather_hc_write_read_f32", "gather_hc_write_read_f32", "norm",
      "Chained TP1 fused MoE gather -> f32 hc_write -> f32 hc_read",
      "M <= 64, n multiple of 128 up to 7552, hc 2..8, top_k 1..64, mix=bf16",
      "bf16 experts, shared arm, mixing weights, x; f32 residual stream h, norm gain, inj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cGatherHcWriteReadF32), NOTUNE,
      nullptr, nullptr, r4d_rad_gather_hc_write_read_f32, r4d_rad_hc_read_f32_scratch,
      nullptr, nullptr, r4d_shape_gather_hc_write_read_f32 },

    { "ar_hc_write_read_f32", "ar_hc_write_read_f32", "norm",
      "Chained TP2 exact-wire P2P fused BF16 all-reduce -> f32 hc_write -> f32 hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, mix=bf16, P2P on",
      "bf16 partial y, mixing weights, x; f32 residual stream h, norm gain, inj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArHcWriteReadF32P2p), NOTUNE,
      r4d_rad_q4_ar_init, r4d_rad_q4_ar_fini, r4d_rad_ar_hc_write_read_f32,
      r4d_rad_hc_read_f32_scratch, nullptr, nullptr, r4d_shape_ar_hc_write_read_f32 },

    { "ar_hc_write_read_f32_host", "ar_hc_write_read_f32", "norm",
      "Chained TP2 exact-wire host-mailbox fused BF16 all-reduce -> f32 hc_write -> f32 hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, mix=bf16, P2P off",
      "bf16 partial y, mixing weights, x; f32 residual stream h, norm gain, inj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArHcWriteReadF32Host), NOTUNE,
      r4d_rad_q4_ar_host_init, r4d_rad_q4_ar_fini, r4d_rad_ar_hc_write_read_f32,
      r4d_rad_hc_read_f32_scratch, nullptr, nullptr, r4d_shape_ar_hc_write_read_f32 },

    { "ar_gather_hc_write_read_f32", "ar_gather_hc_write_read_f32", "norm",
      "Chained TP2 exact-wire P2P fused MoE gather -> BF16 all-reduce -> f32 hc_write -> f32 hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, top_k 1..64, mix=bf16, P2P on",
      "bf16 experts, shared arm, y, mixing weights, x; f32 residual stream h, norm gain, inj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArGatherHcWriteReadF32P2p), NOTUNE,
      r4d_rad_q4_ar_init, r4d_rad_q4_ar_fini, r4d_rad_ar_gather_hc_write_read_f32,
      r4d_rad_hc_read_f32_scratch, nullptr, nullptr, r4d_shape_gather_hc_write_read_f32 },

    { "ar_gather_hc_write_read_f32_host", "ar_gather_hc_write_read_f32", "norm",
      "Chained TP2 exact-wire host-mailbox fused MoE gather -> BF16 all-reduce -> f32 hc_write -> f32 hc_read",
      "M <= 64, world_size=2, wire=0, n multiple of 128 up to 7552, hc 2..8, top_k 1..64, mix=bf16, P2P off",
      "bf16 experts, shared arm, y, mixing weights, x; f32 residual stream h, norm gain, inj",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cArGatherHcWriteReadF32Host), NOTUNE,
      r4d_rad_q4_ar_host_init, r4d_rad_q4_ar_fini, r4d_rad_ar_gather_hc_write_read_f32,
      r4d_rad_hc_read_f32_scratch, nullptr, nullptr, r4d_shape_gather_hc_write_read_f32 },

    { "ple_gate_f32", "ple_gate_f32", "norm",
      "Chained PLE dot-product gate with un-narrowed f32 residual stream q",
      "any M >= 1, n 1..4096, hc 2..8",
      "bf16 k, v, gv, gvn; f32 q and norm gains",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cPleGateF32), NOTUNE,
      nullptr, nullptr, r4d_rad_ple_gate_f32, nullptr, nullptr, nullptr,
      r4d_shape_ple_gate_f32 },

    { "add_f32_bf16", "add_f32_bf16", "elem",
      "Chained f32 residual add with bf16 delta: y = a + bf16_to_f32(b)",
      "any M >= 1, any n >= 1",
      "f32 a, bf16 b, f32 y (allows y == a in place)",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cAddF32Bf16), NOTUNE,
      nullptr, nullptr, r4d_rad_add_f32_bf16, nullptr, nullptr, nullptr,
      r4d_shape_add_f32_bf16 },

    { "gather_rows_f32", "gather_rows_f32", "elem",
      "Chained row gather from f32 tensor into f32 or bf16 output (out_dtype)",
      "any M >= 1, any n >= 1, out_dtype f32 (default) or bf16",
      "f32 x, i32 idx, f32 or bf16 y",
      RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
      ROW(cGatherRowsF32), NOTUNE,
      nullptr, nullptr, r4d_rad_gather_rows_f32, nullptr, nullptr, nullptr,
      r4d_shape_gather_rows_f32 },
};

/* Dispatch log globals referenced by r4d_emit.h (disabled at runtime unless set by a test). */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_n   = 0;
int          r4d_dispatch_cap = 0;

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_qwen4moe",
    "0.6.0",
    "RDNA4 (gfx1201) Qwen4 delta kernels: QSA score h16, chained BF16/F32 HyperConn/PLE kernels, and f32-logit MoE router",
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
        char line[512];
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
    /* Collective ar_* ops, stateful hc_read*_exec ops (which maintain per-stream GPU counters
     * in hc_mix_ctr / hc_f32_mix_ctr), and router_gemm_topk_scatter_f32 (per-instance arrival
     * counter) must not run concurrently. */
    if (std::strncmp(k->name, "ar_", 3) == 0) return 0;
    if (std::strncmp(k->name, "gather_hc_write_read", 20) == 0) return 0;
    if (std::strcmp(k->name, "router_gemm_topk_scatter_f32") == 0) return 0;
    if (std::strcmp(k->name, "hc_read_f32") == 0) return 0;
    if (std::strcmp(k->name, "hc_write_read_f32") == 0) return 0;
    return 1;
}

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

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    return (k->init == r4d_rad_q4_ar_init || k->init == r4d_rad_q4_ar_host_init) ? 1 : 0;
}
