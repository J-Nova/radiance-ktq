/* r4d_rows.cpp -- op schema, kernel rows, and ABI 46 exports for libr4d_qwen4moe.
 *
 * Minimal delta kernel library providing Qwen4-MoE / Qwen4-35B-A3B QSA paged attention at
 * head_dim 256, block_size 4, gqa 8 (TP1/TP2: 16Q/2KV -> 8Q/1KV) and gqa 4 (TP4: 4Q/1KV)
 * across bf16, i8, i4r, and i6r KV caches.
 *
 * Pure host C++ (no r4d.h or <hip/hip_runtime.h>) so host tests and schema checks compile
 * without ROCm. Decode rows advertise level-2 kernel chaining (matching stock libr4d);
 * prefill rows stay unchained (0).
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
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* ==================================================================================== schema */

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
    SCHEMA("attn_paged", pAttnPaged, oAttnPaged,
           "paged attention, varlen, causal or non-causal, optional sliding window"),
    SCHEMA("qsa_score", pQsaScore, oQsaScore,
           "QSA indexer block score: sum over heads of relu(q . bk) / sqrt(n)"),
};

/* ==================================================================================== kernels */

#define Q4_ATTN_CONSTRAINTS(GQA, QMAX, Tag, KVDT)                                                \
static const RadConstraint cAttnPrefillH256G##GQA##Bs4##Tag[] = {                                \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", GQA), C_EQ("block_size", 4),           \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KVDT),                          \
};                                                                                               \
static const RadConstraint cAttnDecodeH256G##GQA##Bs4##Tag[] = {                                 \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", GQA), C_EQ("block_size", 4),           \
    C_GE("causal", 0), C_LE("q_len", QMAX), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KVDT),     \
};

Q4_ATTN_CONSTRAINTS(8, 8,  Bf16, "bf16")
Q4_ATTN_CONSTRAINTS(8, 8,  I8,   "i8")
Q4_ATTN_CONSTRAINTS(8, 8,  I4r,  "i4r")
Q4_ATTN_CONSTRAINTS(8, 8,  I6r,  "i6r")

Q4_ATTN_CONSTRAINTS(4, 16, Bf16, "bf16")
Q4_ATTN_CONSTRAINTS(4, 16, I8,   "i8")
Q4_ATTN_CONSTRAINTS(4, 16, I4r,  "i4r")
Q4_ATTN_CONSTRAINTS(4, 16, I6r,  "i6r")

#define Q4_ATTN_ROWS(GQA, QMAX, Tag, ktag, fn_suf, scr_suf, kv_desc)                             \
{ "attn_prefill_h256_gqa" #GQA "_bs4_" #ktag, "attn_paged", "attn",                              \
  "paged prefill attention (WMMA), head_dim 256, gqa " #GQA ", block_size 4",                    \
  "head_dim 256, " #GQA " queries per kv head, paged block 4, causal, varlen",                   \
  "bf16 query, " kv_desc " kv cache, bf16 out, f32 partials",                                    \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,                                                      \
  ROW(cAttnPrefillH256G##GQA##Bs4##Tag), NOTUNE,                                                 \
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_##fn_suf,                           \
  r4d_rad_attn_prefill_h256_gqa##GQA##_bs4_##scr_suf,                                            \
  nullptr, nullptr, r4d_shape_attn_paged },                                                      \
{ "attn_decode_h256_gqa" #GQA "_bs4_" #ktag, "attn_paged", "attn",                               \
  "paged split-KV decode attention, head_dim 256, gqa " #GQA ", block_size 4",                   \
  "head_dim 256, " #GQA " queries per kv head, paged block 4, q_len <= " #QMAX,                  \
  "bf16 query, " kv_desc " kv cache, bf16 out, f32 partials",                                    \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeH256G##GQA##Bs4##Tag), NOTUNE,                                                  \
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa##GQA##_bs4_##fn_suf,                            \
  r4d_rad_attn_decode_h256_gqa##GQA##_bs4_##scr_suf,                                             \
  nullptr, nullptr, r4d_shape_attn_paged },

static const RadConstraint cQsaScoreH16[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256),
    C_GE("heads", 9), C_LE("heads", 16),
    C_IN("dtype", "bf16"),
};

#define Q4_WIN_H128_CONSTRAINTS(Tag, KVDT)                                                       \
static const RadConstraint cAttnPrefillH128G8Bs16Win##Tag[] = {                                  \
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),            \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KVDT),                          \
};                                                                                               \
static const RadConstraint cAttnDecodeH128G8Bs16Win##Tag[] = {                                   \
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),            \
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KVDT),        \
};

Q4_WIN_H128_CONSTRAINTS(Bf16, "bf16")
Q4_WIN_H128_CONSTRAINTS(I8,   "i8")

#define Q4_WIN_H128_ROWS(Tag, ktag, fn_suf, scr_suf, kv_desc)                                    \
{ "attn_prefill_h128_gqa8_bs16_win_" #ktag, "attn_paged", "attn",                                \
  "paged prefill attention (WMMA), head_dim 128, gqa 8, block_size 16, sliding window",          \
  "head_dim 128, 8 queries per kv head, paged block 16, window >= 1, causal, varlen",            \
  "bf16 query, " kv_desc " kv cache, bf16 out, f32 partials",                                    \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL,                                                      \
  ROW(cAttnPrefillH128G8Bs16Win##Tag), NOTUNE,                                                   \
  nullptr, nullptr, r4d_rad_attn_prefill_h128_gqa8_bs16_win_##fn_suf,                            \
  nullptr, nullptr, nullptr, r4d_shape_attn_paged },                                             \
{ "attn_decode_h128_gqa8_bs16_win_" #ktag, "attn_paged", "attn",                                 \
  "paged split-KV decode attention, head_dim 128, gqa 8, block_size 16, sliding window",         \
  "head_dim 128, 8 queries per kv head, paged block 16, window >= 1, q_len <= 8",                \
  "bf16 query, " kv_desc " kv cache, bf16 out, f32 partials",                                    \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE,                                                       \
  ROW(cAttnDecodeH128G8Bs16Win##Tag), NOTUNE,                                                    \
  nullptr, nullptr, r4d_rad_attn_decode_h128_gqa8_bs16_win_##fn_suf,                             \
  r4d_rad_attn_decode_h128_gqa8_bs16_win_##scr_suf,                                              \
  nullptr, nullptr, r4d_shape_attn_paged },

static const RadKernelInfo kKernels[] = {
    Q4_ATTN_ROWS(8, 8,  Bf16, bf16kv, bf16, scratch,     "bf16")
    Q4_ATTN_ROWS(8, 8,  I8,   i8,     i8,   i8_scratch,  "int8")
    Q4_ATTN_ROWS(8, 8,  I4r,  i4r,    i4r,  i4r_scratch, "rotated int4")
    Q4_ATTN_ROWS(8, 8,  I6r,  i6r,    i6r,  i6r_scratch, "rotated int6")
    Q4_ATTN_ROWS(4, 16, Bf16, bf16kv, bf16, scratch,     "bf16")
    Q4_ATTN_ROWS(4, 16, I8,   i8,     i8,   i8_scratch,  "int8")
    Q4_ATTN_ROWS(4, 16, I4r,  i4r,    i4r,  i4r_scratch, "rotated int4")
    Q4_ATTN_ROWS(4, 16, I6r,  i6r,    i6r,  i6r_scratch, "rotated int6")
    Q4_WIN_H128_ROWS(Bf16, bf16kv, bf16, scratch,    "bf16")
    Q4_WIN_H128_ROWS(I8,   i8,     i8,   i8_scratch, "int8")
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

/* Split-KV count hook referenced by r4d_attn_args.h (0 selects the auto split-KV heuristic). */
extern "C" void r4d_cfg_split(const RadArgs*, R4dSplitCfg* out) {
    if (out) out->splits = 0;
}

/* ==================================================================================== exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_qwen4moe",
    "0.1.0",
    "RDNA4 (gfx1201) delta kernels for Qwen4-MoE / Qwen4-35B-A3B: QSA paged attention "
    "(head_dim 256, block_size 4, gqa 8/4), sliding-window head_dim 128 gqa 8 block_size 16 "
    "(DFlash2), and 16-head QSA indexer score",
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

/* Decode attention rows (attn_decode_*) and qsa_score_bf16_h16 implement level-2 chaining via
 * R4D_EMIT; prefill attention rows (attn_prefill_*) stay unchained (0), matching stock libr4d. */
extern "C" int rad_kernel_chain(int i) {
    if (i < 0 || i >= rad_kernel_count()) return 0;
    if (std::strncmp(kKernels[i].name, "attn_decode_", 12) == 0) return 2;
    if (std::strcmp(kKernels[i].name, "qsa_score_bf16_h16") == 0) return 2;
    return 0;
}

extern "C" int rad_kernel_collective(int) {
    return 0;
}
