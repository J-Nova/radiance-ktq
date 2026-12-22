// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_engram_l1_arch.h -- shared Radiance ABI 52 option parsing, pinned staging, and async
 * Layer-0 overlap wrapper around engram_l1::EngramL1Host for architecture plugins
 * (museglimmer_ktq, nemochonk_ktq, and future architectures).
 */
#ifndef RAD_ENGRAM_L1_ARCH_H
#define RAD_ENGRAM_L1_ARCH_H

#include <arch/rad_linear.h>
#include "rad_engram_l1_common.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace engram_l1 {

inline const char* const kEngramOnOffVals[2] = { "off", "on" };

inline const RadOptionSpec kEngramPluginOptions[] = {
    { "engram-graft", RAD_OPT_STRING, "", nullptr, 0,
      "path to Layer-1 Sparse Engram Graft adapter safetensors (empty disables)" },
    { "engram-tables", RAD_OPT_STRING, "", nullptr, 0,
      "path to Layer-1 Engram tables directory containing engram-L1.json and tokenizer.json" },
    { "engram-alpha", RAD_OPT_FLOAT, "1.0", nullptr, 0,
      "scale factor for Layer-1 Sparse Engram Graft residual update (0.0 disables)" },
    { "engram-cache-rows", RAD_OPT_INT, "65536", nullptr, 0,
      "LRU row cache capacity in 256-dim BF16 rows for Layer-1 Engram pread reader" },
    { "engram-recipient-tok", RAD_OPT_STRING, "", nullptr, 0,
      "optional path to recipient tokenizer.json or .rad file for token-to-UTF-8 bridge" },
    { "engram-preload", RAD_OPT_ENUM, "off", kEngramOnOffVals, 2,
      "mmap Layer-1 Engram tables and pre-fault into host RAM for zero pread syscalls (off|on)" },
    { "engram-suffix-bytes", RAD_OPT_INT, "64", nullptr, 0,
      "causal UTF-8 suffix window in bytes for donor BPE bridge (default 64, 256 for v1 parity)" },
    { "engram-io-threads", RAD_OPT_INT, "8", nullptr, 0,
      "parallel host worker threads for BPE hashing and pread/mmap row gather (default 8)" },
    { "engram-sim-qbits", RAD_OPT_INT, "0", nullptr, 0,
      "compressed table quality simulator bits (0 exact FP8, 4 Q4 g64, 3 Q3 g64, 2 Q2 g64)" },
    { "engram-async", RAD_OPT_ENUM, "on", kEngramOnOffVals, 2,
      "overlap host BPE and lookup on a background thread while GPU runs Block 0 (off|on)" },
};

inline int engram_plugin_option_count() {
    return (int)(sizeof(kEngramPluginOptions) / sizeof(kEngramPluginOptions[0]));
}

inline const RadOptionSpec* engram_plugin_option_at(int i) {
    return (i < 0 || i >= engram_plugin_option_count()) ? nullptr : &kEngramPluginOptions[i];
}

inline const RadParam* engram_opt_find(const RadModelMeta* meta, const char* key) {
    if (!meta || !meta->options || meta->n_options <= 0 || !key) return nullptr;
    for (int i = 0; i < meta->n_options; ++i) {
        if (meta->options[i].key && std::strcmp(meta->options[i].key, key) == 0)
            return &meta->options[i];
    }
    return nullptr;
}

inline const char* engram_opt_gets(const RadModelMeta* meta, const char* key) {
    const RadParam* p = engram_opt_find(meta, key);
    if (!p || p->kind != RAD_P_STR || !p->sval) return "";
    return p->sval;
}

inline bool engram_opt_getf(const RadModelMeta* meta, const char* key, double dflt, double* out) {
    const RadParam* p = engram_opt_find(meta, key);
    if (!p) { *out = dflt; return true; }
    if (p->kind == RAD_P_F64) { *out = p->dval; return true; }
    if (p->kind == RAD_P_INT) { *out = (double)p->ival; return true; }
    if (p->kind == RAD_P_STR && p->sval && p->sval[0]) {
        char* end = nullptr;
        const double v = std::strtod(p->sval, &end);
        if (!end || *end != '\0') return false;
        *out = v;
        return true;
    }
    return false;
}

inline bool engram_opt_geti(const RadModelMeta* meta, const char* key, int64_t dflt, int64_t* out) {
    const RadParam* p = engram_opt_find(meta, key);
    if (!p) { *out = dflt; return true; }
    if (p->kind == RAD_P_INT) { *out = p->ival; return true; }
    if (p->kind == RAD_P_STR && p->sval && p->sval[0]) {
        char* end = nullptr;
        const long long v = std::strtoll(p->sval, &end, 10);
        if (!end || *end != '\0') return false;
        *out = (int64_t)v;
        return true;
    }
    return false;
}

inline bool engram_parse_onoff(const char* s, bool* out) {
    if (!s || !*s) return false;
    if (std::strcmp(s, "on") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "1") == 0) {
        *out = true;
        return true;
    }
    if (std::strcmp(s, "off") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "0") == 0) {
        *out = false;
        return true;
    }
    return false;
}

inline bool engram_opt_get_onoff(const RadModelMeta* meta, const char* key, bool dflt, bool* out) {
    const RadParam* p = engram_opt_find(meta, key);
    if (!p) { *out = dflt; return true; }
    if (p->kind == RAD_P_INT) { *out = (p->ival != 0); return true; }
    if (p->kind == RAD_P_STR) return engram_parse_onoff(p->sval, out);
    return false;
}

struct EngramArchSpec {
    const char* plugin_name         = "engram_ktq";
    const char* env_prefix          = "RADIANCE_ENGRAM_";
    const char* op_name             = "muse_engram_l1_graft";
    const char* tensor_prefix       = "layer1.engram_graft";
    int64_t     expected_streams    = 0;       /* 0 single-stream, 3 wide-residual */
    int32_t     default_bos_id      = 0;
    int32_t     min_normal_token_id = 0;       /* 1000 for Tekken v15, 0 for o200k */
    bool        sp_space_decode     = false;   /* true for SentencePiece U+2581 */
    int64_t     min_blocks          = 2;
    double      norm_eps            = 1e-5;
};

/* RAII move-only host runtime, pinned DMA staging, and async Layer-0 overlap driver. */
struct EngramArchRuntime {
    std::unique_ptr<EngramL1Host>     host;
    std::unique_ptr<AsyncBatchRunner> async_runner;
    EngramArchSpec                    spec{};

    bool        configured       = false;
    bool        shape_probe_only = false;
    rad_buf     b_rows           = 0;
    rad_buf     b_valid          = 0;
    rad_op      op_graft         = 0;
    uint16_t*   rows_pin         = nullptr;
    uint8_t*    valid_pin        = nullptr;
    int32_t*    meta_pin         = nullptr;
    int64_t     max_tok          = 0;
    int64_t     max_seqs         = 0;
    int64_t     cache_rows       = 65536;
    int64_t     suffix_bytes     = 64;
    int64_t     io_threads       = 8;
    int64_t     sim_qbits        = 0;
    double      alpha            = 1.0;
    bool        preload          = false;
    bool        async_on         = true;
    bool        shuffled         = false;
    std::string adapter_path;

    struct StepSnap {
        bool           ready       = false;
        bool           dispatched  = false;
        int64_t        T           = 0;
        int64_t        S           = 0;
        int64_t        n_mm        = 0;
        const int32_t* tok         = nullptr;
        const int32_t* pos         = nullptr;
        const int32_t* cu          = nullptr;
        const int32_t* seq         = nullptr;
        const int32_t* par         = nullptr;
        const int32_t* mm          = nullptr;
    } snap{};

    EngramArchRuntime() = default;
    ~EngramArchRuntime() { release(); }

    EngramArchRuntime(const EngramArchRuntime&) = delete;
    EngramArchRuntime& operator=(const EngramArchRuntime&) = delete;

    EngramArchRuntime(EngramArchRuntime&& o) noexcept { move_from(std::move(o)); }
    EngramArchRuntime& operator=(EngramArchRuntime&& o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    void join_pending_async() {
        if (snap.dispatched && async_runner) {
            (void)async_runner->wait();
            snap.dispatched = false;
        }
    }

    void release() {
        /* Join and stop async worker BEFORE freeing pinned staging or host runtime. */
        if (async_runner) {
            async_runner->stop();
            async_runner.reset();
        }
        if (rows_pin)  rad_dev_free(rows_pin,  RAD_MEM_HOST_PINNED);
        if (valid_pin) rad_dev_free(valid_pin, RAD_MEM_HOST_PINNED);
        if (meta_pin)  rad_dev_free(meta_pin,  RAD_MEM_HOST_PINNED);
        rows_pin         = nullptr;
        valid_pin        = nullptr;
        meta_pin         = nullptr;
        host.reset();
        configured       = false;
        shape_probe_only = false;
        b_rows           = 0;
        b_valid          = 0;
        op_graft         = 0;
        max_tok          = 0;
        max_seqs         = 0;
        cache_rows       = 65536;
        suffix_bytes     = 64;
        io_threads       = 8;
        sim_qbits        = 0;
        alpha            = 1.0;
        preload          = false;
        async_on         = true;
        shuffled         = false;
        adapter_path.clear();
        snap = StepSnap{};
    }

    bool active() const { return configured && host != nullptr && host->active(); }

    /* Phase A (before trunk layers): parse/validate options and initialize host runtime.
     * When engram-graft is empty or engram-alpha == 0.0, opens 0 files, spawns 0 threads,
     * allocates 0 buffers, and declares 0 ops (strict bit-exact off-switch). */
    int configure(const RadModelMeta* meta, const rad::arch::Geom& g,
                  int64_t n_blocks, const EngramArchSpec& sp, bool is_shape_probe = false) {
        release();
        spec = sp;
        shape_probe_only = is_shape_probe;

        auto get_env = [&](const char* suffix) -> const char* {
            std::string k = std::string(spec.env_prefix) + suffix;
            const char* v = std::getenv(k.c_str());
            return (v && *v) ? v : nullptr;
        };

        std::string graft_path = engram_opt_gets(meta, "engram-graft");
        std::string tables_dir = engram_opt_gets(meta, "engram-tables");
        std::string recip_path = engram_opt_gets(meta, "engram-recipient-tok");
        bool        from_env   = false;

        if (graft_path.empty()) {
            if (const char* eg = get_env("GRAFT")) {
                graft_path = eg;
                from_env = true;
            }
        }
        if (tables_dir.empty()) {
            if (const char* et = get_env("TABLES")) tables_dir = et;
        }
        if (recip_path.empty()) {
            if (const char* er = get_env("RECIPIENT_TOK")) recip_path = er;
        }

        double alpha_v = 1.0;
        if (!engram_opt_getf(meta, "engram-alpha", 1.0, &alpha_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-alpha option\n", spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-alpha")) {
            if (const char* ea = get_env("ALPHA")) {
                char* end = nullptr;
                alpha_v = std::strtod(ea, &end);
                if (!end || *end != '\0') {
                    std::fprintf(stderr, "radiance: %s: invalid %sALPHA\n",
                                 spec.plugin_name, spec.env_prefix);
                    return RAD_E_INVAL;
                }
            }
        }
        if (!std::isfinite(alpha_v) || alpha_v < 0.0) {
            std::fprintf(stderr, "radiance: %s: engram-alpha must be finite and >= 0 (got %g)\n",
                         spec.plugin_name, alpha_v);
            return RAD_E_INVAL;
        }

        /* Bit-exact off switch: unset engram-graft or alpha == 0.0 opens 0 files / 0 threads. */
        if (graft_path.empty()) {
            if (!tables_dir.empty() && alpha_v > 0.0) {
                std::fprintf(stderr, "radiance: %s: engram-tables is set without engram-graft\n",
                             spec.plugin_name);
                return RAD_E_INVAL;
            }
            return RAD_OK;
        }
        if (alpha_v == 0.0) return RAD_OK;

        if (tables_dir.empty()) {
            std::fprintf(stderr, "radiance: %s: engram-graft requires engram-tables\n",
                         spec.plugin_name);
            return RAD_E_INVAL;
        }

        int64_t cache_v = 65536;
        if (!engram_opt_geti(meta, "engram-cache-rows", 65536, &cache_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-cache-rows option\n", spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-cache-rows")) {
            if (const char* ec = get_env("CACHE_ROWS")) {
                char* end = nullptr;
                cache_v = (int64_t)std::strtoll(ec, &end, 10);
                if (!end || *end != '\0') {
                    std::fprintf(stderr, "radiance: %s: invalid %sCACHE_ROWS\n",
                                 spec.plugin_name, spec.env_prefix);
                    return RAD_E_INVAL;
                }
            }
        }
        if (cache_v <= 0) {
            std::fprintf(stderr, "radiance: %s: engram-cache-rows must be > 0 (got %lld)\n",
                         spec.plugin_name, (long long)cache_v);
            return RAD_E_INVAL;
        }

        int64_t suffix_v = 64;
        if (!engram_opt_geti(meta, "engram-suffix-bytes", 64, &suffix_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-suffix-bytes option\n", spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-suffix-bytes")) {
            if (const char* es = get_env("SUFFIX_BYTES")) {
                char* end = nullptr;
                suffix_v = (int64_t)std::strtoll(es, &end, 10);
                if (!end || *end != '\0') return RAD_E_INVAL;
            }
        }
        if (suffix_v < 16 || suffix_v > 4096) {
            std::fprintf(stderr, "radiance: %s: engram-suffix-bytes must be in [16, 4096] (got %lld)\n",
                         spec.plugin_name, (long long)suffix_v);
            return RAD_E_INVAL;
        }

        int64_t io_v = 8;
        if (!engram_opt_geti(meta, "engram-io-threads", 8, &io_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-io-threads option\n", spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-io-threads")) {
            if (const char* ei = get_env("IO_THREADS")) {
                char* end = nullptr;
                io_v = (int64_t)std::strtoll(ei, &end, 10);
                if (!end || *end != '\0') return RAD_E_INVAL;
            }
        }
        if (io_v < 1 || io_v > 32) {
            std::fprintf(stderr, "radiance: %s: engram-io-threads must be in [1, 32] (got %lld)\n",
                         spec.plugin_name, (long long)io_v);
            return RAD_E_INVAL;
        }

        int64_t sim_v = 0;
        if (!engram_opt_geti(meta, "engram-sim-qbits", 0, &sim_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-sim-qbits option\n", spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-sim-qbits")) {
            if (const char* eq = get_env("SIM_QBITS")) {
                char* end = nullptr;
                sim_v = (int64_t)std::strtoll(eq, &end, 10);
                if (!end || *end != '\0') return RAD_E_INVAL;
            }
        }
        if (sim_v != 0 && sim_v != 2 && sim_v != 3 && sim_v != 4) {
            std::fprintf(stderr, "radiance: %s: engram-sim-qbits must be 0, 2, 3, or 4 (got %lld)\n",
                         spec.plugin_name, (long long)sim_v);
            return RAD_E_INVAL;
        }

        bool preload_v = false;
        if (!engram_opt_get_onoff(meta, "engram-preload", false, &preload_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-preload option (expected off|on)\n",
                         spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-preload")) {
            if (const char* ep = get_env("PRELOAD")) {
                if (!engram_parse_onoff(ep, &preload_v)) return RAD_E_INVAL;
            }
        }

        bool async_v = true;
        if (!engram_opt_get_onoff(meta, "engram-async", true, &async_v)) {
            std::fprintf(stderr, "radiance: %s: invalid engram-async option (expected off|on)\n",
                         spec.plugin_name);
            return RAD_E_INVAL;
        }
        if (from_env || !engram_opt_find(meta, "engram-async")) {
            if (const char* eas = get_env("ASYNC")) {
                if (!engram_parse_onoff(eas, &async_v)) return RAD_E_INVAL;
            }
        }

        if (n_blocks < spec.min_blocks) {
            std::fprintf(stderr, "radiance: %s: engram-graft requires at least %lld blocks (got %lld)\n",
                         spec.plugin_name, (long long)spec.min_blocks, (long long)n_blocks);
            return RAD_E_INVAL;
        }

        if (recip_path.empty()) {
            const std::string ad_dir = path_dirname(graft_path);
            const std::string cands[] = {
                path_join(ad_dir, "recipient_tokenizer.json"),
                path_join(ad_dir, "tekken.json"),
                path_join(ad_dir, "tokenizer.json"),
                path_join(tables_dir, "recipient_tokenizer.json"),
                path_join(tables_dir, "tekken.json"),
            };
            for (const std::string& cand : cands) {
                if (file_exists(cand)) {
                    recip_path = cand;
                    break;
                }
            }
        }
        if (recip_path.empty() && !is_shape_probe) {
            std::fprintf(stderr, "radiance: %s: engram-graft requires engram-recipient-tok "
                                 "(path to recipient tokenizer.json, tekken.json, or .rad file)\n",
                         spec.plugin_name);
            return RAD_E_INVAL;
        }

        bool shuf = false;
        if (const char* sh = get_env("SHUFFLED")) {
            shuf = (std::strcmp(sh, "1") == 0);
        } else if (const char* sh1 = get_env("SHUFFLE")) {
            shuf = (std::strcmp(sh1, "1") == 0);
        } else if (const char* sh2 = std::getenv("RADIANCE_ENGRAM_SHUFFLE")) {
            shuf = (std::strcmp(sh2, "1") == 0);
        }

        const int32_t bos_id = (int32_t)rad_meta_geti(meta, "bos_token_id", spec.default_bos_id);

        EngramL1Host::Config hcfg;
        hcfg.adapter_path        = graft_path;
        hcfg.tables_dir          = tables_dir;
        hcfg.recipient_tok_path  = recip_path;
        hcfg.tensor_prefix       = spec.tensor_prefix;
        hcfg.expected_d_model    = g.n_embd;
        hcfg.expected_streams    = spec.expected_streams;
        hcfg.bos_id              = bos_id;
        hcfg.min_normal_token_id = spec.min_normal_token_id;
        hcfg.sp_space_decode     = spec.sp_space_decode;
        hcfg.alpha               = alpha_v;
        hcfg.cache_rows          = (size_t)cache_v;
        hcfg.max_seqs            = (size_t)std::max<int64_t>(g.max_seqs, 1);
        hcfg.suffix_bytes        = (size_t)suffix_v;
        hcfg.io_threads          = (size_t)io_v;
        hcfg.sim_qbits           = (int)sim_v;
        hcfg.preload             = preload_v;
        hcfg.shuffled            = shuf;
        hcfg.shape_probe_only    = is_shape_probe;

        auto h = std::make_unique<EngramL1Host>();
        std::string err;
        if (!h->init(hcfg, &err)) {
            std::fprintf(stderr, "radiance: %s: engram-graft init failed: %s\n",
                         spec.plugin_name, err.c_str());
            return RAD_E_INVAL;
        }

        host         = std::move(h);
        configured   = true;
        alpha        = alpha_v;
        cache_rows   = cache_v;
        suffix_bytes = suffix_v;
        io_threads   = io_v;
        sim_qbits    = sim_v;
        preload      = preload_v;
        async_on     = async_v;
        shuffled     = shuf;
        adapter_path = graft_path;
        max_tok      = g.max_tok;
        max_seqs     = std::max<int64_t>(g.max_seqs, 1);
        return RAD_OK;
    }

    /* Phase B (at Layer 0 -> Layer 1 junction): declare transient buffers, graft op,
     * pinned staging, and optional async overlap worker thread. */
    int declare_op(RadBuilder* b, rad::arch::Names& nm, const rad::arch::Geom& g, rad_buf target_buf) {
        if (!active()) return RAD_OK;

        if (!rad_op_declared(b, spec.op_name)) {
            std::fprintf(stderr, "radiance: %s: engram-graft requires kernel op %s\n",
                         spec.plugin_name, spec.op_name);
            release();
            return RAD_E_UNSUPPORTED;
        }

        b_rows  = rad::arch::decl_b(b, nm.f("engram_l1_rows"), RAD_BF16,
                                    { g.max_tok, Layer1EngramReader::kDim });
        b_valid = rad::arch::decl_b(b, nm.f("engram_l1_valid"), RAD_U8, { g.max_tok });
        if (!b_rows || !b_valid) {
            release();
            return RAD_E_INVAL;
        }

        rad_op op = 0;
        if (spec.expected_streams > 0) {
            op = RAD_OP_OPT(b, spec.op_name,
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                       RAD_INT("d_engram", Layer1EngramReader::kDim),
                                       RAD_INT("d_model", g.n_embd),
                                       RAD_INT("streams", spec.expected_streams),
                                       RAD_F64("alpha", alpha),
                                       RAD_F64("eps", spec.norm_eps),
                                       RAD_STR("adapter", adapter_path.c_str()),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS);
        } else {
            op = RAD_OP_OPT(b, spec.op_name,
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                       RAD_INT("d_engram", Layer1EngramReader::kDim),
                                       RAD_INT("d_model", g.n_embd),
                                       RAD_F64("alpha", alpha),
                                       RAD_F64("eps", spec.norm_eps),
                                       RAD_STR("adapter", adapter_path.c_str()),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS);
        }
        if (!op || !rad_op_resolved(b, op)) {
            std::fprintf(stderr, "radiance: %s: failed to resolve %s kernel op\n",
                         spec.plugin_name, spec.op_name);
            release();
            return RAD_E_UNSUPPORTED;
        }
        op_graft = rad::arch::rw(b, op, { target_buf, b_rows, b_valid }, { target_buf });
        if (!op_graft) {
            release();
            return RAD_E_INVAL;
        }

        if (shape_probe_only) return RAD_OK;

        const int64_t rows_bytes  = max_tok * Layer1EngramReader::kDim * (int64_t)sizeof(uint16_t);
        const int64_t valid_bytes = max_tok;
        const int64_t meta_i32s   = 4 * max_tok + 2 * max_seqs + 1;
        rows_pin  = static_cast<uint16_t*>(rad_dev_alloc(rows_bytes,  RAD_MEM_HOST_PINNED));
        valid_pin = static_cast<uint8_t*>(rad_dev_alloc(valid_bytes,  RAD_MEM_HOST_PINNED));
        meta_pin  = static_cast<int32_t*>(rad_dev_alloc(meta_i32s * (int64_t)sizeof(int32_t),
                                                        RAD_MEM_HOST_PINNED));
        if (!rows_pin || !valid_pin || !meta_pin) {
            release();
            std::fprintf(stderr, "radiance: %s: failed to allocate pinned staging for engram-graft\n",
                         spec.plugin_name);
            return RAD_E_NOMEM;
        }

        if (async_on) {
            async_runner = std::make_unique<AsyncBatchRunner>();
        }

        rad_note(b, "%s rank %d/%d: Layer-1 Sparse Engram Graft active "
                    "(fmt=%s, alpha=%g, tau=%g, gamma=%g, suffix=%lldB, io=%lld, "
                    "preload=%s, async=%s, sim_qbits=%lld, cache=%lld, shuffled=%d)",
                 spec.plugin_name, g.rank, g.world,
                 host->adapter().is_q8 ? "q8_0_g128" : "bf16",
                 alpha, (double)host->adapter().calibrated_tau,
                 (double)host->adapter().gamma,
                 (long long)suffix_bytes, (long long)io_threads,
                 preload ? "on" : "off", async_on ? "on" : "off",
                 (long long)sim_qbits, (long long)cache_rows, shuffled ? 1 : 0);
        return RAD_OK;
    }

    /* Copies batch int32 metadata to host pinned staging before embed + Block 0 launch,
     * and when async_on is enabled immediately dispatches prepare_batch() onto the background
     * thread so CPU BPE + 24-head lookup overlaps GPU embed + Block 0 execution. */
    void begin_step(RadCtx* c, const RadBatch* batch) {
        join_pending_async();
        snap = StepSnap{};
        if (!active() || !op_graft || !batch || batch->n_tok <= 0) return;
        const int64_t T    = batch->n_tok;
        const int64_t S    = batch->n_seq > 0 ? batch->n_seq : 1;
        const int64_t n_mm = batch->n_mm_rows > 0 ? batch->n_mm_rows : 0;
        if (T > max_tok || S > max_seqs || n_mm > max_tok) {
            rad_step_fail(c, "engram-graft batch exceeds declared max_tok/max_seqs");
            return;
        }

        int32_t* const tok_h = meta_pin;
        int32_t* const pos_h = tok_h + max_tok;
        int32_t* const par_h = pos_h + max_tok;
        int32_t* const mm_h  = par_h + max_tok;
        int32_t* const cu_h  = mm_h  + max_tok;
        int32_t* const seq_h = cu_h  + (max_seqs + 1);

        const bool fake_ctx = (((uintptr_t)rad_buf_ptr(c, b_rows) >> 61) & 1u) != 0u;
        if (fake_ctx) {
            if (batch->token_ids) std::memcpy(tok_h, batch->token_ids, (size_t)T * sizeof(int32_t));
            if (batch->positions_h) {
                std::memcpy(pos_h, batch->positions_h, (size_t)T * sizeof(int32_t));
                snap.pos = pos_h;
            } else if (batch->positions) {
                std::memcpy(pos_h, batch->positions, (size_t)T * sizeof(int32_t));
                snap.pos = pos_h;
            }
            if (batch->cu_seqlens) {
                std::memcpy(cu_h, batch->cu_seqlens, (size_t)(S + 1) * sizeof(int32_t));
                snap.cu = cu_h;
            }
            if (batch->seq_ids) {
                std::memcpy(seq_h, batch->seq_ids, (size_t)S * sizeof(int32_t));
                snap.seq = seq_h;
            }
            if (batch->spec_parent) {
                std::memcpy(par_h, batch->spec_parent, (size_t)T * sizeof(int32_t));
                snap.par = par_h;
            }
            if (n_mm > 0 && batch->mm_rows) {
                std::memcpy(mm_h, batch->mm_rows, (size_t)n_mm * sizeof(int32_t));
                snap.mm = mm_h;
            }
            snap.tok   = batch->token_ids ? tok_h : nullptr;
            snap.T     = T;
            snap.S     = S;
            snap.n_mm  = n_mm;
            snap.ready = snap.tok != nullptr;
        } else {
            RadStream st = rad_stream(c);
            bool ok = true;
            if (batch->token_ids) {
                ok = ok && rad_memcpy_async(tok_h, batch->token_ids,
                                            T * (int64_t)sizeof(int32_t), st) == RAD_OK;
                snap.tok = tok_h;
            }
            if (batch->positions_h) {
                std::memcpy(pos_h, batch->positions_h, (size_t)T * sizeof(int32_t));
                snap.pos = pos_h;
            } else if (batch->positions) {
                ok = ok && rad_memcpy_async(pos_h, batch->positions,
                                            T * (int64_t)sizeof(int32_t), st) == RAD_OK;
                snap.pos = pos_h;
            }
            if (batch->cu_seqlens) {
                ok = ok && rad_memcpy_async(cu_h, batch->cu_seqlens,
                                            (S + 1) * (int64_t)sizeof(int32_t), st) == RAD_OK;
                snap.cu = cu_h;
            }
            if (batch->seq_ids) {
                ok = ok && rad_memcpy_async(seq_h, batch->seq_ids,
                                            S * (int64_t)sizeof(int32_t), st) == RAD_OK;
                snap.seq = seq_h;
            }
            if (batch->spec_parent) {
                ok = ok && rad_memcpy_async(par_h, batch->spec_parent,
                                            T * (int64_t)sizeof(int32_t), st) == RAD_OK;
                snap.par = par_h;
            }
            if (n_mm > 0 && batch->mm_rows) {
                ok = ok && rad_memcpy_async(mm_h, batch->mm_rows,
                                            n_mm * (int64_t)sizeof(int32_t), st) == RAD_OK;
                snap.mm = mm_h;
            }
            if (!ok || rad_stream_sync(st) != RAD_OK) {
                rad_step_fail(c, "engram-graft D2H metadata copy failed");
                return;
            }
            snap.T     = T;
            snap.S     = S;
            snap.n_mm  = n_mm;
            snap.ready = snap.tok != nullptr;
        }

        if (snap.ready && async_on && async_runner) {
            const StepSnap s_copy = snap;
            EngramL1Host* const h_ptr = host.get();
            uint16_t* const r_pin = rows_pin;
            uint8_t* const  v_pin = valid_pin;
            async_runner->submit([=]() -> bool {
                return h_ptr->prepare_batch(
                    s_copy.T, s_copy.S, s_copy.tok, s_copy.pos, s_copy.cu,
                    s_copy.seq, s_copy.par, s_copy.n_mm, s_copy.mm, r_pin, v_pin);
            });
            snap.dispatched = true;
        }
    }

    /* Joins the background prepare_batch() worker (or runs synchronously when engram-async=off),
     * stages valid rows H2D, and issues the Layer-1 graft GPU op in-place on target_buf. */
    void finish_and_issue(RadCtx* c, rad_buf target_buf) {
        if (!active() || !op_graft || !snap.ready || snap.T <= 0) {
            join_pending_async();
            return;
        }
        const int64_t T = snap.T;
        bool any_valid = false;
        if (snap.dispatched && async_runner) {
            any_valid = async_runner->wait();
            snap.dispatched = false;
        } else {
            any_valid = host->prepare_batch(
                T, snap.S, snap.tok, snap.pos, snap.cu, snap.seq, snap.par,
                snap.n_mm, snap.mm, rows_pin, valid_pin);
        }
        snap.ready = false;
        if (!any_valid) return;

        RadStream st = rad_stream(c);
        const int64_t rbytes = T * Layer1EngramReader::kDim * (int64_t)sizeof(uint16_t);
        if (rad_memcpy_async(rad_buf_ptr(c, b_rows), rows_pin, rbytes, st) != RAD_OK ||
            rad_memcpy_async(rad_buf_ptr(c, b_valid), valid_pin, T, st) != RAD_OK) {
            rad_step_fail(c, "engram-graft H2D staging copy failed");
            return;
        }
        RAD_ISSUE_N(c, op_graft, T,
                    rad::arch::brows(target_buf, T),
                    rad::arch::brows(b_rows, T),
                    rad::arch::brows(b_valid, T));
    }

private:
    void move_from(EngramArchRuntime&& o) noexcept {
        host             = std::move(o.host);
        async_runner     = std::move(o.async_runner);
        spec             = o.spec;
        configured       = o.configured;       o.configured = false;
        shape_probe_only = o.shape_probe_only; o.shape_probe_only = false;
        b_rows           = o.b_rows;           o.b_rows = 0;
        b_valid          = o.b_valid;          o.b_valid = 0;
        op_graft         = o.op_graft;         o.op_graft = 0;
        rows_pin         = o.rows_pin;         o.rows_pin = nullptr;
        valid_pin        = o.valid_pin;        o.valid_pin = nullptr;
        meta_pin         = o.meta_pin;         o.meta_pin = nullptr;
        max_tok          = o.max_tok;          o.max_tok = 0;
        max_seqs         = o.max_seqs;         o.max_seqs = 0;
        cache_rows       = o.cache_rows;       o.cache_rows = 65536;
        suffix_bytes     = o.suffix_bytes;     o.suffix_bytes = 64;
        io_threads       = o.io_threads;       o.io_threads = 8;
        sim_qbits        = o.sim_qbits;        o.sim_qbits = 0;
        alpha            = o.alpha;            o.alpha = 1.0;
        preload          = o.preload;          o.preload = false;
        async_on         = o.async_on;         o.async_on = true;
        shuffled         = o.shuffled;         o.shuffled = false;
        adapter_path     = std::move(o.adapter_path);
        snap             = o.snap;             o.snap = StepSnap{};
    }
};

}  /* namespace engram_l1 */

#endif  /* RAD_ENGRAM_L1_ARCH_H */
