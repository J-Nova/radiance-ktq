// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_deepseek41_claim_test.cpp -- verify ABI 53 kernel plugin exports, schemas, rows, and KFD gate. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void write_props(const std::string& dir, const char* node, const char* text) {
    const std::string nd = dir + "/" + node;
    mkdir(nd.c_str(), 0700);
    const std::string fp = nd + "/properties";
    FILE* f = std::fopen(fp.c_str(), "w");
    if (f) {
        std::fputs(text, f);
        std::fclose(f);
    }
}

void cleanup_dir(const std::string& dir, const char* node) {
    std::string fp = dir + "/" + node + "/properties";
    std::string nd = dir + "/" + node;
    unlink(fp.c_str());
    rmdir(nd.c_str());
    rmdir(dir.c_str());
}

void test_claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn  = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn  = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn  = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto kfd_fn  = reinterpret_cast<int (*)(const char*)>(dlsym(h, "r4d_ds41_check_kfd_topology"));
    const auto sc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto sa_fn   = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn   = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto chn_fn  = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto conc_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto coll_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info && info->name && std::strcmp(info->name, "libr4d_deepseek41") == 0,
          "name == libr4d_deepseek41");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn && sc_fn() == 10, "rad_kernel_schema_count == 10");
    check(kc_fn && kc_fn() == 21, "rad_kernel_count == 21");

    if (sc_fn && sa_fn) {
        bool saw_moe_nzt = false;
        for (int i = 0; i < sc_fn(); ++i) {
            const RadOpSchema* s = sa_fn(i);
            check(s && s->op && s->n_params > 0 && s->n_operands > 0, "schema valid");
            if (s && s->op && std::strcmp(s->op, "gemm_nt_f32") == 0) {
                check(false, "gemm_nt_f32 must stay on stock WMMA");
            }
            if (s && s->op && std::strcmp(s->op, "moe_gemm_q") == 0) {
                for (int p = 0; p < s->n_params; ++p) {
                    if (s->params[p].key && std::strcmp(s->params[p].key, "no_zero_tail") == 0)
                        saw_moe_nzt = true;
                }
            }
        }
        check(saw_moe_nzt, "moe_gemm_q schema includes ABI 53 no_zero_tail");
        check(sa_fn(-1) == nullptr && sa_fn(sc_fn()) == nullptr, "schema out-of-range nullptr");
    }

    if (kc_fn && ka_fn && chn_fn && conc_fn && coll_fn) {
        bool saw_pair = false, saw_mxfp4 = false, saw_topk = false, saw_router = false;
        for (int i = 0; i < kc_fn(); ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k && k->name && k->op && k->launch && k->opd_shape, "kernel info complete");
            if (!k) continue;
            check(k->domain == RAD_DOMAIN_DEVICE, "domain == RAD_DOMAIN_DEVICE");
            check(k->priority >= 240, "priority >= 240");
            /* Verify no C_IN constraint uses comma separators (ABI 53 requires space separators),
             * and no row places RAD_C_DIV on dynamic ranged params (numel, M) that vary inside a
             * band. Collectives must declare device.p2p == 1 (P2P) or == 0 (host twin). */
            int p2p_seen = -1;
            for (int c = 0; c < k->n_constraints; ++c) {
                const RadConstraint& rc = k->constraints[c];
                if (rc.op == RAD_C_IN) {
                    check(rc.sval != nullptr && std::strchr(rc.sval, ',') == nullptr,
                          "C_IN uses space-separated list");
                }
                if (rc.op == RAD_C_DIV && rc.key) {
                    check(std::strcmp(rc.key, "numel") != 0 && std::strcmp(rc.key, "M") != 0,
                          "no C_DIV on dynamic ranged param (numel / M)");
                }
                if (rc.op == RAD_C_EQ && rc.key && std::strcmp(rc.key, "device.p2p") == 0) {
                    p2p_seen = (int)rc.ival;
                }
            }
            const bool is_coll = (i < 14);
            check(coll_fn(i) == (is_coll ? 2 : 0),
                  "rad_kernel_collective contract matches (ABI 53 early link-gate release)");
            check(conc_fn(i) == (is_coll ? 0 : 1), "rad_kernel_concurrent contract matches");
            check(chn_fn(i) == 2, "rad_kernel_chain == 2 for all decode/verify/collective rows");
            /* Verify format/scale constraints never cross-claim invalid fp8+e4m3 or fp4+f32. */
            const char* fmt_in = nullptr;
            const char* sc_in  = nullptr;
            for (int c = 0; c < k->n_constraints; ++c) {
                const RadConstraint& rc = k->constraints[c];
                if (rc.op == RAD_C_IN && rc.key && std::strcmp(rc.key, "format") == 0)
                    fmt_in = rc.sval;
                if (rc.op == RAD_C_IN && rc.key && std::strcmp(rc.key, "scale") == 0)
                    sc_in = rc.sval;
            }
            if (fmt_in && sc_in) {
                if (std::strstr(fmt_in, "fp8_e4m3"))
                    check(std::strstr(sc_in, "e4m3") == nullptr, "fp8 row does not claim e4m3 scale");
                if (std::strstr(fmt_in, "fp4_e2m1"))
                    check(std::strstr(sc_in, "f32") == nullptr, "fp4 row does not claim f32 scale");
            }
            if (is_coll) {
                check(k->init != nullptr && k->fini != nullptr, "collective has init and fini");
                const bool is_host_row = std::strstr(k->name, "_host") != nullptr;
                check(p2p_seen == (is_host_row ? 0 : 1),
                      "collective declares device.p2p == 1 (P2P) or 0 (_host)");
            }
            if (std::strcmp(k->name, "ds41_ar8_mhc_pcn") == 0 ||
                std::strcmp(k->name, "ds41_ar8_gather_mhc_pcn") == 0) {
                bool found_m64 = false;
                for (int c = 0; c < k->n_constraints; ++c) {
                    if (k->constraints[c].op == RAD_C_LE && k->constraints[c].key &&
                        std::strcmp(k->constraints[c].key, "M") == 0 &&
                        k->constraints[c].ival == 64) {
                        found_m64 = true;
                    }
                }
                check(found_m64, "ar8_mhc_pcn / ar8_gather_mhc_pcn covers M <= 64 band");
            }
            if (std::strcmp(k->name, "ds41_router_scored_topk_scatter") == 0) {
                saw_router = true;
                bool found_tk32 = false;
                for (int c = 0; c < k->n_constraints; ++c) {
                    if (k->constraints[c].op == RAD_C_LE && k->constraints[c].key &&
                        std::strcmp(k->constraints[c].key, "top_k") == 0 &&
                        k->constraints[c].ival == 32) {
                        found_tk32 = true;
                    }
                }
                check(found_tk32, "router_scored_topk_scatter allows top_k <= 32");
            }
            if (std::strcmp(k->name, "ds41_gemm_nt_ggml_pair_q8_0") == 0) {
                saw_pair = true;
                check(k->layout != nullptr && k->relayout != nullptr && k->unrelayout != nullptr,
                      "gemm_nt_ggml_pair has layout/relayout/unrelayout");
            }
            if (std::strcmp(k->name, "ds41_moe_mxfp4_decode") == 0) {
                saw_mxfp4 = true;
                check(k->layout != nullptr, "moe_mxfp4_decode has canonical layout validator");
            }
            if (std::strcmp(k->name, "ds41_index_topk_512_fast") == 0) {
                saw_topk = true;
                check(k->scratch != nullptr, "index_topk_512_fast has scratch hook");
            }
        }
        check(saw_pair && saw_mxfp4 && saw_topk && saw_router, "expected flagship rows present");
        check(ka_fn(-1) == nullptr && ka_fn(kc_fn()) == nullptr, "kernel out-of-range nullptr");
    }

    /* Host-only launch and init validation tests (no GPU required: checks fire before HIP calls). */
    if (kc_fn && ka_fn) {
        auto find_row = [&](const char* name) -> const RadKernelInfo* {
            for (int i = 0; i < kc_fn(); ++i) {
                const RadKernelInfo* k = ka_fn(i);
                if (k && k->name && std::strcmp(k->name, name) == 0) return k;
            }
            return nullptr;
        };
        alignas(16) uint8_t dummy[256] = {};
        auto mk2 = [&](uint32_t dt, int64_t r, int64_t c, int64_t sr = -1) {
            RadTensor t{};
            t.data = dummy; t.dtype = dt; t.rank = 2;
            t.shape[0] = r; t.shape[1] = c;
            t.stride[0] = sr >= 0 ? sr : c; t.stride[1] = 1;
            return t;
        };
        auto mk1 = [&](uint32_t dt, int64_t n) {
            RadTensor t{};
            t.data = dummy; t.dtype = dt; t.rank = 1;
            t.shape[0] = n; t.stride[0] = 1;
            return t;
        };

        /* 1. index_score rejects cbs == 0 (prevents GPU divide-by-zero). */
        if (const RadKernelInfo* k = find_row("ds41_index_score_fp8_fast")) {
            RadTensor kc{};
            kc.data = dummy; kc.dtype = RAD_F8E4M3; kc.rank = 4;
            kc.shape[0] = 1; kc.shape[1] = 1; kc.shape[2] = 0; kc.shape[3] = 144;
            kc.stride[3] = 1; kc.stride[2] = 144; kc.stride[1] = 0; kc.stride[0] = 0;
            RadTensor ts[7] = {
                mk2(RAD_BF16, 1, 32 * 128), mk2(RAD_BF16, 1, 32), kc,
                mk2(RAD_I32, 1, 1), mk1(RAD_I32, 1), mk1(RAD_I32, 2), mk2(RAD_F32, 1, 4),
            };
            RadParam ps[] = {
                RAD_INT("M", 1), RAD_INT("heads", 32), RAD_INT("dim", 128), RAD_INT("ratio", 1),
                RAD_INT("width", 4), RAD_F64("wscale", 0.01), RAD_STR("dtype", "bf16"),
                RAD_STR("key_format", "e4m3_ue8m0_32"),
            };
            RadArgs a{}; a.t = ts; a.n_t = 7; a.p = ps; a.n_p = 8;
            check(k->launch(&a, nullptr) == RAD_E_SHAPE, "index_score rejects kc.shape[2] == 0");
        }

        /* 2. router_scored_topk_scatter rejects top_k > 32 with RAD_E_SHAPE before HIP launch. */
        if (const RadKernelInfo* k = find_row("ds41_router_scored_topk_scatter")) {
            RadTensor ts[7] = {
                mk2(RAD_F32, 1, 64), mk1(RAD_F32, 64), mk2(RAD_I32, 1, 33),
                mk2(RAD_F32, 1, 33), mk1(RAD_I32, 33), mk1(RAD_I32, 65), mk1(RAD_I32, 64),
            };
            RadParam ps[] = {
                RAD_INT("M", 1), RAD_INT("n_expert", 64), RAD_INT("n_local", 64),
                RAD_INT("top_k", 33), RAD_INT("norm", 1), RAD_F64("route_scale", 1.0),
                RAD_STR("dtype", "f32"), RAD_INT("expert_base", 0), RAD_STR("score", "sqrtsoftplus"),
            };
            RadArgs a{}; a.t = ts; a.n_t = 7; a.p = ps; a.n_p = 9;
            check(k->launch(&a, nullptr) == RAD_E_SHAPE,
                  "router_scored_topk_scatter rejects top_k == 33");
        }

        /* 3. rmsnorm_rope_rt_kv_store rejects invalid fp4_e2m1 + f32 scale. */
        if (const RadKernelInfo* k = find_row("ds41_rmsnorm_rope_rt_kv_store_fp4")) {
            RadTensor kv{};
            kv.data = dummy; kv.dtype = RAD_BF16; kv.rank = 4;
            kv.shape[0] = 1; kv.shape[1] = 1; kv.shape[2] = 16; kv.shape[3] = 32;
            kv.stride[3] = 1; kv.stride[2] = 32; kv.stride[1] = 512; kv.stride[0] = 512;
            RadTensor ts[6] = {
                mk2(RAD_BF16, 1, 32), mk1(RAD_F32, 32), mk2(RAD_F32, 16, 16),
                mk1(RAD_I32, 1), mk1(RAD_I32, 1), kv,
            };
            RadParam ps[] = {
                RAD_INT("M", 1), RAD_INT("n", 32), RAD_F64("eps", 1e-6), RAD_INT("n_head", 1),
                RAD_INT("head_dim", 32), RAD_INT("rot", 16), RAD_INT("off", 16),
                RAD_STR("mode", "gptj"), RAD_INT("inverse", 0), RAD_INT("block", 32),
                RAD_STR("format", "fp4_e2m1"), RAD_STR("scale", "f32"), RAD_STR("dtype", "bf16"),
                RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16"),
            };
            RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 15;
            check(k->launch(&a, nullptr) == RAD_E_UNSUPPORTED,
                  "kv_fused rejects invalid fp4_e2m1 + f32");
        }

        /* 4. moe_mxfp4_decode rejects Arows < T when a_order=sorted. */
        if (const RadKernelInfo* k = find_row("ds41_moe_mxfp4_decode")) {
            RadTensor w3{};
            w3.data = dummy; w3.dtype = RAD_FP4E2M1; w3.rank = 3;
            w3.shape[0] = 1; w3.shape[1] = 16; w3.shape[2] = 128;
            w3.stride[2] = 1; w3.stride[1] = 128; w3.stride[0] = 2048;
            RadTensor s3 = w3; s3.dtype = RAD_U8; s3.shape[2] = 4; s3.stride[1] = 4; s3.stride[0] = 64;
            RadTensor ts[9] = {
                mk2(RAD_F8E4M3, 2, 128), mk2(RAD_F32, 2, 1), w3, s3,
                mk1(RAD_I32, 4), mk1(RAD_I32, 2), w3, s3, mk2(RAD_BF16, 4, 16),
            };
            RadParam ps[] = {
                RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128), RAD_INT("n_expert", 1),
                RAD_INT("top_k", 2), RAD_INT("group", 128), RAD_STR("a_order", "sorted"),
                RAD_STR("dtype", "mxfp4a8"),
            };
            RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 8;
            check(k->launch(&a, nullptr) == RAD_E_SHAPE,
                  "moe_mxfp4_decode rejects Arows < T when sorted");
        }

        /* 5. gemm_nt_ggml_pair rejects non-contiguous weights. */
        if (const RadKernelInfo* k = find_row("ds41_gemm_nt_ggml_pair_q8_0")) {
            const int64_t w_rb = (256 / 32) * 34;
            RadTensor ts[5] = {
                mk2(RAD_BF16, 1, 256), mk2(RAD_U8, 16, w_rb, w_rb + 16),
                mk2(RAD_U8, 16, w_rb, w_rb), mk2(RAD_BF16, 1, 16), mk2(RAD_BF16, 1, 16),
            };
            RadParam ps[] = {
                RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("N2", 16), RAD_INT("K", 256),
                RAD_STR("type", "q8_0"), RAD_STR("dtype", "bf16"),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 6;
            check(k->launch(&a, nullptr) == RAD_E_SHAPE,
                  "gemm_nt_ggml_pair rejects padded weight stride[0]");
        }

        /* 6. ar8 init rejects unsupported wire != 0 before touching HIP or rendezvous. */
        if (const RadKernelInfo* k = find_row("ds41_ar8_mhc_pcn")) {
            RadParam ps[] = {
                RAD_INT("world_size", 8), RAD_INT("M", 4), RAD_INT("n", 64),
                RAD_STR("dtype", "bf16"), RAD_INT("wire", 6),
            };
            void* inst = nullptr;
            check(k->init(ps, 5, 0, 8, &inst) == RAD_E_UNSUPPORTED && inst == nullptr,
                  "ar8 init rejects wire != 0");
        }

        /* 7. all_gather b32 / b16 rows cover same-width integer and float dtypes in constraints and shapes. */
        if (const RadKernelInfo* k = find_row("ds41_ag8_b32")) {
            bool has_b32_dts = false;
            for (int c = 0; c < k->n_constraints; ++c) {
                if (k->constraints[c].op == RAD_C_IN && k->constraints[c].key &&
                    std::strcmp(k->constraints[c].key, "dtype") == 0 &&
                    std::strstr(k->constraints[c].sval, "f32") &&
                    std::strstr(k->constraints[c].sval, "i32") &&
                    std::strstr(k->constraints[c].sval, "u32"))
                    has_b32_dts = true;
            }
            check(has_b32_dts, "ds41_ag8_b32 constraint includes f32, i32, u32");
            RadParam ps_i32[] = {
                RAD_INT("world_size", 8), RAD_INT("numel", 218624), RAD_STR("dtype", "i32"),
            };
            RadOpdDesc d0{}, d1{};
            check(k->opd_shape(ps_i32, 3, 0, &d0) == RAD_OK && d0.dtype == RAD_I32 &&
                      d0.shape[0] == 218624,
                  "ds41_ag8_b32 opd_shape(i32) input");
            check(k->opd_shape(ps_i32, 3, 1, &d1) == RAD_OK && d1.dtype == RAD_I32 &&
                      d1.shape[0] == 8 * 218624,
                  "ds41_ag8_b32 opd_shape(i32) output");
        }
        if (const RadKernelInfo* k = find_row("ds41_ag8_b16")) {
            bool has_b16_dts = false;
            for (int c = 0; c < k->n_constraints; ++c) {
                if (k->constraints[c].op == RAD_C_IN && k->constraints[c].key &&
                    std::strcmp(k->constraints[c].key, "dtype") == 0 &&
                    std::strstr(k->constraints[c].sval, "bf16") &&
                    std::strstr(k->constraints[c].sval, "f16") &&
                    std::strstr(k->constraints[c].sval, "i16") &&
                    std::strstr(k->constraints[c].sval, "u16"))
                    has_b16_dts = true;
            }
            check(has_b16_dts, "ds41_ag8_b16 constraint includes bf16, f16, i16, u16");
        }

        /* 8. > 256K (512K / 1M) sparse indexer opd_shape and scratch size checks. */
        if (const RadKernelInfo* k = find_row("ds41_index_score_fp8_fast")) {
            const int64_t W = 1048577;
            const int64_t blk = 64;
            const int64_t exp_kw = ((W + blk - 1) / blk + 31) / 32;
            RadParam ps[] = {
                RAD_INT("M", 48), RAD_INT("heads", 32), RAD_INT("dim", 128), RAD_INT("ratio", 1),
                RAD_INT("width", W), RAD_F64("wscale", 0.01), RAD_STR("dtype", "bf16"),
                RAD_STR("key_format", "e4m3_ue8m0_32"), RAD_INT("block", blk),
            };
            RadOpdDesc d_sc{}, d_keep{};
            check(k->opd_shape(ps, 9, 6, &d_sc) == RAD_OK && d_sc.dtype == RAD_F32 &&
                      d_sc.shape[0] == 48 && d_sc.shape[1] == W,
                  "ds41_index_score_fp8_fast opd_shape(1M) score");
            check(k->opd_shape(ps, 9, 7, &d_keep) == RAD_OK && d_keep.dtype == RAD_I32 &&
                      d_keep.shape[0] == 48 && d_keep.shape[1] == exp_kw,
                  "ds41_index_score_fp8_fast opd_shape(1M) keep");
            bool has_block_param = false, has_keep_opd = false;
            if (sc_fn && sa_fn) {
                for (int si = 0; si < sc_fn(); ++si) {
                    const RadOpSchema* s = sa_fn(si);
                    if (!s || std::strcmp(s->op, "index_score") != 0) continue;
                    for (int pi = 0; pi < s->n_params; ++pi)
                        if (std::strcmp(s->params[pi].key, "block") == 0 &&
                            s->params[pi].type == RAD_P_INT && s->params[pi].required == 0)
                            has_block_param = true;
                    for (int oi = 0; oi < s->n_operands; ++oi)
                        if (std::strcmp(s->operands[oi].name, "keep") == 0 &&
                            s->operands[oi].role == RAD_OPD_IN && s->operands[oi].optional == 1)
                            has_keep_opd = true;
                }
            }
            check(has_block_param && has_keep_opd,
                  "index_score schema exposes ABI 54 optional block param and keep operand");
        }
        if (const RadKernelInfo* k = find_row("ds41_index_topk_512_fast")) {
            const int64_t W = 1048577;
            const int64_t blk = 64;
            const int64_t exp_kw = ((W + blk - 1) / blk + 31) / 32;
            const int64_t exp_nch = (W + 8192 - 1) / 8192;
            const int64_t exp_sb = 48 * exp_nch * 512 * 8 + 48 * exp_nch * 4;
            RadParam ps[] = {
                RAD_INT("M", 48), RAD_INT("width", W), RAD_INT("topk", 512),
                RAD_INT("ratio", 1), RAD_INT("block", blk),
            };
            RadArgs a{}; a.p = ps; a.n_p = 5;
            RadOpdDesc d_keep{}, d_sel{};
            check(k->opd_shape(ps, 5, 1, &d_keep) == RAD_OK && d_keep.dtype == RAD_I32 &&
                      d_keep.shape[0] == 48 && d_keep.shape[1] == exp_kw,
                  "ds41_index_topk_512_fast opd_shape(1M) keep");
            check(k->opd_shape(ps, 5, 3, &d_sel) == RAD_OK && d_sel.dtype == RAD_I32 &&
                      d_sel.shape[0] == 48 && d_sel.shape[1] == 512,
                  "ds41_index_topk_512_fast opd_shape(1M) sel");
            check(k->scratch(&a) == exp_sb, "ds41_index_topk_512_fast scratch(1M)");
        }
    }

    if (kfd_fn) {
        char tmpl1[] = "/tmp/r4d_ds41_kfd_ok_XXXXXX";
        char* d1 = mkdtemp(tmpl1);
        check(d1 != nullptr, "mkdtemp ok");
        if (d1) {
            write_props(d1, "1", "gfx_target_version 120001\n");
            check(kfd_fn(d1) == RAD_OK, "gfx1201 topology accepted");
            cleanup_dir(d1, "1");
        }
        char tmpl2[] = "/tmp/r4d_ds41_kfd_no_XXXXXX";
        char* d2 = mkdtemp(tmpl2);
        check(d2 != nullptr, "mkdtemp no");
        if (d2) {
            write_props(d2, "1", "gfx_target_version 110000\n");
            check(kfd_fn(d2) == RAD_E_UNSUPPORTED, "gfx1100 topology refused");
            cleanup_dir(d2, "1");
        }
        check(kfd_fn("/tmp/r4d_ds41_nonexistent_kfd_dir") == RAD_OK,
              "missing KFD root allowed on host");
    }

    dlclose(h);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_deepseek41.so\n", argv[0]);
        return 2;
    }
    test_claims(argv[1]);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_deepseek41_claim_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_deepseek41_claim_test: PASS (10 schemas, 21 kernels, ABI %u)\n",
                RAD_ABI_VERSION);
    return 0;
}
