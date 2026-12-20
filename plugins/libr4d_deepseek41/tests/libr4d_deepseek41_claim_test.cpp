// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_deepseek41_claim_test.cpp -- verify ABI 52 kernel plugin exports, schemas, rows, and KFD gate. */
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
    check(sc_fn && sc_fn() == 13, "rad_kernel_schema_count == 13");
    check(kc_fn && kc_fn() == 25, "rad_kernel_count == 25");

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
        check(saw_moe_nzt, "moe_gemm_q schema includes ABI 52 no_zero_tail");
        check(sa_fn(-1) == nullptr && sa_fn(sc_fn()) == nullptr, "schema out-of-range nullptr");
    }

    if (kc_fn && ka_fn && chn_fn && conc_fn && coll_fn) {
        bool saw_pair = false, saw_mxfp4 = false, saw_topk = false, saw_walk = false;
        for (int i = 0; i < kc_fn(); ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k && k->name && k->op && k->launch && k->opd_shape, "kernel info complete");
            if (!k) continue;
            check(k->domain == RAD_DOMAIN_DEVICE, "domain == RAD_DOMAIN_DEVICE");
            check(k->priority >= 240, "priority >= 240");
            /* Verify no C_IN constraint uses comma separators (ABI 52 requires space separators),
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
            const bool is_prefill_only = (i >= 23);
            check(coll_fn(i) == (is_coll ? 2 : 0),
                  "rad_kernel_collective contract matches (ABI 52 early link-gate release)");
            check(conc_fn(i) == (is_coll ? 0 : 1), "rad_kernel_concurrent contract matches");
            check(chn_fn(i) == (is_prefill_only ? 0 : 2),
                  "rad_kernel_chain == 2 for decode/verify/collectives and 0 for prefill-only");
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
            if (std::strcmp(k->name, "ds41_dspark_walk_step_chained") == 0) {
                saw_walk = true;
                bool found_f32 = false;
                for (int c = 0; c < k->n_constraints; ++c) {
                    if (k->constraints[c].op == RAD_C_IN &&
                        std::strcmp(k->constraints[c].key, "dtype") == 0 &&
                        std::strcmp(k->constraints[c].sval, "f32") == 0) {
                        found_f32 = true;
                    }
                }
                check(found_f32, "dspark_walk_step dtype constraint is f32");
            }
        }
        check(saw_pair && saw_mxfp4 && saw_topk && saw_walk, "expected flagship rows present");
        check(ka_fn(-1) == nullptr && ka_fn(kc_fn()) == nullptr, "kernel out-of-range nullptr");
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
    std::printf("libr4d_deepseek41_claim_test: PASS (13 schemas, 25 kernels, ABI %u)\n",
                RAD_ABI_VERSION);
    return 0;
}
