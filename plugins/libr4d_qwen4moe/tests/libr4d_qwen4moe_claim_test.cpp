// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* libr4d_qwen4moe_claim_test.cpp -- verify ABI 53 kernel plugin exports for libr4d_qwen4moe.so. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn  = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn  = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn  = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto sc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto sa_fn   = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn   = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto chn_fn  = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto conc_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto coll_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_qwen4moe") == 0, "name == libr4d_qwen4moe");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn != nullptr && sc_fn() == 19, "rad_kernel_schema_count == 19");
    if (sc_fn && sa_fn) {
        for (int i = 0; i < sc_fn(); ++i) {
            const RadOpSchema* s = sa_fn(i);
            check(s != nullptr && s->op != nullptr, "schema valid");
            if (!s || !s->op) continue;
            check(std::strcmp(s->op, "hc_enter") != 0 &&
                  std::strcmp(s->op, "hc_write") != 0 &&
                  std::strcmp(s->op, "hc_read") != 0 &&
                  std::strcmp(s->op, "hc_write_read") != 0 &&
                  std::strcmp(s->op, "ple_gate") != 0 &&
                  std::strcmp(s->op, "add") != 0 &&
                  std::strcmp(s->op, "gather_rows") != 0 &&
                  std::strcmp(s->op, "qsa_work_bkey_tail") != 0 &&
                  std::strcmp(s->op, "dflash_conv_had_quant_i8g") != 0 &&
                  std::strcmp(s->op, "dflash_conv_add_rmsnorm") != 0 &&
                  std::strcmp(s->op, "router_topk") != 0 &&
                  std::strcmp(s->op, "router_topk_scatter") != 0 &&
                  std::strcmp(s->op, "router_gemm_topk_scatter") != 0,
                  "no stock v2.13.0 op shadowed");
        }
    }
    check(kc_fn != nullptr && kc_fn() == 23, "rad_kernel_count == 23");

    bool saw_qsa = false;
    bool saw_gw = false, saw_gwr = false, saw_ar_wr = false, saw_ar_gwr = false;
    bool saw_rt = false, saw_rts = false, saw_rgts = false;
    bool saw_hce_f = false, saw_hcw_f = false, saw_hcr_f = false, saw_hcwr_f = false;
    bool saw_gwf = false, saw_gwrf = false, saw_ar_wrf = false, saw_ar_gwrf = false;
    bool saw_ple_f = false, saw_add_f = false, saw_gr_f = false;

    if (ka_fn && kc_fn && chn_fn && conc_fn && coll_fn) {
        const int n = kc_fn();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k != nullptr && k->name != nullptr && k->launch != nullptr &&
                  k->opd_shape != nullptr, "kernel row valid with launch and opd_shape");
            if (!k || !k->name) continue;
            check(chn_fn(i) == 2, "rad_kernel_chain == 2 for every row");
            const bool is_ar    = (std::strncmp(k->name, "ar_", 3) == 0);
            const bool is_gwr   = (std::strncmp(k->name, "gather_hc_write_read", 20) == 0);
            const bool is_rgts  = (std::strcmp(k->name, "router_gemm_topk_scatter_f32") == 0);
            const bool is_hcr_f = (std::strcmp(k->name, "hc_read_f32") == 0) ||
                                  (std::strcmp(k->name, "hc_write_read_f32") == 0);
            check(coll_fn(i) == (is_ar ? 1 : 0), "rad_kernel_collective matches ar_ prefix");
            check(conc_fn(i) == ((is_ar || is_gwr || is_rgts || is_hcr_f) ? 0 : 1),
                  "rad_kernel_concurrent matches stateless rows");
            if (is_ar || is_rgts)
                check(k->init != nullptr && k->fini != nullptr, "stateful row has init and fini");

            if (std::strcmp(k->name, "qsa_score_bf16_h16") == 0) {
                saw_qsa = true;
                check(k->priority > 50, "qsa_score_bf16_h16 priority outranks stock R4D_PRIO_ONLY (50)");
            }
            if (std::strcmp(k->name, "gather_hc_write_bf16") == 0) saw_gw = true;
            if (std::strcmp(k->name, "gather_hc_write_read_bf16") == 0) {
                saw_gwr = true;
                check(k->scratch != nullptr, "gather_hc_write_read_bf16 has scratch hook");
                if (k->scratch) {
                    RadParam ps[] = {
                        RAD_RANGE("M", 1, 64), RAD_INT("n", 2048),
                        RAD_INT("hc", 4), RAD_INT("lowrank", 320),
                    };
                    RadArgs a{ nullptr, 0, ps, 4, nullptr, 0 };
                    const int64_t sb = k->scratch(&a);
                    check(sb >= 64LL * 8192LL * 2LL + 64LL * 320LL * 2LL,
                          "gather_hc_write_read_bf16 scratch covers M=64 n=2048 hc=4 lowrank=320");
                }
            }
            if (std::strcmp(k->name, "ar_hc_write_read_bf16") == 0) saw_ar_wr = true;
            if (std::strcmp(k->name, "ar_gather_hc_write_read_bf16") == 0) saw_ar_gwr = true;
            if (std::strcmp(k->name, "router_topk_f32") == 0) saw_rt = true;
            if (std::strcmp(k->name, "router_topk_scatter_f32") == 0) saw_rts = true;
            if (std::strcmp(k->name, "router_gemm_topk_scatter_f32") == 0) saw_rgts = true;
            if (std::strcmp(k->name, "hc_enter_f32") == 0) saw_hce_f = true;
            if (std::strcmp(k->name, "hc_write_f32") == 0) saw_hcw_f = true;
            if (std::strcmp(k->name, "hc_read_f32") == 0) {
                saw_hcr_f = true;
                check(k->scratch != nullptr, "hc_read_f32 has scratch hook");
                if (k->scratch) {
                    RadParam ps[] = {
                        RAD_RANGE("M", 1, 2048), RAD_INT("n", 2048),
                        RAD_INT("hc", 4), RAD_INT("lowrank", 320),
                    };
                    RadArgs a{ nullptr, 0, ps, 4, nullptr, 0 };
                    const int64_t sb = k->scratch(&a);
                    check(sb >= 2048LL * 320LL * 4LL + 8LL * 8192LL * 4LL,
                          "hc_read_f32 scratch covers M=2048 n=2048 hc=4 lowrank=320");
                }
            }
            if (std::strcmp(k->name, "hc_write_read_f32") == 0) saw_hcwr_f = true;
            if (std::strcmp(k->name, "gather_hc_write_f32") == 0) saw_gwf = true;
            if (std::strcmp(k->name, "gather_hc_write_read_f32") == 0) saw_gwrf = true;
            if (std::strcmp(k->name, "ar_hc_write_read_f32") == 0) saw_ar_wrf = true;
            if (std::strcmp(k->name, "ar_gather_hc_write_read_f32") == 0) saw_ar_gwrf = true;
            if (std::strcmp(k->name, "ple_gate_f32") == 0) saw_ple_f = true;
            if (std::strcmp(k->name, "add_f32_bf16") == 0) saw_add_f = true;
            if (std::strcmp(k->name, "gather_rows_f32") == 0) saw_gr_f = true;
        }
    }
    check(saw_qsa, "saw qsa_score_bf16_h16");
    check(saw_gw, "saw gather_hc_write_bf16");
    check(saw_gwr, "saw gather_hc_write_read_bf16");
    check(saw_ar_wr, "saw ar_hc_write_read_bf16");
    check(saw_ar_gwr, "saw ar_gather_hc_write_read_bf16");
    check(saw_rt, "saw router_topk_f32");
    check(saw_rts, "saw router_topk_scatter_f32");
    check(saw_rgts, "saw router_gemm_topk_scatter_f32");
    check(saw_hce_f, "saw hc_enter_f32");
    check(saw_hcw_f, "saw hc_write_f32");
    check(saw_hcr_f, "saw hc_read_f32");
    check(saw_hcwr_f, "saw hc_write_read_f32");
    check(saw_gwf, "saw gather_hc_write_f32");
    check(saw_gwrf, "saw gather_hc_write_read_f32");
    check(saw_ar_wrf, "saw ar_hc_write_read_f32");
    check(saw_ar_gwrf, "saw ar_gather_hc_write_read_f32");
    check(saw_ple_f, "saw ple_gate_f32");
    check(saw_add_f, "saw add_f32_bf16");
    check(saw_gr_f, "saw gather_rows_f32");
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s libr4d_qwen4moe.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
