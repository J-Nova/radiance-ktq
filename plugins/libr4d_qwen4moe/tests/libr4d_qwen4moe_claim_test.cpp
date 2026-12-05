// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_qwen4moe_claim_test.cpp -- verify ABI 48 kernel plugin exports for libr4d_qwen4moe.so. */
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

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 48");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_qwen4moe") == 0, "name == libr4d_qwen4moe");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn != nullptr && sc_fn() == 11, "rad_kernel_schema_count == 11");
    if (sc_fn && sa_fn) {
        bool saw_hwr_schema = false;
        for (int i = 0; i < sc_fn(); ++i) {
            const RadOpSchema* s = sa_fn(i);
            if (!s || !s->op || std::strcmp(s->op, "hc_write_read") != 0) continue;
            saw_hwr_schema = true;
            check(s->n_params == 11 && s->n_operands == 12,
                  "hc_write_read schema matches v2.6.0 (11 params, 12 operands)");
            check(s->n_operands == 12 &&
                  std::strcmp(s->operands[0].name, "h") == 0 &&
                  std::strcmp(s->operands[5].name, "x") == 0 &&
                  std::strcmp(s->operands[11].name, "inj_prev") == 0,
                  "hc_write_read operands match kRadSo_295 order");
        }
        check(saw_hwr_schema, "hc_write_read schema exported");
    }
    check(kc_fn != nullptr && kc_fn() == 13, "rad_kernel_count == 13");

    bool saw_qsa = false, saw_dfcq = false, saw_dfcan = false, saw_qbt = false;
    bool saw_hcw = false, saw_hcr = false, saw_wr = false;
    bool saw_gw = false, saw_gwr = false, saw_ar_wr = false, saw_ar_gwr = false;

    if (ka_fn && kc_fn && chn_fn && conc_fn && coll_fn) {
        const int n = kc_fn();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k != nullptr && k->name != nullptr && k->launch != nullptr &&
                  k->opd_shape != nullptr, "kernel row valid with launch and opd_shape");
            if (!k || !k->name) continue;
            check(chn_fn(i) == 2, "rad_kernel_chain == 2 for every row");
            const bool is_ar = (std::strncmp(k->name, "ar_", 3) == 0);
            check(coll_fn(i) == (is_ar ? 1 : 0), "rad_kernel_collective matches ar_ prefix");
            check(conc_fn(i) == (is_ar ? 0 : 1), "rad_kernel_concurrent matches stateless rows");
            if (is_ar) check(k->init != nullptr && k->fini != nullptr, "AR row has init and fini");

            if (std::strcmp(k->name, "qsa_score_bf16_h16") == 0) saw_qsa = true;
            if (std::strcmp(k->name, "dflash_conv_had_quant_i8g_bf16") == 0) saw_dfcq = true;
            if (std::strcmp(k->name, "dflash_conv_add_rmsnorm_bf16") == 0) saw_dfcan = true;
            if (std::strcmp(k->name, "qsa_work_bkey_tail_bf16") == 0) saw_qbt = true;
            if (std::strcmp(k->name, "hc_write_bf16_chain") == 0) {
                saw_hcw = true;
                check(k->priority == 60, "hc_write_bf16_chain priority == 60");
            }
            if (std::strcmp(k->name, "hc_read_bf16_chain") == 0) {
                saw_hcr = true;
                check(k->priority == 60, "hc_read_bf16_chain priority == 60");
                check(k->scratch != nullptr, "hc_read_bf16_chain has scratch hook");
                if (k->scratch) {
                    RadParam ps[] = {
                        RAD_RANGE("M", 1, 64), RAD_INT("n", 2048),
                        RAD_INT("hc", 4), RAD_INT("lowrank", 320),
                    };
                    RadArgs a{ nullptr, 0, ps, 4, nullptr, 0 };
                    const int64_t sb = k->scratch(&a);
                    check(sb >= 64LL * 8192LL * 2LL + 64LL * 320LL * 2LL,
                          "hc_read_bf16_chain scratch covers M=64 n=2048 hc=4 lowrank=320");
                }
            }
            if (std::strcmp(k->name, "hc_write_read_bf16") == 0) {
                saw_wr = true;
                check(k->scratch != nullptr, "hc_write_read_bf16 has scratch hook");
            }
            if (std::strcmp(k->name, "gather_hc_write_bf16") == 0) saw_gw = true;
            if (std::strcmp(k->name, "gather_hc_write_read_bf16") == 0) {
                saw_gwr = true;
                check(k->scratch != nullptr, "gather_hc_write_read_bf16 has scratch hook");
            }
            if (std::strcmp(k->name, "ar_hc_write_read_bf16") == 0) saw_ar_wr = true;
            if (std::strcmp(k->name, "ar_gather_hc_write_read_bf16") == 0) saw_ar_gwr = true;
        }
    }
    check(saw_qsa, "saw qsa_score_bf16_h16");
    check(saw_dfcq, "saw dflash_conv_had_quant_i8g_bf16");
    check(saw_dfcan, "saw dflash_conv_add_rmsnorm_bf16");
    check(saw_qbt, "saw qsa_work_bkey_tail_bf16");
    check(saw_hcw, "saw hc_write_bf16_chain");
    check(saw_hcr, "saw hc_read_bf16_chain");
    check(saw_wr, "saw hc_write_read_bf16");
    check(saw_gw, "saw gather_hc_write_bf16");
    check(saw_gwr, "saw gather_hc_write_read_bf16");
    check(saw_ar_wr, "saw ar_hc_write_read_bf16");
    check(saw_ar_gwr, "saw ar_gather_hc_write_read_bf16");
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
