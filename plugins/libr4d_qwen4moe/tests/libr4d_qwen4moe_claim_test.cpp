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
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto sc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto kc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn  = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto chn_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 48");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_qwen4moe") == 0, "name == libr4d_qwen4moe");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn != nullptr && sc_fn() == 4, "rad_kernel_schema_count == 4");
    check(kc_fn != nullptr && kc_fn() == 4, "rad_kernel_count == 4");
    if (ka_fn && kc_fn && chn_fn && kc_fn() == 4) {
        bool seen_qsa = false, seen_dfcq = false, seen_dfcan = false, seen_qbt = false;
        for (int i = 0; i < 4; ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k != nullptr && k->name != nullptr && k->launch != nullptr &&
                  k->opd_shape != nullptr, "kernel row has valid name, launch, and opd_shape");
            check(chn_fn(i) == 2, "kernel row exports level-2 chaining");
            if (!k || !k->name) continue;
            if (std::strcmp(k->name, "qsa_score_bf16_h16") == 0) seen_qsa = true;
            if (std::strcmp(k->name, "dflash_conv_had_quant_i8g_bf16") == 0) seen_dfcq = true;
            if (std::strcmp(k->name, "dflash_conv_add_rmsnorm_bf16") == 0) seen_dfcan = true;
            if (std::strcmp(k->name, "qsa_work_bkey_tail_bf16") == 0) seen_qbt = true;
        }
        check(seen_qsa && seen_dfcq && seen_dfcan && seen_qbt,
              "all four delta kernel rows exported");
    }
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
