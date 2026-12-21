// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* deepseek41_ktq_claim_test.cpp -- verify ABI 52 claim exports, probe, and chat format for deepseek41_ktq.so via dlopen. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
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

void check_probe(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    check(probe_fn != nullptr, "rad_arch_probe");
    if (!probe_fn) return;

    RadModelMeta base{};
    base.arch_id = "deepseek41";
    base.quant = "ktq";
    base.n_layers = 40;
    base.n_embd = 5120;
    base.n_vocab = 129280;

    RadArchProbe p_null{};
    check(probe_fn(nullptr, &p_null) == RAD_E_INVAL && probe_fn(&base, nullptr) == RAD_E_INVAL,
          "rad_arch_probe rejects nullptr");

    RadArchProbe p_text{};
    check(probe_fn(&base, &p_text) == RAD_OK && p_text.shape_probe_ok == 1 &&
          p_text.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe text-only succeeds with chain_pays=RAD_CHAIN_ALWAYS");
}

void verify_so(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto info_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(dlsym(h, "rad_arch_claims"));
    const auto chat_fn = reinterpret_cast<const RadChatFormat* (*)()>(dlsym(h, "rad_arch_chat_format"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(info_fn != nullptr, "rad_plugin_info");
    if (info_fn) {
        const RadPluginInfo* info = info_fn();
        check(info != nullptr && info->kind == RAD_PLUGIN_ARCH && info->name &&
              std::string(info->name) == "deepseek41_ktq",
              "rad_plugin_info matches deepseek41_ktq arch");
    }
    check(claims_fn != nullptr, "rad_arch_claims");
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == "deepseek41" &&
                  cl[0].quant && std::string(cl[0].quant) == "ktq" &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (deepseek41, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == "deepseek41" &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (deepseek41, exl3, NO_IMPORTS)");
        }
    }
    check(chat_fn != nullptr && chat_fn() != nullptr, "rad_arch_chat_format");
    const auto multi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    check(multi_fn != nullptr && multi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check_probe(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s deepseek41_ktq.so\n", argv[0]);
        return 2;
    }
    verify_so(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
