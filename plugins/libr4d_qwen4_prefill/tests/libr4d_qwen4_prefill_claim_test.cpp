// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_qwen4_prefill_claim_test.cpp -- verify ABI 52 exports for libr4d_qwen4_prefill.so. */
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
          std::strcmp(info->name, "libr4d_qwen4_prefill") == 0, "name == libr4d_qwen4_prefill");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn != nullptr && sc_fn() == 1, "rad_kernel_schema_count == 1");
    check(kc_fn != nullptr && kc_fn() == 2, "rad_kernel_count == 2");

    bool saw_gqa8 = false;
    bool saw_gqa4 = false;
    if (ka_fn && kc_fn && chn_fn && conc_fn && coll_fn) {
        for (int i = 0; i < kc_fn(); ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k != nullptr && k->name != nullptr && k->launch != nullptr &&
                  k->scratch != nullptr && k->opd_shape != nullptr && k->replaces != nullptr,
                  "kernel row valid with launch, scratch, opd_shape, replaces");
            if (!k || !k->name) continue;
            check(chn_fn(i) == 2, "rad_kernel_chain == 2");
            check(conc_fn(i) == 1, "rad_kernel_concurrent == 1");
            check(coll_fn(i) == 0, "rad_kernel_collective == 0");
            check(k->priority == 250, "priority == 250");
            if (std::strcmp(k->name, "attn_qsa_pair_ghq_h256_gqa8_bs4_i8") == 0) {
                saw_gqa8 = true;
                RadParam ps[] = {
                    RAD_INT("n_head", 16), RAD_INT("gqa", 8),
                    RAD_INT("max_seqs", 8192), RAD_INT("max_ctx", 40960),
                };
                RadArgs a{ nullptr, 0, ps, 4, nullptr, 0 };
                const int64_t sb = k->scratch(&a);
                check(sb > 0 && sb <= 18LL * 1024LL * 1024LL,
                      "gqa8 scratch bounded to <= 18 MiB even at max_seqs=8192");

                /* TP2 single-seq (n_head=8, gqa=8, max_seqs=1) uses 128 splits and matches
                 * max_seqs=8 scratch ceiling (+0 B TP2 scratch at 128 * 8 * 1032 = 1,056,768 B). */
                RadParam tp2_s1[] = {
                    RAD_INT("n_head", 8), RAD_INT("gqa", 8),
                    RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 40960),
                };
                RadParam tp2_s8[] = {
                    RAD_INT("n_head", 8), RAD_INT("gqa", 8),
                    RAD_INT("max_seqs", 8), RAD_INT("max_ctx", 40960),
                };
                RadArgs a_s1{ nullptr, 0, tp2_s1, 4, nullptr, 0 };
                RadArgs a_s8{ nullptr, 0, tp2_s8, 4, nullptr, 0 };
                check(k->scratch(&a_s1) == 128LL * 8LL * (256LL * 4LL + 8LL) &&
                      k->scratch(&a_s1) == k->scratch(&a_s8),
                      "TP2 gqa8 kMaxSplits=128 saturates 128 splits at +0 B TP2 scratch");
            }
            if (std::strcmp(k->name, "attn_qsa_quad_ghq_h256_gqa4_bs4_i8") == 0) {
                saw_gqa4 = true;
                RadParam ps[] = {
                    RAD_INT("n_head", 4), RAD_INT("gqa", 4),
                    RAD_INT("max_seqs", 8192), RAD_INT("max_ctx", 40960),
                };
                RadArgs a{ nullptr, 0, ps, 4, nullptr, 0 };
                const int64_t sb = k->scratch(&a);
                check(sb > 0 && sb <= 18LL * 1024LL * 1024LL,
                      "gqa4 scratch bounded to <= 18 MiB even at max_seqs=8192");
            }
        }
    }
    check(saw_gqa8, "saw attn_qsa_pair_ghq_h256_gqa8_bs4_i8");
    check(saw_gqa4, "saw attn_qsa_quad_ghq_h256_gqa4_bs4_i8");
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s libr4d_qwen4_prefill.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
