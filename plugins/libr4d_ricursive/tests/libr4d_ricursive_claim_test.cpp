// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode, keptn42, and the radiance contributors
/* libr4d_ricursive_claim_test.cpp -- verify ABI 48 kernel plugin exports for libr4d_ricursive.so via dlopen. */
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
    const auto sa_fn  = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn  = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto con_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto chn_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto col_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches host");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "rad_plugin_info kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_ricursive") == 0, "rad_plugin_info name == libr4d_ricursive");
    check(opn_fn != nullptr, "rad_plugin_open present");
    if (opn_fn) {
        const int rc = opn_fn();
        check(rc == RAD_OK || rc == RAD_E_UNSUPPORTED, "rad_plugin_open returns RAD_OK or RAD_E_UNSUPPORTED");
    }
    check(sc_fn != nullptr && sc_fn() == 8, "rad_kernel_schema_count == 8");
    check(sa_fn != nullptr && sa_fn(0) != nullptr && sa_fn(7) != nullptr && sa_fn(8) == nullptr,
          "rad_kernel_schema_at bounds");
    check(kc_fn != nullptr && kc_fn() == 10, "rad_kernel_count == 10");
    if (ka_fn && kc_fn && kc_fn() == 10) {
        struct WantRow {
            const char* name;
            const char* op;
            bool has_scratch;
            bool has_shape;
        };
        const WantRow want[10] = {
            { "attn_window_h128_gqa10_bf16kv",        "attn_paged",                true,  true  },
            { "attn_window_h128_gqa10_i8kv",          "attn_paged",                true,  true  },
            { "attn_qrow_h128_gqa10_bf16kv",          "attn_paged_qrow",           true,  false },
            { "attn_qrow_h128_gqa10_i8kv",            "attn_paged_qrow",           true,  false },
            { "dflash_conv_t4_g16_bf16",              "dflash_conv",               false, true  },
            { "valres_lerp_bf16",                     "valres_lerp",               false, true  },
            { "swiglu_clamped_bf16",                  "swiglu_clamped",            false, true  },
            { "dflash_conv_had_quant_i8g_t4_g16_bf16","dflash_conv_had_quant_i8g", false, true  },
            { "dflash_conv_add_rmsnorm_t4_g16_bf16",  "dflash_conv_add_rmsnorm",   false, true  },
            { "dflash_conv_quant_fp8_t4_g16_bf16",    "dflash_conv_quant_fp8",     false, true  },
        };
        for (int i = 0; i < 10; ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k != nullptr && k->name != nullptr && k->op != nullptr &&
                  std::strcmp(k->name, want[i].name) == 0 &&
                  std::strcmp(k->op, want[i].op) == 0 &&
                  k->launch != nullptr,
                  "kernel row name, op, and launch present");
            check(k != nullptr && ((k->scratch != nullptr) == want[i].has_scratch),
                  "kernel row scratch presence");
            check(k != nullptr && ((k->opd_shape != nullptr) == want[i].has_shape),
                  "kernel row opd_shape presence");
            if (k && want[i].has_scratch && k->scratch) {
                check(k->scratch(nullptr) == 4056064LL, "h128_gqa10 scratch == 4056064");
            }
            check(con_fn != nullptr && con_fn(i) == 1, "rad_kernel_concurrent row == 1");
            check(chn_fn != nullptr && chn_fn(i) == 2, "rad_kernel_chain row == 2");
            check(col_fn != nullptr && col_fn(i) == 0, "rad_kernel_collective row == 0");
        }
    }
    check(con_fn != nullptr && con_fn(-1) == 0 && con_fn(10) == 0, "rad_kernel_concurrent bounds");
    check(chn_fn != nullptr && chn_fn(-1) == 0 && chn_fn(10) == 0, "rad_kernel_chain bounds");
    check(col_fn != nullptr && col_fn(0) == 0, "rad_kernel_collective == 0");
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s libr4d_ricursive.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
