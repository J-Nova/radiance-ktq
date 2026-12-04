/* libr4d_qwen4moe_claim_test.cpp -- verify ABI 46 kernel plugin exports for libr4d_qwen4moe.so. */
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

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 46");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_qwen4moe") == 0, "name == libr4d_qwen4moe");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn != nullptr && sc_fn() == 2, "rad_kernel_schema_count == 2");
    check(kc_fn != nullptr && kc_fn() == 21, "rad_kernel_count == 21");
    if (ka_fn && kc_fn && chn_fn && kc_fn() == 21) {
        check(chn_fn(0) == 0, "prefill row 0 chain == 0");
        check(chn_fn(1) == 2, "decode row 1 chain == 2");
        check(chn_fn(15) == 2, "decode row 15 chain == 2");
        check(chn_fn(16) == 0, "win h128 prefill row 16 chain == 0");
        check(chn_fn(17) == 2, "win h128 decode row 17 chain == 2");
        check(chn_fn(19) == 2, "win h128 i8 decode row 19 chain == 2");
        check(chn_fn(20) == 2, "qsa_score_bf16_h16 row 20 chain == 2");
        check(ka_fn(1)->launch != nullptr && ka_fn(1)->scratch != nullptr,
              "decode row 1 launch/scratch non-null");
        check(ka_fn(19)->launch != nullptr && ka_fn(19)->scratch != nullptr &&
              std::strcmp(ka_fn(19)->name, "attn_decode_h128_gqa8_bs16_win_i8") == 0,
              "row 19 is attn_decode_h128_gqa8_bs16_win_i8 with non-null launch/scratch");
        check(ka_fn(20)->launch != nullptr &&
              std::strcmp(ka_fn(20)->name, "qsa_score_bf16_h16") == 0,
              "row 20 is qsa_score_bf16_h16 with non-null launch");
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
