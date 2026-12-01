/* hyv4flash_claim_test.cpp -- verify ABI 46 claim exports for hyv4flash.so via dlopen. */
#include <rad_abi.h>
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

void claims(const std::string& so, const char* want_id, const char* want_quant) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto id_fn = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_id"));
    const auto q_fn = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_quant"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const char* id = id_fn ? id_fn() : nullptr;
    const char* quant = q_fn ? q_fn() : nullptr;
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 46");
    check(id != nullptr && std::string(id) == want_id, "rad_arch_id");
    check(quant != nullptr && std::string(quant) == want_quant, "rad_arch_quant");
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_plugin_info") != nullptr, "rad_plugin_info");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(dlsym(h, "rad_arch_probe") != nullptr, "rad_arch_probe");
    check(dlsym(h, "rad_arch_pass_key") != nullptr, "rad_arch_pass_key");
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s hyv4flash.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "hyv4flash", "");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
