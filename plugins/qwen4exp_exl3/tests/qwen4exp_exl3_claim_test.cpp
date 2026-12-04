/* qwen4exp_exl3_claim_test.cpp -- verify ABI 47 claim exports for qwen4exp_exl3.so and
 * qwen4moe_exl3.so via dlopen. */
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

void claims(const std::string& so, const char* want_name, const char* want_id,
            const char* want_quant) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto inf_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto id_fn  = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_id"));
    const auto q_fn   = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_quant"));
    const auto imp_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_serves_imports"));
    const auto mi_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const auto probe_fn = reinterpret_cast<int (*)(const RadModelMeta*, RadArchProbe*)>(
        dlsym(h, "rad_arch_probe"));

    const char* id    = id_fn ? id_fn() : nullptr;
    const char* quant = q_fn  ? q_fn()  : nullptr;
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 47");
    check(info != nullptr && info->name != nullptr && std::string(info->name) == want_name,
          "rad_plugin_info->name");
    check(id != nullptr && std::string(id) == want_id, "rad_arch_id");
    check(quant != nullptr && std::string(quant) == want_quant, "rad_arch_quant");
    check(imp_fn != nullptr && imp_fn() == 0, "rad_arch_serves_imports == 0");
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(dlsym(h, "rad_arch_pass_key") != nullptr, "rad_arch_pass_key");
    check(probe_fn != nullptr, "rad_arch_probe");

    if (probe_fn) {
        RadModelMeta meta{};
        meta.arch_id = want_id;
        meta.quant   = want_quant;
        RadArchProbe p{};
        check(probe_fn(&meta, &p) == RAD_OK, "probe(bare) == RAD_OK");
        check(p.shape_probe_ok == 1, "probe: shape_probe_ok == 1");
        check(p.chain_pays == RAD_CHAIN_ALWAYS, "probe: chain_pays == RAD_CHAIN_ALWAYS");
        check(p.control_vector_ok == 1, "probe: control_vector_ok == 1");
        check(p.ckpt_snap_ok == 1, "probe: ckpt_snap_ok == 1");
        check(p.draft_depth == 0, "probe(bare): draft_depth == 0");

        const char* mk[] = { "mtp_num_hidden_layers" };
        const char* mv[] = { "1" };
        meta.n_kv = 1;
        meta.kv_key = mk;
        meta.kv_val = mv;
        RadArchProbe pm{};
        check(probe_fn(&meta, &pm) == RAD_OK && pm.draft_depth == 3,
              "probe(mtp): draft_depth == 3");

        const char* dk[] = { "draft.architectures", "draft.dflash_config.block_size" };
        const char* dv[] = { "DFlash2DraftModel", "8" };
        meta.n_kv = 2;
        meta.kv_key = dk;
        meta.kv_val = dv;
        RadArchProbe pd{};
        check(probe_fn(&meta, &pd) == RAD_OK && pd.draft_depth == 7 && pd.draft_depth_fixed == 1,
              "probe(dflash2): draft_depth == 7, fixed");
    }
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s qwen4exp_exl3.so qwen4moe_exl3.so qwen4_exl3.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "qwen4exp_exl3", "qwen4exp", "exl3");
    claims(argv[2], "qwen4moe_exl3", "qwen4moe", "exl3");
    claims(argv[3], "qwen4_exl3",    "qwen4",    "exl3");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
