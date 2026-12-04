/* qwen35_exl3_claim_test.cpp -- verify ABI 47 multi-claim exports for qwen35_exl3.so via dlopen. */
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

void probe_arch(int (*probe_fn)(const RadModelMeta*, RadArchProbe*),
                const char* arch_id, bool is_moe) {
    RadModelMeta meta{};
    meta.arch_id = arch_id;
    meta.quant   = "exl3";
    RadArchProbe p{};
    check(probe_fn(&meta, &p) == RAD_OK, "probe(bare) == RAD_OK");
    check(p.shape_probe_ok == 1, "probe: shape_probe_ok == 1");
    check(p.chain_pays == RAD_CHAIN_ALWAYS, "probe: chain_pays == RAD_CHAIN_ALWAYS");
    check(p.state_f16_ok == 1, "probe: state_f16_ok == 1");
    check(p.control_vector_ok == 1, "probe: control_vector_ok == 1");
    check(p.kv_stream_ok == 0, "probe: kv_stream_ok == 0");
    check(p.draft_depth == 0 && p.draft_depth_fixed == 0 && p.tree_pays == 0,
          "probe(bare): no drafter");

    const char* mk[] = { "mtp_num_hidden_layers" };
    const char* mv[] = { "1" };
    meta.n_kv = 1; meta.kv_key = mk; meta.kv_val = mv;
    RadArchProbe pm{};
    check(probe_fn(&meta, &pm) == RAD_OK && pm.draft_depth == 3 && pm.draft_depth_fixed == 0,
          "probe(mtp): draft_depth == 3");

    const char* d2k[] = { "draft.architectures", "draft.dflash_config.block_size" };
    const char* d2v[] = { "DFlash2DraftModel", "8" };
    meta.n_kv = 2; meta.kv_key = d2k; meta.kv_val = d2v;
    RadArchProbe pd2{};
    check(probe_fn(&meta, &pd2) == RAD_OK && pd2.draft_depth == 7 &&
          pd2.draft_depth_fixed == 1 && pd2.tree_pays == (is_moe ? 0 : 1),
          "probe(dflash2): draft_depth == 7, fixed, tree_pays");

    const char* d1k[] = { "draft.architectures", "draft.block_size" };
    const char* d1v[] = { "DFlashDraftModel", "16" };
    meta.n_kv = 2; meta.kv_key = d1k; meta.kv_val = d1v;
    RadArchProbe pd1{};
    check(probe_fn(&meta, &pd1) == RAD_OK && pd1.draft_depth == 15 &&
          pd1.draft_depth_fixed == 1,
          "probe(dflash1): draft_depth == 15, fixed");
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s qwen35_exl3.so\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", argv[1], dlerror());
        return 2;
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto inf_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(
        dlsym(h, "rad_arch_claims"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const auto probe_fn = reinterpret_cast<int (*)(const RadModelMeta*, RadArchProbe*)>(
        dlsym(h, "rad_arch_probe"));

    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 47");
    check(dlsym(h, "rad_plugin_abi_layout") != nullptr, "rad_plugin_abi_layout");
    check(info != nullptr && info->name != nullptr && std::string(info->name) == "qwen35_exl3",
          "rad_plugin_info->name == qwen35_exl3");
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(claims_fn != nullptr, "rad_arch_claims");

    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == "qwen35" &&
                  cl[0].quant && std::string(cl[0].quant) == "exl3" &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (qwen35, exl3, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == "qwen35moe" &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (qwen35moe, exl3, NO_IMPORTS)");
        }
    }

    check(probe_fn != nullptr, "rad_arch_probe");
    if (probe_fn) {
        probe_arch(probe_fn, "qwen35", false);
        probe_arch(probe_fn, "qwen35moe", true);
        RadModelMeta bad{};
        bad.arch_id = "unknown_arch";
        bad.quant   = "exl3";
        RadArchProbe pb{};
        check(probe_fn(&bad, &pb) == RAD_E_UNSUPPORTED, "probe(unknown) == RAD_E_UNSUPPORTED");
    }

    dlclose(h);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
