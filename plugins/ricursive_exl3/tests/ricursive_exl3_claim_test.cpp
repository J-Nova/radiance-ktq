/* ricursive_exl3_claim_test.cpp -- verify ABI 46 claim exports and probe contract for ricursive_exl3.so via dlopen. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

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

    RadModelMeta plain{};
    plain.arch_id = "ricursive";
    plain.name = "Ripple-65B-Preview-Test";
    plain.quant = "exl3";
    plain.n_layers = 5;
    plain.n_embd = 256;
    plain.n_head = 20;
    plain.n_head_kv = 2;
    plain.head_dim = 128;
    plain.n_ff = 512;
    plain.n_vocab = 512;
    plain.n_ctx_train = 8192;
    plain.rms_eps = 1e-6f;
    plain.rope_theta = 10000.0f;
    plain.rope_scale = 1.0f;

    RadArchProbe p_plain{};
    check(probe_fn(&plain, &p_plain) == RAD_OK &&
          p_plain.shape_probe_ok == 1 &&
          p_plain.chain_pays == RAD_CHAIN_ALWAYS &&
          p_plain.control_vector_ok == 1 &&
          p_plain.draft_depth == 0 &&
          p_plain.draft_depth_fixed == 0,
          "rad_arch_probe base trunk fields");

    const char* df_keys[] = { "draft.architectures", "draft.dflash_config.block_size" };
    const char* df_vals[] = { "DFlash2DraftModel", "16" };
    RadModelMeta df = plain;
    df.n_kv = 2;
    df.kv_key = df_keys;
    df.kv_val = df_vals;

    RadArchProbe p_df{};
    check(probe_fn(&df, &p_df) == RAD_OK &&
          p_df.shape_probe_ok == 1 &&
          p_df.chain_pays == RAD_CHAIN_ALWAYS &&
          p_df.control_vector_ok == 1 &&
          p_df.draft_depth == 15 &&
          p_df.draft_depth_fixed == 1,
          "rad_arch_probe DFlash2 fields (draft_depth=15, draft_depth_fixed=1)");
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
    const auto imp_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_serves_imports"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const char* id = id_fn ? id_fn() : nullptr;
    const char* quant = q_fn ? q_fn() : nullptr;
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 46");
    check(id != nullptr && std::string(id) == want_id, "rad_arch_id");
    check(quant != nullptr && std::string(quant) == want_quant, "rad_arch_quant");
    check(imp_fn != nullptr && imp_fn() == 0, "rad_arch_serves_imports == 0");
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_plugin_info") != nullptr, "rad_plugin_info");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(dlsym(h, "rad_arch_probe") != nullptr, "rad_arch_probe");
    const auto cf_fn = reinterpret_cast<const RadChatFormat* (*)(const RadModelMeta*)>(
        dlsym(h, "rad_arch_chat_format"));
    check(cf_fn != nullptr, "rad_arch_chat_format");
    if (cf_fn) {
        const RadChatFormat* cf = cf_fn(nullptr);
        check(cf != nullptr && cf->name != nullptr && std::string(cf->name) == "ricursive",
              "rad_arch_chat_format name");
        check(cf != nullptr && cf->reasoning_open != nullptr &&
                  std::string(cf->reasoning_open) == "<think>\n",
              "rad_arch_chat_format reasoning_open");
        check(cf != nullptr && cf->reasoning_close != nullptr &&
                  std::string(cf->reasoning_close) == "</think>\n",
              "rad_arch_chat_format reasoning_close");
    }
    check_probe(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s ricursive_exl3.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "ricursive", "exl3");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
