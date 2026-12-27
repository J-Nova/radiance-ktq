// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
/* ricursive_ktq_claim_test.cpp -- verify Plugin ABI claim exports and probe contract for ricursive_ktq.so via dlopen. */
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
    plain.quant = "ktq";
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
    const auto claims_fn = reinterpret_cast<const RadArchClaim* (*)(int*)>(dlsym(h, "rad_arch_claims"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const auto opt_cnt_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_option_count"));
    const auto opt_at_fn = reinterpret_cast<const RadOptionSpec* (*)(int)>(
        dlsym(h, "rad_plugin_option_at"));
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(claims_fn != nullptr, "rad_arch_claims");
    check(opt_cnt_fn != nullptr && opt_at_fn != nullptr, "ABI 53 plugin-options exports present");
    if (opt_cnt_fn && opt_at_fn) {
        check(opt_cnt_fn() == 1, "rad_plugin_option_count == 1");
        const RadOptionSpec* o0 = opt_at_fn(0);
        check(o0 != nullptr && o0->key && std::string(o0->key) == "df2-repl",
              "option 0 key == df2-repl");
        check(o0 != nullptr && o0->type == RAD_OPT_ENUM, "df2-repl type == RAD_OPT_ENUM");
        check(o0 != nullptr && o0->deflt && std::string(o0->deflt) == "auto",
              "df2-repl default == auto");
        check(o0 != nullptr && o0->n_values == 3 && o0->values &&
              std::string(o0->values[0]) == "auto" &&
              std::string(o0->values[1]) == "on" &&
              std::string(o0->values[2]) == "off",
              "df2-repl enum values == {auto, on, off}");
        check(opt_at_fn(-1) == nullptr && opt_at_fn(1) == nullptr,
              "rad_plugin_option_at out-of-range == nullptr");
    }
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == want_id &&
                  cl[0].quant && std::string(cl[0].quant) == want_quant &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (ricursive, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == want_id &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (ricursive, exl3, NO_IMPORTS)");
        }
    }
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
        std::fprintf(stderr, "usage: %s ricursive_ktq.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "ricursive", "ktq");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
