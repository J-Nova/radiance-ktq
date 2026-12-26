// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* nemotronh_ktq_claim_test.cpp -- verify ABI 53 claim exports for nemotronh_ktq.so via dlopen. */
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

struct MetaPack {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    const RadModelMeta* build() {
        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

void check_probe(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    check(probe_fn != nullptr, "rad_arch_probe");
    if (!probe_fn) return;

    MetaPack text_meta;
    text_meta.m.arch_id = "nemotronh";
    text_meta.m.quant = "ktq";
    text_meta.build();

    RadArchProbe p_null{};
    check(probe_fn(nullptr, &p_null) == RAD_E_INVAL, "rad_arch_probe(nullptr, out) == RAD_E_INVAL");
    check(probe_fn(&text_meta.m, nullptr) == RAD_E_INVAL, "rad_arch_probe(meta, nullptr) == RAD_E_INVAL");

    RadArchProbe p_text{};
    check(probe_fn(&text_meta.m, &p_text) == RAD_OK && p_text.shape_probe_ok == 1 &&
          p_text.chain_pays == RAD_CHAIN_ALWAYS && p_text.control_vector_ok == 1 &&
          p_text.ckpt_snap_ok == 1 && p_text.ar_slots_bounded == 1 &&
          p_text.draft_depth == 0 && p_text.draft_depth_fixed == 0 && p_text.enc_merge == 0,
          "rad_arch_probe text-only fields");

    MetaPack full_meta;
    full_meta.m.arch_id = "nemotronh";
    full_meta.m.quant = "ktq";
    full_meta.kv("draft.architectures", "[\"LiLiCorr\"]");
    full_meta.kv("draft.dflash_config.block_size", "8");
    full_meta.kv("vision_config.model_type", "radio");
    full_meta.kv("vision_config.num_hidden_layers", "4");
    full_meta.kv("downsample_ratio", "0.5");
    full_meta.build();

    RadArchProbe p_full{};
    check(probe_fn(&full_meta.m, &p_full) == RAD_OK && p_full.shape_probe_ok == 1 &&
          p_full.chain_pays == RAD_CHAIN_ALWAYS && p_full.control_vector_ok == 1 &&
          p_full.ar_slots_bounded == 1 &&
          p_full.draft_depth == 7 && p_full.draft_depth_fixed == 1 && p_full.enc_merge == 4,
          "rad_arch_probe LiLiCorr + RADIO fields");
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
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(claims_fn != nullptr, "rad_arch_claims");
    if (claims_fn) {
        int n = 0;
        const RadArchClaim* cl = claims_fn(&n);
        check(cl != nullptr && n == 2, "rad_arch_claims count == 2 (ktq + legacy exl3)");
        if (cl && n == 2) {
            check(cl[0].arch_id && std::string(cl[0].arch_id) == want_id &&
                  cl[0].quant && std::string(cl[0].quant) == want_quant &&
                  (cl[0].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[0] == (nemotronh, ktq, NO_IMPORTS)");
            check(cl[1].arch_id && std::string(cl[1].arch_id) == want_id &&
                  cl[1].quant && std::string(cl[1].quant) == "exl3" &&
                  (cl[1].flags & RAD_ARCH_CLAIM_NO_IMPORTS) != 0,
                  "claim[1] == (nemotronh, exl3, NO_IMPORTS)");
        }
    }
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_plugin_info") != nullptr, "rad_plugin_info");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check_probe(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s nemotronh_ktq.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "nemotronh", "ktq");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
