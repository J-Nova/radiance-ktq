/* nemotronh_exl3_claim_test.cpp -- verify ABI 46 claim exports for nemotronh_exl3.so via dlopen. */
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
    text_meta.m.quant = "exl3";
    text_meta.build();

    RadArchProbe p_null{};
    check(probe_fn(nullptr, &p_null) == RAD_E_INVAL, "rad_arch_probe(nullptr, out) == RAD_E_INVAL");
    check(probe_fn(&text_meta.m, nullptr) == RAD_E_INVAL, "rad_arch_probe(meta, nullptr) == RAD_E_INVAL");

    RadArchProbe p_text{};
    check(probe_fn(&text_meta.m, &p_text) == RAD_OK && p_text.shape_probe_ok == 1 &&
          p_text.chain_pays == RAD_CHAIN_ALWAYS && p_text.control_vector_ok == 1 &&
          p_text.draft_depth == 0 && p_text.draft_depth_fixed == 0 && p_text.enc_merge == 0,
          "rad_arch_probe text-only fields");

    MetaPack full_meta;
    full_meta.m.arch_id = "nemotronh";
    full_meta.m.quant = "exl3";
    full_meta.kv("draft.architectures", "[\"LiLiCorr\"]");
    full_meta.kv("draft.dflash_config.block_size", "8");
    full_meta.kv("vision_config.model_type", "radio");
    full_meta.kv("vision_config.num_hidden_layers", "4");
    full_meta.kv("downsample_ratio", "0.5");
    full_meta.build();

    RadArchProbe p_full{};
    check(probe_fn(&full_meta.m, &p_full) == RAD_OK && p_full.shape_probe_ok == 1 &&
          p_full.chain_pays == RAD_CHAIN_ALWAYS && p_full.control_vector_ok == 1 &&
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
    check_probe(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s nemotronh_exl3.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "nemotronh", "exl3");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
