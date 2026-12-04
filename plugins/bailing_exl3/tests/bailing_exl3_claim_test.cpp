/* bailing_exl3_claim_test.cpp -- verify ABI 47 claim exports and probe() for bailing_exl3.so via dlopen. */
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

void check_probe(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    check(probe_fn != nullptr, "rad_arch_probe");
    if (!probe_fn) return;

    RadModelMeta base{};
    base.arch_id = "bailinghybrid";
    base.quant = "exl3";
    base.n_layers = 42;
    base.n_embd = 2560;
    base.n_vocab = 157184;

    RadArchProbe p_null{};
    check(probe_fn(nullptr, &p_null) == RAD_E_INVAL && probe_fn(&base, nullptr) == RAD_E_INVAL,
          "rad_arch_probe rejects nullptr");

    RadArchProbe p_text{};
    check(probe_fn(&base, &p_text) == RAD_OK && p_text.shape_probe_ok == 1 &&
          p_text.control_vector_ok == 1 && p_text.chain_pays == RAD_CHAIN_ALWAYS &&
          p_text.kv_stream_ok == 0 && p_text.draft_depth == 0 && p_text.draft_depth_fixed == 0 &&
          p_text.enc_merge == 0,
          "rad_arch_probe text-only fields");

    const char* mtp_k[] = { "num_nextn_predict_layers" };
    const char* mtp_v[] = { "1" };
    RadModelMeta mtp = base;
    mtp.n_kv = 1;
    mtp.kv_key = mtp_k;
    mtp.kv_val = mtp_v;
    RadArchProbe p_mtp{};
    check(probe_fn(&mtp, &p_mtp) == RAD_OK && p_mtp.shape_probe_ok == 1 &&
          p_mtp.control_vector_ok == 1 && p_mtp.chain_pays == RAD_CHAIN_ALWAYS &&
          p_mtp.kv_stream_ok == 0 && p_mtp.draft_depth == 3 && p_mtp.draft_depth_fixed == 0 &&
          p_mtp.enc_merge == 0,
          "rad_arch_probe MTP fields");

    const char* vl_k[] = { "vision_config.depth", "vision_config.spatial_merge_size",
                           "text_config.num_nextn_predict_layers" };
    const char* vl_v[] = { "27", "2", "1" };
    RadModelMeta vl = base;
    vl.n_kv = 3;
    vl.kv_key = vl_k;
    vl.kv_val = vl_v;
    RadArchProbe p_vl{};
    check(probe_fn(&vl, &p_vl) == RAD_OK && p_vl.shape_probe_ok == 1 &&
          p_vl.control_vector_ok == 1 && p_vl.chain_pays == RAD_CHAIN_ALWAYS &&
          p_vl.kv_stream_ok == 0 && p_vl.draft_depth == 3 && p_vl.draft_depth_fixed == 0 &&
          p_vl.enc_merge == 4,
          "rad_arch_probe VL+MTP fields");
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
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 47");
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
        std::fprintf(stderr, "usage: %s bailing_exl3.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "bailinghybrid", "exl3");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
