// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_nemochonk_claim_test.cpp: Verify ABI 52 kernel plugin exports and KFD topology check. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

const RadConstraint* find_constraint(const RadKernelInfo* k, const char* key) {
    if (!k || !k->constraints) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0)
            return &k->constraints[i];
    }
    return nullptr;
}

bool ends_with(const char* s, const char* suffix) {
    if (!s || !suffix) return false;
    const size_t ns = std::strlen(s), nf = std::strlen(suffix);
    return ns >= nf && std::strcmp(s + ns - nf, suffix) == 0;
}

void write_props(const std::string& dir, const char* node, const char* text) {
    const std::string nd = dir + "/" + node;
    mkdir(nd.c_str(), 0700);
    const std::string fp = nd + "/properties";
    FILE* f = std::fopen(fp.c_str(), "w");
    if (f) {
        std::fputs(text, f);
        std::fclose(f);
    }
}

void cleanup_dir(const std::string& dir, const char* node) {
    std::string fp = dir + "/" + node + "/properties";
    std::string nd = dir + "/" + node;
    unlink(fp.c_str());
    rmdir(nd.c_str());
    rmdir(dir.c_str());
}

bool is_unchained_prefill_name(const char* name) {
    if (!name) return false;
    return std::strcmp(name, "nemo_gemm_nt_f32_bf16_wmma") == 0 ||
           std::strncmp(name, "nemo_mqa_attn_sparse_", 21) == 0 ||
           std::strcmp(name, "nemo_gdp_chunk_k128_c64_bf16") == 0 ||
           std::strcmp(name, "nemo_dsa_token_score_fp8_h4_fast") == 0 ||
           std::strcmp(name, "nemo_dsa_token_score_fp8_h8_fast") == 0 ||
           (std::strncmp(name, "nemo_ar_wres_write_read", 23) == 0 &&
            std::strstr(name, "_wht6_") != nullptr);
}

void test_claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn  = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn  = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn  = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto kfd_fn  = reinterpret_cast<int (*)(const char*)>(dlsym(h, "r4d_nemochonk_check_kfd_topology"));
    const auto sc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto sa_fn   = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn   = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn   = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto chn_fn  = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto conc_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto coll_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == RAD_ABI_VERSION");
    check(lay_fn && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info && info->kind == RAD_PLUGIN_KERNEL, "kind == RAD_PLUGIN_KERNEL");
    check(info && info->name && std::strcmp(info->name, "libr4d_nemochonk") == 0,
          "name == libr4d_nemochonk");
    check(opn_fn != nullptr, "rad_plugin_open present");
    check(sc_fn && sc_fn() == 49, "rad_kernel_schema_count == 49");
    check(kc_fn && kc_fn() == 194, "rad_kernel_count == 194 (141 base + 53 host twins)");

    if (sc_fn && sa_fn) {
        for (int i = 0; i < sc_fn(); ++i) {
            const RadOpSchema* s = sa_fn(i);
            check(s && s->op && s->n_params > 0 && s->n_operands > 0, "schema valid");
        }
        check(sa_fn(-1) == nullptr && sa_fn(sc_fn()) == nullptr, "schema out-of-range nullptr");
    }

    if (kc_fn && ka_fn && chn_fn && conc_fn && coll_fn) {
        std::map<std::string, const RadKernelInfo*> p2p_ar;
        std::map<std::string, const RadKernelInfo*> host_ar;
        int n_coll = 0;
        int n_coll_early = 0;
        int n_coll_ov = 0;
        int n_chained = 0;
        int n_unchained = 0;
        for (int i = 0; i < kc_fn(); ++i) {
            const RadKernelInfo* k = ka_fn(i);
            check(k && k->name && k->op && k->launch && k->shape, "kernel info complete");
            const bool unchained = k && is_unchained_prefill_name(k->name);
            const int expect_chain = unchained ? 0 : 2;
            check(chn_fn(i) == expect_chain, "rad_kernel_chain contract matches");
            if (chn_fn(i) == 2) ++n_chained;
            else ++n_unchained;
            const bool is_host = k && ends_with(k->name, "_host");
            const int expect_coll = coll_fn(i);
            check(expect_coll == 0 || expect_coll == 1 || expect_coll == 2,
                  "rad_kernel_collective is 0, 1, or 2");
            const RadConstraint* ov = find_constraint(k, "overlap");
            const bool is_ov = ov && ov->op == RAD_C_EQ && ov->ival == 1;
            const int expect_conc = (!expect_coll || is_ov) ? 1 : 0;
            check(conc_fn(i) == expect_conc, "rad_kernel_concurrent contract matches");
            const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
            if (expect_coll) {
                ++n_coll;
                if (expect_coll == 2) ++n_coll_early;
                if (is_ov) ++n_coll_ov;
                check(k && k->init != nullptr && k->fini != nullptr, "AR init/fini present");
                check(p2p != nullptr && p2p->op == RAD_C_EQ, "AR RAD_FACT_P2P constraint present");
                if (p2p) check(p2p->ival == (is_host ? 0 : 1), "AR RAD_FACT_P2P value matches");
                if (is_host) host_ar[k->name] = k;
                else         p2p_ar[k->name] = k;
            } else {
                check(!is_host, "non-AR kernel omits _host suffix");
                check(p2p == nullptr, "non-AR kernel omits RAD_FACT_P2P");
            }
        }
        check(n_chained == 152, "152 chained kernels");
        check(n_unchained == 42, "42 unchained prefill kernels");
        check(n_coll == 106, "106 collective kernels (53 P2P + 53 host twins)");
        check(n_coll_early == 56, "56 early-releasing collective kernels (rad_kernel_collective == 2)");
        check(n_coll_ov == 14, "14 overlap=1 concurrent collective kernels (7 P2P + 7 host)");
        check(p2p_ar.size() == 53 && host_ar.size() == 53, "53 P2P and 53 host twins");
        for (const auto& kv : p2p_ar) {
            const std::string hname = kv.first + "_host";
            const auto it = host_ar.find(hname);
            check(it != host_ar.end(), "matching _host twin exists");
            if (it == host_ar.end()) continue;
            const RadKernelInfo* pk = kv.second;
            const RadKernelInfo* hk = it->second;
            check(std::strcmp(pk->op, hk->op) == 0, "twin op matches");
            check(pk->launch == hk->launch, "twin launch matches");
            check(pk->fini == hk->fini, "twin fini matches");
            check(pk->init != hk->init, "twin init differs from P2P init");
        }
        check(ka_fn(-1) == nullptr && ka_fn(kc_fn()) == nullptr, "kernel out-of-range nullptr");
    }

    if (kfd_fn) {
        char tmpl1[] = "/tmp/r4d_nemo_kfd_ok_XXXXXX";
        char* d1 = mkdtemp(tmpl1);
        check(d1 != nullptr, "mkdtemp ok");
        if (d1) {
            write_props(d1, "1", "gfx_target_version 120001\n");
            check(kfd_fn(d1) == RAD_OK, "gfx1201 topology accepted");
            cleanup_dir(d1, "1");
        }
        char tmpl2[] = "/tmp/r4d_nemo_kfd_no_XXXXXX";
        char* d2 = mkdtemp(tmpl2);
        check(d2 != nullptr, "mkdtemp no");
        if (d2) {
            write_props(d2, "1", "gfx_target_version 110000\n");
            check(kfd_fn(d2) == RAD_E_UNSUPPORTED, "gfx1100 topology refused");
            cleanup_dir(d2, "1");
        }
    }

    dlclose(h);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_nemochonk.so\n", argv[0]);
        return 2;
    }
    test_claims(argv[1]);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_claim_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_nemochonk_claim_test: PASS (49 schemas, 194 kernels [141+53 host], ABI %u)\n",
                RAD_ABI_VERSION);
    return 0;
}
