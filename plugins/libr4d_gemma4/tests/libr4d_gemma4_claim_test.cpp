// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_gemma4_claim_test.cpp -- host ABI, schema, chain, collective, shape, layout, and KFD
 * topology checks for libr4d_gemma4.so (no GPU required). */
#undef NDEBUG

#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_lm_row.h"
#include "r4d_plugin.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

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

template <typename Fn>
Fn load_sym(void* dl, const char* name) {
    void* p = dlsym(dl, name);
    assert(p != nullptr);
    return reinterpret_cast<Fn>(p);
}

void write_prop(const std::string& dir, const char* content) {
    assert(mkdir(dir.c_str(), 0755) == 0);
    std::string p = dir + "/properties";
    FILE* f = std::fopen(p.c_str(), "w");
    assert(f != nullptr);
    std::fputs(content, f);
    std::fclose(f);
}

void test_kfd_topology(int (*check_fn)(const char*)) {
    char tmpl[] = "/tmp/g4_kfd_XXXXXX";
    char* base = mkdtemp(tmpl);
    assert(base != nullptr);
    std::string root(base);

    assert(check_fn(root.c_str()) == RAD_OK);

    std::string n0 = root + "/0";
    write_prop(n0, "cpu_cores_count 0\ngfx_target_version 110000\n");
    assert(check_fn(root.c_str()) == RAD_E_UNSUPPORTED);

    std::string n1 = root + "/1";
    write_prop(n1, "cpu_cores_count 0\ngfx_target_version 120100\n");
    assert(check_fn(root.c_str()) == RAD_OK);

    std::remove((n0 + "/properties").c_str());
    std::remove((n1 + "/properties").c_str());
    rmdir(n0.c_str());
    rmdir(n1.c_str());
    rmdir(root.c_str());
}

}  /* namespace */

int main(int argc, char** argv) {
    assert(argc >= 2);
    void* dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 1;
    }

    auto abi_ver   = load_sym<uint32_t (*)(void)>(dl, "rad_plugin_abi_version");
    auto info_fn   = load_sym<const RadPluginInfo* (*)(void)>(dl, "rad_plugin_info");
    auto sc_count  = load_sym<int (*)(void)>(dl, "rad_kernel_schema_count");
    auto sc_at     = load_sym<const RadOpSchema* (*)(int)>(dl, "rad_kernel_schema_at");
    auto k_count   = load_sym<int (*)(void)>(dl, "rad_kernel_count");
    auto k_at      = load_sym<const RadKernelInfo* (*)(int)>(dl, "rad_kernel_at");
    auto k_chain   = load_sym<int (*)(int)>(dl, "rad_kernel_chain");
    auto k_conc    = load_sym<int (*)(int)>(dl, "rad_kernel_concurrent");
    auto k_coll    = load_sym<int (*)(int)>(dl, "rad_kernel_collective");
    auto check_kfd = load_sym<int (*)(const char*)>(dl, "r4d_gemma4_check_kfd_topology");

    assert(abi_ver() == RAD_ABI_VERSION);
    const RadPluginInfo* pi = info_fn();
    assert(pi != nullptr);
    assert(pi->kind == RAD_PLUGIN_KERNEL);
    assert(std::strcmp(pi->name, "libr4d_gemma4") == 0);

    const int ns = sc_count();
    const int nk = k_count();
    assert(ns == 17);
    assert(nk == 81);  /* 76 base + 5 _host twins */

    int n_coll = 0;
    int n_attn_scratch = 0;
    std::map<std::string, const RadKernelInfo*> by_name;
    std::map<std::string, const RadKernelInfo*> p2p_ar;
    std::map<std::string, const RadKernelInfo*> host_ar;

    for (int i = 0; i < ns; ++i) {
        const RadOpSchema* s = sc_at(i);
        assert(s != nullptr && s->op != nullptr && s->n_params > 0 && s->n_operands > 0);
    }
    for (int i = 0; i < nk; ++i) {
        const RadKernelInfo* k = k_at(i);
        assert(k != nullptr && k->name != nullptr && k->op != nullptr);
        assert(k->launch != nullptr && k->opd_shape != nullptr);
        assert(k_chain(i) == (std::strcmp(k->op, "g4_attn_paged_rot") == 0 ? 0 : 2));
        by_name[k->name] = k;
        if (k->scratch) {
            assert(k->scratch(nullptr) > 0);
            ++n_attn_scratch;
        }
        const RadConstraint* p2p = find_constraint(k, RAD_FACT_P2P);
        const int coll = k_coll(i);
        if (coll) {
            ++n_coll;
            assert(coll == 2);
            assert(k->init != nullptr && k->fini != nullptr);
            assert(k_conc(i) == 0);
            assert(p2p != nullptr && p2p->op == RAD_C_EQ);
            const bool is_host = ends_with(k->name, "_host");
            assert(p2p->ival == (is_host ? 0 : 1));
            if (is_host) host_ar[k->name] = k;
            else         p2p_ar[k->name] = k;
        } else {
            assert(k_conc(i) == 1);
            assert(p2p == nullptr);
        }
    }
    assert(n_coll == 10);
    assert(n_attn_scratch == 56);
    assert(p2p_ar.size() == 5 && host_ar.size() == 5);
    for (const auto& kv : p2p_ar) {
        const auto it = host_ar.find(kv.first + "_host");
        assert(it != host_ar.end());
        const RadKernelInfo* pk = kv.second;
        const RadKernelInfo* hk = it->second;
        assert(std::strcmp(pk->op, hk->op) == 0);
        assert(pk->launch == hk->launch);
        assert(pk->fini == hk->fini);
        assert(pk->init != hk->init);
    }
    assert(k_at(-1) == nullptr && k_at(nk) == nullptr);

    /* Verify i8 lm_head layout, relayout, and unrelayout hooks + encoding rejection. */
    {
        const RadKernelInfo* k = by_name["g4_logits_gemm_i8"];
        assert(k != nullptr && std::strcmp(k->op, "logits_gemm") == 0);
        assert(k->priority == R4D_PRIO_G4_LOGITS);
        assert(k->layout != nullptr && k->relayout != nullptr && k->unrelayout != nullptr);

        const int64_t N = 4, K = 256, sk = K / 128;
        RadParam p[] = {
            RAD_INT("M", 7), RAD_INT("n_vocab", N), RAD_INT("n_embd", K), RAD_STR("dtype", "bf16"),
        };
        RadEncoding enc{};
        std::strcpy(enc.scheme, "affine");
        enc.n_planes = 2;
        std::strcpy(enc.plane[0].role, "codes");
        enc.plane[0].dtype    = RAD_I8;
        enc.plane[0].block[0] = 1;
        enc.plane[0].block[1] = 1;
        std::strcpy(enc.plane[1].role, "scale");
        enc.plane[1].dtype    = RAD_BF16;
        enc.plane[1].kind     = RAD_PLANE_TILED;
        enc.plane[1].block[0] = 1;
        enc.plane[1].block[1] = 128;

        std::vector<int8_t>   codes((size_t)(N * K));
        std::vector<uint16_t> scales((size_t)(N * sk));
        for (size_t i = 0; i < codes.size(); ++i)  codes[i]  = (int8_t)((i * 13u) % 251u - 125u);
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = (uint16_t)(0x3c00u + (uint16_t)i);

        RadTensor pl[2]{};
        pl[0].dtype = RAD_I8;   pl[0].rank = 2; pl[0].shape[0] = N; pl[0].shape[1] = K;  pl[0].data = codes.data();
        pl[1].dtype = RAD_BF16; pl[1].rank = 2; pl[1].shape[0] = N; pl[1].shape[1] = sk; pl[1].data = scales.data();
        const int sel[2] = { 0, 1 };

        RadLayout L{};
        assert(k->layout(p, 4, 1, &enc, sel, pl, 2, &L) == RAD_OK);
        assert(std::strcmp(L.tag, "r4d.i8lm.r128") == 0);
        assert(L.dtype == RAD_I8 && L.align == 16);
        assert(L.shape[0] == N && L.shape[1] == g4_lm::lm_row_bytes(K));
        assert(L.bytes == N * g4_lm::lm_row_bytes(K));

        std::vector<uint8_t> packed((size_t)L.bytes, 0xA5u);
        assert(k->relayout(p, 4, 1, &enc, sel, pl, 2, packed.data(), L.bytes) == RAD_OK);

        std::vector<int8_t>   out_codes((size_t)(N * K), 0);
        std::vector<uint16_t> out_scales((size_t)(N * sk), 0);
        RadTensor out_pl[2] = { pl[0], pl[1] };
        out_pl[0].data = out_codes.data();
        out_pl[1].data = out_scales.data();
        assert(k->unrelayout(p, 4, 1, &enc, sel, packed.data(), L.bytes, out_pl, 2) == RAD_OK);
        assert(out_codes == codes && out_scales == scales);

        /* Reject plain BF16 and rotated i8 heads so stock libr4d serves them. */
        RadEncoding e_bf16{};
        std::strcpy(e_bf16.scheme, "plain");
        e_bf16.n_planes = 1;
        e_bf16.plane[0].dtype = RAD_BF16;
        assert(k->layout(p, 4, 1, &e_bf16, sel, pl, 1, &L) == RAD_E_DTYPE);

        RadEncoding e_rot = enc;
        std::strcpy(e_rot.transform, "fwht128");
        assert(k->layout(p, 4, 1, &e_rot, sel, pl, 2, &L) == RAD_E_DTYPE);
    }

    /* Spot-check priority separation and constraints on critical rows. */
    {
        const RadKernelInfo* rq = by_name["g4_rmsnorm_quant_i8_bf16"];
        assert(rq && rq->priority > 100);  /* beats libgeneric GEN_PRIO_ONLY=100 */

        const RadKernelInfo* cs = by_name["g4_cast_bf16_bf16"];
        assert(cs && cs->priority > 100);

        const RadKernelInfo* gm = by_name["g4_gemm_bf16_mvm"];
        assert(gm && gm->priority == R4D_PRIO_G4 && gm->layout == nullptr);
        const RadConstraint* cn = find_constraint(gm, "N");
        assert(cn != nullptr);
        int has_n_le_1024 = 0;
        for (int ci = 0; ci < gm->n_constraints; ++ci) {
            if (std::strcmp(gm->constraints[ci].key, "N") == 0 &&
                gm->constraints[ci].op == RAD_C_LE && gm->constraints[ci].ival == 1024)
                ++has_n_le_1024;
        }
        assert(has_n_le_1024 == 1);
        RadParam pgm[] = {
            RAD_INT("M", 8), RAD_INT("N", 1024), RAD_INT("K", 5376), RAD_STR("dtype", "bf16"),
        };
        RadOpdDesc dgm{};
        assert(gm->opd_shape(pgm, 4, 0, &dgm) == RAD_OK && dgm.dtype == RAD_BF16 && dgm.shape[1] == 5376);
        assert(gm->opd_shape(pgm, 4, 1, &dgm) == RAD_OK && dgm.dtype == RAD_BF16 && dgm.shape[0] == 1024);
        assert(gm->opd_shape(pgm, 4, 2, &dgm) == RAD_OK && dgm.dtype == RAD_BF16 && dgm.shape[1] == 1024);

        const RadKernelInfo* lgb = by_name["g4_logits_gemm_bf16"];
        assert(lgb && lgb->priority == R4D_PRIO_G4_LOGITS && lgb->layout == nullptr);
        RadParam plgb[] = {
            RAD_INT("M", 3), RAD_INT("n_vocab", 131072), RAD_INT("n_embd", 1024), RAD_STR("dtype", "bf16"),
        };
        assert(lgb->opd_shape(plgb, 4, 1, &dgm) == RAD_OK && dgm.dtype == RAD_BF16);
        assert(lgb->opd_shape(plgb, 4, 2, &dgm) == RAD_OK && dgm.dtype == RAD_F32);

        const RadKernelInfo* gelu = by_name["g4_gelu_mul_bf16"];
        assert(gelu && gelu->priority == R4D_PRIO_G4);
        RadParam pgl[] = { RAD_INT("M", 4), RAD_INT("n", 8192), RAD_STR("dtype", "bf16") };
        assert(gelu->opd_shape(pgl, 3, 0, &dgm) == RAD_OK && dgm.shape[1] == 16384);
        assert(gelu->opd_shape(pgl, 3, 1, &dgm) == RAD_OK && dgm.shape[1] == 8192);

        const RadKernelInfo* rtab = by_name["g4_rope_table_f32"];
        assert(rtab && rtab->priority == R4D_PRIO_G4 && std::strcmp(rtab->op, "g4_rope_table") == 0);
        RadParam prt[] = { RAD_INT("M", 16), RAD_INT("head_dim", 512), RAD_F64("theta", 1000000.0),
                           RAD_INT("rotary_dim", 128), RAD_STR("ladder", "head") };
        assert(rtab->opd_shape(prt, 5, 0, &dgm) == RAD_OK && dgm.dtype == RAD_I32 && dgm.shape[0] == 16);
        assert(rtab->opd_shape(prt, 5, 1, &dgm) == RAD_OK && dgm.dtype == RAD_F32 &&
               dgm.shape[0] == 16 && dgm.shape[1] == 128);

        for (const char* nm : { "g4_qkv_norm_rope_kv_h256", "g4_qkv_norm_rope_kv_h512",
                                "g4_qkv_norm_rope_kv_store_h256", "g4_qkv_norm_rope_kv_store_h512" }) {
            const RadKernelInfo* qk = by_name[nm];
            assert(qk != nullptr && qk->priority == R4D_PRIO_G4);
        }
        const RadKernelInfo* qk512 = by_name["g4_qkv_norm_rope_kv_h512"];
        RadParam pqk[] = {
            RAD_INT("M", 8), RAD_INT("head_dim", 512), RAD_INT("n_head", 16), RAD_INT("n_head_kv", 2),
            RAD_F64("eps", 1e-6), RAD_INT("rotary_dim", 128), RAD_STR("ladder", "head"),
            RAD_INT("v_from_k", 1), RAD_STR("dtype", "bf16"), RAD_INT("v_norm", 1),
            RAD_INT("block_size", 16), RAD_STR("kv_dtype", "i8"),
        };
        assert(qk512->opd_shape(pqk, 12, 0, &dgm) == RAD_OK && dgm.dtype == RAD_BF16 && dgm.shape[1] == 8192);
        assert(qk512->opd_shape(pqk, 12, 3, &dgm) == RAD_OK && dgm.dtype == RAD_F32 && dgm.shape[1] == 128);
        assert(qk512->opd_shape(pqk, 12, 7, &dgm) == RAD_OK && dgm.dtype == RAD_I8 && dgm.shape[3] == 1028);

        const RadKernelInfo* ar4 = by_name["g4_ar_rmsnorm_quant_i8_4rank_bf16"];
        assert(ar4 && ar4->priority > 50);
        const RadConstraint* cm = find_constraint(ar4, "M");
        assert(cm != nullptr);

        /* Windowed h256 decode + prefill rows require window >= 1 with uncapped q_len >= 1. */
        for (const char* nm : { "g4_attn_paged_h256_gqa4w_bf16", "g4_attn_qrow_h256_gqa4w_i8",
                                "g4_attn_paged_h256_gqa8w_bf16", "g4_attn_qrow_h256_gqa8w_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && k->priority == R4D_PRIO_G4_ATTN_DEC);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_GE && cw->ival == 1);
            int n_qlen_c = 0;
            for (int ci = 0; ci < k->n_constraints; ++ci)
                if (std::strcmp(k->constraints[ci].key, "q_len") == 0) ++n_qlen_c;
            assert(n_qlen_c == 1);
        }

        /* h512 decode + 32-wave R=128 FlashAttention prefill rows sit at priority 65 with uncapped q_len >= 1. */
        for (const char* nm : { "g4_attn_qrow_h512_gqa16_i8", "g4_attn_qrow_h512_gqa8_bf16",
                                "g4_attn_qrow_h512_gqa8_i8", "g4_attn_qrow_h512_gqa4_bf16",
                                "g4_attn_qrow_h512_gqa4_i8", "g4_attn_qrow_h512_gqa2_bf16",
                                "g4_attn_qrow_h512_gqa2_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && k->priority == R4D_PRIO_G4_ATTN_H512 && k->priority > 60);
            const RadConstraint* cq = find_constraint(k, "q_len");
            assert(cq != nullptr && cq->op == RAD_C_GE && cq->ival == 1);
            int n_qlen_c = 0;
            for (int ci = 0; ci < k->n_constraints; ++ci)
                if (std::strcmp(k->constraints[ci].key, "q_len") == 0) ++n_qlen_c;
            assert(n_qlen_c == 1);
        }
        const RadKernelInfo* h512 = by_name["g4_attn_qrow_h512_gqa16_i8"];
        RadParam pa[] = {
            RAD_INT("q_len", 8), RAD_INT("head_dim", 512), RAD_INT("gqa", 16),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
            RAD_INT("n_head", 16), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 1024),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
        };
        RadOpdDesc d{};
        assert(h512->opd_shape(pa, 11, 0, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 8192);
        assert(h512->opd_shape(pa, 11, 1, &d) == RAD_OK && d.dtype == RAD_I8 && d.shape[3] == 1028);
        assert(h512->opd_shape(pa, 11, 7, &d) == RAD_OK && d.dtype == RAD_BF16 && d.shape[1] == 8192);

        /* Tree verify rows (attn_paged_qrow_tree) sit above stock scalar fallback with q_len 1..64. */
        for (const char* nm : { "g4_attn_qrow_tree_h256_gqa4w_bf16", "g4_attn_qrow_tree_h256_gqa4w_i8",
                                "g4_attn_qrow_tree_h256_gqa8w_bf16", "g4_attn_qrow_tree_h256_gqa8w_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged_qrow_tree") == 0);
            assert(k->priority == R4D_PRIO_G4_ATTN_DEC);
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cw != nullptr && cw->op == RAD_C_GE && cw->ival == 1);
            int n_qlen_c = 0;
            bool has_le64 = false;
            for (int ci = 0; ci < k->n_constraints; ++ci) {
                if (std::strcmp(k->constraints[ci].key, "q_len") == 0) {
                    ++n_qlen_c;
                    if (k->constraints[ci].op == RAD_C_LE && k->constraints[ci].ival == 64) has_le64 = true;
                }
            }
            assert(n_qlen_c == 2 && has_le64);
        }
        for (const char* nm : { "g4_attn_qrow_tree_h512_gqa16_bf16", "g4_attn_qrow_tree_h512_gqa16_i8",
                                "g4_attn_qrow_tree_h512_gqa8_bf16",  "g4_attn_qrow_tree_h512_gqa8_i8",
                                "g4_attn_qrow_tree_h512_gqa4_bf16",  "g4_attn_qrow_tree_h512_gqa4_i8",
                                "g4_attn_qrow_tree_h512_gqa2_bf16",  "g4_attn_qrow_tree_h512_gqa2_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && std::strcmp(k->op, "attn_paged_qrow_tree") == 0);
            assert(k->priority == R4D_PRIO_G4_ATTN_H512);
            int n_qlen_c = 0;
            bool has_le64 = false;
            for (int ci = 0; ci < k->n_constraints; ++ci) {
                if (std::strcmp(k->constraints[ci].key, "q_len") == 0) {
                    ++n_qlen_c;
                    if (k->constraints[ci].op == RAD_C_LE && k->constraints[ci].ival == 64) has_le64 = true;
                }
            }
            assert(n_qlen_c == 2 && has_le64);
        }
        const RadKernelInfo* ht = by_name["g4_attn_qrow_tree_h512_gqa16_i8"];
        assert(ht->opd_shape(pa, 11, 8, &d) == RAD_OK && d.dtype == RAD_I32 && d.rank == 1 && d.shape[0] == 8);

        /* Verify h256 gqa=2 windowed attention rows (paged, qrow, qrow_tree x bf16/i8). */
        for (const char* nm : { "g4_attn_paged_h256_gqa2w_bf16", "g4_attn_paged_h256_gqa2w_i8",
                                "g4_attn_qrow_h256_gqa2w_bf16",  "g4_attn_qrow_h256_gqa2w_i8",
                                "g4_attn_qrow_tree_h256_gqa2w_bf16", "g4_attn_qrow_tree_h256_gqa2w_i8" }) {
            const RadKernelInfo* k = by_name[nm];
            assert(k != nullptr && k->priority == R4D_PRIO_G4_ATTN_DEC);
            const RadConstraint* cg = find_constraint(k, "gqa");
            const RadConstraint* ch = find_constraint(k, "head_dim");
            const RadConstraint* cw = find_constraint(k, "window");
            assert(cg && cg->ival == 2 && ch && ch->ival == 256 && cw && cw->ival == 1);
        }

        /* Verify g4_ar_sandwich_rmsnorm_rot ktqi.f16.vec suh layout hooks and shapes. */
        const RadKernelInfo* ar_rot = by_name["g4_ar_sandwich_rmsnorm_rot_2rank_bf16"];
        assert(ar_rot != nullptr && ar_rot->layout != nullptr &&
               ar_rot->relayout != nullptr && ar_rot->unrelayout != nullptr);
        RadParam pr[] = {
            RAD_INT("M", 7), RAD_INT("n", 256), RAD_INT("planes", 3),
            RAD_F64("eps", 1e-6), RAD_INT("world_size", 2), RAD_STR("dtype", "bf16"),
        };
        assert(ar_rot->opd_shape(pr, 6, 3, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[1] == 256);
        assert(ar_rot->opd_shape(pr, 6, 7, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[1] == 768);
        RadEncoding esuh{};
        std::strcpy(esuh.scheme, "ktqi");
        esuh.n_planes = 1;
        std::strcpy(esuh.plane[0].role, "suh");
        esuh.plane[0].dtype = RAD_F16;
        std::vector<uint16_t> suh_in(256, 0x3c00u), suh_out(256, 0);
        RadTensor tsuh{};
        tsuh.dtype = RAD_F16; tsuh.rank = 2; tsuh.shape[0] = 1; tsuh.shape[1] = 256; tsuh.data = suh_in.data();
        const int sel0 = 0;
        RadLayout Lsuh{};
        assert(ar_rot->layout(pr, 6, 3, &esuh, &sel0, &tsuh, 1, &Lsuh) == RAD_OK);
        assert(std::strcmp(Lsuh.tag, "ktqi.f16.vec") == 0 && Lsuh.align == 256 && Lsuh.bytes == 512);
        std::vector<uint8_t> suh_pk(512, 0);
        assert(ar_rot->relayout(pr, 6, 3, &esuh, &sel0, &tsuh, 1, suh_pk.data(), 512) == RAD_OK);
        RadTensor tsuh_o = tsuh;
        tsuh_o.data = suh_out.data();
        assert(ar_rot->unrelayout(pr, 6, 3, &esuh, &sel0, suh_pk.data(), 512, &tsuh_o, 1) == RAD_OK);
        assert(suh_out == suh_in);

        /* Verify g4_attn_paged_rot schema, operand 8 suh layout hooks, and q_len >= 129 constraint. */
        const RadKernelInfo* arot = by_name["g4_attn_paged_rot_h512_gqa8_i8"];
        assert(arot != nullptr && std::strcmp(arot->op, "g4_attn_paged_rot") == 0);
        assert(arot->priority == R4D_PRIO_G4_ATTN_H512);
        assert(arot->layout != nullptr && arot->relayout != nullptr && arot->unrelayout != nullptr);
        const RadConstraint* cqrot = find_constraint(arot, "q_len");
        assert(cqrot != nullptr && cqrot->op == RAD_C_GE && cqrot->ival == 129);
        RadParam par[] = {
            RAD_INT("q_len", 136), RAD_INT("head_dim", 512), RAD_INT("gqa", 8),
            RAD_INT("block_size", 16), RAD_INT("causal", 1), RAD_INT("window", 0),
            RAD_INT("n_head", 8), RAD_INT("max_seqs", 1), RAD_INT("max_ctx", 1024),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
        };
        assert(arot->opd_shape(par, 11, 8, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[1] == 4096);
        assert(arot->opd_shape(par, 11, 9, &d) == RAD_OK && d.dtype == RAD_F16 && d.shape[1] == 4096);
        std::vector<uint16_t> asuh_in(4096, 0x3c00u), asuh_out(4096, 0);
        RadTensor tasuh{};
        tasuh.dtype = RAD_F16; tasuh.rank = 2; tasuh.shape[0] = 1; tasuh.shape[1] = 4096;
        tasuh.data = asuh_in.data();
        RadLayout Lasuh{};
        assert(arot->layout(par, 11, 8, &esuh, &sel0, &tasuh, 1, &Lasuh) == RAD_OK);
        assert(std::strcmp(Lasuh.tag, "ktqi.f16.vec") == 0 && Lasuh.align == 256 && Lasuh.bytes == 8192);
        std::vector<uint8_t> asuh_pk(8192, 0);
        assert(arot->relayout(par, 11, 8, &esuh, &sel0, &tasuh, 1, asuh_pk.data(), 8192) == RAD_OK);
        RadTensor tasuh_o = tasuh;
        tasuh_o.data = asuh_out.data();
        assert(arot->unrelayout(par, 11, 8, &esuh, &sel0, asuh_pk.data(), 8192, &tasuh_o, 1) == RAD_OK);
        assert(asuh_out == asuh_in);
    }

    test_kfd_topology(check_kfd);
    dlclose(dl);
    std::printf("PASS libr4d_gemma4_claim_test (17 schemas, 81 kernels [76+5 host], 10 collectives [abi=2])\n");
    return 0;
}
