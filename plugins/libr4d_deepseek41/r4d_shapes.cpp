// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- operand shape hooks for libr4d_deepseek41 (pure host C++, ABI 51). */

#include "r4d_plugin.h"
#include "rad_kv_fp8.h"

#include <cstring>

namespace {

int64_t sh_pint(const RadParam* p, int n_p, const char* key, int64_t dflt = 0) {
    const RadParam* q = rad_param_find(p, n_p, key);
    if (!q) return dflt;
    if (q->kind == RAD_P_RANGE) return (int64_t)q->ihi;
    return q->kind == RAD_P_INT ? (int64_t)q->ival : dflt;
}

const char* sh_pstr(const RadParam* p, int n_p, const char* key) {
    const RadParam* q = rad_param_find(p, n_p, key);
    return (q && q->kind == RAD_P_STR) ? q->sval : nullptr;
}

uint32_t sh_dtype_of(const char* s, uint32_t dflt = RAD_BF16) {
    if (!s) return dflt;
    if (!std::strcmp(s, "bf16")) return RAD_BF16;
    if (!std::strcmp(s, "fp16") || !std::strcmp(s, "f16")) return RAD_F16;
    if (!std::strcmp(s, "fp32") || !std::strcmp(s, "f32")) return RAD_F32;
    if (!std::strcmp(s, "i32")) return RAD_I32;
    if (!std::strcmp(s, "i8")) return RAD_I8;
    if (!std::strcmp(s, "u8")) return RAD_U8;
    if (!std::strcmp(s, "fp8_e4m3")) return RAD_F8E4M3;
    return dflt;
}

void set1d(RadOpdDesc* o, uint32_t dt, int64_t d0) {
    std::memset(o, 0, sizeof *o);
    o->dtype = dt; o->rank = 1; o->shape[0] = d0;
}

void set2d(RadOpdDesc* o, uint32_t dt, int64_t d0, int64_t d1) {
    std::memset(o, 0, sizeof *o);
    o->dtype = dt; o->rank = 2; o->shape[0] = d0; o->shape[1] = d1;
}

void set3d(RadOpdDesc* o, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
    std::memset(o, 0, sizeof *o);
    o->dtype = dt; o->rank = 3; o->shape[0] = d0; o->shape[1] = d1; o->shape[2] = d2;
}

}  // namespace

extern "C" int r4d_shape_ds41_all_reduce(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t n = sh_pint(p, n_p, "numel");
    const uint32_t dt = sh_dtype_of(sh_pstr(p, n_p, "dtype"));
    if (n <= 0 || opd < 0 || opd > 1) return RAD_E_SHAPE;
    set1d(out, dt, n);
    return RAD_OK;
}

extern "C" int r4d_shape_ds41_all_gather(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t n = sh_pint(p, n_p, "numel"), ws = sh_pint(p, n_p, "world_size", 8);
    const int64_t row = sh_pint(p, n_p, "row", 0);
    const uint32_t dt = sh_dtype_of(sh_pstr(p, n_p, "dtype"));
    if (n <= 0 || ws < 1 || opd < 0 || opd > 1) return RAD_E_SHAPE;
    if (row > 0 && n % row == 0) {
        const int64_t rows = n / row;
        if (opd == 0) set2d(out, dt, rows, row);
        else          set2d(out, dt, rows, ws * row);
        return RAD_OK;
    }
    set1d(out, dt, opd == 0 ? n : ws * n);
    return RAD_OK;
}

extern "C" int r4d_shape_ds41_ar_mhc_pcn(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M = sh_pint(p, n_p, "M"), n = sh_pint(p, n_p, "n"), hc = sh_pint(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc < 2) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16, M, n); return RAD_OK;
        case 1: set2d(out, RAD_BF16, M, hc * n); return RAD_OK;
        case 2: set2d(out, RAD_F32,  M, hc); return RAD_OK;
        case 3: set2d(out, RAD_F32,  M, hc * hc); return RAD_OK;
        case 4: set2d(out, RAD_BF16, M, hc * n); return RAD_OK;
        case 5: set2d(out, RAD_F32,  M, hc); return RAD_OK;
        case 6: set2d(out, RAD_BF16, M, n); return RAD_OK;
        case 7: set1d(out, RAD_F32,  n); return RAD_OK;
        case 8: set2d(out, RAD_BF16, M, n); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_ar_gather_mhc_pcn(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M  = sh_pint(p, n_p, "M"), n = sh_pint(p, n_p, "n");
    const int64_t hc = sh_pint(p, n_p, "hc"), tk = sh_pint(p, n_p, "top_k");
    if (M <= 0 || n <= 0 || hc < 2 || tk < 1) return RAD_E_SHAPE;
    switch (opd) {
        case 0:  set2d(out, RAD_BF16, M * tk, n); return RAD_OK;
        case 1:  set2d(out, RAD_F32,  M, tk); return RAD_OK;
        case 2:  set1d(out, RAD_I32,  M * tk); return RAD_OK;
        case 3:  set2d(out, RAD_BF16, M, n); return RAD_OK;
        case 4:  set2d(out, RAD_BF16, M, 1); return RAD_OK;
        case 5:  set2d(out, RAD_BF16, M, n); return RAD_OK;
        case 6:  set2d(out, RAD_BF16, M, hc * n); return RAD_OK;
        case 7:  set2d(out, RAD_F32,  M, hc); return RAD_OK;
        case 8:  set2d(out, RAD_F32,  M, hc * hc); return RAD_OK;
        case 9:  set2d(out, RAD_BF16, M, hc * n); return RAD_OK;
        case 10: set2d(out, RAD_F32,  M, hc); return RAD_OK;
        case 11: set2d(out, RAD_BF16, M, n); return RAD_OK;
        case 12: set1d(out, RAD_F32,  n); return RAD_OK;
        case 13: set2d(out, RAD_BF16, M, n); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_router_scored_topk_scatter(const RadParam* p, int n_p, int opd,
                                                         RadOpdDesc* out) {
    const int64_t M  = sh_pint(p, n_p, "M");
    const int64_t ne = sh_pint(p, n_p, "n_expert");
    const int64_t nl = sh_pint(p, n_p, "n_local", ne);
    const int64_t k  = sh_pint(p, n_p, "top_k");
    if (M <= 0 || ne <= 0 || nl <= 0 || k <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_F32,  M, ne); return RAD_OK;
        case 1: set1d(out, RAD_F32,  ne); return RAD_OK;
        case 2: set2d(out, RAD_I32,  M, k); return RAD_OK;
        case 3: set2d(out, RAD_F32,  M, k); return RAD_OK;
        case 4: set1d(out, RAD_I32,  M * k); return RAD_OK;
        case 5: set1d(out, RAD_I32,  nl + 1); return RAD_OK;
        case 6: set1d(out, RAD_I32,  nl); return RAD_OK;
        case 7: set2d(out, RAD_BF16, M, 1); return RAD_OK;
        case 8: set1d(out, RAD_I32,  M * k); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_gemm_nt_ggml_pair(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M  = sh_pint(p, n_p, "M");
    const int64_t N  = sh_pint(p, n_p, "N");
    const int64_t N2 = sh_pint(p, n_p, "N2");
    const int64_t K  = sh_pint(p, n_p, "K");
    if (M <= 0 || N <= 0 || N2 <= 0 || K <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16, M, K); return RAD_OK;
        case 1: set2d(out, RAD_BF16, N, K); return RAD_OK;
        case 2: set2d(out, RAD_BF16, N2, K); return RAD_OK;
        case 3: set2d(out, RAD_BF16, M, N); return RAD_OK;
        case 4: set2d(out, RAD_BF16, M, N2); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_rmsnorm_rope_rt_kv_store(const RadParam* p, int n_p, int opd,
                                                       RadOpdDesc* out) {
    const int64_t M   = sh_pint(p, n_p, "M");
    const int64_t n   = sh_pint(p, n_p, "n");
    const int64_t rot = sh_pint(p, n_p, "rot");
    const int64_t bs  = sh_pint(p, n_p, "block_size", 16);
    if (M <= 0 || n <= 0 || rot <= 0 || bs <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16, M, n); return RAD_OK;
        case 1: set1d(out, RAD_F32,  n); return RAD_OK;
        case 2: set2d(out, RAD_F32,  M, rot); return RAD_OK;
        case 3: set1d(out, RAD_I32,  M); return RAD_OK;
        case 4: set1d(out, RAD_I32,  M); return RAD_OK;
        case 5:
            std::memset(out, 0, sizeof *out);
            out->dtype = RAD_BF16; out->rank = 4;
            out->shape[0] = 1; out->shape[1] = 1; out->shape[2] = bs; out->shape[3] = n;
            return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_index_score(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M     = sh_pint(p, n_p, "M");
    const int64_t H     = sh_pint(p, n_p, "heads");
    const int64_t Dm    = sh_pint(p, n_p, "dim");
    const int64_t ratio = sh_pint(p, n_p, "ratio", 1);
    const int64_t W     = sh_pint(p, n_p, "width");
    const int kf        = rad_kvf_parse(sh_pstr(p, n_p, "key_format"));
    if (M <= 0 || H <= 0 || Dm <= 0 || ratio <= 0 || W <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16, M, H * Dm); return RAD_OK;
        case 1: set2d(out, RAD_BF16, M, H); return RAD_OK;
        case 2:
            std::memset(out, 0, sizeof *out);
            out->dtype = kf == RAD_KVF_E4M3_UE8M0_32 ? RAD_F8E4M3 : RAD_BF16;
            out->rank = 4;
            out->shape[0] = 1; out->shape[1] = 1; out->shape[2] = ratio;
            out->shape[3] = (kf == RAD_KVF_E4M3_UE8M0_32 ? rad_kvf_bytes(kf, Dm) : Dm) / ratio;
            return RAD_OK;
        case 3: set2d(out, RAD_I32, 1, W); return RAD_OK;
        case 4: set1d(out, RAD_I32, M); return RAD_OK;
        case 5: set1d(out, RAD_I32, 2); return RAD_OK;
        case 6: set2d(out, RAD_F32, M, W); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_index_topk(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M     = sh_pint(p, n_p, "M");
    const int64_t W     = sh_pint(p, n_p, "width");
    const int64_t K     = sh_pint(p, n_p, "topk");
    const int64_t block = sh_pint(p, n_p, "block", 8);
    if (M <= 0 || W <= 0 || K <= 0 || block <= 0) return RAD_E_SHAPE;
    const int64_t kw = ((W + block - 1) / block + 31) / 32;
    switch (opd) {
        case 0: set2d(out, RAD_F32, M, W); return RAD_OK;
        case 1: set2d(out, RAD_I32, M, kw); return RAD_OK;
        case 2: set1d(out, RAD_I32, M); return RAD_OK;
        case 3: set2d(out, RAD_I32, M, K); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_dspark_walk_step(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M     = sh_pint(p, n_p, "M");
    const int64_t steps = sh_pint(p, n_p, "steps");
    const int64_t R     = sh_pint(p, n_p, "rank");
    const int64_t V     = sh_pint(p, n_p, "n_vocab");
    const int64_t N     = sh_pint(p, n_p, "N");
    const int64_t world = sh_pint(p, n_p, "world", 1);
    const int64_t sh    = sh_pint(p, n_p, "succ_sharded", 0);
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || world <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_F32,  M * steps, N); return RAD_OK;
        case 1: set1d(out, RAD_I32,  M); return RAD_OK;
        case 2: set2d(out, RAD_F32,  M, 4 * world); return RAD_OK;
        case 3: set2d(out, RAD_BF16, V, R); return RAD_OK;
        case 4: set2d(out, RAD_BF16, sh ? N : V, R); return RAD_OK;
        case 5: set2d(out, RAD_F32,  M, 4); return RAD_OK;
        case 6: set2d(out, RAD_I32,  M, steps); return RAD_OK;
        case 7: set1d(out, RAD_F32,  4); return RAD_OK;
        case 8: set1d(out, RAD_F32,  4); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_moe_gemm_q(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M     = sh_pint(p, n_p, "M");
    const int64_t N     = sh_pint(p, n_p, "N");
    const int64_t K     = sh_pint(p, n_p, "K");
    const int64_t ne    = sh_pint(p, n_p, "n_expert");
    const int64_t tk    = sh_pint(p, n_p, "top_k");
    const int64_t agrp  = sh_pint(p, n_p, "a_group", 128);
    const int64_t n_odd = sh_pint(p, n_p, "N_odd", N);
    const int64_t k_odd = sh_pint(p, n_p, "K_odd", K);
    const char* ao      = sh_pstr(p, n_p, "a_order");
    const bool sorted_a = ao && !std::strcmp(ao, "sorted");
    if (M <= 0 || N <= 0 || K <= 0 || ne <= 0 || tk <= 0 || agrp <= 0) return RAD_E_SHAPE;
    const int64_t T = M * tk;
    const int64_t arows = sorted_a ? T : M;
    const int64_t maxN = N > n_odd ? N : n_odd;
    const int64_t maxK = K > k_odd ? K : k_odd;
    switch (opd) {
        case 0: set2d(out, RAD_F8E4M3, arows, maxK); return RAD_OK;
        case 1: set2d(out, RAD_F32,    arows, maxK / agrp); return RAD_OK;
        case 2: set3d(out, RAD_FP4E2M1, (ne + 1) / 2, N, K); return RAD_OK;
        case 3: set3d(out, RAD_U8,      (ne + 1) / 2, N, K / 32); return RAD_OK;
        case 4: set1d(out, RAD_I32,    T); return RAD_OK;
        case 5: set1d(out, RAD_I32,    ne + 1); return RAD_OK;
        case 6: set3d(out, RAD_FP4E2M1, ne / 2, n_odd, k_odd); return RAD_OK;
        case 7: set3d(out, RAD_U8,      ne / 2, n_odd, k_odd / 32); return RAD_OK;
        case 8: set2d(out, RAD_BF16,   T, maxN); return RAD_OK;
        case 9: set1d(out, RAD_I32,    1); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_swiglu_clamped_quant_fp8(const RadParam* p, int n_p, int opd,
                                                       RadOpdDesc* out) {
    const int64_t M = sh_pint(p, n_p, "M"), n = sh_pint(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16,   M, 2 * n); return RAD_OK;
        case 1: set2d(out, RAD_F8E4M3, M, n); return RAD_OK;
        case 2: set2d(out, RAD_F32,    M, (n + 127) / 128); return RAD_OK;
        case 3: set2d(out, RAD_BF16,   M, n); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_rope_rt(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M   = sh_pint(p, n_p, "M");
    const int64_t nh  = sh_pint(p, n_p, "n_head");
    const int64_t hd  = sh_pint(p, n_p, "head_dim");
    const int64_t rot = sh_pint(p, n_p, "rot");
    if (M <= 0 || nh <= 0 || hd <= 0 || rot <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16, M, nh * hd); return RAD_OK;
        case 1: set2d(out, RAD_F32,  M, rot); return RAD_OK;
        case 2: set1d(out, RAD_I32,  M); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}

extern "C" int r4d_shape_ds41_gemm_nt_f32(const RadParam* p, int n_p, int opd, RadOpdDesc* out) {
    const int64_t M = sh_pint(p, n_p, "M");
    const int64_t N = sh_pint(p, n_p, "N");
    const int64_t K = sh_pint(p, n_p, "K");
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_SHAPE;
    switch (opd) {
        case 0: set2d(out, RAD_BF16, M, K); return RAD_OK;
        case 1: set2d(out, RAD_BF16, N, K); return RAD_OK;
        case 2: set2d(out, RAD_F32,  M, N); return RAD_OK;
        default: return RAD_E_SHAPE;
    }
}
