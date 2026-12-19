// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_args.h (v2.10.1), modified for KTQ.
/* r4d_args.h -- RadArgs parameter and operand helpers for libr4d_deepseek41.
 * Pure host-safe header (no HIP includes). */
#ifndef R4D_DS41_ARGS_H
#define R4D_DS41_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline int r4d_geti(const RadArgs* a, const char* k, long long* out) {
    return rad_args_geti(a, k, out);
}

static inline long long r4d_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* r4d_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline double r4d_getf(const RadArgs* a, const char* k, double dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
        if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        if (a->p[i].kind == RAD_P_STR && a->p[i].sval && a->p[i].sval[0]) {
            char* end = nullptr;
            const double v = std::strtod(a->p[i].sval, &end);
            return (end && end != a->p[i].sval) ? v : dflt;
        }
        return dflt;
    }
    return dflt;
}

static inline long long r4d_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return rad_param_geti(p, n_p, k, dflt);
}

static inline const char* r4d_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }
static inline const void* r4d_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* r4d_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long long r4d_numel(const RadTensor* t) { return rad_tensor_numel(t); }
static inline int r4d_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

static inline long long r4d_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long r4d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? r4d_row_pitch(t) : -1;
}

static inline int r4d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

static inline int r4d_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_R4D_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}

static inline int r4d_refused(int code, const char* file, int line) {
    if (r4d_trace_on()) std::fprintf(stderr, "[r4d_ds41] %s:%d refused -> %d\n", file, line, code);
    return code;
}

#define R4D_NO(code) r4d_refused((code), __FILE__, __LINE__)

static inline int r4d_ar_dtype_code(const char* s) {
    if (!s) return -1;
    if (!std::strcmp(s, "bf16")) return 0;
    if (!std::strcmp(s, "fp16") || !std::strcmp(s, "f16")) return 1;
    if (!std::strcmp(s, "fp32") || !std::strcmp(s, "f32")) return 2;
    return -1;
}

static inline int r4d_ag_dtype_code(const char* s) {
    if (!s) return -1;
    if (!std::strcmp(s, "bf16")) return 0;
    if (!std::strcmp(s, "fp16") || !std::strcmp(s, "f16")) return 1;
    if (!std::strcmp(s, "fp32") || !std::strcmp(s, "f32") || !std::strcmp(s, "i32")) return 2;
    if (!std::strcmp(s, "i8") || !std::strcmp(s, "u8") || !std::strcmp(s, "fp8_e4m3")) return 3;
    return -1;
}

static inline int r4d_ag_esize(int code) {
    return code == 2 ? 4 : (code == 3 ? 1 : 2);
}

#endif /* R4D_DS41_ARGS_H */
