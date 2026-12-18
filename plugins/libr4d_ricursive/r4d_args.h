// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernels/libr4d and arch/common (v2.9.0), modified for KTQ.
/* r4d_args.h -- shared parameter, operand, and contiguity helpers for libr4d_ricursive.
 *
 * Pure host-safe helpers over rad_abi.h and rad_plugin.h (no HIP dependency), so host table and
 * shape units compile and test without ROCm.
 */
#ifndef R4D_ARGS_H
#define R4D_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* Parameter access over RadArgs and RadParam. */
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

static inline const char* r4d_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

/* Operand access. */
static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }

static inline long long r4d_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}

static inline long long r4d_numel(const RadTensor* t) { return rad_tensor_numel(t); }

/* Dense row-major contiguity over the whole tensor. */
static inline int r4d_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

/* Contiguous in every axis except the leading one; returns stride[0] in elements, or -1. */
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

/* [rows..., n] read as (rows, n): returns row pitch in elements, or -1 if unpitched. */
static inline long long r4d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        const long long pitch = t->stride[t->rank - 2];
        if (pitch < n) return -1;
        if (nel > 0) {
            long long expected = pitch;
            for (int i = (int)t->rank - 2; i >= 1; --i) {
                if (t->shape[i] <= 0 || expected > LLONG_MAX / t->shape[i]) return -1;
                expected *= t->shape[i];
                if (t->shape[i - 1] != 1 && t->stride[i - 1] != expected) return -1;
            }
        }
        return pitch;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? r4d_row_pitch(t) : -1;
}

/* Byte alignment check for 16-byte vector loads. */
static inline int r4d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

/* Optional refusal trace controlled by RAD_R4D_TRACE. */
static inline int r4d_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_R4D_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}

static inline int r4d_refused(int code, const char* file, int line) {
    if (r4d_trace_on()) std::fprintf(stderr, "[r4d] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R4D_NO(code) r4d_refused((code), __FILE__, __LINE__)

/* Check an operand's dtype (an absent optional operand passes). */
static inline int r4d_dt(const RadTensor* t, uint32_t want) {
    if (!t) return RAD_OK;
    return t->dtype == want ? RAD_OK : RAD_E_DTYPE;
}
#define R4D_DT(t, want) \
    do { const int _d = r4d_dt((t), (want)); if (_d != RAD_OK) return R4D_NO(_d); } while (0)

/* Map a raw launch return code (0 ok, <0 geometry error, >0 hipError_t) to a RAD status. */
static inline int r4d_raw_status(int rc, const char* file, int line) {
    if (rc == 0) return RAD_OK;
    return r4d_refused(rc < 0 ? RAD_E_SHAPE : RAD_E_DEVICE, file, line);
}
#define R4D_RAW(rc) r4d_raw_status((rc), __FILE__, __LINE__)

#endif  /* R4D_ARGS_H */
