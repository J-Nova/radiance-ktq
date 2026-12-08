// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_args.h -- shared parameter, operand, and alignment helpers for libr4d_bailing.
 *
 * Pure host-safe helpers over rad_abi.h and rad_plugin.h (no HIP dependency), so host table and
 * shape units compile and test without ROCm.
 */
#ifndef R4D_BAILING_ARGS_H
#define R4D_BAILING_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

/* Parameter access over RadArgs and RadParam. */
static inline long long r4d_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* r4d_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline const char* r4d_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

/* Optional operand access. */
static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }

/* Dense row-major contiguity over the whole tensor. */
static inline int r4d_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

/* Byte alignment check for 16-byte vector loads and stores. */
static inline int r4d_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

/* Optional refusal trace controlled by RAD_R4D_TRACE. */
static inline int r4d_trace_on(void) {
    static int on = -1;
    if (on < 0) {
        const char* e = std::getenv("RAD_R4D_TRACE");
        on = (e && *e && *e != '0');
    }
    return on;
}

static inline int r4d_refused(int code, const char* file, int line) {
    if (r4d_trace_on()) std::fprintf(stderr, "[r4d_bailing] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R4D_NO(code) r4d_refused((code), __FILE__, __LINE__)

#endif /* R4D_BAILING_ARGS_H */
