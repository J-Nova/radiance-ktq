// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
#pragma once
#include "../../common/r4d_chain.h"

/* Chained launch cap for libr4d_qwen4moe: up to 32 token rows. */
constexpr long long kR4dChainMaxRows = 32;
inline bool r4d_chain_rows_ok(long long rows) { return rows <= kR4dChainMaxRows; }

/* Entry scalar D-cache flush for chained kernels that touch s[0:1] kernel arguments
 * (weight preload or early PCIe link wake) ahead of r4d_chain_wait(). Splits the entry
 * basic block on an opaque uniform SGPR predicate so LLVM CodeGenPrepare sinks all
 * !invariant.load kernarg reads behind s_dcache_inv + s_wait_kmcnt 0x0. */
#if defined(__HIP__) && !defined(R4D_CHAIN_SURVEY_NO_SCALAR)
#if defined(__GFX12__)
#define R4D_CHAIN_PREWAIT_FLUSH()                                              \
    do {                                                                       \
        r4d_chain_flush_scalar();                                              \
        unsigned r4d_z_ = 0u;                                                  \
        asm volatile("" : "+s"(r4d_z_));                                       \
        if (__builtin_expect(r4d_z_ != 0u, 0)) return;                         \
    } while (0)
#else
#define R4D_CHAIN_PREWAIT_FLUSH()                                              \
    do {                                                                       \
        r4d_chain_flush_scalar();                                              \
    } while (0)
#endif
#else
#define R4D_CHAIN_PREWAIT_FLUSH() do {} while (0)
#endif
