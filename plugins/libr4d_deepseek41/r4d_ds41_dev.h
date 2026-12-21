// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_ds41_dev.h -- DeepSeek-V4.1 device rounding and chain-emit helpers on top of common/r4d/. */
#ifndef R4D_DS41_DEV_H
#define R4D_DS41_DEV_H

#include <cstdlib>

#include "r4d_common.h"
#include "r4d_emit.h"
#include "../../common/r4d_chain.h"

/* Lift 384-wave AQL chain_room() grid caps when running on engines with unbounded chaining. */
static inline bool r4d_ds41_chain_unbounded() {
    const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
    return !(e && e[0] == '0' && !e[1]);
}

/* RNE float -> BF16 with quieted NaNs (matches rad_f32_to_bf16). */
__device__ __forceinline__ uint16_t ds_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float ds_round_bf16(float f) {
    return __uint_as_float((uint32_t)ds_bf16_rne(f) << 16);
}

/* Chained launches only at decode/verify heights (matching stock libr4d/r4d_chain.h and
 * kernelcommon/rad_ar_entry.h) so spinning r4d_chain_wait blocks cannot starve a wide prefill
 * predecessor of WGP slots on gfx12xx. */
constexpr long long kR4dChainMaxRows    = 32;
constexpr long long kR4dArChainMaxElems = 64LL * 8192LL;
inline bool r4d_chain_rows_ok(long long rows) { return rows <= kR4dChainMaxRows; }

#define R4D_CH_EMIT(chain, ...)                                                                    \
    ((chain) ? [&] { using CH = r4dchain; return R4D_EMIT(__VA_ARGS__); }()                        \
             : [&] { using CH = R4dUnchained; return R4D_EMIT(__VA_ARGS__); }())

#endif /* R4D_DS41_DEV_H */
