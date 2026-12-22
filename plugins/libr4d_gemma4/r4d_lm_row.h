// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_lm_row.h -- stored row geometry of the 8-bit lm_head (r4d.i8lm.r128).
 * Pure C++ (no HIP) so layout hooks and device entrypoints share one definition. */
#pragma once

#include <cstdint>

namespace g4_lm {

/* Bytes one stored int8 lm_head row occupies: K codes, then K/128 bf16 block scales,
 * padded to a 16-byte boundary. K must be a multiple of 128. */
inline int64_t lm_row_bytes(int64_t K) {
    const int64_t used = K + 2 * (K / 128);
    return (used + 15) & ~(int64_t)15;
}

}  /* namespace g4_lm */
