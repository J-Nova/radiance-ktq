// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_args.h -- shared parameter, operand, and alignment helpers for libr4d_museglimmer. */
#ifndef R4D_MUSEGLIMMER_ARGS_H
#define R4D_MUSEGLIMMER_ARGS_H

#include "../../common/r4d/r4d_args.h"

#include <cstdlib>
#include <cstring>

static inline bool r4d_chain_unbounded(void) {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && *e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 ||
                             std::strcmp(e, "false") == 0));
    }();
    return on;
}

#endif /* R4D_MUSEGLIMMER_ARGS_H */
