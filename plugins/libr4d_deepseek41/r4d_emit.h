// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_emit.h (v2.10.1), modified for KTQ.
// r4d_emit.h -- typed hipLaunchKernel wrapper for libr4d_deepseek41.
#ifndef R4D_DS41_EMIT_H
#define R4D_DS41_EMIT_H

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <tuple>

#include "rad_abi.h"
#include "r4d_args.h"

extern const void** r4d_ds41_dispatch_log;
extern int          r4d_ds41_dispatch_cap;
extern int          r4d_ds41_dispatch_n;

template <class... P, class... A>
inline int r4d_emit(RadStream stream, void (*kernel)(P...), dim3 grid, dim3 block,
                    uint32_t shared_bytes, const A&... args) {
    static_assert(sizeof...(P) == sizeof...(A),
                  "a kernel argument list must match the kernel parameter list");
    const void* func = (const void*)kernel;
    std::tuple<P...> vals(static_cast<P>(args)...);
    void* params[sizeof...(P) + 1];
    std::apply([&](P&... v) {
        int i = 0;
        ((params[i++] = (void*)&v), ...);
    }, vals);
    params[sizeof...(P)] = nullptr;

    if (r4d_ds41_dispatch_log) {
        if (r4d_ds41_dispatch_n < r4d_ds41_dispatch_cap) r4d_ds41_dispatch_log[r4d_ds41_dispatch_n] = func;
        ++r4d_ds41_dispatch_n;
    }
    if (r4d_trace_on()) {
        static constexpr size_t kSize[] = { sizeof(P)..., 0 };
        char line[1024];
        int  o = snprintf(line, sizeof line,
                          "[r4d_ds41] emit %p grid=%ux%ux%u block=%ux%ux%u lds=%u np=%u",
                          func, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                          shared_bytes, (unsigned)sizeof...(P));
        for (size_t k = 0; k < sizeof...(P) && o > 0 && o < (int)sizeof line - 32; ++k) {
            unsigned long long v = 0;
            memcpy(&v, params[k], kSize[k] > 8 ? 8 : kSize[k]);
            o += snprintf(line + o, sizeof line - (size_t)o, " %u:%llx", (unsigned)kSize[k], v);
        }
        std::fprintf(stderr, "%s\n", line);
        std::fflush(stderr);
    }
    const int rc = hipLaunchKernel(func, grid, block, params, shared_bytes,
                                   (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    if (r4d_trace_on()) { std::fprintf(stderr, "[r4d_ds41] ret %p %d\n", func, rc); std::fflush(stderr); }
    return rc;
}

#ifndef R4D_EMIT
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) \
    r4d_emit((stream), (kernel), (grid), (block), (uint32_t)(lds), __VA_ARGS__)
#endif

#define R4D_CH_EMIT(chain, ...)                                                                    \
    ((chain) ? [&] { using CH = r4dchain; return R4D_EMIT(__VA_ARGS__); }()                        \
             : [&] { using CH = R4dUnchained; return R4D_EMIT(__VA_ARGS__); }())

#endif /* R4D_DS41_EMIT_H */
