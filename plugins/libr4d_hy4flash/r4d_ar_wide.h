// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Pearcenator and the RadianceTP4-Lab contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (v2.13.0) and Pearcenator/RadianceTP4-Lab, modified for KTQ.
// r4d_ar_wide.h -- self-contained wide (4-rank) all-reduce transport primitives for libr4d_hy4flash.
#pragma once
#include "r4d_ar_seq.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifndef R4D_AR_SPIN_MAX
#define R4D_AR_SPIN_MAX        100000000ULL
#endif
#define R4D_AR_WIDE_MAX_BLOCKS 64
#define R4D_AR_NB_DESIGN       16
#define R4D_AR_WIDE_MAX_PEERS  7

template <typename S, int NPEERS>
struct R4DArWidePeers {
    S*            scratch[NPEERS];
    unsigned int* flags[NPEERS];
    int           rank[NPEERS];
};

__device__ __forceinline__ void r4d_ar_store_sys_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void r4d_ar_store_sys_rlx(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int r4d_ar_load_sys_rlx(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void r4d_ar_acquire(int acq) {
    if (acq == 1) __threadfence_system();
    else if (acq != 2) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

inline void r4d_ar_check_extent(long p, long need, const char* prefix, const char* what) {
    hipDeviceptr_t base = nullptr;
    size_t sz = 0;
    hipError_t e = hipMemGetAddressRange(&base, &sz, (hipDeviceptr_t)(uintptr_t)p);
    if (e != hipSuccess)
        throw std::runtime_error(std::string(prefix) + ": " + what +
                                 " is not an allocation the runtime can size (" +
                                 hipGetErrorString(e) + ")");
    const long avail = (long)(((char*)base + sz) - (char*)(uintptr_t)p);
    if (avail < need)
        throw std::runtime_error(std::string(prefix) + ": " + what + " backs " +
                                 std::to_string(avail) + " bytes, needs " +
                                 std::to_string(need));
}
