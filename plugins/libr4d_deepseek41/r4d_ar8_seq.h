// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance kernelcommon/rad_gpu_ar_wide.h and libr4d/r4d_ar_mhc_pcn.hip (v2.10.1), modified for KTQ.
/* r4d_ar8_seq.h -- 8-rank sequence counters, device-resident peer table handshake, and zero-spill
 * exact mHC PCN row arithmetic shared across libr4d_deepseek41 collective kernels. */
#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r4d_common.h"
#include "r4d_ds41_dev.h"

#define R4D_AR8_MAX_BLOCKS 64
#define R4D_AR8_SPIN_MAX   4000000000ULL

/* Device-resident 8-rank peer table: passed as a single pointer (2 SGPRs) instead of 45 SGPRs. */
struct Ds41Ar8PeerTab {
    int4*         scratch[7];
    unsigned int* flags[7];
    int4*         my_base;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    unsigned int* tail;
    unsigned int* gate_ctr;
    int           slot_stride16;
    int           rank[7];
};

__device__ __forceinline__ void r4d_ar8_store_sys_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void r4d_ar8_store_sys_rlx(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned int r4d_ar8_load_sys_rlx(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ float r4d_ar8_to_f(const float& x) { return x; }
__device__ __forceinline__ float r4d_ar8_to_f(const __half& x) { return __half2float(x); }
__device__ __forceinline__ float r4d_ar8_to_f(const __hip_bfloat16& x) { return (float)x; }

__device__ __forceinline__ void r4d_ar8_from_f(float v, float& o) { o = v; }
__device__ __forceinline__ void r4d_ar8_from_f(float v, __half& o) { o = __float2half(v); }
__device__ __forceinline__ void r4d_ar8_from_f(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

__device__ __forceinline__ void r4d_ar8_seq_take(unsigned int* __restrict__ ctrs,
                                                 unsigned int nbw,
                                                 unsigned int& s_seq, unsigned int& s_slot,
                                                 unsigned int steps = 1u) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = nt > 32u ? 32u : 0u;
    if (tid == 0) s_seq = atomicAdd(&ctrs[b], steps) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    lds_barrier();
}

__device__ __forceinline__ void r4d_ar8_seq_take_nbt(unsigned int* __restrict__ ctrs,
                                                     unsigned int nbw, int nbt,
                                                     unsigned int& s_seq, unsigned int& s_slot) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = nt > 32u ? 32u : 0u;
    if (b < (unsigned int)nbt && tid == 0) s_seq = atomicAdd(&ctrs[b], 1u) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    lds_barrier();
}

__device__ __forceinline__ void r4d_ar8_drain(int drain) {
    if (drain == 1) __threadfence_system();
    else if (drain == 3) {
#if defined(__GFX12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
    }
}

__device__ __forceinline__ void r4d_ar8_acquire(int acq) {
    if (acq == 1) __threadfence_system();
    else if (acq != 2) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

template <int WS>
__device__ __forceinline__ void r4d_ar8_link_wake(const Ds41Ar8PeerTab* __restrict__ ptab) {
    if (threadIdx.x != 0) return;
#pragma unroll 1
    for (int p = 0; p < WS - 1; ++p)
        r4d_ar8_store_sys_rlx(&ptab->flags[p][(size_t)WS * R4D_AR8_MAX_BLOCKS], 1u);
}

/* ABI 53 collective early link-gate release (rad_kernel_collective() == 2):
 * Read the engine's host-resident 64-bit link gate word once on kernel start, then decrement it
 * atomically at system scope once the last participating block observes final peer arrival. */
__device__ __forceinline__ unsigned int r4d_ar8_link_word(const long long* gate, unsigned int tid) {
    return gate && tid == 0u
        ? (unsigned int)(__hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) & 1LL)
        : 0u;
}

__device__ __forceinline__ void r4d_ar8_link_landed(long long* gate, unsigned int armed,
                                                    unsigned int* ctr, unsigned int nb,
                                                    unsigned int tid) {
    if (!gate || tid != 0u) return;
    const unsigned int prev = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u != nb) return;
    __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (armed)
        __hip_atomic_fetch_add(gate, -1LL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

template <int WS>
__device__ __forceinline__ void r4d_ar8_handshake(const Ds41Ar8PeerTab* __restrict__ ptab,
                                                  unsigned int* __restrict__ my_flags,
                                                  unsigned int b, int rank, unsigned int val,
                                                  int drain, int acq, int pub) {
    r4d_ar8_drain(drain);
    __syncthreads();
    const unsigned int tid = threadIdx.x;
    if (tid == 0u) {
        if (drain == 2) __threadfence_system();
        if (pub) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll 1
            for (int p = 0; p < WS - 1; ++p)
                r4d_ar8_store_sys_rlx(
                    &ptab->flags[p][(size_t)b * (size_t)WS + (size_t)(unsigned int)rank], val);
        } else {
#pragma unroll 1
            for (int p = 0; p < WS - 1; ++p)
                r4d_ar8_store_sys_rel(
                    &ptab->flags[p][(size_t)b * (size_t)WS + (size_t)(unsigned int)rank], val);
        }
    }
    if (tid < (unsigned int)(WS - 1)) {
        const unsigned int* f =
            &my_flags[(size_t)b * (size_t)WS + (size_t)(unsigned int)ptab->rank[tid]];
        unsigned long long z = 0;
        while ((int)(r4d_ar8_load_sys_rlx(f) - val) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > R4D_AR8_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    r4d_ar8_acquire(acq);
}

/* Ascending-rank FP32 fold without holding 8 separate pointer pairs in SGPRs. */
template <int WS, typename T, int LANES>
__device__ __forceinline__ int4 r4d_ar8_vsum_base(
    const int4* __restrict__ my_slot_base, size_t slot_stride16,
    const int4* __restrict__ self_src, int rank, size_t k) {
    float acc[LANES];
#pragma unroll
    for (int j = 0; j < LANES; ++j) acc[j] = 0.0f;
#pragma unroll 1
    for (int r = 0; r < WS; ++r) {
        const int4* sp = (r == rank) ? self_src : (my_slot_base + (size_t)r * slot_stride16);
        const int4 v = sp[k];
        const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
        for (int j = 0; j < LANES; ++j) acc[j] += r4d_ar8_to_f(pv[j]);
    }
    int4 o;
    T* po = reinterpret_cast<T*>(&o);
#pragma unroll
    for (int j = 0; j < LANES; ++j) r4d_ar8_from_f(acc[j], po[j]);
    return o;
}

constexpr uint32_t kDs41PcnWave = 32;

struct Ds41PcnLds {
    float sum[1024 / kDs41PcnWave];
    float pj[8];
    float pk[8];
    float cb[8][8];
};

template <uint32_t NW>
__device__ __forceinline__ float ds41_pcn_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kDs41PcnWave - 1u), wave = threadIdx.x / kDs41PcnWave;
    if (lane == 0u) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll 1
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* Exact mhc_post_collapse_rmsnorm row arithmetic (bit-identical to stock r4d_ar_mhc_pcn.hip).
 * Stores pj/pk/cb in LDS (320 bytes) so HCM=4 and HCM=8 both compile with 0 SGPR/VGPR spills. */
template <bool WF32, uint32_t THR, int HCM>
__device__ __forceinline__ void ds41_ar_mhc_pcn_row(
    const uint16_t* __restrict__ xir, const uint16_t* __restrict__ hr,
    const float* __restrict__ po_r, const float* __restrict__ cb_r, uint16_t* __restrict__ orow,
    const float* __restrict__ pr_r, int pst, uint16_t* __restrict__ xr, const void* __restrict__ w,
    uint16_t* __restrict__ yr, uint32_t n, int hc, float eps, float wadd, float mult,
    Ds41PcnLds& lds) {
    const uint32_t tid = threadIdx.x;
    if (tid < (uint32_t)hc) {
        lds.pj[tid] = pr_r[(long)tid * pst];
        lds.pk[tid] = po_r[tid];
    }
    if (tid < (uint32_t)(hc * hc)) {
        const int j = (int)(tid / (uint32_t)hc);
        const int k = (int)(tid - (uint32_t)j * (uint32_t)hc);
        lds.cb[j][k] = cb_r[tid];
    }
    lds_barrier();

    constexpr int kCols = (HCM <= 4) ? 5 : 4;
    const bool one = n <= (uint32_t)kCols * THR;
    float xv[kCols], gv[kCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = tid; i0 < n; i0 += (uint32_t)kCols * THR) {
#pragma unroll 1
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            const uint32_t ic = i < n ? i : (n - 1u);
            const float xif = bf16_to_f32(xir[ic]);
            gv[c] = WF32 ? ((const float*)w)[ic] : bf16_to_f32(((const uint16_t*)w)[ic]);
            float v = 0.0f;
#pragma unroll 1
            for (int k = 0; k < hc; ++k) {
                float u = 0.0f;
#pragma unroll 1
                for (int j = 0; j < hc; ++j)
                    u += lds.cb[j][k] * bf16_to_f32(hr[(long)j * n + ic]);
                u += lds.pk[k] * xif;
                const uint16_t o = f32_to_bf16(u);
                if (i < n) orow[(long)k * n + i] = o;
                v += lds.pj[k] * bf16_to_f32(o);
            }
            const uint16_t b = ds_bf16_rne(v);
            xv[c] = bf16_to_f32(b);
            if (i < n) {
                if (xr) xr[i] = b;
                ss += xv[c] * xv[c];
            }
        }
    }
    ss = ds41_pcn_block_sum<THR / kDs41PcnWave>(ss, lds.sum);
    const float s = rsqrtf(ss / (float)n + eps);
    if (one) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = tid + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
        return;
    }
#pragma unroll 1
    for (uint32_t i0 = tid; i0 < n; i0 += (uint32_t)kCols * THR) {
#pragma unroll 1
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            if (i < n) {
                const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
                uint16_t xb = 0u;
                if (xr) {
                    xb = xr[i];
                } else {
                    float v = 0.0f;
#pragma unroll 1
                    for (int k = 0; k < hc; ++k)
                        v += lds.pj[k] * bf16_to_f32(orow[(long)k * n + i]);
                    xb = ds_bf16_rne(v);
                }
                yr[i] = f32_to_bf16(bf16_to_f32(xb) * s * (g + wadd) * mult);
            }
        }
    }
}
