// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_gdp_update_rsplit.hip: Row-split chained GDP recurrent decode/verify kernel for gfx1201.
 *
 * Uses GVS=8 rows/WG x 16 lanes/row (128 threads/WG = 4 waves/WG), launching 96 WGs/seq at TP2
 * and 192 WGs/seq at TP1. Each thread holds 8 state floats (two 16B float4 accesses per row)
 * with zero spills, an occupancy-gated fused anchor replay path, and level-2 r4dchain support.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gfx12_occupancy.h"
#include "r4d_plugin.h"

namespace {

constexpr int kGkd   = 128;
constexpr int kGvs   = 8;
constexpr int kRowL  = 16;
constexpr int kUThr  = kGvs * kRowL;   /* 128 threads = 4 waves/WG; 96 WGs/seq at TP2, 192 at TP1 */
constexpr int kMaxN  = 4;

enum {
    GP_Q = 0, GP_K = 1, GP_V = 2, GP_A = 3, GP_B = 4,
    GP_ALOG = 5, GP_DTB = 6, GP_STATE = 7, GP_IDX = 8, GP_CU = 9,
};

struct NemoGdpArgs {
    const uint16_t *q, *k, *v, *a, *b;
    long qp, kp, vp, ap, bp, op;
    const float *alog, *dtb;
    float* state;
    long ss0, ss1, slots;
    const int* sidx;
    long is0, is1, iw;
    const int *cu, *acc, *init;
    uint16_t* o;
    int H, V, n, verify, anchor;
    float scale, eps;
    int N;
    unsigned int* sync_ctr;
    int sync_cap;
};

struct GdpSyncInst {
    unsigned int* ctr = nullptr;
    int cap = 0;
    int safe_max_wgs = 0;
    int safe_max_wgs_64 = 0;
    int safe_max_wgs_128 = 0;
};

static bool want_gdp_fuse_replay() {
    const char* e = std::getenv("RADIANCE_NEMO_GDP_FUSE_REPLAY");
    return !(e && e[0] == '0' && !e[1]);
}

static int gdp_dec_wgs_pref() {
    const char* e = std::getenv("RADIANCE_NEMO_GDP_DEC_WGS");
    if (e && *e) {
        const int v = std::atoi(e);
        if (v == 64 || v == 96 || v == 128) return v;
    }
    return 64;
}

__device__ __forceinline__ float bfv(uint16_t h) {
    return __builtin_bit_cast(float, (unsigned)h << 16);
}
__device__ __forceinline__ uint16_t bf_rne(float f) {
    unsigned u = __builtin_bit_cast(unsigned, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float softplus20(float x) {
    if (x > 20.0f) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}
__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float wave_sum_f(float x) {
    return r4d_wave_sum(x);
}
__device__ __forceinline__ float row16_sum_f(float x) {
    x = r4d_dpp_xor_add<0x161>(x);
    x = r4d_dpp_xor_add<0x162>(x);
    x = r4d_dpp_xor_add<0x164>(x);
    x = r4d_dpp_xor_add<0x168>(x);
    return x;
}

__device__ __forceinline__ void gdp_update_rsplit_body(NemoGdpArgs g) {
    __shared__ float kn[kMaxN + 1][kGkd];
    const int sl   = (int)blockIdx.x;
    const int h    = (int)blockIdx.y;
    const int s    = (int)blockIdx.z;
    const int tid  = (int)threadIdx.x;
    const int part = tid & (kRowL - 1);
    const int e    = sl * kGvs + (tid >> 4);
    const int w    = tid >> 5;
    const int lane = tid & 31;

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0) return;
    const int na = g.acc ? g.acc[s] : 1;
    const int rcol = g.verify && !g.anchor ? na - 1 : 0;
    if (rcol < 0 || rcol >= g.iw) return;
    const long read = g.sidx[(long)s * g.is0 + (long)rcol * g.is1];
    const long fac  = g.anchor ? g.sidx[(long)s * g.is0 + 3L * g.is1] : -1L;
    uint16_t* const orow = g.o + (long)h * g.V + e;
    if (read < 0 || (g.anchor && fac < 0)) {
        if (part == 0)
            for (int t = b0; t < e0; ++t) orow[(long)t * g.op] = 0;
        return;
    }
    if (read >= g.slots || fac >= g.slots) return;

    const bool warm = !g.init || g.init[s] != 0;
    const int n = g.n;
    const int R = 1 + n * (kGkd + g.V + 1);
    float S[8];
    const float neg_exp_alog = -expf(g.alog[h]);
    const float dtb = g.dtb[h];

    for (int t = b0; t < e0; ++t) {
        float vv[kMaxN], bt[kMaxN];
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {
            vv[j] = j < n ? bfv(g.v[(long)t * g.vp + (long)(h * n + j) * g.V + e]) : 0.f;
            bt[j] = j < n ? sigmoidf_(bfv(g.b[(long)t * g.bp + h * n + j])) : 0.f;
        }
        const float ax = bfv(g.a[(long)t * g.ap + h]);

        uint2 kq[2];
#pragma unroll
        for (int zz = 0; zz < 2; ++zz) {
            const int z = w + zz * 4;
            kq[zz] = make_uint2(0u, 0u);
            if (z <= n) {
                const uint16_t* src = z < n ? g.k + (long)t * g.kp + (long)(h * n + z) * kGkd
                                            : g.q + (long)t * g.qp + (long)h * kGkd;
                kq[zz] = *(const uint2*)(src + lane * 4);
            }
        }
        if (t == b0) {
            const float* sp = g.state + read * g.ss0 + (long)h * g.ss1 + (long)e * kGkd;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float4 x = warm ? *(const float4*)(sp + 4 * (part + 16 * m))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                S[4 * m + 0] = x.x;
                S[4 * m + 1] = x.y;
                S[4 * m + 2] = x.z;
                S[4 * m + 3] = x.w;
            }
        }
#pragma unroll
        for (int zz = 0; zz < 2; ++zz) {
            const int z = w + zz * 4;
            if (z > n) break;
            const uint2 wv = kq[zz];
            const float x0 = bfv((uint16_t)(wv.x & 0xffffu));
            const float x1 = bfv((uint16_t)(wv.x >> 16));
            const float x2 = bfv((uint16_t)(wv.y & 0xffffu));
            const float x3 = bfv((uint16_t)(wv.y >> 16));
            const float ss = wave_sum_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float r  = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
            *(float4*)&kn[z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
        }
        lds_barrier();

        const float gdec  = neg_exp_alog * softplus20(ax + dtb);
        const float alpha = expf(gdec);
#pragma unroll
        for (int d = 0; d < 8; ++d) S[d] *= alpha;

        for (int j = 0; j < n; ++j) {
            const float4 k0 = *(const float4*)&kn[j][4 * part];
            const float4 k1 = *(const float4*)&kn[j][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
            p0 = __builtin_fmaf(S[1], k0.y, p0);
            p1 = __builtin_fmaf(S[5], k1.y, p1);
            p0 = __builtin_fmaf(S[2], k0.z, p0);
            p1 = __builtin_fmaf(S[6], k1.z, p1);
            p0 = __builtin_fmaf(S[3], k0.w, p0);
            p1 = __builtin_fmaf(S[7], k1.w, p1);
            const float pred = row16_sum_f(p0 + p1);
            const float u    = bt[j] * (vv[j] - pred);
            S[0] = __builtin_fmaf(u, k0.x, S[0]);
            S[1] = __builtin_fmaf(u, k0.y, S[1]);
            S[2] = __builtin_fmaf(u, k0.z, S[2]);
            S[3] = __builtin_fmaf(u, k0.w, S[3]);
            S[4] = __builtin_fmaf(u, k1.x, S[4]);
            S[5] = __builtin_fmaf(u, k1.y, S[5]);
            S[6] = __builtin_fmaf(u, k1.z, S[6]);
            S[7] = __builtin_fmaf(u, k1.w, S[7]);
        }

        {
            const float4 q0 = *(const float4*)&kn[n][4 * part];
            const float4 q1 = *(const float4*)&kn[n][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], q0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], q1.x, 0.f);
            p0 = __builtin_fmaf(S[1], q0.y, p0);
            p1 = __builtin_fmaf(S[5], q1.y, p1);
            p0 = __builtin_fmaf(S[2], q0.z, p0);
            p1 = __builtin_fmaf(S[6], q1.z, p1);
            p0 = __builtin_fmaf(S[3], q0.w, p0);
            p1 = __builtin_fmaf(S[7], q1.w, p1);
            const float o = row16_sum_f(p0 + p1);
            if (part == 0) orow[(long)t * g.op] = bf_rne(o);
        }

        if (g.anchor) {
            if ((long)(t - b0 + 1) * R <= (long)g.V * kGkd) {
                float* rb = g.state + fac * g.ss0 + (long)h * g.ss1 + (long)(t - b0) * R;
                if (sl == 0 && tid == 0) rb[0] = gdec;
                for (int j = 0; j < n; ++j) {
                    float* kb = rb + 1 + j * (kGkd + g.V + 1);
                    if (sl == 0) kb[tid] = kn[j][tid];
                    if (sl == 0 && tid == 0) kb[kGkd + g.V] = bt[j];
                    if (part == 0) kb[kGkd + e] = vv[j];
                }
            }
        }

        const int wcol = g.verify ? t - b0 : 0;
        if (!g.anchor && (g.verify || t + 1 == e0) && wcol < g.iw) {
            const long wr = g.sidx[(long)s * g.is0 + (long)wcol * g.is1];
            if (wr >= 0 && wr < g.slots) {
                float* sp = g.state + wr * g.ss0 + (long)h * g.ss1 + (long)e * kGkd;
#pragma unroll
                for (int m = 0; m < 2; ++m)
                    *(float4*)(sp + 4 * (part + 16 * m)) =
                        make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
            }
        }
        lds_barrier();
    }
}

__device__ __forceinline__ void gdp_replay_rsplit_body(NemoGdpArgs g) {
    __shared__ float kn[kMaxN][kGkd];
    const int sl   = (int)blockIdx.x;
    const int h    = (int)blockIdx.y;
    const int s    = (int)blockIdx.z;
    const int tid  = (int)threadIdx.x;
    const int part = tid & (kRowL - 1);
    const int e    = sl * kGvs + (tid >> 4);

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0) return;
    const long anc = g.sidx[(long)s * g.is0];
    const long fac = g.sidx[(long)s * g.is0 + 3L * g.is1];
    if (anc < 0 || anc >= g.slots || fac < 0 || fac >= g.slots) return;

    const bool warm = !g.init || g.init[s] != 0;
    const int n = g.n;
    const int R = 1 + n * (kGkd + g.V + 1);
    const int na = g.acc ? g.acc[s] : 1;
    float* const arow = g.state + anc * g.ss0 + (long)h * g.ss1 + (long)e * kGkd;
    float S[8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float4 x = warm ? *(const float4*)(arow + 4 * (part + 16 * m))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m + 0] = x.x;
        S[4 * m + 1] = x.y;
        S[4 * m + 2] = x.z;
        S[4 * m + 3] = x.w;
    }

    if (warm) {
        const float* fb = g.state + fac * g.ss0 + (long)h * g.ss1;
        for (int i = 0; i < na; ++i) {
            const float* rb = fb + (long)i * R;
            const float alpha = expf(rb[0]);
#pragma unroll
            for (int d = 0; d < 8; ++d) S[d] *= alpha;
            for (int j = 0; j < n; ++j) {
                const float* kb = rb + 1 + j * (kGkd + g.V + 1);
                kn[j][tid] = kb[tid];
            }
            lds_barrier();
            for (int j = 0; j < n; ++j) {
                const float* kb = rb + 1 + j * (kGkd + g.V + 1);
                const float vj = kb[kGkd + e], bt = kb[kGkd + g.V];
                const float4 k0 = *(const float4*)&kn[j][4 * part];
                const float4 k1 = *(const float4*)&kn[j][4 * (part + 16)];
                float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
                float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
                p0 = __builtin_fmaf(S[1], k0.y, p0);
                p1 = __builtin_fmaf(S[5], k1.y, p1);
                p0 = __builtin_fmaf(S[2], k0.z, p0);
                p1 = __builtin_fmaf(S[6], k1.z, p1);
                p0 = __builtin_fmaf(S[3], k0.w, p0);
                p1 = __builtin_fmaf(S[7], k1.w, p1);
                const float pred = row16_sum_f(p0 + p1);
                const float u    = bt * (vj - pred);
                S[0] = __builtin_fmaf(u, k0.x, S[0]);
                S[1] = __builtin_fmaf(u, k0.y, S[1]);
                S[2] = __builtin_fmaf(u, k0.z, S[2]);
                S[3] = __builtin_fmaf(u, k0.w, S[3]);
                S[4] = __builtin_fmaf(u, k1.x, S[4]);
                S[5] = __builtin_fmaf(u, k1.y, S[5]);
                S[6] = __builtin_fmaf(u, k1.z, S[6]);
                S[7] = __builtin_fmaf(u, k1.w, S[7]);
            }
            lds_barrier();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m)
        *(float4*)(arow + 4 * (part + 16 * m)) =
            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
}

template <class CH>
__global__ __launch_bounds__(kUThr)
void nemo_gdp_update_rsplit_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_update_rsplit_body(g);
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kUThr)
void nemo_gdp_replay_rsplit_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_replay_rsplit_body(g);
    if constexpr (CH::on) r4d_chain_done();
}

/* Single-launch fused anchor replay + per-head 8-slice L2 barrier + update (96 WGs/seq at TP2,
 * 192 at TP1, hardware-occupancy gated, zero state reload). */
__device__ __forceinline__ void gdp_anchor_fused_rsplit_body(NemoGdpArgs g) {
    __shared__ float kn[kMaxN + 1][kGkd];
    const int sl       = (int)blockIdx.x;
    const int n_slices = (int)gridDim.x;
    const int h        = (int)blockIdx.y;
    const int s        = (int)blockIdx.z;
    const int tid      = (int)threadIdx.x;
    const int part     = tid & (kRowL - 1);
    const int e        = sl * kGvs + (tid >> 4);
    const int w        = tid >> 5;
    const int lane     = tid & 31;

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0) return;
    const long anc = g.sidx[(long)s * g.is0];
    const long fac = g.sidx[(long)s * g.is0 + 3L * g.is1];
    uint16_t* const orow = g.o + (long)h * g.V + e;
    if (anc < 0 || fac < 0) {
        if (part == 0)
            for (int t = b0; t < e0; ++t) orow[(long)t * g.op] = 0;
        return;
    }
    if (anc >= g.slots || fac >= g.slots) return;

    const bool warm = !g.init || g.init[s] != 0;
    const int n = g.n;
    const int R = 1 + n * (kGkd + g.V + 1);
    const int na = g.acc ? g.acc[s] : 1;
    float* const arow = g.state + anc * g.ss0 + (long)h * g.ss1 + (long)e * kGkd;

    /* 1. Load anchor state S[8] ONCE into registers. */
    float S[8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float4 x = warm ? *(const float4*)(arow + 4 * (part + 16 * m))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m + 0] = x.x;
        S[4 * m + 1] = x.y;
        S[4 * m + 2] = x.z;
        S[4 * m + 3] = x.w;
    }

    /* 2. Replay accepted factor records in registers and commit updated anchor state to HBM. */
    if (warm) {
        const float* fb = g.state + fac * g.ss0 + (long)h * g.ss1;
        for (int i = 0; i < na; ++i) {
            const float* rb = fb + (long)i * R;
            const float alpha = expf(rb[0]);
#pragma unroll
            for (int d = 0; d < 8; ++d) S[d] *= alpha;
            for (int j = 0; j < n; ++j) {
                const float* kb = rb + 1 + j * (kGkd + g.V + 1);
                kn[j][tid] = kb[tid];
            }
            lds_barrier();
            for (int j = 0; j < n; ++j) {
                const float* kb = rb + 1 + j * (kGkd + g.V + 1);
                const float vj = kb[kGkd + e], bt = kb[kGkd + g.V];
                const float4 k0 = *(const float4*)&kn[j][4 * part];
                const float4 k1 = *(const float4*)&kn[j][4 * (part + 16)];
                float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
                float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
                p0 = __builtin_fmaf(S[1], k0.y, p0);
                p1 = __builtin_fmaf(S[5], k1.y, p1);
                p0 = __builtin_fmaf(S[2], k0.z, p0);
                p1 = __builtin_fmaf(S[6], k1.z, p1);
                p0 = __builtin_fmaf(S[3], k0.w, p0);
                p1 = __builtin_fmaf(S[7], k1.w, p1);
                const float pred = row16_sum_f(p0 + p1);
                const float u    = bt * (vj - pred);
                S[0] = __builtin_fmaf(u, k0.x, S[0]);
                S[1] = __builtin_fmaf(u, k0.y, S[1]);
                S[2] = __builtin_fmaf(u, k0.z, S[2]);
                S[3] = __builtin_fmaf(u, k0.w, S[3]);
                S[4] = __builtin_fmaf(u, k1.x, S[4]);
                S[5] = __builtin_fmaf(u, k1.y, S[5]);
                S[6] = __builtin_fmaf(u, k1.z, S[6]);
                S[7] = __builtin_fmaf(u, k1.w, S[7]);
            }
            lds_barrier();
        }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
        *(float4*)(arow + 4 * (part + 16 * m)) =
            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);

    /* 3. Per-(s, h) L2 atomic barrier across the n_slices slices so all slices finish reading fac
     *    before sl == 0 overwrites fac in step 4. Guaranteed co-resident (grid <= safe_max_wgs). */
    __syncthreads();
    if (tid == 0) {
        unsigned int* const cp = &g.sync_ctr[s * g.H + h];
        const unsigned int ns = (unsigned int)n_slices;
        const unsigned int prev = __hip_atomic_fetch_add(cp, 1u, __ATOMIC_ACQ_REL,
                                                         __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int target = (prev / ns + 1u) * ns;
        while ((int)(__hip_atomic_load(cp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    /* 4. Candidate update loop directly from register-resident S[8] (zero state reload). */
    const float neg_exp_alog = -expf(g.alog[h]);
    const float dtb = g.dtb[h];
    for (int t = b0; t < e0; ++t) {
        float vv[kMaxN], bt[kMaxN];
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {
            vv[j] = j < n ? bfv(g.v[(long)t * g.vp + (long)(h * n + j) * g.V + e]) : 0.f;
            bt[j] = j < n ? sigmoidf_(bfv(g.b[(long)t * g.bp + h * n + j])) : 0.f;
        }
        const float ax = bfv(g.a[(long)t * g.ap + h]);

        uint2 kq[2];
#pragma unroll
        for (int zz = 0; zz < 2; ++zz) {
            const int z = w + zz * 4;
            kq[zz] = make_uint2(0u, 0u);
            if (z <= n) {
                const uint16_t* src = z < n ? g.k + (long)t * g.kp + (long)(h * n + z) * kGkd
                                            : g.q + (long)t * g.qp + (long)h * kGkd;
                kq[zz] = *(const uint2*)(src + lane * 4);
            }
        }
#pragma unroll
        for (int zz = 0; zz < 2; ++zz) {
            const int z = w + zz * 4;
            if (z > n) break;
            const uint2 wv = kq[zz];
            const float x0 = bfv((uint16_t)(wv.x & 0xffffu));
            const float x1 = bfv((uint16_t)(wv.x >> 16));
            const float x2 = bfv((uint16_t)(wv.y & 0xffffu));
            const float x3 = bfv((uint16_t)(wv.y >> 16));
            const float ss = wave_sum_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float r  = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
            *(float4*)&kn[z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
        }
        lds_barrier();

        const float gdec  = neg_exp_alog * softplus20(ax + dtb);
        const float alpha = expf(gdec);
#pragma unroll
        for (int d = 0; d < 8; ++d) S[d] *= alpha;

        for (int j = 0; j < n; ++j) {
            const float4 k0 = *(const float4*)&kn[j][4 * part];
            const float4 k1 = *(const float4*)&kn[j][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
            p0 = __builtin_fmaf(S[1], k0.y, p0);
            p1 = __builtin_fmaf(S[5], k1.y, p1);
            p0 = __builtin_fmaf(S[2], k0.z, p0);
            p1 = __builtin_fmaf(S[6], k1.z, p1);
            p0 = __builtin_fmaf(S[3], k0.w, p0);
            p1 = __builtin_fmaf(S[7], k1.w, p1);
            const float pred = row16_sum_f(p0 + p1);
            const float u    = bt[j] * (vv[j] - pred);
            S[0] = __builtin_fmaf(u, k0.x, S[0]);
            S[1] = __builtin_fmaf(u, k0.y, S[1]);
            S[2] = __builtin_fmaf(u, k0.z, S[2]);
            S[3] = __builtin_fmaf(u, k0.w, S[3]);
            S[4] = __builtin_fmaf(u, k1.x, S[4]);
            S[5] = __builtin_fmaf(u, k1.y, S[5]);
            S[6] = __builtin_fmaf(u, k1.z, S[6]);
            S[7] = __builtin_fmaf(u, k1.w, S[7]);
        }

        {
            const float4 q0 = *(const float4*)&kn[n][4 * part];
            const float4 q1 = *(const float4*)&kn[n][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], q0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], q1.x, 0.f);
            p0 = __builtin_fmaf(S[1], q0.y, p0);
            p1 = __builtin_fmaf(S[5], q1.y, p1);
            p0 = __builtin_fmaf(S[2], q0.z, p0);
            p1 = __builtin_fmaf(S[6], q1.z, p1);
            p0 = __builtin_fmaf(S[3], q0.w, p0);
            p1 = __builtin_fmaf(S[7], q1.w, p1);
            const float o = row16_sum_f(p0 + p1);
            if (part == 0) orow[(long)t * g.op] = bf_rne(o);
        }

        if ((long)(t - b0 + 1) * R <= (long)g.V * kGkd) {
            float* rb = g.state + fac * g.ss0 + (long)h * g.ss1 + (long)(t - b0) * R;
            if (sl == 0 && tid == 0) rb[0] = gdec;
            for (int j = 0; j < n; ++j) {
                float* kb = rb + 1 + j * (kGkd + g.V + 1);
                if (sl == 0) kb[tid] = kn[j][tid];
                if (sl == 0 && tid == 0) kb[kGkd + g.V] = bt[j];
                if (part == 0) kb[kGkd + e] = vv[j];
            }
        }
        lds_barrier();
    }
}

template <class CH>
__global__ __launch_bounds__(kUThr)
void nemo_gdp_anchor_fused_rsplit_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_anchor_fused_rsplit_body(g);
    if constexpr (CH::on) r4d_chain_done();
}

/* Flat-row exact CU-multiple kernels for N=1, H=12, V=64 (H*V=768):
 *   RPB=12 -> 64 WGs x 192 threads (6 waves/WG, 1 WG/CU on 64 CUs)
 *   RPB=6  -> 128 WGs x 96 threads (3 waves/WG, 2 WGs/CU on 64 CUs)
 * Preserves exact F32 recurrence order and bit parity with the 96-WG kGvs=8 path. */
template <int RPB>
__device__ __forceinline__ void gdp_update_flat_body(NemoGdpArgs g) {
    constexpr int kThr = RPB * kRowL;
    constexpr int kWvs = kThr / 32;
    __shared__ float kn[2][kMaxN + 1][kGkd];

    const int blk   = (int)blockIdx.x;
    const int s     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & (kRowL - 1);
    const int r_loc = tid >> 4;
    const int row   = blk * RPB + r_loc;
    const int cur_h = row / g.V;
    const int e     = row - cur_h * g.V;
    const int h0    = (blk * RPB) / g.V;
    const int h1    = (blk * RPB + (RPB - 1)) / g.V;
    const int nh    = (h1 > h0) ? 2 : 1;
    const int hs    = cur_h - h0;
    const int w     = tid >> 5;
    const int lane  = tid & 31;

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0) return;
    const int na = g.acc ? g.acc[s] : 1;
    const int rcol = g.verify && !g.anchor ? na - 1 : 0;
    if (rcol < 0 || rcol >= g.iw) return;
    const long read = g.sidx[(long)s * g.is0 + (long)rcol * g.is1];
    const long fac  = g.anchor ? g.sidx[(long)s * g.is0 + 3L * g.is1] : -1L;
    uint16_t* const orow = g.o + (long)cur_h * g.V + e;
    if (read < 0 || (g.anchor && fac < 0)) {
        if (part == 0)
            for (int t = b0; t < e0; ++t) orow[(long)t * g.op] = 0;
        return;
    }
    if (read >= g.slots || fac >= g.slots) return;

    const bool warm = !g.init || g.init[s] != 0;
    const int n = g.n;
    const int R = 1 + n * (kGkd + g.V + 1);
    const int kq_tot = nh * (n + 1);
    float S[8];
    const float neg_exp_alog = -expf(g.alog[cur_h]);
    const float dtb = g.dtb[cur_h];

    for (int t = b0; t < e0; ++t) {
        float vv[kMaxN], bt[kMaxN];
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {
            vv[j] = j < n ? bfv(g.v[(long)t * g.vp + (long)(cur_h * n + j) * g.V + e]) : 0.f;
            bt[j] = j < n ? sigmoidf_(bfv(g.b[(long)t * g.bp + cur_h * n + j])) : 0.f;
        }
        const float ax = bfv(g.a[(long)t * g.ap + cur_h]);

        if (t == b0) {
            const float* sp = g.state + read * g.ss0 + (long)cur_h * g.ss1 + (long)e * kGkd;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float4 x = warm ? *(const float4*)(sp + 4 * (part + 16 * m))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                S[4 * m + 0] = x.x;
                S[4 * m + 1] = x.y;
                S[4 * m + 2] = x.z;
                S[4 * m + 3] = x.w;
            }
        }
        for (int idx = w; idx < kq_tot; idx += kWvs) {
            const int ih = idx / (n + 1);
            const int z  = idx - ih * (n + 1);
            const int kh = h0 + ih;
            const uint16_t* src = z < n ? g.k + (long)t * g.kp + (long)(kh * n + z) * kGkd
                                        : g.q + (long)t * g.qp + (long)kh * kGkd;
            const uint2 wv = *(const uint2*)(src + lane * 4);
            const float x0 = bfv((uint16_t)(wv.x & 0xffffu));
            const float x1 = bfv((uint16_t)(wv.x >> 16));
            const float x2 = bfv((uint16_t)(wv.y & 0xffffu));
            const float x3 = bfv((uint16_t)(wv.y >> 16));
            const float ss = wave_sum_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float r  = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
            *(float4*)&kn[ih][z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
        }
        lds_barrier();

        const float gdec  = neg_exp_alog * softplus20(ax + dtb);
        const float alpha = expf(gdec);
#pragma unroll
        for (int d = 0; d < 8; ++d) S[d] *= alpha;

        for (int j = 0; j < n; ++j) {
            const float4 k0 = *(const float4*)&kn[hs][j][4 * part];
            const float4 k1 = *(const float4*)&kn[hs][j][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
            p0 = __builtin_fmaf(S[1], k0.y, p0);
            p1 = __builtin_fmaf(S[5], k1.y, p1);
            p0 = __builtin_fmaf(S[2], k0.z, p0);
            p1 = __builtin_fmaf(S[6], k1.z, p1);
            p0 = __builtin_fmaf(S[3], k0.w, p0);
            p1 = __builtin_fmaf(S[7], k1.w, p1);
            const float pred = row16_sum_f(p0 + p1);
            const float u    = bt[j] * (vv[j] - pred);
            S[0] = __builtin_fmaf(u, k0.x, S[0]);
            S[1] = __builtin_fmaf(u, k0.y, S[1]);
            S[2] = __builtin_fmaf(u, k0.z, S[2]);
            S[3] = __builtin_fmaf(u, k0.w, S[3]);
            S[4] = __builtin_fmaf(u, k1.x, S[4]);
            S[5] = __builtin_fmaf(u, k1.y, S[5]);
            S[6] = __builtin_fmaf(u, k1.z, S[6]);
            S[7] = __builtin_fmaf(u, k1.w, S[7]);
        }

        {
            const float4 q0 = *(const float4*)&kn[hs][n][4 * part];
            const float4 q1 = *(const float4*)&kn[hs][n][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], q0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], q1.x, 0.f);
            p0 = __builtin_fmaf(S[1], q0.y, p0);
            p1 = __builtin_fmaf(S[5], q1.y, p1);
            p0 = __builtin_fmaf(S[2], q0.z, p0);
            p1 = __builtin_fmaf(S[6], q1.z, p1);
            p0 = __builtin_fmaf(S[3], q0.w, p0);
            p1 = __builtin_fmaf(S[7], q1.w, p1);
            const float o = row16_sum_f(p0 + p1);
            if (part == 0) orow[(long)t * g.op] = bf_rne(o);
        }

        if (g.anchor) {
            if ((long)(t - b0 + 1) * R <= (long)g.V * kGkd) {
                float* rb = g.state + fac * g.ss0 + (long)cur_h * g.ss1 + (long)(t - b0) * R;
                if (e == 0 && part == 0) rb[0] = gdec;
                for (int j = 0; j < n; ++j) {
                    float* kb = rb + 1 + j * (kGkd + g.V + 1);
                    if (e == 0) {
                        for (int c = part; c < kGkd; c += kRowL) kb[c] = kn[hs][j][c];
                        if (part == 0) kb[kGkd + g.V] = bt[j];
                    }
                    if (part == 0) kb[kGkd + e] = vv[j];
                }
            }
        }

        const int wcol = g.verify ? t - b0 : 0;
        if (!g.anchor && (g.verify || t + 1 == e0) && wcol < g.iw) {
            const long wr = g.sidx[(long)s * g.is0 + (long)wcol * g.is1];
            if (wr >= 0 && wr < g.slots) {
                float* sp = g.state + wr * g.ss0 + (long)cur_h * g.ss1 + (long)e * kGkd;
#pragma unroll
                for (int m = 0; m < 2; ++m)
                    *(float4*)(sp + 4 * (part + 16 * m)) =
                        make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
            }
        }
        lds_barrier();
    }
}

template <int RPB>
__device__ __forceinline__ void gdp_replay_flat_body(NemoGdpArgs g) {
    constexpr int kThr = RPB * kRowL;
    __shared__ float kn[2][kMaxN][kGkd];

    const int blk   = (int)blockIdx.x;
    const int s     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & (kRowL - 1);
    const int r_loc = tid >> 4;
    const int row   = blk * RPB + r_loc;
    const int cur_h = row / g.V;
    const int e     = row - cur_h * g.V;
    const int h0    = (blk * RPB) / g.V;
    const int h1    = (blk * RPB + (RPB - 1)) / g.V;
    const int nh    = (h1 > h0) ? 2 : 1;
    const int hs    = cur_h - h0;

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0) return;
    const long anc = g.sidx[(long)s * g.is0];
    const long fac = g.sidx[(long)s * g.is0 + 3L * g.is1];
    if (anc < 0 || anc >= g.slots || fac < 0 || fac >= g.slots) return;

    const bool warm = !g.init || g.init[s] != 0;
    const int n = g.n;
    const int R = 1 + n * (kGkd + g.V + 1);
    const int na = g.acc ? g.acc[s] : 1;
    float* const arow = g.state + anc * g.ss0 + (long)cur_h * g.ss1 + (long)e * kGkd;
    float S[8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float4 x = warm ? *(const float4*)(arow + 4 * (part + 16 * m))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m + 0] = x.x;
        S[4 * m + 1] = x.y;
        S[4 * m + 2] = x.z;
        S[4 * m + 3] = x.w;
    }

    if (warm) {
        const float* fb_cur = g.state + fac * g.ss0 + (long)cur_h * g.ss1;
        for (int i = 0; i < na; ++i) {
            const float* rb_cur = fb_cur + (long)i * R;
            const float alpha = expf(rb_cur[0]);
#pragma unroll
            for (int d = 0; d < 8; ++d) S[d] *= alpha;
            for (int ih = 0; ih < nh; ++ih) {
                const float* rb_h = g.state + fac * g.ss0 + (long)(h0 + ih) * g.ss1 + (long)i * R;
                for (int j = 0; j < n; ++j) {
                    const float* kb = rb_h + 1 + j * (kGkd + g.V + 1);
                    for (int c = tid; c < kGkd; c += kThr) kn[ih][j][c] = kb[c];
                }
            }
            lds_barrier();
            for (int j = 0; j < n; ++j) {
                const float* kb = rb_cur + 1 + j * (kGkd + g.V + 1);
                const float vj = kb[kGkd + e], bt = kb[kGkd + g.V];
                const float4 k0 = *(const float4*)&kn[hs][j][4 * part];
                const float4 k1 = *(const float4*)&kn[hs][j][4 * (part + 16)];
                float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
                float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
                p0 = __builtin_fmaf(S[1], k0.y, p0);
                p1 = __builtin_fmaf(S[5], k1.y, p1);
                p0 = __builtin_fmaf(S[2], k0.z, p0);
                p1 = __builtin_fmaf(S[6], k1.z, p1);
                p0 = __builtin_fmaf(S[3], k0.w, p0);
                p1 = __builtin_fmaf(S[7], k1.w, p1);
                const float pred = row16_sum_f(p0 + p1);
                const float u    = bt * (vj - pred);
                S[0] = __builtin_fmaf(u, k0.x, S[0]);
                S[1] = __builtin_fmaf(u, k0.y, S[1]);
                S[2] = __builtin_fmaf(u, k0.z, S[2]);
                S[3] = __builtin_fmaf(u, k0.w, S[3]);
                S[4] = __builtin_fmaf(u, k1.x, S[4]);
                S[5] = __builtin_fmaf(u, k1.y, S[5]);
                S[6] = __builtin_fmaf(u, k1.z, S[6]);
                S[7] = __builtin_fmaf(u, k1.w, S[7]);
            }
            lds_barrier();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m)
        *(float4*)(arow + 4 * (part + 16 * m)) =
            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
}

template <int RPB>
__device__ __forceinline__ void gdp_anchor_fused_flat_body(NemoGdpArgs g) {
    constexpr int kThr = RPB * kRowL;
    constexpr int kWvs = kThr / 32;
    __shared__ float kn[2][kMaxN + 1][kGkd];

    const int blk   = (int)blockIdx.x;
    const int s     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & (kRowL - 1);
    const int r_loc = tid >> 4;
    const int row   = blk * RPB + r_loc;
    const int cur_h = row / g.V;
    const int e     = row - cur_h * g.V;
    const int h0    = (blk * RPB) / g.V;
    const int h1    = (blk * RPB + (RPB - 1)) / g.V;
    const int nh    = (h1 > h0) ? 2 : 1;
    const int hs    = cur_h - h0;
    const int w     = tid >> 5;
    const int lane  = tid & 31;

    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0) return;
    const long anc = g.sidx[(long)s * g.is0];
    const long fac = g.sidx[(long)s * g.is0 + 3L * g.is1];
    uint16_t* const orow = g.o + (long)cur_h * g.V + e;
    if (anc < 0 || fac < 0) {
        if (part == 0)
            for (int t = b0; t < e0; ++t) orow[(long)t * g.op] = 0;
        return;
    }
    if (anc >= g.slots || fac >= g.slots) return;

    const bool warm = !g.init || g.init[s] != 0;
    const int n = g.n;
    const int R = 1 + n * (kGkd + g.V + 1);
    const int na = g.acc ? g.acc[s] : 1;
    const int kq_tot = nh * (n + 1);
    float* const arow = g.state + anc * g.ss0 + (long)cur_h * g.ss1 + (long)e * kGkd;

    float S[8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float4 x = warm ? *(const float4*)(arow + 4 * (part + 16 * m))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m + 0] = x.x;
        S[4 * m + 1] = x.y;
        S[4 * m + 2] = x.z;
        S[4 * m + 3] = x.w;
    }

    if (warm) {
        const float* fb_cur = g.state + fac * g.ss0 + (long)cur_h * g.ss1;
        for (int i = 0; i < na; ++i) {
            const float* rb_cur = fb_cur + (long)i * R;
            const float alpha = expf(rb_cur[0]);
#pragma unroll
            for (int d = 0; d < 8; ++d) S[d] *= alpha;
            for (int ih = 0; ih < nh; ++ih) {
                const float* rb_h = g.state + fac * g.ss0 + (long)(h0 + ih) * g.ss1 + (long)i * R;
                for (int j = 0; j < n; ++j) {
                    const float* kb = rb_h + 1 + j * (kGkd + g.V + 1);
                    for (int c = tid; c < kGkd; c += kThr) kn[ih][j][c] = kb[c];
                }
            }
            lds_barrier();
            for (int j = 0; j < n; ++j) {
                const float* kb = rb_cur + 1 + j * (kGkd + g.V + 1);
                const float vj = kb[kGkd + e], bt = kb[kGkd + g.V];
                const float4 k0 = *(const float4*)&kn[hs][j][4 * part];
                const float4 k1 = *(const float4*)&kn[hs][j][4 * (part + 16)];
                float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
                float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
                p0 = __builtin_fmaf(S[1], k0.y, p0);
                p1 = __builtin_fmaf(S[5], k1.y, p1);
                p0 = __builtin_fmaf(S[2], k0.z, p0);
                p1 = __builtin_fmaf(S[6], k1.z, p1);
                p0 = __builtin_fmaf(S[3], k0.w, p0);
                p1 = __builtin_fmaf(S[7], k1.w, p1);
                const float pred = row16_sum_f(p0 + p1);
                const float u    = bt * (vj - pred);
                S[0] = __builtin_fmaf(u, k0.x, S[0]);
                S[1] = __builtin_fmaf(u, k0.y, S[1]);
                S[2] = __builtin_fmaf(u, k0.z, S[2]);
                S[3] = __builtin_fmaf(u, k0.w, S[3]);
                S[4] = __builtin_fmaf(u, k1.x, S[4]);
                S[5] = __builtin_fmaf(u, k1.y, S[5]);
                S[6] = __builtin_fmaf(u, k1.z, S[6]);
                S[7] = __builtin_fmaf(u, k1.w, S[7]);
            }
            lds_barrier();
        }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
        *(float4*)(arow + 4 * (part + 16 * m)) =
            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);

    __syncthreads();
    if (tid == 0) {
        unsigned int* const cp = &g.sync_ctr[s];
        const unsigned int ns = (unsigned int)gridDim.x;
        const unsigned int prev = __hip_atomic_fetch_add(cp, 1u, __ATOMIC_ACQ_REL,
                                                         __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int target = (prev / ns + 1u) * ns;
        while ((int)(__hip_atomic_load(cp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const float neg_exp_alog = -expf(g.alog[cur_h]);
    const float dtb = g.dtb[cur_h];
    for (int t = b0; t < e0; ++t) {
        float vv[kMaxN], bt[kMaxN];
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {
            vv[j] = j < n ? bfv(g.v[(long)t * g.vp + (long)(cur_h * n + j) * g.V + e]) : 0.f;
            bt[j] = j < n ? sigmoidf_(bfv(g.b[(long)t * g.bp + cur_h * n + j])) : 0.f;
        }
        const float ax = bfv(g.a[(long)t * g.ap + cur_h]);

        for (int idx = w; idx < kq_tot; idx += kWvs) {
            const int ih = idx / (n + 1);
            const int z  = idx - ih * (n + 1);
            const int kh = h0 + ih;
            const uint16_t* src = z < n ? g.k + (long)t * g.kp + (long)(kh * n + z) * kGkd
                                        : g.q + (long)t * g.qp + (long)kh * kGkd;
            const uint2 wv = *(const uint2*)(src + lane * 4);
            const float x0 = bfv((uint16_t)(wv.x & 0xffffu));
            const float x1 = bfv((uint16_t)(wv.x >> 16));
            const float x2 = bfv((uint16_t)(wv.y & 0xffffu));
            const float x3 = bfv((uint16_t)(wv.y >> 16));
            const float ss = wave_sum_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float r  = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
            *(float4*)&kn[ih][z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
        }
        lds_barrier();

        const float gdec  = neg_exp_alog * softplus20(ax + dtb);
        const float alpha = expf(gdec);
#pragma unroll
        for (int d = 0; d < 8; ++d) S[d] *= alpha;

        for (int j = 0; j < n; ++j) {
            const float4 k0 = *(const float4*)&kn[hs][j][4 * part];
            const float4 k1 = *(const float4*)&kn[hs][j][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], k0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], k1.x, 0.f);
            p0 = __builtin_fmaf(S[1], k0.y, p0);
            p1 = __builtin_fmaf(S[5], k1.y, p1);
            p0 = __builtin_fmaf(S[2], k0.z, p0);
            p1 = __builtin_fmaf(S[6], k1.z, p1);
            p0 = __builtin_fmaf(S[3], k0.w, p0);
            p1 = __builtin_fmaf(S[7], k1.w, p1);
            const float pred = row16_sum_f(p0 + p1);
            const float u    = bt[j] * (vv[j] - pred);
            S[0] = __builtin_fmaf(u, k0.x, S[0]);
            S[1] = __builtin_fmaf(u, k0.y, S[1]);
            S[2] = __builtin_fmaf(u, k0.z, S[2]);
            S[3] = __builtin_fmaf(u, k0.w, S[3]);
            S[4] = __builtin_fmaf(u, k1.x, S[4]);
            S[5] = __builtin_fmaf(u, k1.y, S[5]);
            S[6] = __builtin_fmaf(u, k1.z, S[6]);
            S[7] = __builtin_fmaf(u, k1.w, S[7]);
        }

        {
            const float4 q0 = *(const float4*)&kn[hs][n][4 * part];
            const float4 q1 = *(const float4*)&kn[hs][n][4 * (part + 16)];
            float p0 = __builtin_fmaf(S[0], q0.x, 0.f);
            float p1 = __builtin_fmaf(S[4], q1.x, 0.f);
            p0 = __builtin_fmaf(S[1], q0.y, p0);
            p1 = __builtin_fmaf(S[5], q1.y, p1);
            p0 = __builtin_fmaf(S[2], q0.z, p0);
            p1 = __builtin_fmaf(S[6], q1.z, p1);
            p0 = __builtin_fmaf(S[3], q0.w, p0);
            p1 = __builtin_fmaf(S[7], q1.w, p1);
            const float o = row16_sum_f(p0 + p1);
            if (part == 0) orow[(long)t * g.op] = bf_rne(o);
        }

        if ((long)(t - b0 + 1) * R <= (long)g.V * kGkd) {
            float* rb = g.state + fac * g.ss0 + (long)cur_h * g.ss1 + (long)(t - b0) * R;
            if (e == 0 && part == 0) rb[0] = gdec;
            for (int j = 0; j < n; ++j) {
                float* kb = rb + 1 + j * (kGkd + g.V + 1);
                if (e == 0) {
                    for (int c = part; c < kGkd; c += kRowL) kb[c] = kn[hs][j][c];
                    if (part == 0) kb[kGkd + g.V] = bt[j];
                }
                if (part == 0) kb[kGkd + e] = vv[j];
            }
        }
        lds_barrier();
    }
}

template <int RPB, class CH>
__global__ __launch_bounds__(RPB * kRowL)
void nemo_gdp_update_flat_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_update_flat_body<RPB>(g);
    if constexpr (CH::on) r4d_chain_done();
}

template <int RPB, class CH>
__global__ __launch_bounds__(RPB * kRowL)
void nemo_gdp_replay_flat_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_replay_flat_body<RPB>(g);
    if constexpr (CH::on) r4d_chain_done();
}

template <int RPB, class CH>
__global__ __launch_bounds__(RPB * kRowL)
void nemo_gdp_anchor_fused_flat_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_anchor_fused_flat_body<RPB>(g);
    if constexpr (CH::on) r4d_chain_done();
}

long long gdp_rows(const RadTensor* t, long long T, long long width) {
    if (!t || !t->data || t->rank < 1 || t->shape[0] != T) return -1;
    long long inner = 1;
    for (uint32_t i = 1; i < t->rank; ++i) inner *= t->shape[i];
    if (t->rank == 1) inner = 1;
    if (inner != width) return -1;
    long long span = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != span) return -1;
        span *= t->shape[i];
    }
    return t->rank >= 2 ? t->stride[0] : width;
}

bool al16(const void* p) { return (((uintptr_t)p) & 15u) == 0u; }

int seqs_of(const RadTensor* cu, int* out_n) {
    if (!cu || !cu->data || cu->dtype != RAD_I32 || cu->rank != 1 || cu->shape[0] < 2 ||
        cu->stride[0] != 1)
        return R4D_NO(RAD_E_SHAPE);
    const long long n = cu->shape[0] - 1;
    if (n < 1 || n > 65535) return R4D_NO(RAD_E_SHAPE);
    *out_n = (int)n;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_nemo_gdp_update_init(const RadParam* /*p*/, int /*n_p*/,
                                            int /*rank*/, int /*world_size*/, void** out_inst) {
    if (!out_inst) return RAD_E_INVAL;
    auto* inst = new (std::nothrow) GdpSyncInst();
    if (!inst) return RAD_E_NOMEM;
    inst->cap = 256;
    inst->safe_max_wgs = 0;
    inst->safe_max_wgs_64 = 0;
    inst->safe_max_wgs_128 = 0;
    int dev = 0, num_cus = 0, b_ch = 0, b_un = 0;
    if (hipGetDevice(&dev) == hipSuccess &&
        hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
        num_cus > 0) {
        if (r4d_gfx12_occupancy_max_blocks(
                &b_ch, nemo_gdp_anchor_fused_rsplit_kernel<r4dchain>, kUThr, 0) == hipSuccess &&
            r4d_gfx12_occupancy_max_blocks(
                &b_un, nemo_gdp_anchor_fused_rsplit_kernel<R4dUnchained>, kUThr, 0) == hipSuccess &&
            b_ch > 0 && b_un > 0) {
            inst->safe_max_wgs = num_cus * (b_ch < b_un ? b_ch : b_un);
        }
        int b64_ch = 0, b64_un = 0, b128_ch = 0, b128_un = 0;
        if (r4d_gfx12_occupancy_max_blocks(
                &b64_ch, nemo_gdp_anchor_fused_flat_kernel<12, r4dchain>, 12 * kRowL, 0) == hipSuccess &&
            r4d_gfx12_occupancy_max_blocks(
                &b64_un, nemo_gdp_anchor_fused_flat_kernel<12, R4dUnchained>, 12 * kRowL, 0) == hipSuccess &&
            b64_ch > 0 && b64_un > 0) {
            inst->safe_max_wgs_64 = num_cus * (b64_ch < b64_un ? b64_ch : b64_un);
        }
        if (r4d_gfx12_occupancy_max_blocks(
                &b128_ch, nemo_gdp_anchor_fused_flat_kernel<6, r4dchain>, 6 * kRowL, 0) == hipSuccess &&
            r4d_gfx12_occupancy_max_blocks(
                &b128_un, nemo_gdp_anchor_fused_flat_kernel<6, R4dUnchained>, 6 * kRowL, 0) == hipSuccess &&
            b128_ch > 0 && b128_un > 0) {
            inst->safe_max_wgs_128 = num_cus * (b128_ch < b128_un ? b128_ch : b128_un);
        }
    }
    const size_t ctr_bytes = (size_t)inst->cap * 3u * sizeof(unsigned int);
    if (hipMalloc(&inst->ctr, ctr_bytes) != hipSuccess) {
        delete inst;
        return RAD_E_NOMEM;
    }
    if (hipMemset(inst->ctr, 0, ctr_bytes) != hipSuccess) {
        (void)hipFree(inst->ctr);
        delete inst;
        return RAD_E_DEVICE;
    }
    *out_inst = inst;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_gdp_update_fini(void* inst) {
    auto* p = static_cast<GdpSyncInst*>(inst);
    if (!p) return;
    if (p->ctr) (void)hipFree(p->ctr);
    delete p;
}

extern "C" int r4d_rad_nemo_gdp_update_rsplit(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 13) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 10; ++i)
        if (!r4d_opt(a, i)) return R4D_NO(RAD_E_INVAL);
    const RadTensor* o = r4d_opt(a, 12);
    if (!o) return R4D_NO(RAD_E_INVAL);
    const RadTensor* acc  = r4d_opt(a, 10);
    const RadTensor* init = r4d_opt(a, 11);

    NemoGdpArgs g{};
    const long long H = r4d_geti_or(a, "heads", 0);
    const long long K = r4d_geti_or(a, "head_k", 0);
    const long long V = r4d_geti_or(a, "head_v", 0);
    const long long n = r4d_geti_or(a, "householder", 0);
    if (K != kGkd || V < kGvs || V > 128 || (V % kGvs) != 0 || n < 1 || n > kMaxN ||
        H < 1 || H > 65535)
        return R4D_NO(RAD_E_SHAPE);

    const char* mode = r4d_gets(a, "mode");
    if (!mode) return R4D_NO(RAD_E_INVAL);
    if (!std::strcmp(mode, "verify")) g.verify = 1;
    else if (std::strcmp(mode, "prefill")) return R4D_NO(RAD_E_INVAL);
    const char* form = r4d_gets(a, "state_form");
    if (form && std::strcmp(form, "anchor") && std::strcmp(form, "per_candidate"))
        return R4D_NO(RAD_E_INVAL);
    g.anchor = g.verify && form && !std::strcmp(form, "anchor");

    g.scale = (float)r4d_getf(a, "scale", 1.0);
    g.eps   = (float)r4d_getf(a, "l2_eps", 1e-6);
    if (!std::isfinite(g.scale) || !std::isfinite(g.eps) || g.eps <= 0.0f) return R4D_NO(RAD_E_SHAPE);

    const RadTensor *q  = r4d_opt(a, GP_Q),    *k  = r4d_opt(a, GP_K),
                    *v  = r4d_opt(a, GP_V),    *ga = r4d_opt(a, GP_A),
                    *gb = r4d_opt(a, GP_B),    *al = r4d_opt(a, GP_ALOG),
                    *dt = r4d_opt(a, GP_DTB),  *st = r4d_opt(a, GP_STATE),
                    *idx = r4d_opt(a, GP_IDX), *cu = r4d_opt(a, GP_CU);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        ga->dtype != RAD_BF16 || gb->dtype != RAD_BF16 || o->dtype != RAD_BF16 ||
        al->dtype != RAD_F32 || dt->dtype != RAD_F32 || st->dtype != RAD_F32 ||
        idx->dtype != RAD_I32 || (acc && acc->dtype != RAD_I32) ||
        (init && init->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    int N = 0;
    if (const int rc = seqs_of(cu, &N); rc != RAD_OK) return rc;
    const long long T = q->rank >= 1 ? q->shape[0] : 0;
    if (T < 1 || T * n >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);

    const long long qp = gdp_rows(q, T, H * K);
    const long long kp = gdp_rows(k, T, H * n * K);
    const long long vp = gdp_rows(v, T, H * n * V);
    const long long ap = gdp_rows(ga, T, H);
    const long long bp = gdp_rows(gb, T, H * n);
    const long long op = gdp_rows(o, T, H * V);
    if (qp < 0 || kp < 0 || vp < 0 || ap < 0 || bp < 0 || op < 0) return R4D_NO(RAD_E_STRIDE);
    if (!al16(q->data) || !al16(k->data) || (qp & 7) || (kp & 7)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
        return R4D_NO(RAD_E_SHAPE);
    if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K)
        return R4D_NO(RAD_E_SHAPE);
    if (st->stride[3] != 1 || st->stride[2] != K || (st->stride[0] & 3) || (st->stride[1] & 3) ||
        !al16(st->data))
        return R4D_NO(RAD_E_STRIDE);
    if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1) return R4D_NO(RAD_E_SHAPE);
    if ((acc && (r4d_numel(acc) < N || acc->stride[acc->rank - 1] != 1)) ||
        (init && (r4d_numel(init) < N || init->stride[init->rank - 1] != 1)))
        return R4D_NO(RAD_E_SHAPE);

    g.q = (const uint16_t*)q->data;  g.k = (const uint16_t*)k->data;
    g.v = (const uint16_t*)v->data;  g.a = (const uint16_t*)ga->data;
    g.b = (const uint16_t*)gb->data; g.o = (uint16_t*)o->data;
    g.qp = qp; g.kp = kp; g.vp = vp; g.ap = ap; g.bp = bp; g.op = op;
    g.alog = (const float*)al->data; g.dtb = (const float*)dt->data;
    g.state = (float*)st->data; g.ss0 = st->stride[0]; g.ss1 = st->stride[1]; g.slots = st->shape[0];
    g.sidx = (const int*)idx->data; g.is0 = idx->stride[0]; g.is1 = idx->stride[1]; g.iw = idx->shape[1];
    g.cu = (const int*)cu->data;
    g.acc = acc ? (const int*)acc->data : nullptr;
    g.init = init ? (const int*)init->data : nullptr;
    g.H = (int)H; g.V = (int)V; g.n = (int)n; g.N = N;

    if (g.anchor && (g.iw < 4 || 6 * (1 + n * (kGkd + V + 1)) > V * kGkd)) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t stream = (hipStream_t)s;
    const GdpSyncInst* inst = static_cast<const GdpSyncInst*>(a->instance);
    const int dec_wgs = gdp_dec_wgs_pref();

    if (N == 1 && H == 12 && V == 64 && (dec_wgs == 64 || dec_wgs == 128)) {
        if (dec_wgs == 64) {
            const dim3 fgrid(64u, 1u, 1u);
            const dim3 fblk(12u * kRowL);
            if (g.anchor && inst && inst->ctr && N <= inst->cap &&
                64 <= inst->safe_max_wgs_64 && want_gdp_fuse_replay()) {
                g.sync_ctr = inst->ctr + inst->cap;
                g.sync_cap = inst->cap;
                return ch
                    ? R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_kernel<12, r4dchain>), fgrid, fblk, 0, g)
                    : R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_kernel<12, R4dUnchained>), fgrid, fblk, 0, g);
            }
            if (g.anchor) {
                const int rcr = ch
                    ? R4D_EMIT(stream, (nemo_gdp_replay_flat_kernel<12, r4dchain>), fgrid, fblk, 0, g)
                    : R4D_EMIT(stream, (nemo_gdp_replay_flat_kernel<12, R4dUnchained>), fgrid, fblk, 0, g);
                if (rcr != RAD_OK) return rcr;
            }
            return ch
                ? R4D_EMIT(stream, (nemo_gdp_update_flat_kernel<12, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_update_flat_kernel<12, R4dUnchained>), fgrid, fblk, 0, g);
        }
        const dim3 fgrid(128u, 1u, 1u);
        const dim3 fblk(6u * kRowL);
        if (g.anchor && inst && inst->ctr && N <= inst->cap &&
            128 <= inst->safe_max_wgs_128 && want_gdp_fuse_replay()) {
            g.sync_ctr = inst->ctr + 2 * inst->cap;
            g.sync_cap = inst->cap;
            return ch
                ? R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_kernel<6, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_kernel<6, R4dUnchained>), fgrid, fblk, 0, g);
        }
        if (g.anchor) {
            const int rcr = ch
                ? R4D_EMIT(stream, (nemo_gdp_replay_flat_kernel<6, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_replay_flat_kernel<6, R4dUnchained>), fgrid, fblk, 0, g);
            if (rcr != RAD_OK) return rcr;
        }
        return ch
            ? R4D_EMIT(stream, (nemo_gdp_update_flat_kernel<6, r4dchain>), fgrid, fblk, 0, g)
            : R4D_EMIT(stream, (nemo_gdp_update_flat_kernel<6, R4dUnchained>), fgrid, fblk, 0, g);
    }

    const dim3 grid((unsigned)(V / kGvs), (unsigned)H, (unsigned)N);
    const long long total_wgs = (V / kGvs) * H * (long long)N;
    if (g.anchor && inst && inst->ctr && (long long)N * H <= (long long)inst->cap &&
        total_wgs <= (long long)inst->safe_max_wgs && want_gdp_fuse_replay()) {
        g.sync_ctr = inst->ctr;
        g.sync_cap = inst->cap;
        return ch
            ? R4D_EMIT(stream, (nemo_gdp_anchor_fused_rsplit_kernel<r4dchain>), grid, dim3(kUThr), 0, g)
            : R4D_EMIT(stream, (nemo_gdp_anchor_fused_rsplit_kernel<R4dUnchained>), grid, dim3(kUThr), 0, g);
    }

    if (g.anchor) {
        const int rcr = ch
            ? R4D_EMIT(stream, (nemo_gdp_replay_rsplit_kernel<r4dchain>), grid, dim3(kUThr), 0, g)
            : R4D_EMIT(stream, (nemo_gdp_replay_rsplit_kernel<R4dUnchained>), grid, dim3(kUThr), 0, g);
        if (rcr != RAD_OK) return rcr;
    }
    return ch
        ? R4D_EMIT(stream, (nemo_gdp_update_rsplit_kernel<r4dchain>), grid, dim3(kUThr), 0, g)
        : R4D_EMIT(stream, (nemo_gdp_update_rsplit_kernel<R4dUnchained>), grid, dim3(kUThr), 0, g);
}
