// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_gdp_update_rsplit.hip: Row-split chained GDP recurrent decode/verify kernel for gfx1201.
 *
 * Uses GVS=8 rows/WG x 16 lanes/row (128 threads/WG = 4 waves/WG), launching 96 WGs/seq at TP2
 * and 192 WGs/seq at TP1. Each thread holds 8 state floats (two 16B float4 accesses per row)
 * with zero spills, an occupancy-gated fused anchor replay path, and level-2 r4dchain support.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_gfx12_occupancy.h"
#include "r4d_flash_compute_decl.h"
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
    float decay_lb;
    int has_decay_lb;
    int N;
    unsigned int* sync_ctr;
    int sync_cap;
    int _pad;
};
static_assert(sizeof(NemoGdpArgs) < RAD_CHAIN_KARG_OFF,
              "NemoGdpArgs overlaps chain record");
static_assert((sizeof(NemoGdpArgs) % 8u) == 0u,
              "NemoGdpArgs must have zero tail padding for tape memcmp");

struct GdpSyncInst {
    unsigned int* ctr = nullptr;
    int cap = 0;
    unsigned int* pair_ctr = nullptr;
    int pair_cap = 0;
    std::mutex pair_mu;
    std::vector<unsigned int*> old_pair_ctrs;
    unsigned int* head_ctr = nullptr;
    int head_cap = 0;
    std::mutex head_mu;
    std::vector<unsigned int*> old_head_ctrs;
    float* vs_u = nullptr;
    long long vs_u_cap = 0;
    std::mutex vs_u_mu;
    std::vector<float*> old_vs_u;
    int safe_max_wgs = 0;
    int safe_max_wgs_64 = 0;
    int safe_max_wgs_128 = 0;
    int safe_max_wgs_h10 = 0;
    int safe_max_wgs_h5 = 0;
    int safe_max_wgs_vs = 0;
};

struct NemoGdpFusedArgs {
    const uint16_t *q, *k, *v, *a, *b;
    const float *alog, *dtb;
    float* state;
    const int* sidx;
    const int *cu, *acc, *init;
    uint16_t* o;
    const uint16_t* cw;
    uint16_t* cstate;
    const int* cidx;
    const uint16_t* in_x;
    const uint16_t* ab_w;
    const uint16_t* z_gate;
    const float* o_norm_w;
    int8_t* oq;
    float* os;
    unsigned int* pair_ctr;
    unsigned int* head_ctr;
    float* vs_u;
    int qp, kp, vp, ap, bp, op;
    int ss0, ss1, slots;
    int is0, is1, iw;
    int H, V, n, verify;
    int anchor;
    float scale, eps;
    int N;
    int cw_ld;
    int cs0, cs1, cs2;
    int cslots, cslen;
    int in_xp, ab_wp;
    int K_in;
    int ab_aligned;
    int zp, oqp, osp;
    float norm_eps;
    int o_aligned;
    float decay_lb;
    int has_decay_lb;
    int oq_g256;
    int vs_coop;
    int vs_T;
    int seq_rows, pad_;      /* rows a sequence where all have the same */
};
static_assert(sizeof(NemoGdpFusedArgs) < RAD_CHAIN_KARG_OFF,
              "NemoGdpFusedArgs overlaps chain record");
static_assert((sizeof(NemoGdpFusedArgs) % 8u) == 0u,
              "NemoGdpFusedArgs must have zero tail padding for tape memcmp");

static bool want_gdp_fuse_replay() {
    const char* e = std::getenv("RADIANCE_NEMO_GDP_FUSE_REPLAY");
    return !(e && e[0] == '0' && !e[1]);
}

static bool gdp_chain_unbounded() {
    const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
    return !(e && e[0] == '0' && !e[1]);
}

static int gdp_vs_pref() {
    const char* e = std::getenv("RADIANCE_NEMO_GDP_VS");
    if (e && *e) {
        const int v = std::atoi(e);
        if (v == 1 || v == 4 || v == 8) return v;
    }
    return 0; /* auto */
}

static int gdp_fused22_vsplit_pref() {
    const char* e = std::getenv("RADIANCE_NEMO_GDP_FUSED22_VSPLIT");
    if (e && *e) {
        if (e[0] == '0' && !e[1]) return 0;
        const int v = std::atoi(e);
        if (v == 4 || v == 8) return v;
        if (v == 1) return 1;
    }
    return 1; /* default ON */
}

static bool gdp_vs_coop_enabled() {
    const char* e = std::getenv("RADIANCE_NEMO_GDP_VS_COOP");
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
/* Exact bit-parity with row16_sum_f(p0 + p1) when lanes l and l^16 hold p0 and p1. */
__device__ __forceinline__ float row32_sum_f(float x) {
    x += swap16(x);
    return row16_sum_f(x);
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

        float gdec = neg_exp_alog * softplus20(ax + dtb);
        if (g.has_decay_lb) gdec = fmaxf(gdec, g.decay_lb);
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

        float gdec = neg_exp_alog * softplus20(ax + dtb);
        if (g.has_decay_lb) gdec = fmaxf(gdec, g.decay_lb);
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

        float gdec = neg_exp_alog * softplus20(ax + dtb);
        if (g.has_decay_lb) gdec = fmaxf(gdec, g.decay_lb);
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

        float gdec = neg_exp_alog * softplus20(ax + dtb);
        if (g.has_decay_lb) gdec = fmaxf(gdec, g.decay_lb);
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

/* Flat-row exact 64-CU kernel using 1 full wave32 per row (kRowL=32, 4 state floats/lane)
 * for Flash TP8 (N=1, H=5, V=64, H*V=320 -> 64 WGs x 5 waves = 320 waves, zero idle lanes). */
template <int RPB>
__device__ __forceinline__ void gdp_update_flat_r32_body(NemoGdpArgs g) {
    constexpr int kThr = RPB * 32;
    constexpr int kWvs = RPB;
    __shared__ float kn[2][kMaxN + 1][kGkd];

    const int blk   = (int)blockIdx.x;
    const int s     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & 31;
    const int r_loc = tid >> 5;
    const int row   = blk * RPB + r_loc;
    const int cur_h = row / g.V;
    const int e     = row - cur_h * g.V;
    const int h0    = (blk * RPB) / g.V;
    const int h1    = (blk * RPB + (RPB - 1)) / g.V;
    const int nh    = (h1 > h0) ? 2 : 1;
    const int hs    = cur_h - h0;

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
    float S[4];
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
            const float4 x = warm ? *(const float4*)(sp + 4 * part)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
            S[0] = x.x; S[1] = x.y; S[2] = x.z; S[3] = x.w;
        }
        for (int idx = r_loc; idx < kq_tot; idx += kWvs) {
            const int ih = idx / (n + 1);
            const int z  = idx - ih * (n + 1);
            const int kh = h0 + ih;
            const uint16_t* src = z < n ? g.k + (long)t * g.kp + (long)(kh * n + z) * kGkd
                                        : g.q + (long)t * g.qp + (long)kh * kGkd;
            const uint2 wv = *(const uint2*)(src + part * 4);
            const float x0 = bfv((uint16_t)(wv.x & 0xffffu));
            const float x1 = bfv((uint16_t)(wv.x >> 16));
            const float x2 = bfv((uint16_t)(wv.y & 0xffffu));
            const float x3 = bfv((uint16_t)(wv.y >> 16));
            const float ss = wave_sum_f(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float r  = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
            *(float4*)&kn[ih][z][part * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
        }
        lds_barrier();

        float gdec = neg_exp_alog * softplus20(ax + dtb);
        if (g.has_decay_lb) gdec = fmaxf(gdec, g.decay_lb);
        const float alpha = expf(gdec);
#pragma unroll
        for (int d = 0; d < 4; ++d) S[d] *= alpha;

        for (int j = 0; j < n; ++j) {
            const float4 k0 = *(const float4*)&kn[hs][j][4 * part];
            float p = __builtin_fmaf(S[0], k0.x, 0.f);
            p = __builtin_fmaf(S[1], k0.y, p);
            p = __builtin_fmaf(S[2], k0.z, p);
            p = __builtin_fmaf(S[3], k0.w, p);
            const float pred = row32_sum_f(p);
            const float u    = bt[j] * (vv[j] - pred);
            S[0] = __builtin_fmaf(u, k0.x, S[0]);
            S[1] = __builtin_fmaf(u, k0.y, S[1]);
            S[2] = __builtin_fmaf(u, k0.z, S[2]);
            S[3] = __builtin_fmaf(u, k0.w, S[3]);
        }

        {
            const float4 q0 = *(const float4*)&kn[hs][n][4 * part];
            float p = __builtin_fmaf(S[0], q0.x, 0.f);
            p = __builtin_fmaf(S[1], q0.y, p);
            p = __builtin_fmaf(S[2], q0.z, p);
            p = __builtin_fmaf(S[3], q0.w, p);
            const float o = row32_sum_f(p);
            if (part == 0) orow[(long)t * g.op] = bf_rne(o);
        }

        if (g.anchor) {
            if ((long)(t - b0 + 1) * R <= (long)g.V * kGkd) {
                float* rb = g.state + fac * g.ss0 + (long)cur_h * g.ss1 + (long)(t - b0) * R;
                if (e == 0 && part == 0) rb[0] = gdec;
                for (int j = 0; j < n; ++j) {
                    float* kb = rb + 1 + j * (kGkd + g.V + 1);
                    if (e == 0) {
                        for (int c = part; c < kGkd; c += 32) kb[c] = kn[hs][j][c];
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
                *(float4*)(sp + 4 * part) = make_float4(S[0], S[1], S[2], S[3]);
            }
        }
        lds_barrier();
    }
    (void)kThr;
}

template <int RPB>
__device__ __forceinline__ void gdp_replay_flat_r32_body(NemoGdpArgs g) {
    constexpr int kThr = RPB * 32;
    __shared__ float kn[2][kMaxN][kGkd];

    const int blk   = (int)blockIdx.x;
    const int s     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & 31;
    const int r_loc = tid >> 5;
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
    const float4 x = warm ? *(const float4*)(arow + 4 * part)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    float S[4] = { x.x, x.y, x.z, x.w };

    if (warm) {
        const float* fb_cur = g.state + fac * g.ss0 + (long)cur_h * g.ss1;
        for (int i = 0; i < na; ++i) {
            const float* rb_cur = fb_cur + (long)i * R;
            const float alpha = expf(rb_cur[0]);
#pragma unroll
            for (int d = 0; d < 4; ++d) S[d] *= alpha;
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
                float p = __builtin_fmaf(S[0], k0.x, 0.f);
                p = __builtin_fmaf(S[1], k0.y, p);
                p = __builtin_fmaf(S[2], k0.z, p);
                p = __builtin_fmaf(S[3], k0.w, p);
                const float pred = row32_sum_f(p);
                const float u    = bt * (vj - pred);
                S[0] = __builtin_fmaf(u, k0.x, S[0]);
                S[1] = __builtin_fmaf(u, k0.y, S[1]);
                S[2] = __builtin_fmaf(u, k0.z, S[2]);
                S[3] = __builtin_fmaf(u, k0.w, S[3]);
            }
            lds_barrier();
        }
    }

    *(float4*)(arow + 4 * part) = make_float4(S[0], S[1], S[2], S[3]);
}

template <int RPB>
__device__ __forceinline__ void gdp_anchor_fused_flat_r32_body(NemoGdpArgs g) {
    constexpr int kThr = RPB * 32;
    constexpr int kWvs = RPB;
    __shared__ float kn[2][kMaxN + 1][kGkd];

    const int blk   = (int)blockIdx.x;
    const int s     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & 31;
    const int r_loc = tid >> 5;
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
    const float4 x0 = warm ? *(const float4*)(arow + 4 * part)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
    float S[4] = { x0.x, x0.y, x0.z, x0.w };

    if (warm) {
        const float* fb_cur = g.state + fac * g.ss0 + (long)cur_h * g.ss1;
        for (int i = 0; i < na; ++i) {
            const float* rb_cur = fb_cur + (long)i * R;
            const float alpha = expf(rb_cur[0]);
#pragma unroll
            for (int d = 0; d < 4; ++d) S[d] *= alpha;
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
                float p = __builtin_fmaf(S[0], k0.x, 0.f);
                p = __builtin_fmaf(S[1], k0.y, p);
                p = __builtin_fmaf(S[2], k0.z, p);
                p = __builtin_fmaf(S[3], k0.w, p);
                const float pred = row32_sum_f(p);
                const float u    = bt * (vj - pred);
                S[0] = __builtin_fmaf(u, k0.x, S[0]);
                S[1] = __builtin_fmaf(u, k0.y, S[1]);
                S[2] = __builtin_fmaf(u, k0.z, S[2]);
                S[3] = __builtin_fmaf(u, k0.w, S[3]);
            }
            lds_barrier();
        }
    }
    *(float4*)(arow + 4 * part) = make_float4(S[0], S[1], S[2], S[3]);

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

        for (int idx = r_loc; idx < kq_tot; idx += kWvs) {
            const int ih = idx / (n + 1);
            const int z  = idx - ih * (n + 1);
            const int kh = h0 + ih;
            const uint16_t* src = z < n ? g.k + (long)t * g.kp + (long)(kh * n + z) * kGkd
                                        : g.q + (long)t * g.qp + (long)kh * kGkd;
            const uint2 wv = *(const uint2*)(src + part * 4);
            const float x0_ = bfv((uint16_t)(wv.x & 0xffffu));
            const float x1_ = bfv((uint16_t)(wv.x >> 16));
            const float x2_ = bfv((uint16_t)(wv.y & 0xffffu));
            const float x3_ = bfv((uint16_t)(wv.y >> 16));
            const float ss  = wave_sum_f(x0_ * x0_ + x1_ * x1_ + x2_ * x2_ + x3_ * x3_);
            const float r   = (z < n ? 1.0f : g.scale) * rsqrtf(ss + g.eps);
            *(float4*)&kn[ih][z][part * 4] = make_float4(x0_ * r, x1_ * r, x2_ * r, x3_ * r);
        }
        lds_barrier();

        float gdec = neg_exp_alog * softplus20(ax + dtb);
        if (g.has_decay_lb) gdec = fmaxf(gdec, g.decay_lb);
        const float alpha = expf(gdec);
#pragma unroll
        for (int d = 0; d < 4; ++d) S[d] *= alpha;

        for (int j = 0; j < n; ++j) {
            const float4 k0 = *(const float4*)&kn[hs][j][4 * part];
            float p = __builtin_fmaf(S[0], k0.x, 0.f);
            p = __builtin_fmaf(S[1], k0.y, p);
            p = __builtin_fmaf(S[2], k0.z, p);
            p = __builtin_fmaf(S[3], k0.w, p);
            const float pred = row32_sum_f(p);
            const float u    = bt[j] * (vv[j] - pred);
            S[0] = __builtin_fmaf(u, k0.x, S[0]);
            S[1] = __builtin_fmaf(u, k0.y, S[1]);
            S[2] = __builtin_fmaf(u, k0.z, S[2]);
            S[3] = __builtin_fmaf(u, k0.w, S[3]);
        }

        {
            const float4 q0 = *(const float4*)&kn[hs][n][4 * part];
            float p = __builtin_fmaf(S[0], q0.x, 0.f);
            p = __builtin_fmaf(S[1], q0.y, p);
            p = __builtin_fmaf(S[2], q0.z, p);
            p = __builtin_fmaf(S[3], q0.w, p);
            const float o = row32_sum_f(p);
            if (part == 0) orow[(long)t * g.op] = bf_rne(o);
        }

        if ((long)(t - b0 + 1) * R <= (long)g.V * kGkd) {
            float* rb = g.state + fac * g.ss0 + (long)cur_h * g.ss1 + (long)(t - b0) * R;
            if (e == 0 && part == 0) rb[0] = gdec;
            for (int j = 0; j < n; ++j) {
                float* kb = rb + 1 + j * (kGkd + g.V + 1);
                if (e == 0) {
                    for (int c = part; c < kGkd; c += 32) kb[c] = kn[hs][j][c];
                    if (part == 0) kb[kGkd + g.V] = bt[j];
                }
                if (part == 0) kb[kGkd + e] = vv[j];
            }
        }
        lds_barrier();
    }
}

template <int RPB, class CH>
__global__ __launch_bounds__(RPB * 32)
void nemo_gdp_update_flat_r32_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_update_flat_r32_body<RPB>(g);
    if constexpr (CH::on) r4d_chain_done();
}

template <int RPB, class CH>
__global__ __launch_bounds__(RPB * 32)
void nemo_gdp_replay_flat_r32_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_replay_flat_r32_body<RPB>(g);
    if constexpr (CH::on) r4d_chain_done();
}

template <int RPB, class CH>
__global__ __launch_bounds__(RPB * 32)
void nemo_gdp_anchor_fused_flat_r32_kernel(NemoGdpArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    gdp_anchor_fused_flat_r32_body<RPB>(g);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================ decay-bounded fused-22 path */

__device__ __forceinline__ float gdp_expf(float x) {
    return ex2(x * 1.4426950408889634074f);
}

__device__ __forceinline__ float gdp_sigmoidf(float x) {
    const float e = ex2(-x * 1.4426950408889634074f);
    const float d = 1.0f + e;
    const float r = __builtin_amdgcn_rcpf(d);
    return r == 0.0f ? 0.0f : r * __builtin_fmaf(-d, r, 2.0f);
}

__device__ __forceinline__ float gdp_siluf(float z) {
    return z * gdp_sigmoidf(z);
}

__device__ __forceinline__ int gdp_divn_rt(int x, int n) {
    return n == 3 ? (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1) : (x >> (n >> 1));
}

template <int HN>
__device__ __forceinline__ int gdp_divn_c(int x) {
    if constexpr (HN == 3) return (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1);
    else if constexpr (HN == 2) return x >> 1;
    else return x >> 2;
}

template <int HN>
__device__ __forceinline__ int gdp_divn(int x, int n) {
    if constexpr (HN > 0) return gdp_divn_c<HN>(x);
    else return gdp_divn_rt(x, n);
}

template <int ROWL>
__device__ __forceinline__ float gdp_row_sum(float v) {
    if constexpr (ROWL >= 2)  v = r4d_dpp_xor_add<0x161>(v);
    if constexpr (ROWL >= 4)  v = r4d_dpp_xor_add<0x162>(v);
    if constexpr (ROWL >= 8)  v = r4d_dpp_xor_add<0x164>(v);
    if constexpr (ROWL >= 16) v = r4d_dpp_xor_add<0x168>(v);
    return v;
}

/* One Householder step over an f32 key in LDS (anchor replay). Streams float4s for COLS > 32
 * (THR=128) so 64-col state rows never spill VGPRs. */
template <int COLS, int ROWL>
__device__ __forceinline__ void gdp_step_row_f32(float S[COLS], const float* kj, int part,
                                                 float vj, float bt) {
    constexpr int F4 = COLS / 4;
    if constexpr (COLS <= 32) {
        float kk[COLS];
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            const float4 k0 = *(const float4*)(kj + 4 * (part + ROWL * m));
            kk[4 * m + 0] = k0.x;
            kk[4 * m + 1] = k0.y;
            kk[4 * m + 2] = k0.z;
            kk[4 * m + 3] = k0.w;
            p0 = __builtin_fmaf(S[4 * m + 0], k0.x, p0);
            p1 = __builtin_fmaf(S[4 * m + 1], k0.y, p1);
            p2 = __builtin_fmaf(S[4 * m + 2], k0.z, p2);
            p3 = __builtin_fmaf(S[4 * m + 3], k0.w, p3);
        }
        const float pred = gdp_row_sum<ROWL>((p0 + p1) + (p2 + p3));
        const float u = bt * (vj - pred);
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            S[4 * m + 0] = __builtin_fmaf(u, kk[4 * m + 0], S[4 * m + 0]);
            S[4 * m + 1] = __builtin_fmaf(u, kk[4 * m + 1], S[4 * m + 1]);
            S[4 * m + 2] = __builtin_fmaf(u, kk[4 * m + 2], S[4 * m + 2]);
            S[4 * m + 3] = __builtin_fmaf(u, kk[4 * m + 3], S[4 * m + 3]);
        }
    } else {
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            const float4 k0 = *(const float4*)(kj + 4 * (part + ROWL * m));
            p0 = __builtin_fmaf(S[4 * m + 0], k0.x, p0);
            p1 = __builtin_fmaf(S[4 * m + 1], k0.y, p1);
            p2 = __builtin_fmaf(S[4 * m + 2], k0.z, p2);
            p3 = __builtin_fmaf(S[4 * m + 3], k0.w, p3);
        }
        const float pred = gdp_row_sum<ROWL>((p0 + p1) + (p2 + p3));
        const float u = bt * (vj - pred);
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            const float4 k0 = *(const float4*)(kj + 4 * (part + ROWL * m));
            S[4 * m + 0] = __builtin_fmaf(u, k0.x, S[4 * m + 0]);
            S[4 * m + 1] = __builtin_fmaf(u, k0.y, S[4 * m + 1]);
            S[4 * m + 2] = __builtin_fmaf(u, k0.z, S[4 * m + 2]);
            S[4 * m + 3] = __builtin_fmaf(u, k0.w, S[4 * m + 3]);
        }
    }
}

/* One Householder step over an unnormalized bf16 key in LDS with L2 reciprocal rj factored onto
 * the dot and rank-1 scale. Streams uint2s for COLS > 32 (THR=128) to guarantee 0 VGPR spills. */
template <int COLS, int ROWL>
__device__ __forceinline__ void gdp_step_row_bf16(float S[COLS], const uint16_t* kj,
                                                  float rj, int part, float vj, float bt) {
    constexpr int F4 = COLS / 4;
    if constexpr (COLS <= 32) {
        uint32_t kx[F4], ky[F4];
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            const uint2 raw = *(const uint2*)(kj + 4 * (part + ROWL * m));
            kx[m] = raw.x;
            ky[m] = raw.y;
            p0 = __builtin_fmaf(S[4 * m + 0], bf16w_lo(raw.x), p0);
            p1 = __builtin_fmaf(S[4 * m + 1], bf16w_hi(raw.x), p1);
            p2 = __builtin_fmaf(S[4 * m + 2], bf16w_lo(raw.y), p2);
            p3 = __builtin_fmaf(S[4 * m + 3], bf16w_hi(raw.y), p3);
        }
        const float pred = rj * gdp_row_sum<ROWL>((p0 + p1) + (p2 + p3));
        const float ur = (bt * (vj - pred)) * rj;
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            S[4 * m + 0] = __builtin_fmaf(ur, bf16w_lo(kx[m]), S[4 * m + 0]);
            S[4 * m + 1] = __builtin_fmaf(ur, bf16w_hi(kx[m]), S[4 * m + 1]);
            S[4 * m + 2] = __builtin_fmaf(ur, bf16w_lo(ky[m]), S[4 * m + 2]);
            S[4 * m + 3] = __builtin_fmaf(ur, bf16w_hi(ky[m]), S[4 * m + 3]);
        }
    } else {
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            const uint2 raw = *(const uint2*)(kj + 4 * (part + ROWL * m));
            p0 = __builtin_fmaf(S[4 * m + 0], bf16w_lo(raw.x), p0);
            p1 = __builtin_fmaf(S[4 * m + 1], bf16w_hi(raw.x), p1);
            p2 = __builtin_fmaf(S[4 * m + 2], bf16w_lo(raw.y), p2);
            p3 = __builtin_fmaf(S[4 * m + 3], bf16w_hi(raw.y), p3);
        }
        const float pred = rj * gdp_row_sum<ROWL>((p0 + p1) + (p2 + p3));
        const float ur = (bt * (vj - pred)) * rj;
#pragma unroll
        for (int m = 0; m < F4; ++m) {
            const uint2 raw = *(const uint2*)(kj + 4 * (part + ROWL * m));
            S[4 * m + 0] = __builtin_fmaf(ur, bf16w_lo(raw.x), S[4 * m + 0]);
            S[4 * m + 1] = __builtin_fmaf(ur, bf16w_hi(raw.x), S[4 * m + 1]);
            S[4 * m + 2] = __builtin_fmaf(ur, bf16w_lo(raw.y), S[4 * m + 2]);
            S[4 * m + 3] = __builtin_fmaf(ur, bf16w_hi(raw.y), S[4 * m + 3]);
        }
    }
}

/* Shared memory for nemo_gdp_anchor_v64_body (<= 32 KiB for all THR in {128,256,512} and HN). */
template <bool FUSE_CONV, bool FUSE_AB, int THR, int HN>
struct alignas(16) NemoAnchorSmem {
    static constexpr int kRows     = 64;
    static constexpr int kWaves    = THR / 32;
    static constexpr int kMaxNLoc  = (HN > 0) ? HN : kMaxN;
    static constexpr int kChunk    = 6;
    static constexpr int kRepChunk = 5;
    static constexpr int kAbBatch  = 6;
    static constexpr int kMaxAbTok = 48;

    int s_flag;
    float s_gdec[FUSE_AB ? kMaxAbTok : 1];
    float s_alpha[FUSE_AB ? kMaxAbTok : 1];
    float s_bt[FUSE_AB ? kMaxAbTok : 1][kMaxNLoc];
    alignas(16) float ab_tmp[FUSE_AB ? kAbBatch : 1][FUSE_AB ? (1 + kMaxNLoc) : 1][FUSE_AB ? kWaves : 1];

    struct alignas(16) {
        alignas(16) float kn[kRepChunk][kMaxNLoc][kGkd];
        float vv[kRepChunk][kMaxNLoc][kRows];
        float alpha[kRepChunk];
        float bt[kRepChunk][kMaxNLoc];
    } rep;

    struct alignas(16) {
        alignas(16) uint16_t kq[kChunk][kMaxNLoc + 1][kGkd];
        uint16_t vv[kChunk][kMaxNLoc][kRows];
        uint16_t o_raw[kChunk][kRows];
        float r[kChunk][kMaxNLoc + 1];
        float gdec[FUSE_AB ? 1 : kChunk];
        float alpha[FUSE_AB ? 1 : kChunk];
        float bt[FUSE_AB ? 1 : kChunk][kMaxNLoc];
    } upd;
};

/* Non-hoistable addrspace(4) handle to NemoGdpFusedArgs at kernarg offset 0. Prevents LICM from
 * hoarding all pointers in SGPRs and prevents any pre-wait kernarg load above r4d_chain_wait(). */
typedef const __attribute__((address_space(4))) NemoGdpFusedArgs NemoGdpFusedArgsKarg;
using NemoGdpFusedKarg = NemoGdpFusedArgsKarg*;
__device__ __forceinline__ NemoGdpFusedKarg nemo_gdp_karg() {
    NemoGdpFusedKarg p = (NemoGdpFusedKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

#include "r4d_gdp_fetch.h"
#include "r4d_gdp_early.h"
#include "r4d_gdp_meet.h"

/* Shared FWHT128 + symmetric int8 quantizer over BF16 o for head pair (g=128) or quad (g=256). */
template <bool CHECKED = false>
__device__ __forceinline__ void nemo_gdp_fwht_quant_o(
    const NemoGdpFusedKarg k4, int h, int b0, int len, int w, int kWaves, int lane)
{
    if (CHECKED || !k4->oq_g256) {
        const int p = h >> 1;
        const long col0 = (long)p * 128 + (long)lane * 4;
        for (int t = b0 + w; t < b0 + len; t += kWaves) {
            const uint16_t* or_ = k4->o + (long)t * k4->op + col0;
            float v[4];
            if (CHECKED || k4->o_aligned) {
                const uint2 raw = *(const uint2*)or_;
                v[0] = bf16w_lo(raw.x);
                v[1] = bf16w_hi(raw.x);
                v[2] = bf16w_lo(raw.y);
                v[3] = bf16w_hi(raw.y);
            } else {
                v[0] = bf16w_lo(ldg_u16(or_ + 0));
                v[1] = bf16w_lo(ldg_u16(or_ + 1));
                v[2] = bf16w_lo(ldg_u16(or_ + 2));
                v[3] = bf16w_lo(ldg_u16(or_ + 3));
            }
            r4d_fwht_wave<128>(v, lane);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) k4->os[(long)t * k4->osp + p] = sc;
            const float isc = 1.0f / sc;
            const uint32_t pk = q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
            if (CHECKED || k4->o_aligned) {
                *(uint32_t*)(k4->oq + (long)t * k4->oqp + col0) = pk;
            } else {
                int8_t* qr = k4->oq + (long)t * k4->oqp + col0;
                qr[0] = (int8_t)(pk & 0xffu);
                qr[1] = (int8_t)((pk >> 8) & 0xffu);
                qr[2] = (int8_t)((pk >> 16) & 0xffu);
                qr[3] = (int8_t)((pk >> 24) & 0xffu);
            }
        }
    } else {
        const int q = h >> 2;
        const long col0 = (long)q * 256 + (long)lane * 4;
        for (int t = b0 + w; t < b0 + len; t += kWaves) {
            const uint16_t* or0 = k4->o + (long)t * k4->op + col0;
            const uint16_t* or1 = or0 + 128;
            float v0[4], v1[4];
            if (k4->o_aligned) {
                const uint2 r0 = *(const uint2*)or0;
                v0[0] = bf16w_lo(r0.x);
                v0[1] = bf16w_hi(r0.x);
                v0[2] = bf16w_lo(r0.y);
                v0[3] = bf16w_hi(r0.y);
                const uint2 r1 = *(const uint2*)or1;
                v1[0] = bf16w_lo(r1.x);
                v1[1] = bf16w_hi(r1.x);
                v1[2] = bf16w_lo(r1.y);
                v1[3] = bf16w_hi(r1.y);
            } else {
                v0[0] = bf16w_lo(ldg_u16(or0 + 0));
                v0[1] = bf16w_lo(ldg_u16(or0 + 1));
                v0[2] = bf16w_lo(ldg_u16(or0 + 2));
                v0[3] = bf16w_lo(ldg_u16(or0 + 3));
                v1[0] = bf16w_lo(ldg_u16(or1 + 0));
                v1[1] = bf16w_lo(ldg_u16(or1 + 1));
                v1[2] = bf16w_lo(ldg_u16(or1 + 2));
                v1[3] = bf16w_lo(ldg_u16(or1 + 3));
            }
            r4d_fwht_wave<128>(v0, lane);
            r4d_fwht_wave<128>(v1, lane);
            const float m0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])),
                                   fmaxf(fabsf(v0[2]), fabsf(v0[3])));
            const float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])),
                                   fmaxf(fabsf(v1[2]), fabsf(v1[3])));
            const float m  = r4d_wave_max(fmaxf(m0, m1));
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) k4->os[(long)t * k4->osp + q] = sc;
            const float isc = 1.0f / sc;
            const uint32_t pk0 = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], isc);
            const uint32_t pk1 = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], isc);
            if (k4->o_aligned) {
                *(uint32_t*)(k4->oq + (long)t * k4->oqp + col0)       = pk0;
                *(uint32_t*)(k4->oq + (long)t * k4->oqp + col0 + 128) = pk1;
            } else {
                int8_t* q0 = k4->oq + (long)t * k4->oqp + col0;
                q0[0] = (int8_t)(pk0 & 0xffu);
                q0[1] = (int8_t)((pk0 >> 8) & 0xffu);
                q0[2] = (int8_t)((pk0 >> 16) & 0xffu);
                q0[3] = (int8_t)((pk0 >> 24) & 0xffu);
                int8_t* q1 = q0 + 128;
                q1[0] = (int8_t)(pk1 & 0xffu);
                q1[1] = (int8_t)((pk1 >> 8) & 0xffu);
                q1[2] = (int8_t)((pk1 >> 16) & 0xffu);
                q1[3] = (int8_t)((pk1 >> 24) & 0xffu);
            }
        }
    }
}

/* LEAN: the launcher has checked what a server's step for one user always is (gdp_step_lean below), so the ways for everything else are left out: with them the code is 47 KB,
 * more than the instruction cache and than what a launch loads of it ahead (32 KB each), and the recurrence and the end of the step lie at the back. */
/* CT (LEAN): the rows a sequence can have, 1 or a chunk */
/* SERVED: the same for more users (256 or 128 lanes a head and user): the launcher has checked all but the rows of each sequence (gdp_step_served), so only the ways for unaligned operands, steps without
 * records or window, and a transform of 256 are left out. */
template <bool FUSE_CONV, bool FUSE_AB, bool FUSE_GATE, int THR, int HN, bool LEAN = false, int CT = 6, bool SERVED = false>
__device__ __forceinline__ void nemo_gdp_anchor_v64_body(NemoGdpFusedArgs g_in) {
    (void)g_in;
    static_assert(THR == 128 || THR == 256 || THR == 512, "128, 256 or 512 threads");
    static_assert(HN == 0 || HN == 3, "generic or specialized HN=3");
    static_assert(!LEAN || (FUSE_CONV && FUSE_AB && FUSE_GATE && THR == 512 && HN == 3), "one user, three reflections");
    static_assert(!SERVED || (!LEAN && FUSE_CONV && FUSE_AB && FUSE_GATE && THR <= 256 && HN == 3), "more users, three reflections");
    constexpr bool CHECKED = LEAN || SERVED;
    constexpr bool PW = SERVED;      /* the window by whole channels (r4d_gdp_window.h): -1 to -3 % for eight and sixteen users, but +1 to +2 % for one, whose lean form asks for it early anyway */
    using Smem = NemoAnchorSmem<FUSE_CONV, FUSE_AB, THR, HN>;
    static_assert(sizeof(Smem) <= 32768, "NemoAnchorSmem exceeds 32 KiB LDS budget");
    constexpr int kRows      = Smem::kRows;
    constexpr int kRowsShift = 6;
    constexpr int kWaves     = Smem::kWaves;
    constexpr int kRowL      = THR / kRows;
    constexpr int kRowLShift = (kRowL == 8) ? 3 : (kRowL == 4) ? 2 : 1;
    constexpr int kCols      = kGkd / kRowL;
    constexpr int kF4        = kCols / 4;
    constexpr int kKGrp      = THR / kGkd;
    constexpr int kMaxNLoc   = Smem::kMaxNLoc;
    constexpr int kChunk     = Smem::kChunk;
    constexpr int kRepChunk  = Smem::kRepChunk;
    constexpr int kAbBatch   = Smem::kAbBatch;
    constexpr int kMaxAbTok  = Smem::kMaxAbTok;

    __shared__ Smem sm;

    const NemoGdpFusedKarg ki = nemo_gdp_karg();
    gdp_args_ahead(ki);
    const int h = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    if (h >= ki->H || s >= ki->N) return;
    const int tid  = (int)threadIdx.x;
    const int part = tid & (kRowL - 1);
    const int e    = tid >> kRowLShift;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int kd   = tid & (kGkd - 1);
    const int kh   = w >> 2;

    /* a chunk's rows, windows and weights: 128 lanes: a wave has a key or query and a value; 256: one of them; 512: a key or query, or half a value */
    constexpr int kVC = THR == 512 ? 1 : 2;
    constexpr int kIn = LEAN ? CT : kChunk;
    static_assert(kIn <= kChunk && kIn <= kAbBatch, "a chunk of rows at most");
    struct UpdIn { GdpQkIn<kIn, PW> q; GdpVIn<kIn, kVC, PW> v; };
    /* LEAN: the layer's weights (gate projections, convolution, gain) need only the head, so they are asked for beside the sequence's integers and not a trip behind them */
    [[maybe_unused]] UpdIn upl;
    [[maybe_unused]] GdpAbIn<LEAN ? CT : kAbBatch, THR> abl;
    [[maybe_unused]] float2 gw_l;
    [[maybe_unused]] uint32_t z_l;
    [[maybe_unused]] int col_l, ch_l, guess;      /* the lane's first column and channel; where the sequence's rows should start */
    [[maybe_unused]] GdpTrip trip;
    auto ask_weights = [&]() __attribute__((always_inline)) {      /* as many loads in every wave and no branch (what a wave has no use for is asked for at a clamped address): the wait for the integers can count them */
        static_assert(!LEAN || GdpAbIn<kAbBatch, THR>::IT == 1, "a lane has 8 columns");
        const int nl = HN, vl = min(max(w - (nl + 1), 0), 2 * nl - 1), isk = w < nl, isq = w == nl;
        const long abp = ki->ab_wp, ld = ki->cw_ld;
        const int col = (w * 256 < ki->K_in ? tid : lane) * 8;
        const uint16_t *const wa = ki->ab_w + (long)h * abp + col, *const wb = ki->ab_w + (long)(ki->H + h * nl) * abp + col;
        const int ch = isq ? h * kGkd + lane * 4 : isk ? (ki->H + h * nl + w) * kGkd + lane * 4 : ki->H * (1 + nl) * kGkd + (h * nl + (vl >> 1)) * 64 + (vl & 1) * 32 + lane;
        const uint16_t* const cw = ki->cw + (long)ch * ld;
        const long up = w <= nl ? ld : 0;
        abl.w[0][0] = *(const r4d_u32x4*)wa;
#pragma unroll
        for (int j = 0; j < 3; ++j) abl.w[0][1 + j] = *(const r4d_u32x4*)(wb + j * abp);
#pragma unroll
        for (int i = 0; i < 4; ++i) upl.q.cw[i] = *(const uint2*)(cw + i * up);
        upl.v.cw[0] = upl.q.cw[0];
        gw_l = *(const float2*)(ki->o_norm_w + (long)h * 64 + lane * 2);
        col_l = col; ch_l = ch;
        if constexpr (LEAN) gdp_rows_ask<CT, THR>(abl, upl.q, upl.v, z_l, ki, guess, ki->seq_rows, HN, h, w, lane, col);
    };
    if constexpr (LEAN) { trip = gdp_trip_args(ki, h); guess = s * ki->seq_rows; }
    GdpHead hd;
    if constexpr (LEAN) hd = gdp_head_with(ki, h, s, ask_weights); else hd = gdp_head(ki, h, s);
    const int b0 = hd.b0, e0 = hd.e0;
    const int len = LEAN ? min(e0 - b0, CT) : e0 - b0;
    if (len <= 0 || (!CHECKED && ki->iw < (ki->anchor ? 4 : 1))) return;
    const int rcol = (!CHECKED && ki->verify && !ki->anchor && ki->acc) ? hd.acc - 1 : 0;
    if (!CHECKED && (rcol < 0 || rcol >= ki->iw)) return;
    const int anc   = rcol ? ki->sidx[(long)s * ki->is0 + (long)rcol * ki->is1] : hd.idx0;
    const int fac   = (CHECKED || ki->anchor) ? hd.idx3 : 0;
    const int cslot = FUSE_CONV ? hd.cslot : 0;
    const bool dead = anc < 0 || ((CHECKED || ki->anchor) && fac < 0) || (FUSE_CONV && cslot < 0);
    [[maybe_unused]] int coff = 0;
    if (!dead) {
        const int slots = LEAN ? trip.slots : ki->slots;
        bool bad = anc >= slots || ((CHECKED || ki->anchor) && fac >= slots) ||
                   (FUSE_CONV && cslot >= (LEAN ? trip.cslots : ki->cslots));
        if constexpr (FUSE_CONV) {
            coff = hd.acc - 1;
            bad = bad || coff < 0 || coff > (LEAN ? trip.cslen : ki->cslen) - 3;
        }
        if constexpr (FUSE_AB) {
            bad = bad || len > kMaxAbTok;
        }
        if (bad) return;
    }

    if (dead) {
        const NemoGdpFusedKarg kd0 = nemo_gdp_karg();
        for (int idx = tid; idx < len * 64; idx += THR)
            kd0->o[(long)(b0 + (idx >> 6)) * kd0->op + (long)h * 64 + (idx & 63)] = 0;
        if constexpr (LEAN) gdp_meet_dead(kd0, h, b0, len, w, kWaves, lane);
    } else {
        const NemoGdpFusedKarg k0 = nemo_gdp_karg();
        const int n = (HN > 0) ? HN : k0->n;
        const int ct0 = len < kChunk ? len : kChunk;
        const bool warm = HN > 0 ? hd.init != 0 : !k0->init || k0->init[s] != 0;
        const int R = 1 + n * (kGkd + 64 + 1);
        const int max_rec = (int)((long)64 * kGkd / R);
        int na = (CHECKED || k0->anchor) ? hd.acc : 0;
        if (na < 0) na = 0;
        if (na > max_rec) na = max_rec;
        const bool do_replay = (CHECKED || k0->anchor) && warm && na > 0;
        const int rc0 = do_replay ? (na < kRepChunk ? na : kRepChunk) : 0;

        float S[kCols];
        auto load_S = [&]() __attribute__((always_inline)) {
            const float* arow;
            if constexpr (LEAN) arow = trip.state + (long)anc * trip.ss0 + (long)e * kGkd;
            else { const NemoGdpFusedKarg ks = nemo_gdp_karg(); arow = ks->state + (long)anc * ks->ss0 + (long)h * ks->ss1 + (long)e * kGkd; }
#pragma unroll
            for (int m = 0; m < kF4; ++m) {
                const float4 x = *(const float4*)(arow + 4 * (part + kRowL * m));      /* a new sequence clears it below */
                S[4 * m + 0] = x.x;
                S[4 * m + 1] = x.y;
                S[4 * m + 2] = x.z;
                S[4 * m + 3] = x.w;
            }
        };

        const int abn = len < kAbBatch ? len : kAbBatch;
        constexpr int kAbAhead = THR == 128 ? 4 : kAbBatch;      /* rows whose gate projections are asked for in one go */
        const bool ab_ahead = CHECKED || (HN == 3 && abn <= kAbAhead && gdp_ab_fits(k0));
        typedef GdpRepIn<kRepChunk, kMaxNLoc, kRows, THR> RepIn;
        RepIn repin;
        auto fetch_rep = [&](int i0, int rc, RepIn& d) __attribute__((always_inline)) {
            const NemoGdpFusedKarg krp = nemo_gdp_karg();
            gdp_rep_fetch<HN>(d, krp->state + (long)fac * krp->ss0 + (long)h * krp->ss1, R, i0, rc, n, 0, tid);
        };
        const int uq = w, uv = THR == 128 ? w : THR == 256 ? w - (n + 1) : (w - (n + 1)) >> 1;      /* the wave's first ones */
        const int uve = THR == 512 ? (((w - (n + 1)) & 1) << 5) | lane : lane * 2;
        auto fetch_upd = [&](int t0, int ct, UpdIn& d) __attribute__((always_inline)) {
            if (uq <= n) gdp_qk_fetch(d.q, nemo_gdp_karg(), uq, n, h, lane, cslot, coff, b0, t0, ct);
            if (uv >= 0 && uv < n) gdp_v_fetch(d.v, nemo_gdp_karg(), uv, uve, n, h, cslot, coff, b0, t0, ct);
        };
        UpdIn upin;
        if constexpr (LEAN) {      /* the second trip: the same loads in every wave (r4d_gdp_early.h), the state last because it is needed last */
            const int nr = nemo_gdp_karg()->seq_rows;
            if (__builtin_expect(b0 != guess || len > nr, 0)) gdp_rows_ask<CT, THR>(abl, upl.q, upl.v, z_l, nemo_gdp_karg(), b0, len, HN, h, w, lane, col_l);
            gdp_window_ask(upl.q, upl.v, trip, cslot, coff, ch_l, w <= HN);
            gdp_rep_fetch<HN>(repin, trip.state + (long)fac * trip.ss0, R, 0, max(rc0, 1), n, 0, tid);
            load_S();
            upin = upl;
        }

        /* All asked for before the first wait; 128 lanes hold too much state for that and ask for state and rows behind the gate projections. */
        if constexpr (THR != 128 && !LEAN) load_S();
        if constexpr (THR != 128 && !LEAN) { if (rc0 > 0) fetch_rep(0, rc0, repin); fetch_upd(0, ct0, upin); }

        /* Super-Phase 1a: FUSE_AB wave-dot pass for tokens [0, min(len, kAbBatch)). */
        if constexpr (LEAN) {
            gdp_ab_sum<CT, THR>(sm.ab_tmp, abl, nemo_gdp_karg()->K_in, abn, w, lane);
        } else if constexpr (SERVED) {
#pragma unroll
            for (int b = 0; b < kAbBatch; b += kAbAhead)
                if (b < abn) {
                    GdpAbIn<kAbAhead, THR> abin;
                    const int nb = min(abn - b, kAbAhead);
                    gdp_ab_fetch<kAbAhead, THR>(abin, nemo_gdp_karg(), h, b0 + b, nb, w, tid);
                    float (*const tmp)[1 + kMaxNLoc][kWaves] = &sm.ab_tmp[b];
                    gdp_ab_sum<kAbAhead, THR>(tmp, abin, nemo_gdp_karg()->K_in, nb, w, lane);
                }
        } else if (ab_ahead) {
            GdpAbIn<kAbAhead, THR> abin;
            gdp_ab_fetch<kAbAhead, THR>(abin, nemo_gdp_karg(), h, b0, abn, w, tid);
            gdp_ab_sum<kAbAhead, THR>(sm.ab_tmp, abin, nemo_gdp_karg()->K_in, abn, w, lane);
        } else if constexpr (FUSE_AB) {
            const NemoGdpFusedKarg k1 = nemo_gdp_karg();
            const int ab0 = len < kAbBatch ? len : kAbBatch;
            const uint16_t* wa  = k1->ab_w + (long)h * k1->ab_wp;
            const uint16_t* wb0 = k1->ab_w + (long)(k1->H + h * n) * k1->ab_wp;
            if (ab0 == 1) {
                const uint16_t* x_row = k1->in_x + (long)b0 * k1->in_xp;
                if (k1->ab_aligned && w * 32 * 8 >= k1->K_in) {
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r <= kMaxNLoc; ++r)
                            if (HN > 0 || r <= n) sm.ab_tmp[0][r][w] = 0.f;
                    }
                } else {
                    float acc1[1 + kMaxNLoc];
#pragma unroll
                    for (int r = 0; r <= kMaxNLoc; ++r) acc1[r] = 0.f;
                    if (k1->ab_aligned) {
                        for (int k = tid * 8; k < k1->K_in; k += THR * 8) {
                            const r4d_u32x4 xv = *(const r4d_u32x4*)(x_row + k);
                            r4d_u32x4 wv[1 + kMaxNLoc];
                            wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                            for (int j = 0; j < kMaxNLoc; ++j)
                                wv[1 + j] = (HN > 0 || j < n)
                                                ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
                            const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
                            const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
                            const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
                            const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r) {
                                if (HN > 0 || r <= n) {
                                    float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                                    float p1 = xf1 * bf16w_hi(wv[r][0]);
                                    p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                    p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                    p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                    p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                    p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                    p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                    acc1[r] = p0 + p1;
                                }
                            }
                        }
                    } else {
                        for (int k = tid; k < k1->K_in; k += THR) {
                            const float xv = bf16w_lo(ldg_u16(x_row + k));
                            acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
                            for (int j = 0; j < kMaxNLoc; ++j)
                                if (HN > 0 || j < n)
                                    acc1[1 + j] = __builtin_fmaf(
                                        xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k)),
                                        acc1[1 + j]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r <= kMaxNLoc; ++r) {
                        if (HN > 0 || r <= n) {
                            const float ws = r4d_wave_sum(acc1[r]);
                            if (lane == 0) sm.ab_tmp[0][r][w] = ws;
                        }
                    }
                }
            } else {
                const uint16_t* x_base = k1->in_x + (long)b0 * k1->in_xp;
                if (k1->ab_aligned && w * 32 * 8 >= k1->K_in) {
                    if (lane == 0) {
#pragma unroll
                        for (int c = 0; c < kAbBatch; ++c)
                            if (c < ab0) {
#pragma unroll
                                for (int r = 0; r <= kMaxNLoc; ++r)
                                    if (HN > 0 || r <= n) sm.ab_tmp[c][r][w] = 0.f;
                            }
                    }
                } else {
                    float acc[kAbBatch][1 + kMaxNLoc];
#pragma unroll
                    for (int c = 0; c < kAbBatch; ++c)
#pragma unroll
                        for (int r = 0; r <= kMaxNLoc; ++r) acc[c][r] = 0.f;
                    if (k1->ab_aligned) {
                        for (int k = tid * 8; k < k1->K_in; k += THR * 8) {
                            r4d_u32x4 xv[kAbBatch];
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c)
                                xv[c] = c < ab0 ? *(const r4d_u32x4*)(x_base + (long)c * k1->in_xp + k)
                                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
                            r4d_u32x4 wv[1 + kMaxNLoc];
                            wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                            for (int j = 0; j < kMaxNLoc; ++j)
                                wv[1 + j] = (HN > 0 || j < n)
                                                ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c) {
                                if (c < ab0) {
                                    const float xf0 = bf16w_lo(xv[c][0]), xf1 = bf16w_hi(xv[c][0]);
                                    const float xf2 = bf16w_lo(xv[c][1]), xf3 = bf16w_hi(xv[c][1]);
                                    const float xf4 = bf16w_lo(xv[c][2]), xf5 = bf16w_hi(xv[c][2]);
                                    const float xf6 = bf16w_lo(xv[c][3]), xf7 = bf16w_hi(xv[c][3]);
#pragma unroll
                                    for (int r = 0; r <= kMaxNLoc; ++r) {
                                        if (HN > 0 || r <= n) {
                                            float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc[c][r]);
                                            float p1 = xf1 * bf16w_hi(wv[r][0]);
                                            p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                            p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                            p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                            p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                            p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                            p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                            acc[c][r] = p0 + p1;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (int k = tid; k < k1->K_in; k += THR) {
                            float xv[kAbBatch];
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c)
                                xv[c] = c < ab0 ? bf16w_lo(ldg_u16(x_base + (long)c * k1->in_xp + k)) : 0.f;
                            const float w0 = bf16w_lo(ldg_u16(wa + k));
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c)
                                if (c < ab0) acc[c][0] = __builtin_fmaf(xv[c], w0, acc[c][0]);
#pragma unroll
                            for (int j = 0; j < kMaxNLoc; ++j) {
                                if (HN > 0 || j < n) {
                                    const float wj = bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k));
#pragma unroll
                                    for (int c = 0; c < kAbBatch; ++c)
                                        if (c < ab0) acc[c][1 + j] = __builtin_fmaf(xv[c], wj, acc[c][1 + j]);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < kAbBatch; ++c) {
                        if (c < ab0) {
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r) {
                                if (HN > 0 || r <= n) {
                                    const float ws = r4d_wave_sum(acc[c][r]);
                                    if (lane == 0) sm.ab_tmp[c][r][w] = ws;
                                }
                            }
                        }
                    }
                }
            }
        }

        if constexpr (THR == 128) { load_S(); if (rc0 > 0) fetch_rep(0, rc0, repin); if constexpr (HN > 0) fetch_upd(0, ct0, upin); }

        /* Helper: the fetched replay records into sm.rep. */
        auto stage_rep = [&](int rc, const RepIn& d) __attribute__((always_inline)) {
            gdp_rep_stage<HN>(sm.rep, d, rc, n, tid);
        };

        /* Helper: stage token chunk [t0, t0 + ct) into sm.upd (1-pass FUSE_CONV + L2 norm). */
        auto stage_upd = [&](int t0, int ct, UpdIn d) __attribute__((always_inline)) {
            if constexpr (FUSE_CONV) {
                auto conv_qk_vec = [&](int v_idx, GdpQkIn<kIn, PW> in) __attribute__((always_inline)) {
                    const NemoGdpFusedKarg kq = nemo_gdp_karg();
                    const bool has_acc = CHECKED || kq->acc != nullptr;
                    const int q_dim = kq->H * kGkd;
                    const int d0 = lane * 4;
                    const int qk_ch0 = (v_idx < n ? (q_dim + (h * n + v_idx) * kGkd) : (h * kGkd)) + d0;
                    const uint2 cw0 = in.cw[0], cw1 = in.cw[1], cw2 = in.cw[2], cw3 = in.cw[3];
                    uint16_t* cs0 = kq->cstate + (long)cslot * kq->cs0 + (long)qk_ch0 * kq->cs1;
                    const int cs1 = kq->cs1, cs2 = kq->cs2;
                    gdp_qk_arrive(in, t0 == 0, t0 == 0 && !warm, coff, kq->cslen);
                    uint2 uh0 = in.old[0], uh1 = in.old[1], uh2 = in.old[2];
                    if constexpr (PW) {      /* the window's new rows: the two in front of the step (first chunk), then the chunk's */
                        uint32_t rx[8], ry[8];
                        const bool first = t0 == 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint2 a = i == 0 ? uh1 : i == 1 ? uh2 : in.tk[min(max(i - 2, 0), kIn - 1)], c = first ? a : in.tk[min(i, kIn - 1)];
                            rx[i] = c.x; ry[i] = c.y;
                        }
                        const int at = first ? 0 : 2 + t0, put = min(first ? 2 + ct : ct, kq->cslen - at);
                        if (put > 0) {
                            gdp_win_put<false>(cs0 + at, rx, put); gdp_win_put<true>(cs0 + cs1 + at, rx, put);
                            gdp_win_put<false>(cs0 + 2L * cs1 + at, ry, put); gdp_win_put<true>(cs0 + 3L * cs1 + at, ry, put);
                        }
                    }
                    if (!PW && t0 == 0 && has_acc) {
                        cs0[0]               = (uint16_t)(uh1.x & 0xffffu);
                        cs0[cs2]             = (uint16_t)(uh2.x & 0xffffu);
                        cs0[cs1]             = (uint16_t)(uh1.x >> 16);
                        cs0[(long)cs1 + cs2] = (uint16_t)(uh2.x >> 16);
                        cs0[2L * cs1]        = (uint16_t)(uh1.y & 0xffffu);
                        cs0[2L * cs1 + cs2]  = (uint16_t)(uh2.y & 0xffffu);
                        cs0[3L * cs1]        = (uint16_t)(uh1.y >> 16);
                        cs0[3L * cs1 + cs2]  = (uint16_t)(uh2.y >> 16);
                    }
#pragma nounroll
                    for (int ti = 0; ti < ct; ++ti) {
                        const uint2 cur = in.tk[0];
                        const float a0 = bf16w_lo(uh0.x) * bf16w_lo(cw0.x) + bf16w_lo(uh1.x) * bf16w_hi(cw0.x) +
                                         bf16w_lo(uh2.x) * bf16w_lo(cw0.y) + bf16w_lo(cur.x) * bf16w_hi(cw0.y);
                        const float a1 = bf16w_hi(uh0.x) * bf16w_lo(cw1.x) + bf16w_hi(uh1.x) * bf16w_hi(cw1.x) +
                                         bf16w_hi(uh2.x) * bf16w_lo(cw1.y) + bf16w_hi(cur.x) * bf16w_hi(cw1.y);
                        const float a2 = bf16w_lo(uh0.y) * bf16w_lo(cw2.x) + bf16w_lo(uh1.y) * bf16w_hi(cw2.x) +
                                         bf16w_lo(uh2.y) * bf16w_lo(cw2.y) + bf16w_lo(cur.y) * bf16w_hi(cw2.y);
                        const float a3 = bf16w_hi(uh0.y) * bf16w_lo(cw3.x) + bf16w_hi(uh1.y) * bf16w_hi(cw3.x) +
                                         bf16w_hi(uh2.y) * bf16w_lo(cw3.y) + bf16w_hi(cur.y) * bf16w_hi(cw3.y);
                        const uint16_t ob0 = bf_rne(gdp_siluf(a0));
                        const uint16_t ob1 = bf_rne(gdp_siluf(a1));
                        const uint16_t ob2 = bf_rne(gdp_siluf(a2));
                        const uint16_t ob3 = bf_rne(gdp_siluf(a3));
                        *(uint2*)&sm.upd.kq[ti][v_idx][d0] = make_uint2(
                            (uint32_t)ob0 | ((uint32_t)ob1 << 16), (uint32_t)ob2 | ((uint32_t)ob3 << 16));
                        const float f0 = bfv(ob0), f1 = bfv(ob1), f2 = bfv(ob2), f3 = bfv(ob3);
                        const float ss = r4d_wave_sum((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3));
                        if (lane == 0)
                            sm.upd.r[ti][v_idx] = (v_idx < n ? 1.0f : kq->scale) * rsqrtf(ss + kq->eps);
                        if (!PW && has_acc && (2 + t0 + ti) < kq->cslen) {
                            const long wo = (long)(2 + t0 + ti) * cs2;
                            cs0[wo]            = (uint16_t)(cur.x & 0xffffu);
                            cs0[cs1 + wo]      = (uint16_t)(cur.x >> 16);
                            cs0[2L * cs1 + wo] = (uint16_t)(cur.y & 0xffffu);
                            cs0[3L * cs1 + wo] = (uint16_t)(cur.y >> 16);
                        }
                        uh0 = uh1; uh1 = uh2; uh2 = cur;
#pragma unroll
                        for (int i = 0; i + 1 < kIn; ++i) in.tk[i] = in.tk[i + 1];
                    }
                    if (!has_acc && t0 + ct == len) {
                        cs0[0]                      = (uint16_t)(uh0.x & 0xffffu);
                        cs0[cs2]                    = (uint16_t)(uh1.x & 0xffffu);
                        cs0[2L * cs2]               = (uint16_t)(uh2.x & 0xffffu);
                        cs0[cs1]                    = (uint16_t)(uh0.x >> 16);
                        cs0[(long)cs1 + cs2]        = (uint16_t)(uh1.x >> 16);
                        cs0[(long)cs1 + 2L * cs2]   = (uint16_t)(uh2.x >> 16);
                        cs0[2L * cs1]               = (uint16_t)(uh0.y & 0xffffu);
                        cs0[2L * cs1 + cs2]         = (uint16_t)(uh1.y & 0xffffu);
                        cs0[2L * cs1 + 2L * cs2]    = (uint16_t)(uh2.y & 0xffffu);
                        cs0[3L * cs1]               = (uint16_t)(uh0.y >> 16);
                        cs0[3L * cs1 + cs2]         = (uint16_t)(uh1.y >> 16);
                        cs0[3L * cs1 + 2L * cs2]    = (uint16_t)(uh2.y >> 16);
                    }
                };

                auto conv_v_vec2 = [&](int vj_idx, GdpVIn<kIn, 2, PW> in) __attribute__((always_inline)) {
                    const NemoGdpFusedKarg kv = nemo_gdp_karg();
                    const bool has_acc = CHECKED || kv->acc != nullptr;
                    const int ve0 = lane * 2;
                    const int cs1 = kv->cs1, cs2 = kv->cs2;
                    const int cv_ch0 = kv->H * (1 + n) * kGkd + h * n * 64 + vj_idx * 64 + ve0;
                    const uint2 cw0 = in.cw[0], cw1 = in.cw[1];
                    uint16_t* vd0 = kv->cstate + (long)cslot * kv->cs0 + (long)cv_ch0 * cs1;
                    const bool clear = t0 == 0 && !warm;
                    gdp_v_arrive(in, t0 == 0, coff, kv->cslen);
                    uint32_t uh0 = clear ? 0u : gdp_v_pack(in.old[0]), uh1 = clear ? 0u : gdp_v_pack(in.old[1]), uh2 = clear ? 0u : gdp_v_pack(in.old[2]);
                    if constexpr (PW) {
                        uint32_t rv[8];
                        const bool first = t0 == 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) rv[i] = !first ? in.tk[min(i, kIn - 1)] : i == 0 ? uh1 : i == 1 ? uh2 : in.tk[min(max(i - 2, 0), kIn - 1)];
                        const int at = first ? 0 : 2 + t0, put = min(first ? 2 + ct : ct, kv->cslen - at);
                        if (put > 0) { gdp_win_put<false>(vd0 + at, rv, put); gdp_win_put<true>(vd0 + cs1 + at, rv, put); }
                    }
                    if (!PW && t0 == 0 && has_acc) {
                        vd0[0]               = (uint16_t)(uh1 & 0xffffu);
                        vd0[cs2]             = (uint16_t)(uh2 & 0xffffu);
                        vd0[cs1]             = (uint16_t)(uh1 >> 16);
                        vd0[(long)cs1 + cs2] = (uint16_t)(uh2 >> 16);
                    }
#pragma nounroll
                    for (int ti = 0; ti < ct; ++ti) {
                        const uint32_t cur = in.tk[0];
                        const float a0 = bf16w_lo(uh0) * bf16w_lo(cw0.x) + bf16w_lo(uh1) * bf16w_hi(cw0.x) +
                                         bf16w_lo(uh2) * bf16w_lo(cw0.y) + bf16w_lo(cur) * bf16w_hi(cw0.y);
                        const float a1 = bf16w_hi(uh0) * bf16w_lo(cw1.x) + bf16w_hi(uh1) * bf16w_hi(cw1.x) +
                                         bf16w_hi(uh2) * bf16w_lo(cw1.y) + bf16w_hi(cur) * bf16w_hi(cw1.y);
                        const uint16_t ob0 = bf_rne(gdp_siluf(a0));
                        const uint16_t ob1 = bf_rne(gdp_siluf(a1));
                        *(uint32_t*)&sm.upd.vv[ti][vj_idx][ve0] = (uint32_t)ob0 | ((uint32_t)ob1 << 16);
                        if (!PW && has_acc && (2 + t0 + ti) < kv->cslen) {
                            const long wo = (long)(2 + t0 + ti) * cs2;
                            vd0[wo]       = (uint16_t)(cur & 0xffffu);
                            vd0[cs1 + wo] = (uint16_t)(cur >> 16);
                        }
                        uh0 = uh1; uh1 = uh2; uh2 = cur;
#pragma unroll
                        for (int i = 0; i + 1 < kIn; ++i) in.tk[i] = in.tk[i + 1];
                    }
                    if (!has_acc && t0 + ct == len) {
                        vd0[0]                    = (uint16_t)(uh0 & 0xffffu);
                        vd0[cs2]                  = (uint16_t)(uh1 & 0xffffu);
                        vd0[2L * cs2]             = (uint16_t)(uh2 & 0xffffu);
                        vd0[cs1]                  = (uint16_t)(uh0 >> 16);
                        vd0[(long)cs1 + cs2]      = (uint16_t)(uh1 >> 16);
                        vd0[(long)cs1 + 2L * cs2] = (uint16_t)(uh2 >> 16);
                    }
                };

                if constexpr (THR == 128) {
                    /* 4 waves cover all (n+1) q/k vectors then all n v vectors (disjoint buffers). */
                    /* a later chunk: the state fills the registers, so one after the other */
                    if (uq <= n) { if (HN == 0 || t0 > 0) gdp_qk_fetch(d.q, nemo_gdp_karg(), uq, n, h, lane, cslot, coff, b0, t0, ct); conv_qk_vec(uq, d.q); }
                    if (uv < n) { if (HN == 0 || t0 > 0) gdp_v_fetch(d.v, nemo_gdp_karg(), uv, uve, n, h, cslot, coff, b0, t0, ct); conv_v_vec2(uv, d.v); }
                    if constexpr (kMaxNLoc >= kWaves)
                        for (int v_idx = w + kWaves; v_idx <= n; v_idx += kWaves) { gdp_qk_fetch(d.q, nemo_gdp_karg(), v_idx, n, h, lane, cslot, coff, b0, t0, ct); conv_qk_vec(v_idx, d.q); }
                } else if (w <= n) {
                    conv_qk_vec(w, d.q);
                } else if constexpr (THR == 512) {
                    const NemoGdpFusedKarg kv = nemo_gdp_karg();
                    const bool has_acc = CHECKED || kv->acc != nullptr;
                    const int vw = w - (n + 1);
                    if (vw < (n << 1)) {
                        const int vj_idx = vw >> 1;
                        const int ve = ((vw & 1) << 5) | lane;
                        const int cv_ch = kv->H * (1 + n) * kGkd + h * n * 64 + vj_idx * 64 + ve;
                        const uint2 vw_c = d.v.cw[0];
                        const float vw0 = bf16w_lo(vw_c.x), vw1 = bf16w_hi(vw_c.x);
                        const float vw2 = bf16w_lo(vw_c.y), vw3 = bf16w_hi(vw_c.y);
                        uint16_t* v_dst = kv->cstate + (long)cslot * kv->cs0 + (long)cv_ch * kv->cs1;
                        const bool clear = t0 == 0 && !warm;
                        gdp_v_arrive(d.v, t0 == 0, coff, kv->cslen);
                        uint32_t uh0 = clear ? 0u : gdp_v_pack(d.v.old[0]), uh1 = clear ? 0u : gdp_v_pack(d.v.old[1]), uh2 = clear ? 0u : gdp_v_pack(d.v.old[2]);
                        if constexpr (PW) {
                            uint32_t rv[8];
                            const bool first = t0 == 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) rv[i] = !first ? d.v.tk[min(i, kIn - 1)] : i == 0 ? uh1 : i == 1 ? uh2 : d.v.tk[min(max(i - 2, 0), kIn - 1)];
                            const int at = first ? 0 : 2 + t0, put = min(first ? 2 + ct : ct, kv->cslen - at);
                            if (put > 0) { gdp_win_put<false>(v_dst + at, rv, put); }
                        }
                        if (!PW && t0 == 0 && has_acc) {
                            v_dst[0]       = (uint16_t)uh1;
                            v_dst[kv->cs2] = (uint16_t)uh2;
                        }
#pragma nounroll
                        for (int ti = 0; ti < ct; ++ti) {
                            const uint32_t cur = d.v.tk[0];
                            const float acc = bf16w_lo(uh0) * vw0 + bf16w_lo(uh1) * vw1 +
                                              bf16w_lo(uh2) * vw2 + bf16w_lo(cur) * vw3;
                            sm.upd.vv[ti][vj_idx][ve] = bf_rne(gdp_siluf(acc));
                            if (!PW && has_acc && (2 + t0 + ti) < kv->cslen)
                                v_dst[(long)(2 + t0 + ti) * kv->cs2] = (uint16_t)cur;
                            uh0 = uh1; uh1 = uh2; uh2 = cur;
#pragma unroll
                            for (int i = 0; i + 1 < kIn; ++i) d.v.tk[i] = d.v.tk[i + 1];
                        }
                        if (!has_acc && t0 + ct == len) {
                            v_dst[0]            = (uint16_t)uh0;
                            v_dst[kv->cs2]      = (uint16_t)uh1;
                            v_dst[2L * kv->cs2] = (uint16_t)uh2;
                        }
                    }
                } else {
                    if (uv < n) conv_v_vec2(uv, d.v);
                    if constexpr (HN == 0)
                        for (int vj_idx = uv + kWaves - (n + 1); vj_idx < n; vj_idx += kWaves - (n + 1)) { gdp_v_fetch(d.v, nemo_gdp_karg(), vj_idx, lane * 2, n, h, cslot, coff, b0, t0, ct); conv_v_vec2(vj_idx, d.v); }
                }
            } else {
                const NemoGdpFusedKarg ku = nemo_gdp_karg();
                const int np1 = n + 1;
                int ti = 0, vi = w;
                while (vi >= np1) { vi -= np1; ++ti; }
                for (; ti < ct;) {
                    const uint16_t* src =
                        vi < n ? ku->k + (long)(b0 + t0 + ti) * ku->kp + (long)(h * n + vi) * kGkd
                               : ku->q + (long)(b0 + t0 + ti) * ku->qp + (long)h * kGkd;
                    const uint2 wv = *(const uint2*)(src + lane * 4);
                    *(uint2*)&sm.upd.kq[ti][vi][lane * 4] = wv;
                    const float x0 = bf16w_lo(wv.x), x1 = bf16w_hi(wv.x);
                    const float x2 = bf16w_lo(wv.y), x3 = bf16w_hi(wv.y);
                    const float ss = r4d_wave_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
                    if (lane == 0) sm.upd.r[ti][vi] = (vi < n ? 1.0f : ku->scale) * rsqrtf(ss + ku->eps);
                    vi += kWaves;
                    while (vi >= np1) { vi -= np1; ++ti; }
                }
                const int total_vv = ct * n * kRows;
                for (int idx = tid; idx < total_vv; idx += THR) {
                    const int ve = idx & (kRows - 1);
                    const int cj = idx >> kRowsShift;
                    const int v_ti = gdp_divn<HN>(cj, n), j = cj - v_ti * n;
                    sm.upd.vv[v_ti][j][ve] = (uint16_t)ldg_u16(
                        ku->v + (long)(b0 + t0 + v_ti) * ku->vp + (long)(h * n + j) * 64 + ve);
                }
            }

            if constexpr (!FUSE_AB) {
                const int a_ti = tid >> 3, a_r = tid & 7;
                if (a_ti < ct && a_r <= n) {
                    const NemoGdpFusedKarg kab = nemo_gdp_karg();
                    const int t = b0 + t0 + a_ti;
                    if (a_r == 0) {
                        const float ax = bf16w_lo(ldg_u16(kab->a + (long)t * kab->ap + h));
                        float gd = -expf(kab->alog[h]) * softplus20(ax + kab->dtb[h]);
                        if (kab->has_decay_lb && gd < kab->decay_lb) gd = kab->decay_lb;
                        sm.upd.gdec[a_ti]  = gd;
                        sm.upd.alpha[a_ti] = gdp_expf(gd);
                    } else {
                        sm.upd.bt[a_ti][a_r - 1] =
                            gdp_sigmoidf(bf16w_lo(ldg_u16(kab->b + (long)t * kab->bp + h * n + (a_r - 1))));
                    }
                }
            }
        };

        /* Super-Phase 1b/1c: overlap first replay chunk and first token chunk ahead of Barrier #1. */
        if (rc0 > 0) stage_rep(rc0, repin);
        stage_upd(0, ct0, upin);

        lds_barrier();

        /* Super-Phase 2a: finalize FUSE_AB batch 0 and any tokens past kAbBatch. */
        if constexpr (FUSE_AB) {
            const NemoGdpFusedKarg k1r = nemo_gdp_karg();
            const float neg_ea = -expf(HN > 0 ? hd.alog : k1r->alog[h]), dtb = HN > 0 ? hd.dtb : k1r->dtb[h];
            const int ab0 = len < kAbBatch ? len : kAbBatch;
            const int rc_c = tid >> 3, rc_r = tid & 7;
            if (rc_c < ab0 && rc_r <= n) {
                const float* p = sm.ab_tmp[rc_c][rc_r];
                float sum = (p[0] + p[1]) + (p[2] + p[3]);
                if constexpr (kWaves >= 8) {
                    sum += (p[4] + p[5]) + (p[6] + p[7]);
                }
                if constexpr (kWaves == 16) {
                    sum += ((p[8] + p[9]) + (p[10] + p[11])) + ((p[12] + p[13]) + (p[14] + p[15]));
                }
                const float ab_val = bfv(bf_rne(sum));
                if (rc_r == 0) {
                    float gd = neg_ea * softplus20(ab_val + dtb);
                    if (k1r->has_decay_lb && gd < k1r->decay_lb) gd = k1r->decay_lb;
                    sm.s_gdec[rc_c]  = gd;
                    sm.s_alpha[rc_c] = gdp_expf(gd);
                } else {
                    sm.s_bt[rc_c][rc_r - 1] = gdp_sigmoidf(ab_val);
                }
            }
            if (!LEAN && __builtin_expect(len > kAbBatch, !SERVED)) {
                const uint16_t* wa  = k1r->ab_w + (long)h * k1r->ab_wp;
                const uint16_t* wb0 = k1r->ab_w + (long)(k1r->H + h * n) * k1r->ab_wp;
                for (int ab_t = kAbBatch; ab_t < len; ++ab_t) {
                    lds_barrier();
                    const uint16_t* x_row = k1r->in_x + (long)(b0 + ab_t) * k1r->in_xp;
                    float acc1[1 + kMaxNLoc];
#pragma unroll
                    for (int r = 0; r <= kMaxNLoc; ++r) acc1[r] = 0.f;
                    if (SERVED || k1r->ab_aligned) {
                        for (int k = tid * 8; k < k1r->K_in; k += THR * 8) {
                            const r4d_u32x4 xv = *(const r4d_u32x4*)(x_row + k);
                            r4d_u32x4 wv[1 + kMaxNLoc];
                            wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                            for (int j = 0; j < kMaxNLoc; ++j)
                                wv[1 + j] = (HN > 0 || j < n)
                                                ? *(const r4d_u32x4*)(wb0 + (long)j * k1r->ab_wp + k)
                                                : r4d_u32x4{ 0u, 0u, 0u, 0u };
                            const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
                            const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
                            const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
                            const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r) {
                                if (HN > 0 || r <= n) {
                                    float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                                    float p1 = xf1 * bf16w_hi(wv[r][0]);
                                    p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                    p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                    p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                    p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                    p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                    p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                    acc1[r] = p0 + p1;
                                }
                            }
                        }
                    } else {
                        for (int k = tid; k < k1r->K_in; k += THR) {
                            const float xv = bf16w_lo(ldg_u16(x_row + k));
                            acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
                            for (int j = 0; j < kMaxNLoc; ++j)
                                if (HN > 0 || j < n)
                                    acc1[1 + j] = __builtin_fmaf(
                                        xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1r->ab_wp + k)),
                                        acc1[1 + j]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r <= kMaxNLoc; ++r) {
                        if (HN > 0 || r <= n) {
                            const float ws = r4d_wave_sum(acc1[r]);
                            if (lane == 0) sm.ab_tmp[0][r][w] = ws;
                        }
                    }
                    lds_barrier();
                    if (tid <= n) {
                        const float* p = sm.ab_tmp[0][tid];
                        float sum = (p[0] + p[1]) + (p[2] + p[3]);
                        if constexpr (kWaves >= 8) {
                            sum += (p[4] + p[5]) + (p[6] + p[7]);
                        }
                        if constexpr (kWaves == 16) {
                            sum += ((p[8] + p[9]) + (p[10] + p[11])) + ((p[12] + p[13]) + (p[14] + p[15]));
                        }
                        const float ab_val = bfv(bf_rne(sum));
                        if (tid == 0) {
                            float gd = neg_ea * softplus20(ab_val + dtb);
                            if (k1r->has_decay_lb && gd < k1r->decay_lb) gd = k1r->decay_lb;
                            sm.s_gdec[ab_t]  = gd;
                            sm.s_alpha[ab_t] = gdp_expf(gd);
                        } else {
                            sm.s_bt[ab_t][tid - 1] = gdp_sigmoidf(ab_val);
                        }
                    }
                }
            }
        }

        /* Super-Phase 2b: Replay accepted anchor records on S and commit updated anchor state. */
        auto run_rep = [&](int rc) __attribute__((always_inline)) {
            for (int ci = 0; ci < rc; ++ci) {
                const float alpha = sm.rep.alpha[ci];
#pragma unroll
                for (int d = 0; d < kCols; ++d) S[d] *= alpha;
                if constexpr (HN > 0) {
#pragma unroll
                    for (int j = 0; j < HN; ++j)
                        gdp_step_row_f32<kCols, kRowL>(S, sm.rep.kn[ci][j], part,
                                                       sm.rep.vv[ci][j][e], sm.rep.bt[ci][j]);
                } else {
                    for (int j = 0; j < n; ++j)
                        gdp_step_row_f32<kCols, kRowL>(S, sm.rep.kn[ci][j], part,
                                                       sm.rep.vv[ci][j][e], sm.rep.bt[ci][j]);
                }
            }
        };
        if (!warm) {
#pragma unroll
            for (int d = 0; d < kCols; ++d) S[d] = 0.f;
        }
        if (do_replay) {
            if constexpr (!CHECKED) run_rep(rc0);
            for (int i0 = CHECKED ? 0 : kRepChunk; i0 < na; i0 += kRepChunk) {      /* CHECKED: one copy of the replay */
                const int rc = (na - i0) < kRepChunk ? (na - i0) : kRepChunk;
                if (!CHECKED || i0 > 0) {
                    RepIn rin;
                    fetch_rep(i0, rc, rin);
                    lds_barrier();
                    stage_rep(rc, rin);
                    lds_barrier();
                }
                run_rep(rc);
            }
        }
        {
            const NemoGdpFusedKarg k2c = nemo_gdp_karg();
            if ((CHECKED || k2c->anchor) && (!warm || na > 0)) {
                float* arow = k2c->state + (long)anc * k2c->ss0 + (long)h * k2c->ss1 + (long)e * kGkd;
#pragma unroll
                for (int m = 0; m < kF4; ++m)
                    *(float4*)(arow + 4 * (part + kRowL * m)) =
                        make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
            }
        }

        if constexpr (FUSE_AB) lds_barrier();

        /* Super-Phase 3: Chunked factor writes + barrier-free recurrence + deferred gated norm. */
        for (int t0 = 0; t0 < (LEAN ? 1 : len); t0 += kChunk) {
            const int ct = (len - t0) < kChunk ? (len - t0) : kChunk;
            if (!LEAN && __builtin_expect(t0 > 0, !SERVED)) {
                UpdIn upn;
                if constexpr (THR != 128) fetch_upd(t0, ct, upn);
                lds_barrier();
                stage_upd(t0, ct, upn);
                lds_barrier();
            }

            {
                const NemoGdpFusedKarg kf = nemo_gdp_karg();
                if (CHECKED || kf->anchor) {
                    const int ct_fac = (t0 < max_rec) ? ((max_rec - t0) < ct ? (max_rec - t0) : ct) : 0;
                    if (ct_fac > 0) {
                        float* fb = kf->state + (long)fac * kf->ss0 + (long)h * kf->ss1;
                        const int total_v = ct_fac * n * kRows;
                        for (int idx = tid; idx < total_v; idx += THR) {
                            const int ve = idx & (kRows - 1);
                            const int cj = idx >> kRowsShift;
                            const int ti = gdp_divn<HN>(cj, n), j = cj - ti * n;
                            float* kb = fb + (long)(t0 + ti) * R + 1 + (long)j * (kGkd + 64 + 1);
                            kb[kGkd + ve] = bfv(sm.upd.vv[ti][j][ve]);
                        }
                        const int total_k = ct_fac * n;
                        for (int idx = kh; idx < total_k; idx += kKGrp) {
                            const int ti = gdp_divn<HN>(idx, n), j = idx - ti * n;
                            float* kb = fb + (long)(t0 + ti) * R + 1 + (long)j * (kGkd + 64 + 1);
                            kb[kd] = bfv(sm.upd.kq[ti][j][kd]) * sm.upd.r[ti][j];
                        }
                        if (tid < ct_fac) {
                            fb[(long)(t0 + tid) * R] = FUSE_AB ? sm.s_gdec[t0 + tid] : sm.upd.gdec[tid];
                        }
                        if (tid < total_k) {
                            const int ti = gdp_divn<HN>(tid, n), j = tid - ti * n;
                            fb[(long)(t0 + ti) * R + 1 + (long)j * (kGkd + 64 + 1) + kGkd + 64] =
                                FUSE_AB ? sm.s_bt[t0 + ti][j] : sm.upd.bt[ti][j];
                        }
                    }
                }
            }

            /* the gate's input and gain for the token this wave finishes first, asked for ahead of the recurrence */
            const NemoGdpFusedKarg kga = nemo_gdp_karg();
            const bool z_ahead = CHECKED ? w < ct : FUSE_GATE && HN > 0 && w < ct && ((uintptr_t)kga->z_gate & 3u) == 0u && (kga->zp & 1) == 0 && ((uintptr_t)kga->o_norm_w & 7u) == 0u;
            uint32_t z_in; float2 gw_in;
            if constexpr (LEAN) {
                z_in = z_l;
                gw_in = gw_l;
            } else if (z_ahead) {
                z_in = *(const uint32_t*)(kga->z_gate + (long)(b0 + t0 + w) * kga->zp + (long)h * 64 + lane * 2);
                gw_in = *(const float2*)(kga->o_norm_w + (long)h * 64 + lane * 2);
            }

            {
                const NemoGdpFusedKarg kr = nemo_gdp_karg();
                for (int ti = 0; ti < ct; ++ti) {
                    const float alpha = FUSE_AB ? sm.s_alpha[t0 + ti] : sm.upd.alpha[ti];
#pragma unroll
                    for (int d = 0; d < kCols; ++d) S[d] *= alpha;
                    if constexpr (HN > 0) {
#pragma unroll
                        for (int j = 0; j < HN; ++j) {
                            const float vj  = bfv(sm.upd.vv[ti][j][e]);
                            const float btj = FUSE_AB ? sm.s_bt[t0 + ti][j] : sm.upd.bt[ti][j];
                            gdp_step_row_bf16<kCols, kRowL>(S, sm.upd.kq[ti][j], sm.upd.r[ti][j], part, vj, btj);
                        }
                    } else {
                        for (int j = 0; j < n; ++j) {
                            const float vj  = bfv(sm.upd.vv[ti][j][e]);
                            const float btj = FUSE_AB ? sm.s_bt[t0 + ti][j] : sm.upd.bt[ti][j];
                            gdp_step_row_bf16<kCols, kRowL>(S, sm.upd.kq[ti][j], sm.upd.r[ti][j], part, vj, btj);
                        }
                    }
                    {
                        const uint16_t* qj = sm.upd.kq[ti][n];
                        const float rq = sm.upd.r[ti][n];
                        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
                        for (int m = 0; m < kF4; ++m) {
                            const uint2 raw = *(const uint2*)(qj + 4 * (part + kRowL * m));
                            p0 = __builtin_fmaf(S[4 * m + 0], bf16w_lo(raw.x), p0);
                            p1 = __builtin_fmaf(S[4 * m + 1], bf16w_hi(raw.x), p1);
                            p2 = __builtin_fmaf(S[4 * m + 2], bf16w_lo(raw.y), p2);
                            p3 = __builtin_fmaf(S[4 * m + 3], bf16w_hi(raw.y), p3);
                        }
                        const float o = rq * gdp_row_sum<kRowL>((p0 + p1) + (p2 + p3));
                        if (part == 0) {
                            const uint16_t ob = bf_rne(o);
                            if constexpr (FUSE_GATE) {
                                sm.upd.o_raw[ti][e] = ob;
                            } else {
                                kr->o[(long)(b0 + t0 + ti) * kr->op + (long)h * 64 + e] = ob;
                            }
                        }
                    }
                    if (!CHECKED && !kr->anchor && (kr->verify || (t0 + ti + 1 == len))) {
                        const int wcol = kr->verify ? (t0 + ti) : 0;
                        if (wcol < kr->iw) {
                            const int wr = kr->sidx[(long)s * kr->is0 + (long)wcol * kr->is1];
                            if (wr >= 0 && wr < kr->slots) {
                                float* sp = kr->state + (long)wr * kr->ss0 + (long)h * kr->ss1 + (long)e * kGkd;
#pragma unroll
                                for (int m = 0; m < kF4; ++m)
                                    *(float4*)(sp + 4 * (part + kRowL * m)) =
                                        make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
                            }
                        }
                    }
                }
            }

            /* Deferred gated RMSNorm epilogue for this chunk (loops across kWaves for THR=128). */
            if constexpr (FUSE_GATE) {
                lds_barrier();
                for (int ti = w; ti < ct; ti += kWaves) {
                    const NemoGdpFusedKarg kgn = nemo_gdp_karg();
                    const int t = b0 + t0 + ti;
                    const int c0 = lane * 2;
                    const uint32_t o01 = *(const uint32_t*)&sm.upd.o_raw[ti][c0];
                    const float o0 = bf16w_lo(o01), o1 = bf16w_hi(o01);
                    const uint16_t* zp_row = kgn->z_gate + (long)t * kgn->zp + (long)h * 64 + c0;
                    float z0, z1;
                    if (LEAN || (SERVED && kWaves >= kChunk) || (z_ahead && ti == w)) {
                        z0 = bf16w_lo(z_in);
                        z1 = bf16w_hi(z_in);
                    } else if (SERVED || ((((uintptr_t)kgn->z_gate & 3u) == 0u) && ((kgn->zp & 1) == 0))) {
                        const uint32_t z01 = *(const uint32_t*)zp_row;
                        z0 = bf16w_lo(z01);
                        z1 = bf16w_hi(z01);
                    } else {
                        z0 = bf16w_lo(ldg_u16(zp_row));
                        z1 = bf16w_lo(ldg_u16(zp_row + 1));
                    }
                    const float u0 = gdp_siluf(z0) * o0;
                    const float u1 = gdp_siluf(z1) * o1;
                    const float ss = r4d_wave_sum(u0 * u0 + u1 * u1);
                    const float rs = rsqrtf(ss * (1.0f / 64.0f) + kgn->norm_eps);
                    const float* gw_p = kgn->o_norm_w + (long)h * 64 + c0;
                    float gw0, gw1;
                    if (LEAN || (SERVED && kWaves >= kChunk) || z_ahead) {
                        gw0 = gw_in.x;
                        gw1 = gw_in.y;
                    } else if (((uintptr_t)kgn->o_norm_w & 7u) == 0u) {
                        const float2 gw = *(const float2*)gw_p;
                        gw0 = gw.x;
                        gw1 = gw.y;
                    } else {
                        gw0 = gw_p[0];
                        gw1 = gw_p[1];
                    }
                    const uint16_t ho0 = bf_rne(u0 * rs * gw0);
                    const uint16_t ho1 = bf_rne(u1 * rs * gw1);
                    uint16_t* dst = kgn->o + (long)t * kgn->op + (long)h * 64 + c0;
                    if (CHECKED || kgn->o_aligned) {
                        *(uint32_t*)dst = (uint32_t)ho0 | ((uint32_t)ho1 << 16);
                    } else {
                        dst[0] = ho0;
                        dst[1] = ho1;
                    }
                    if constexpr (LEAN) gdp_meet<true>(nemo_gdp_karg(), h, s, t, ti, lane, (uint32_t)ho0 | ((uint32_t)ho1 << 16));
                }
            }
        }
    }

    if constexpr (FUSE_GATE && !LEAN) {
        const NemoGdpFusedKarg k4 = nemo_gdp_karg();
        if (CHECKED || (k4->oq && k4->os)) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
            lds_barrier();
            const bool g256    = !CHECKED && k4->oq_g256;
            const int g_heads  = g256 ? 4 : 2;
            const int grp      = g256 ? (h >> 2) : (h >> 1);
            const int n_grps   = g256 ? (k4->H >> 2) : (k4->H >> 1);
            const int pair_idx = s * n_grps + grp;
            if (tid == 0) {
                const unsigned prev = __hip_atomic_fetch_add(
                    &k4->pair_ctr[pair_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const int last = (prev + 1u == (unsigned)g_heads) ? 1 : 0;
                if (last)
                    __hip_atomic_store(&k4->pair_ctr[pair_idx], 0u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
                sm.s_flag = last;
            }
            lds_barrier();
            if (sm.s_flag) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                nemo_gdp_fwht_quant_o<CHECKED>(k4, h, b0, len, w, kWaves, lane);
            }
        }
    }
}

template <bool FUSE_CONV, bool FUSE_AB, bool FUSE_GATE, int THR, int HN, class CH, bool LEAN = false, int CT = 6, bool SERVED = false>
__global__ __attribute__((aligned(LEAN ? 32768 : 256))) __launch_bounds__(THR)      /* one user's, at most 25 KB: never over a 64 KB boundary, which makes a kernel that is loaded anew each layer slower */
void nemo_gdp_anchor_v64_kernel(NemoGdpFusedArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    nemo_gdp_anchor_v64_body<FUSE_CONV, FUSE_AB, FUSE_GATE, THR, HN, LEAN, CT, SERVED>(g);
    if constexpr (CH::on) r4d_chain_done();
}

/* Shared memory for split-V fused-22 kernel (VS in {4, 8}, THR = 128, <= 16 KiB -> 4 WGs/CU). */
template <int VS, int HN>
struct alignas(16) NemoAnchorVsSmem {
    static constexpr int kRows     = 64 / VS;
    static constexpr int kWaves    = 4;
    static constexpr int kMaxNLoc  = (HN > 0) ? HN : kMaxN;
    static constexpr int kChunk    = 6;
    static constexpr int kRepChunk = (HN > 0) ? 5 : 4;
    static constexpr int kAbBatch  = 6;
    static constexpr int kMaxAbTok = 48;

    int s_flag;
    float s_gdec[kMaxAbTok];
    float s_alpha[kMaxAbTok];
    float s_bt[kMaxAbTok][kMaxNLoc];
    alignas(16) float ab_tmp[kAbBatch][1 + kMaxNLoc][kWaves];
    alignas(16) uint16_t qk_hist[3][kMaxNLoc + 1][kGkd];

    union alignas(16) {
        struct alignas(16) {
            alignas(16) float kn[kRepChunk][kMaxNLoc][kGkd];
            float vv[kRepChunk][kMaxNLoc][kRows];
            float alpha[kRepChunk];
            float bt[kRepChunk][kMaxNLoc];
        } rep;

        struct alignas(16) {
            alignas(16) uint16_t kq[kChunk][kMaxNLoc + 1][kGkd];
            uint16_t vv[kChunk][kMaxNLoc][kRows];
            float r[kChunk][kMaxNLoc + 1];
        } upd;
    } u;
};

/* Cooperative split-V scratch layout packed behind vs_u (all offsets 16 B aligned):
 *   [0 .. TH*64)                           float    vs_u[T][H][64]
 *   [off_ab .. off_ab + TH*40)             float    ab_part[T][H][5][8]
 *   [off_kq .. off_kq + TH*320)            uint16_t kq_g[T][H][5][128]
 *   [off_r .. off_r + align4(TH*5))        float    r_g[T][H][5]
 *   [off_hist .. off_hist + NH*960)        uint16_t qk_hist_g[N*H][3][5][128] */
constexpr int kVsCoopMaxV = kMaxN + 1;

__host__ __device__ __forceinline__ long long gdp_vs_coop_off_ab(long long th) {
    return th * 64LL;
}
__host__ __device__ __forceinline__ long long gdp_vs_coop_off_kq(long long th) {
    return th * (64LL + (long long)kVsCoopMaxV * 8LL);
}
__host__ __device__ __forceinline__ long long gdp_vs_coop_off_r(long long th) {
    return th * (64LL + (long long)kVsCoopMaxV * (8LL + 64LL));
}
__host__ __device__ __forceinline__ long long gdp_vs_coop_off_hist(long long th) {
    return gdp_vs_coop_off_r(th) + ((th * (long long)kVsCoopMaxV + 3LL) & ~3LL);
}
__host__ __device__ __forceinline__ long long gdp_vs_coop_total_floats(long long th, long long nh) {
    return gdp_vs_coop_off_hist(th) + nh * (3LL * (long long)kVsCoopMaxV * 64LL);
}

/* Split-V (VS in {4, 8}) fused-22 GDP decode/verify kernel (THR = 128, 4 waves/WG):
 *   - Grid = (VS, H, N): 80 WGs (VS=8) on Flash TP4 (H=10, N=1), 96 WGs on Nano TP2 (H=12, N=1).
 *   - Each WG owns V_SLICE = 64 / VS rows of S (16 or 8 floats/thread -> 0 spills, 4 WGs/CU).
 *   - When co-resident (vs_coop == 1), shards FUSE_AB (K_in / VS per WG) and q/k conv1d (1 channel
 *     per WG) across vs_id using a per-head L2 barrier on head_ctr[3 * head_idx + (VS == 8)],
 *     eliminating 4x/8x redundant ab_w and q/k conv1d traffic.
 *   - Barrier-free atomic arrival on head_ctr[3 * head_idx + 2] commits cstate[q/k], state[fac]
 *     shared fields, and exact V=64 RMSNorm + gain -> o, then atomic arrival on pair_ctr
 *     (2 heads for g=128 or 4 heads for g=256) runs FWHT128 + symmetric int8 quant. */
template <int VS, int HN>
__device__ __forceinline__ void nemo_gdp_anchor_v64_vs_body(NemoGdpFusedArgs g_in) {
    (void)g_in;
    static_assert(VS == 4 || VS == 8, "VS must be 4 or 8");
    static_assert(HN == 0 || HN == 3, "generic or specialized HN=3");
    using Smem = NemoAnchorVsSmem<VS, HN>;
    static_assert(sizeof(Smem) <= 16384, "NemoAnchorVsSmem exceeds 16 KiB LDS budget");
    constexpr int THR        = 128;
    constexpr int kRows      = Smem::kRows;
    constexpr int kRowsShift = (VS == 4) ? 4 : 3;
    constexpr int kWaves     = Smem::kWaves;
    constexpr int kRowL      = THR / kRows;
    constexpr int kRowLShift = (VS == 4) ? 3 : 4;
    constexpr int kCols      = kGkd / kRowL;
    constexpr int kF4        = kCols / 4;
    constexpr int kMaxNLoc   = Smem::kMaxNLoc;
    constexpr int kChunk     = Smem::kChunk;
    constexpr int kRepChunk  = Smem::kRepChunk;
    constexpr int kAbBatch   = Smem::kAbBatch;
    constexpr int kMaxAbTok  = Smem::kMaxAbTok;

    __shared__ Smem sm;

    const NemoGdpFusedKarg ki = nemo_gdp_karg();
    const int vs_id = (int)blockIdx.x;
    const int h     = (int)blockIdx.y;
    const int s     = (int)blockIdx.z;
    if (vs_id >= VS || h >= ki->H || s >= ki->N) return;
    const int v0    = vs_id * kRows;
    const int tid   = (int)threadIdx.x;
    const int part  = tid & (kRowL - 1);
    const int e_loc = tid >> kRowLShift;
    const int e     = v0 + e_loc;
    const int w     = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane  = tid & 31;
    const int kd    = tid;

    const int b0 = ki->cu[s], e0 = ki->cu[s + 1];
    const int len = e0 - b0;
    if (len <= 0 || ki->iw < (ki->anchor ? 4 : 1)) return;
    const int rcol = (ki->verify && !ki->anchor && ki->acc) ? ki->acc[s] - 1 : 0;
    if (rcol < 0 || rcol >= ki->iw) return;
    const int anc   = ki->sidx[(long)s * ki->is0 + (long)rcol * ki->is1];
    const int fac   = ki->anchor ? ki->sidx[(long)s * ki->is0 + 3L * ki->is1] : 0;
    const int cslot = ki->cidx ? ki->cidx[s] : s;
    const bool dead = anc < 0 || (ki->anchor && fac < 0) || cslot < 0;
    int coff = 0;
    if (!dead) {
        coff = ki->acc ? ki->acc[s] - 1 : 0;
        const bool bad = anc >= ki->slots || (ki->anchor && fac >= ki->slots) ||
                         cslot >= ki->cslots || coff < 0 || coff > ki->cslen - 3 ||
                         len > kMaxAbTok;
        if (bad) return;
    }

    if (dead) {
        const NemoGdpFusedKarg kd0 = nemo_gdp_karg();
        for (int idx = tid; idx < len * kRows; idx += THR) {
            const int ti = idx >> kRowsShift;
            const int vl = idx & (kRows - 1);
            kd0->o[(long)(b0 + ti) * kd0->op + (long)h * 64 + v0 + vl] = 0;
        }
    } else {
        const NemoGdpFusedKarg k0 = nemo_gdp_karg();
        const int n = (HN > 0) ? HN : k0->n;
        const int ct0 = len < kChunk ? len : kChunk;
        const bool warm = !k0->init || k0->init[s] != 0;
        const int R = 1 + n * (kGkd + 64 + 1);
        const int max_rec = (int)((long)64 * kGkd / R);
        int na = k0->anchor ? (k0->acc ? k0->acc[s] : 1) : 0;
        if (na < 0) na = 0;
        if (na > max_rec) na = max_rec;
        const bool do_replay = k0->anchor && warm && na > 0;
        const int rc0 = do_replay ? (na < kRepChunk ? na : kRepChunk) : 0;
        const bool coop = (k0->vs_coop != 0);

        /* 1. Load only our V_SLICE rows of state[anc] into 16 (VS=4) or 8 (VS=8) VGPRs. */
        float S[kCols];
        {
            const NemoGdpFusedKarg ks = nemo_gdp_karg();
            const float* arow = ks->state + (long)anc * ks->ss0 + (long)h * ks->ss1 + (long)e * kGkd;
#pragma unroll
            for (int m = 0; m < kF4; ++m) {
                const float4 x = warm ? *(const float4*)(arow + 4 * (part + kRowL * m))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                S[4 * m + 0] = x.x;
                S[4 * m + 1] = x.y;
                S[4 * m + 2] = x.z;
                S[4 * m + 3] = x.w;
            }
        }

        /* Helper: stage replay records [i0, i0 + rc) into sm.u.rep (read-only on state[fac]). */
        auto stage_rep = [&](int i0, int rc) __attribute__((always_inline)) {
            const NemoGdpFusedKarg krp = nemo_gdp_karg();
            const float* fb = krp->state + (long)fac * krp->ss0 + (long)h * krp->ss1;
            const int total_k = rc * n;
            for (int idx = 0; idx < total_k; ++idx) {
                const int ci = gdp_divn<HN>(idx, n), j = idx - ci * n;
                const float* kb = fb + (long)(i0 + ci) * R + 1 + (long)j * (kGkd + 64 + 1);
                sm.u.rep.kn[ci][j][kd] = kb[kd];
            }
            const int total_vv = total_k * kRows;
            for (int idx = tid; idx < total_vv; idx += THR) {
                const int el = idx & (kRows - 1);
                const int cj = idx >> kRowsShift;
                const int ci = gdp_divn<HN>(cj, n), j = cj - ci * n;
                const float* kb = fb + (long)(i0 + ci) * R + 1 + (long)j * (kGkd + 64 + 1);
                sm.u.rep.vv[ci][j][el] = kb[kGkd + v0 + el];
            }
            if (tid < rc) sm.u.rep.alpha[tid] = gdp_expf(fb[(long)(i0 + tid) * R]);
            if (tid < total_k) {
                const int ci = gdp_divn<HN>(tid, n), j = tid - ci * n;
                sm.u.rep.bt[ci][j] = fb[(long)(i0 + ci) * R + 1 + (long)j * (kGkd + 64 + 1) + kGkd + 64];
            }
        };

        /* Helper: replay staged records on our V_SLICE. */
        auto run_rep = [&](int rc) __attribute__((always_inline)) {
            for (int ci = 0; ci < rc; ++ci) {
                const float alpha = sm.u.rep.alpha[ci];
#pragma unroll
                for (int d = 0; d < kCols; ++d) S[d] *= alpha;
                if constexpr (HN > 0) {
#pragma unroll
                    for (int j = 0; j < HN; ++j)
                        gdp_step_row_f32<kCols, kRowL>(S, sm.u.rep.kn[ci][j], part,
                                                       sm.u.rep.vv[ci][j][e_loc], sm.u.rep.bt[ci][j]);
                } else {
                    for (int j = 0; j < n; ++j)
                        gdp_step_row_f32<kCols, kRowL>(S, sm.u.rep.kn[ci][j], part,
                                                       sm.u.rep.vv[ci][j][e_loc], sm.u.rep.bt[ci][j]);
                }
            }
        };

        /* Helper: stage own V_SLICE v conv1d for [t0, t0 + ct) and update cstate[v] in place. */
        auto stage_v_upd = [&](int t0, int ct) __attribute__((always_inline)) {
            if (tid < n * kRows) {
                const NemoGdpFusedKarg kv = nemo_gdp_karg();
                const bool has_acc = kv->acc != nullptr;
                const int vj_idx = tid >> kRowsShift;
                const int vl     = tid & (kRows - 1);
                const int ve     = v0 + vl;
                const int cv_ch  = kv->H * (1 + n) * kGkd + h * n * 64 + vj_idx * 64 + ve;
                const uint2 vw_c = *(const uint2*)(kv->cw + (long)cv_ch * kv->cw_ld);
                const float vw0 = bf16w_lo(vw_c.x), vw1 = bf16w_hi(vw_c.x);
                const float vw2 = bf16w_lo(vw_c.y), vw3 = bf16w_hi(vw_c.y);
                uint16_t* v_dst = kv->cstate + (long)cslot * kv->cs0 + (long)cv_ch * kv->cs1;
                const uint16_t* v_src = kv->v + (long)(h * n + vj_idx) * 64 + ve;
                uint32_t uh0 = 0u, uh1 = 0u, uh2 = 0u;
                if (t0 == 0) {
                    if (warm) {
                        const uint16_t* vh = v_dst + (long)coff * kv->cs2;
                        uh0 = ldg_u16(vh);
                        uh1 = ldg_u16(vh + kv->cs2);
                        uh2 = ldg_u16(vh + 2L * kv->cs2);
                    }
                } else {
                    uh0 = ldg_u16(v_src + (long)(b0 + t0 - 3) * kv->vp);
                    uh1 = ldg_u16(v_src + (long)(b0 + t0 - 2) * kv->vp);
                    uh2 = ldg_u16(v_src + (long)(b0 + t0 - 1) * kv->vp);
                }
                uint32_t cur = ldg_u16(v_src + (long)(b0 + t0) * kv->vp);
                if (t0 == 0 && has_acc) {
                    v_dst[0]       = (uint16_t)uh1;
                    v_dst[kv->cs2] = (uint16_t)uh2;
                }
                for (int ti = 0; ti < ct; ++ti) {
                    const uint32_t nxt =
                        (ti + 1 < ct) ? ldg_u16(v_src + (long)(b0 + t0 + ti + 1) * kv->vp) : 0u;
                    const float acc = bf16w_lo(uh0) * vw0 + bf16w_lo(uh1) * vw1 +
                                      bf16w_lo(uh2) * vw2 + bf16w_lo(cur) * vw3;
                    sm.u.upd.vv[ti][vj_idx][vl] = bf_rne(gdp_siluf(acc));
                    if (has_acc && (2 + t0 + ti) < kv->cslen)
                        v_dst[(long)(2 + t0 + ti) * kv->cs2] = (uint16_t)cur;
                    uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
                }
                if (!has_acc && t0 + ct == len) {
                    v_dst[0]            = (uint16_t)uh0;
                    v_dst[kv->cs2]      = (uint16_t)uh1;
                    v_dst[2L * kv->cs2] = (uint16_t)uh2;
                }
            }
        };

        /* Helper: load shared q/k conv1d outputs from L2 scratch into sm.u.upd (coop path). */
        auto load_kq_upd = [&](int t0, int ct) __attribute__((always_inline)) {
            const NemoGdpFusedKarg kl = nemo_gdp_karg();
            const long long th = (long long)kl->vs_T * kl->H;
            const uint16_t* kq_g = (const uint16_t*)(kl->vs_u + gdp_vs_coop_off_kq(th));
            const float* r_g     = kl->vs_u + gdp_vs_coop_off_r(th);
            const int total_kq   = ct * (n + 1);
            for (int idx = w; idx < total_kq; idx += kWaves) {
                const int ti = (HN > 0) ? (idx >> 2) : (idx / (n + 1));
                const int vi = (HN > 0) ? (idx & 3)  : (idx - ti * (n + 1));
                const long long base_idx = ((long long)(b0 + t0 + ti) * kl->H + h) * kVsCoopMaxV + vi;
                *(uint2*)&sm.u.upd.kq[ti][vi][lane * 4] =
                    *(const uint2*)(kq_g + base_idx * kGkd + lane * 4);
            }
            for (int idx = tid; idx < total_kq; idx += THR) {
                const int ti = (HN > 0) ? (idx >> 2) : (idx / (n + 1));
                const int vi = (HN > 0) ? (idx & 3)  : (idx - ti * (n + 1));
                const long long base_idx = ((long long)(b0 + t0 + ti) * kl->H + h) * kVsCoopMaxV + vi;
                sm.u.upd.r[ti][vi] = r_g[base_idx];
            }
        };

        /* Helper: non-coop fallback stages q/k and v conv1d into sm.u.upd. */
        auto stage_upd_full = [&](int t0, int ct) __attribute__((always_inline)) {
            for (int v_idx = w; v_idx <= n; v_idx += kWaves) {
                const NemoGdpFusedKarg kq = nemo_gdp_karg();
                const int q_dim = kq->H * kGkd;
                const int d0 = lane * 4;
                const int qk_ch0 = (v_idx < n ? (q_dim + (h * n + v_idx) * kGkd) : (h * kGkd)) + d0;
                const uint2 cw0 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 0) * kq->cw_ld);
                const uint2 cw1 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 1) * kq->cw_ld);
                const uint2 cw2 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 2) * kq->cw_ld);
                const uint2 cw3 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 3) * kq->cw_ld);
                const uint16_t* cs0 = kq->cstate + (long)cslot * kq->cs0 + (long)qk_ch0 * kq->cs1;
                const int cs1 = kq->cs1, cs2 = kq->cs2;
                const int qk_pitch = (v_idx < n) ? kq->kp : kq->qp;
                const uint16_t* qk_src =
                    (v_idx < n ? kq->k + (long)(h * n + v_idx) * kGkd : kq->q + (long)h * kGkd) + d0;

                uint2 uh0 = make_uint2(0u, 0u), uh1 = make_uint2(0u, 0u), uh2 = make_uint2(0u, 0u);
                if (t0 == 0) {
                    if (warm) {
                        const long co0 = (long)coff * cs2;
                        const long co1 = co0 + cs2, co2 = co0 + 2L * cs2;
                        const uint16_t* d_0 = cs0;
                        const uint16_t* d_1 = cs0 + cs1;
                        const uint16_t* d_2 = cs0 + 2L * cs1;
                        const uint16_t* d_3 = cs0 + 3L * cs1;
                        uh0 = make_uint2(ldg_u16(d_0 + co0) | (ldg_u16(d_1 + co0) << 16),
                                         ldg_u16(d_2 + co0) | (ldg_u16(d_3 + co0) << 16));
                        uh1 = make_uint2(ldg_u16(d_0 + co1) | (ldg_u16(d_1 + co1) << 16),
                                         ldg_u16(d_2 + co1) | (ldg_u16(d_3 + co1) << 16));
                        uh2 = make_uint2(ldg_u16(d_0 + co2) | (ldg_u16(d_1 + co2) << 16),
                                         ldg_u16(d_2 + co2) | (ldg_u16(d_3 + co2) << 16));
                    }
                    *(uint2*)&sm.qk_hist[0][v_idx][d0] = uh0;
                    *(uint2*)&sm.qk_hist[1][v_idx][d0] = uh1;
                    *(uint2*)&sm.qk_hist[2][v_idx][d0] = uh2;
                } else {
                    uh0 = *(const uint2*)(qk_src + (long)(b0 + t0 - 3) * qk_pitch);
                    uh1 = *(const uint2*)(qk_src + (long)(b0 + t0 - 2) * qk_pitch);
                    uh2 = *(const uint2*)(qk_src + (long)(b0 + t0 - 1) * qk_pitch);
                }
                uint2 cur = *(const uint2*)(qk_src + (long)(b0 + t0) * qk_pitch);
                for (int ti = 0; ti < ct; ++ti) {
                    const uint2 nxt =
                        (ti + 1 < ct) ? *(const uint2*)(qk_src + (long)(b0 + t0 + ti + 1) * qk_pitch)
                                      : make_uint2(0u, 0u);
                    const float a0 = bf16w_lo(uh0.x) * bf16w_lo(cw0.x) + bf16w_lo(uh1.x) * bf16w_hi(cw0.x) +
                                     bf16w_lo(uh2.x) * bf16w_lo(cw0.y) + bf16w_lo(cur.x) * bf16w_hi(cw0.y);
                    const float a1 = bf16w_hi(uh0.x) * bf16w_lo(cw1.x) + bf16w_hi(uh1.x) * bf16w_hi(cw1.x) +
                                     bf16w_hi(uh2.x) * bf16w_lo(cw1.y) + bf16w_hi(cur.x) * bf16w_hi(cw1.y);
                    const float a2 = bf16w_lo(uh0.y) * bf16w_lo(cw2.x) + bf16w_lo(uh1.y) * bf16w_hi(cw2.x) +
                                     bf16w_lo(uh2.y) * bf16w_lo(cw2.y) + bf16w_lo(cur.y) * bf16w_hi(cw2.y);
                    const float a3 = bf16w_hi(uh0.y) * bf16w_lo(cw3.x) + bf16w_hi(uh1.y) * bf16w_hi(cw3.x) +
                                     bf16w_hi(uh2.y) * bf16w_lo(cw3.y) + bf16w_hi(cur.y) * bf16w_hi(cw3.y);
                    const uint16_t ob0 = bf_rne(gdp_siluf(a0));
                    const uint16_t ob1 = bf_rne(gdp_siluf(a1));
                    const uint16_t ob2 = bf_rne(gdp_siluf(a2));
                    const uint16_t ob3 = bf_rne(gdp_siluf(a3));
                    *(uint2*)&sm.u.upd.kq[ti][v_idx][d0] = make_uint2(
                        (uint32_t)ob0 | ((uint32_t)ob1 << 16), (uint32_t)ob2 | ((uint32_t)ob3 << 16));
                    const float f0 = bfv(ob0), f1 = bfv(ob1), f2 = bfv(ob2), f3 = bfv(ob3);
                    const float ss = r4d_wave_sum((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3));
                    if (lane == 0)
                        sm.u.upd.r[ti][v_idx] = (v_idx < n ? 1.0f : kq->scale) * rsqrtf(ss + kq->eps);
                    uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
                }
            }
            stage_v_upd(t0, ct);
        };

        if (coop) {
            /* Coop Super-Phase 1a: Sharded FUSE_AB (K_in / VS per WG) -> ab_part in L2. */
            {
                const NemoGdpFusedKarg k1 = nemo_gdp_karg();
                const long long th = (long long)k1->vs_T * k1->H;
                float* ab_part = k1->vs_u + gdp_vs_coop_off_ab(th);
                const int n8 = k1->K_in >> 3;
                const int k_lo = ((vs_id * n8) / VS) << 3;
                const int k_hi = (((vs_id + 1) * n8) / VS) << 3;
                const uint16_t* wa  = k1->ab_w + (long)h * k1->ab_wp;
                const uint16_t* wb0 = k1->ab_w + (long)(k1->H + h * n) * k1->ab_wp;
                for (int ab_t0 = 0; ab_t0 < len; ab_t0 += kAbBatch) {
                    if (ab_t0 > 0) lds_barrier();
                    const int ab_c = (len - ab_t0) < kAbBatch ? (len - ab_t0) : kAbBatch;
                    const uint16_t* x_base = k1->in_x + (long)(b0 + ab_t0) * k1->in_xp;
                    if (ab_c == 1) {
                        if (k1->ab_aligned && k_lo + w * 32 * 8 >= k_hi) {
                            if (lane == 0) {
#pragma unroll
                                for (int r = 0; r <= kMaxNLoc; ++r)
                                    if (HN > 0 || r <= n) sm.ab_tmp[0][r][w] = 0.f;
                            }
                        } else {
                            float acc1[1 + kMaxNLoc];
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r) acc1[r] = 0.f;
                            if (k1->ab_aligned) {
                                for (int k = k_lo + tid * 8; k < k_hi; k += THR * 8) {
                                    const r4d_u32x4 xv = *(const r4d_u32x4*)(x_base + k);
                                    r4d_u32x4 wv[1 + kMaxNLoc];
                                    wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                                    for (int j = 0; j < kMaxNLoc; ++j)
                                        wv[1 + j] = (HN > 0 || j < n)
                                                        ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                                        : r4d_u32x4{ 0u, 0u, 0u, 0u };
                                    const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
                                    const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
                                    const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
                                    const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
                                    for (int r = 0; r <= kMaxNLoc; ++r) {
                                        if (HN > 0 || r <= n) {
                                            float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                                            float p1 = xf1 * bf16w_hi(wv[r][0]);
                                            p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                            p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                            p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                            p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                            p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                            p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                            acc1[r] = p0 + p1;
                                        }
                                    }
                                }
                            } else {
                                for (int k = k_lo + tid; k < k_hi; k += THR) {
                                    const float xv = bf16w_lo(ldg_u16(x_base + k));
                                    acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
                                    for (int j = 0; j < kMaxNLoc; ++j)
                                        if (HN > 0 || j < n)
                                            acc1[1 + j] = __builtin_fmaf(
                                                xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k)),
                                                acc1[1 + j]);
                                }
                            }
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r) {
                                if (HN > 0 || r <= n) {
                                    const float ws = r4d_wave_sum(acc1[r]);
                                    if (lane == 0) sm.ab_tmp[0][r][w] = ws;
                                }
                            }
                        }
                    } else {
                        if (k1->ab_aligned && k_lo + w * 32 * 8 >= k_hi) {
                            if (lane == 0) {
#pragma unroll
                                for (int c = 0; c < kAbBatch; ++c)
                                    if (c < ab_c) {
#pragma unroll
                                        for (int r = 0; r <= kMaxNLoc; ++r)
                                            if (HN > 0 || r <= n) sm.ab_tmp[c][r][w] = 0.f;
                                    }
                            }
                        } else {
                            float acc[kAbBatch][1 + kMaxNLoc];
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c)
#pragma unroll
                                for (int r = 0; r <= kMaxNLoc; ++r) acc[c][r] = 0.f;
                            if (k1->ab_aligned) {
                                for (int k = k_lo + tid * 8; k < k_hi; k += THR * 8) {
                                    r4d_u32x4 xv[kAbBatch];
#pragma unroll
                                    for (int c = 0; c < kAbBatch; ++c)
                                        xv[c] = c < ab_c ? *(const r4d_u32x4*)(x_base + (long)c * k1->in_xp + k)
                                                         : r4d_u32x4{ 0u, 0u, 0u, 0u };
                                    r4d_u32x4 wv[1 + kMaxNLoc];
                                    wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                                    for (int j = 0; j < kMaxNLoc; ++j)
                                        wv[1 + j] = (HN > 0 || j < n)
                                                        ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                                        : r4d_u32x4{ 0u, 0u, 0u, 0u };
#pragma unroll
                                    for (int c = 0; c < kAbBatch; ++c) {
                                        if (c < ab_c) {
                                            const float xf0 = bf16w_lo(xv[c][0]), xf1 = bf16w_hi(xv[c][0]);
                                            const float xf2 = bf16w_lo(xv[c][1]), xf3 = bf16w_hi(xv[c][1]);
                                            const float xf4 = bf16w_lo(xv[c][2]), xf5 = bf16w_hi(xv[c][2]);
                                            const float xf6 = bf16w_lo(xv[c][3]), xf7 = bf16w_hi(xv[c][3]);
#pragma unroll
                                            for (int r = 0; r <= kMaxNLoc; ++r) {
                                                if (HN > 0 || r <= n) {
                                                    float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc[c][r]);
                                                    float p1 = xf1 * bf16w_hi(wv[r][0]);
                                                    p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                                    p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                                    p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                                    p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                                    p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                                    p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                                    acc[c][r] = p0 + p1;
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                for (int k = k_lo + tid; k < k_hi; k += THR) {
                                    float xv[kAbBatch];
#pragma unroll
                                    for (int c = 0; c < kAbBatch; ++c)
                                        xv[c] = c < ab_c ? bf16w_lo(ldg_u16(x_base + (long)c * k1->in_xp + k)) : 0.f;
                                    const float w0 = bf16w_lo(ldg_u16(wa + k));
#pragma unroll
                                    for (int c = 0; c < kAbBatch; ++c)
                                        if (c < ab_c) acc[c][0] = __builtin_fmaf(xv[c], w0, acc[c][0]);
#pragma unroll
                                    for (int j = 0; j < kMaxNLoc; ++j) {
                                        if (HN > 0 || j < n) {
                                            const float wj = bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k));
#pragma unroll
                                            for (int c = 0; c < kAbBatch; ++c)
                                                if (c < ab_c) acc[c][1 + j] = __builtin_fmaf(xv[c], wj, acc[c][1 + j]);
                                        }
                                    }
                                }
                            }
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c) {
                                if (c < ab_c) {
#pragma unroll
                                    for (int r = 0; r <= kMaxNLoc; ++r) {
                                        if (HN > 0 || r <= n) {
                                            const float ws = r4d_wave_sum(acc[c][r]);
                                            if (lane == 0) sm.ab_tmp[c][r][w] = ws;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    lds_barrier();
                    const int rc_c = tid >> 3, rc_r = tid & 7;
                    if (rc_c < ab_c && rc_r <= n) {
                        const float* p = sm.ab_tmp[rc_c][rc_r];
                        const float sum = (p[0] + p[1]) + (p[2] + p[3]);
                        const long long ab_idx =
                            (((long long)(b0 + ab_t0 + rc_c) * k1->H + h) * kVsCoopMaxV + rc_r) * 8LL +
                            vs_id;
                        ab_part[ab_idx] = sum;
                    }
                }
            }

            /* Coop Super-Phase 1b: Sharded q/k conv1d (1 channel per WG for n <= 3) -> L2 scratch. */
            {
                const NemoGdpFusedKarg kq = nemo_gdp_karg();
                const long long th = (long long)kq->vs_T * kq->H;
                uint16_t* kq_g   = (uint16_t*)(kq->vs_u + gdp_vs_coop_off_kq(th));
                float* r_g       = kq->vs_u + gdp_vs_coop_off_r(th);
                uint16_t* hist_g = (uint16_t*)(kq->vs_u + gdp_vs_coop_off_hist(th));
                const int head_idx = s * kq->H + h;
                const int q_dim = kq->H * kGkd;
                const int d0 = lane * 4;
                const int cs1 = kq->cs1, cs2 = kq->cs2;
                for (int v_idx = vs_id + w * VS; v_idx <= n; v_idx += VS * kWaves) {
                    const int qk_ch0 = (v_idx < n ? (q_dim + (h * n + v_idx) * kGkd) : (h * kGkd)) + d0;
                    const uint2 cw0 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 0) * kq->cw_ld);
                    const uint2 cw1 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 1) * kq->cw_ld);
                    const uint2 cw2 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 2) * kq->cw_ld);
                    const uint2 cw3 = *(const uint2*)(kq->cw + (long)(qk_ch0 + 3) * kq->cw_ld);
                    const uint16_t* cs0 = kq->cstate + (long)cslot * kq->cs0 + (long)qk_ch0 * cs1;
                    const int qk_pitch = (v_idx < n) ? kq->kp : kq->qp;
                    const uint16_t* qk_src =
                        (v_idx < n ? kq->k + (long)(h * n + v_idx) * kGkd : kq->q + (long)h * kGkd) + d0;

                    uint2 uh0 = make_uint2(0u, 0u), uh1 = make_uint2(0u, 0u), uh2 = make_uint2(0u, 0u);
                    if (warm) {
                        const long co0 = (long)coff * cs2;
                        const long co1 = co0 + cs2, co2 = co0 + 2L * cs2;
                        const uint16_t* d_0 = cs0;
                        const uint16_t* d_1 = cs0 + cs1;
                        const uint16_t* d_2 = cs0 + 2L * cs1;
                        const uint16_t* d_3 = cs0 + 3L * cs1;
                        uh0 = make_uint2(ldg_u16(d_0 + co0) | (ldg_u16(d_1 + co0) << 16),
                                         ldg_u16(d_2 + co0) | (ldg_u16(d_3 + co0) << 16));
                        uh1 = make_uint2(ldg_u16(d_0 + co1) | (ldg_u16(d_1 + co1) << 16),
                                         ldg_u16(d_2 + co1) | (ldg_u16(d_3 + co1) << 16));
                        uh2 = make_uint2(ldg_u16(d_0 + co2) | (ldg_u16(d_1 + co2) << 16),
                                         ldg_u16(d_2 + co2) | (ldg_u16(d_3 + co2) << 16));
                    }
                    const long long hb0 = ((long long)head_idx * 3LL + 0LL) * kVsCoopMaxV + v_idx;
                    const long long hb1 = ((long long)head_idx * 3LL + 1LL) * kVsCoopMaxV + v_idx;
                    const long long hb2 = ((long long)head_idx * 3LL + 2LL) * kVsCoopMaxV + v_idx;
                    *(uint2*)(hist_g + hb0 * kGkd + d0) = uh0;
                    *(uint2*)(hist_g + hb1 * kGkd + d0) = uh1;
                    *(uint2*)(hist_g + hb2 * kGkd + d0) = uh2;

                    uint2 cur = *(const uint2*)(qk_src + (long)b0 * qk_pitch);
                    for (int ti = 0; ti < len; ++ti) {
                        const uint2 nxt =
                            (ti + 1 < len) ? *(const uint2*)(qk_src + (long)(b0 + ti + 1) * qk_pitch)
                                           : make_uint2(0u, 0u);
                        const float a0 = bf16w_lo(uh0.x) * bf16w_lo(cw0.x) + bf16w_lo(uh1.x) * bf16w_hi(cw0.x) +
                                         bf16w_lo(uh2.x) * bf16w_lo(cw0.y) + bf16w_lo(cur.x) * bf16w_hi(cw0.y);
                        const float a1 = bf16w_hi(uh0.x) * bf16w_lo(cw1.x) + bf16w_hi(uh1.x) * bf16w_hi(cw1.x) +
                                         bf16w_hi(uh2.x) * bf16w_lo(cw1.y) + bf16w_hi(cur.x) * bf16w_hi(cw1.y);
                        const float a2 = bf16w_lo(uh0.y) * bf16w_lo(cw2.x) + bf16w_lo(uh1.y) * bf16w_hi(cw2.x) +
                                         bf16w_lo(uh2.y) * bf16w_lo(cw2.y) + bf16w_lo(cur.y) * bf16w_hi(cw2.y);
                        const float a3 = bf16w_hi(uh0.y) * bf16w_lo(cw3.x) + bf16w_hi(uh1.y) * bf16w_hi(cw3.x) +
                                         bf16w_hi(uh2.y) * bf16w_lo(cw3.y) + bf16w_hi(cur.y) * bf16w_hi(cw3.y);
                        const uint16_t ob0 = bf_rne(gdp_siluf(a0));
                        const uint16_t ob1 = bf_rne(gdp_siluf(a1));
                        const uint16_t ob2 = bf_rne(gdp_siluf(a2));
                        const uint16_t ob3 = bf_rne(gdp_siluf(a3));
                        const long long out_idx = ((long long)(b0 + ti) * kq->H + h) * kVsCoopMaxV + v_idx;
                        *(uint2*)(kq_g + out_idx * kGkd + d0) = make_uint2(
                            (uint32_t)ob0 | ((uint32_t)ob1 << 16), (uint32_t)ob2 | ((uint32_t)ob3 << 16));
                        const float f0 = bfv(ob0), f1 = bfv(ob1), f2 = bfv(ob2), f3 = bfv(ob3);
                        const float ss = r4d_wave_sum((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3));
                        if (lane == 0)
                            r_g[out_idx] = (v_idx < n ? 1.0f : kq->scale) * rsqrtf(ss + kq->eps);
                        uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
                    }
                }
            }

            /* Overlap anchor replay (or first v conv1d) with L2 stores before Barrier 1. */
            if (do_replay) {
                stage_rep(0, rc0);
                lds_barrier();
                run_rep(rc0);
                for (int i0 = kRepChunk; i0 < na; i0 += kRepChunk) {
                    const int rc = (na - i0) < kRepChunk ? (na - i0) : kRepChunk;
                    lds_barrier();
                    stage_rep(i0, rc);
                    lds_barrier();
                    run_rep(rc);
                }
            } else {
                stage_v_upd(0, ct0);
            }
            {
                const NemoGdpFusedKarg k2c = nemo_gdp_karg();
                if (k2c->anchor && (!warm || na > 0)) {
                    float* arow = k2c->state + (long)anc * k2c->ss0 + (long)h * k2c->ss1 + (long)e * kGkd;
#pragma unroll
                    for (int m = 0; m < kF4; ++m)
                        *(float4*)(arow + 4 * (part + kRowL * m)) =
                            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
                }
            }

            /* Barrier 1: per-head co-resident L2 barrier across the VS WGs (slot 0=VS4, 1=VS8). */
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
            lds_barrier();
            if (tid == 0) {
                const NemoGdpFusedKarg kb = nemo_gdp_karg();
                const int head_idx = s * kb->H + h;
                unsigned int* const cp = &kb->head_ctr[3 * head_idx + ((VS == 8) ? 1 : 0)];
                const unsigned int prev = __hip_atomic_fetch_add(
                    cp, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const unsigned int target = (prev / (unsigned)VS + 1u) * (unsigned)VS;
                while ((int)(__hip_atomic_load(cp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            lds_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

            /* Coop Super-Phase 2: reduce ab_part across VS shards and load chunk 0 kq/r from L2. */
            {
                const NemoGdpFusedKarg k2a = nemo_gdp_karg();
                const long long th = (long long)k2a->vs_T * k2a->H;
                const float* ab_part = k2a->vs_u + gdp_vs_coop_off_ab(th);
                const float neg_ea = -expf(k2a->alog[h]), dtb = k2a->dtb[h];
                const int ab_total = len * (n + 1);
                for (int idx = tid; idx < ab_total; idx += THR) {
                    const int ti = (HN > 0) ? (idx >> 2) : (idx / (n + 1));
                    const int r  = (HN > 0) ? (idx & 3)  : (idx - ti * (n + 1));
                    const float* p = ab_part +
                        (((long long)(b0 + ti) * k2a->H + h) * kVsCoopMaxV + r) * 8LL;
                    float sum;
                    if constexpr (VS == 4) {
                        sum = (p[0] + p[1]) + (p[2] + p[3]);
                    } else {
                        sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                    }
                    const float ab_val = bfv(bf_rne(sum));
                    if (r == 0) {
                        float gd = neg_ea * softplus20(ab_val + dtb);
                        if (k2a->has_decay_lb && gd < k2a->decay_lb) gd = k2a->decay_lb;
                        sm.s_gdec[ti]  = gd;
                        sm.s_alpha[ti] = gdp_expf(gd);
                    } else {
                        sm.s_bt[ti][r - 1] = gdp_sigmoidf(ab_val);
                    }
                }
            }
            load_kq_upd(0, ct0);
            if (do_replay) stage_v_upd(0, ct0);
            lds_barrier();
        } else {
            /* Fallback Super-Phase 1a: unsharded FUSE_AB when grid exceeds co-resident capacity. */
            {
                const NemoGdpFusedKarg k1 = nemo_gdp_karg();
                const int ab0 = len < kAbBatch ? len : kAbBatch;
                const uint16_t* wa  = k1->ab_w + (long)h * k1->ab_wp;
                const uint16_t* wb0 = k1->ab_w + (long)(k1->H + h * n) * k1->ab_wp;
                if (ab0 == 1) {
                    const uint16_t* x_row = k1->in_x + (long)b0 * k1->in_xp;
                    if (k1->ab_aligned && w * 32 * 8 >= k1->K_in) {
                        if (lane == 0) {
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r)
                                if (HN > 0 || r <= n) sm.ab_tmp[0][r][w] = 0.f;
                        }
                    } else {
                        float acc1[1 + kMaxNLoc];
#pragma unroll
                        for (int r = 0; r <= kMaxNLoc; ++r) acc1[r] = 0.f;
                        if (k1->ab_aligned) {
                            for (int k = tid * 8; k < k1->K_in; k += THR * 8) {
                                const r4d_u32x4 xv = *(const r4d_u32x4*)(x_row + k);
                                r4d_u32x4 wv[1 + kMaxNLoc];
                                wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                                for (int j = 0; j < kMaxNLoc; ++j)
                                    wv[1 + j] = (HN > 0 || j < n)
                                                    ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                                    : r4d_u32x4{ 0u, 0u, 0u, 0u };
                                const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
                                const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
                                const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
                                const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
                                for (int r = 0; r <= kMaxNLoc; ++r) {
                                    if (HN > 0 || r <= n) {
                                        float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                                        float p1 = xf1 * bf16w_hi(wv[r][0]);
                                        p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                        p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                        p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                        p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                        p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                        p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                        acc1[r] = p0 + p1;
                                    }
                                }
                            }
                        } else {
                            for (int k = tid; k < k1->K_in; k += THR) {
                                const float xv = bf16w_lo(ldg_u16(x_row + k));
                                acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
                                for (int j = 0; j < kMaxNLoc; ++j)
                                    if (HN > 0 || j < n)
                                        acc1[1 + j] = __builtin_fmaf(
                                            xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k)),
                                            acc1[1 + j]);
                            }
                        }
#pragma unroll
                        for (int r = 0; r <= kMaxNLoc; ++r) {
                            if (HN > 0 || r <= n) {
                                const float ws = r4d_wave_sum(acc1[r]);
                                if (lane == 0) sm.ab_tmp[0][r][w] = ws;
                            }
                        }
                    }
                } else {
                    const uint16_t* x_base = k1->in_x + (long)b0 * k1->in_xp;
                    if (k1->ab_aligned && w * 32 * 8 >= k1->K_in) {
                        if (lane == 0) {
#pragma unroll
                            for (int c = 0; c < kAbBatch; ++c)
                                if (c < ab0) {
#pragma unroll
                                    for (int r = 0; r <= kMaxNLoc; ++r)
                                        if (HN > 0 || r <= n) sm.ab_tmp[c][r][w] = 0.f;
                                }
                        }
                    } else {
                        float acc[kAbBatch][1 + kMaxNLoc];
#pragma unroll
                        for (int c = 0; c < kAbBatch; ++c)
#pragma unroll
                            for (int r = 0; r <= kMaxNLoc; ++r) acc[c][r] = 0.f;
                        if (k1->ab_aligned) {
                            for (int k = tid * 8; k < k1->K_in; k += THR * 8) {
                                r4d_u32x4 xv[kAbBatch];
#pragma unroll
                                for (int c = 0; c < kAbBatch; ++c)
                                    xv[c] = c < ab0 ? *(const r4d_u32x4*)(x_base + (long)c * k1->in_xp + k)
                                                    : r4d_u32x4{ 0u, 0u, 0u, 0u };
                                r4d_u32x4 wv[1 + kMaxNLoc];
                                wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                                for (int j = 0; j < kMaxNLoc; ++j)
                                    wv[1 + j] = (HN > 0 || j < n)
                                                    ? *(const r4d_u32x4*)(wb0 + (long)j * k1->ab_wp + k)
                                                    : r4d_u32x4{ 0u, 0u, 0u, 0u };
#pragma unroll
                                for (int c = 0; c < kAbBatch; ++c) {
                                    if (c < ab0) {
                                        const float xf0 = bf16w_lo(xv[c][0]), xf1 = bf16w_hi(xv[c][0]);
                                        const float xf2 = bf16w_lo(xv[c][1]), xf3 = bf16w_hi(xv[c][1]);
                                        const float xf4 = bf16w_lo(xv[c][2]), xf5 = bf16w_hi(xv[c][2]);
                                        const float xf6 = bf16w_lo(xv[c][3]), xf7 = bf16w_hi(xv[c][3]);
#pragma unroll
                                        for (int r = 0; r <= kMaxNLoc; ++r) {
                                            if (HN > 0 || r <= n) {
                                                float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc[c][r]);
                                                float p1 = xf1 * bf16w_hi(wv[r][0]);
                                                p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                                p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                                p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                                p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                                p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                                p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                                acc[c][r] = p0 + p1;
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for (int k = tid; k < k1->K_in; k += THR) {
                                float xv[kAbBatch];
#pragma unroll
                                for (int c = 0; c < kAbBatch; ++c)
                                    xv[c] = c < ab0 ? bf16w_lo(ldg_u16(x_base + (long)c * k1->in_xp + k)) : 0.f;
                                const float w0 = bf16w_lo(ldg_u16(wa + k));
#pragma unroll
                                for (int c = 0; c < kAbBatch; ++c)
                                    if (c < ab0) acc[c][0] = __builtin_fmaf(xv[c], w0, acc[c][0]);
#pragma unroll
                                for (int j = 0; j < kMaxNLoc; ++j) {
                                    if (HN > 0 || j < n) {
                                        const float wj = bf16w_lo(ldg_u16(wb0 + (long)j * k1->ab_wp + k));
#pragma unroll
                                        for (int c = 0; c < kAbBatch; ++c)
                                            if (c < ab0) acc[c][1 + j] = __builtin_fmaf(xv[c], wj, acc[c][1 + j]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < kAbBatch; ++c) {
                            if (c < ab0) {
#pragma unroll
                                for (int r = 0; r <= kMaxNLoc; ++r) {
                                    if (HN > 0 || r <= n) {
                                        const float ws = r4d_wave_sum(acc[c][r]);
                                        if (lane == 0) sm.ab_tmp[c][r][w] = ws;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /* Fallback Super-Phase 1b: overlap either first replay chunk or first upd chunk. */
            if (do_replay) stage_rep(0, rc0);
            else           stage_upd_full(0, ct0);

            lds_barrier();

            /* Fallback Super-Phase 2a: finalize FUSE_AB batch 0 and any tokens past kAbBatch. */
            {
                const NemoGdpFusedKarg k1r = nemo_gdp_karg();
                const float neg_ea = -expf(k1r->alog[h]), dtb = k1r->dtb[h];
                const int ab0 = len < kAbBatch ? len : kAbBatch;
                const int rc_c = tid >> 3, rc_r = tid & 7;
                if (rc_c < ab0 && rc_r <= n) {
                    const float* p = sm.ab_tmp[rc_c][rc_r];
                    const float sum = (p[0] + p[1]) + (p[2] + p[3]);
                    const float ab_val = bfv(bf_rne(sum));
                    if (rc_r == 0) {
                        float gd = neg_ea * softplus20(ab_val + dtb);
                        if (k1r->has_decay_lb && gd < k1r->decay_lb) gd = k1r->decay_lb;
                        sm.s_gdec[rc_c]  = gd;
                        sm.s_alpha[rc_c] = gdp_expf(gd);
                    } else {
                        sm.s_bt[rc_c][rc_r - 1] = gdp_sigmoidf(ab_val);
                    }
                }
                if (len > kAbBatch) {
                    const uint16_t* wa  = k1r->ab_w + (long)h * k1r->ab_wp;
                    const uint16_t* wb0 = k1r->ab_w + (long)(k1r->H + h * n) * k1r->ab_wp;
                    for (int ab_t = kAbBatch; ab_t < len; ++ab_t) {
                        lds_barrier();
                        const uint16_t* x_row = k1r->in_x + (long)(b0 + ab_t) * k1r->in_xp;
                        float acc1[1 + kMaxNLoc];
#pragma unroll
                        for (int r = 0; r <= kMaxNLoc; ++r) acc1[r] = 0.f;
                        if (k1r->ab_aligned) {
                            for (int k = tid * 8; k < k1r->K_in; k += THR * 8) {
                                const r4d_u32x4 xv = *(const r4d_u32x4*)(x_row + k);
                                r4d_u32x4 wv[1 + kMaxNLoc];
                                wv[0] = *(const r4d_u32x4*)(wa + k);
#pragma unroll
                                for (int j = 0; j < kMaxNLoc; ++j)
                                    wv[1 + j] = (HN > 0 || j < n)
                                                    ? *(const r4d_u32x4*)(wb0 + (long)j * k1r->ab_wp + k)
                                                    : r4d_u32x4{ 0u, 0u, 0u, 0u };
                                const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]);
                                const float xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
                                const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]);
                                const float xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
                                for (int r = 0; r <= kMaxNLoc; ++r) {
                                    if (HN > 0 || r <= n) {
                                        float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[r][0]), acc1[r]);
                                        float p1 = xf1 * bf16w_hi(wv[r][0]);
                                        p0 = __builtin_fmaf(xf2, bf16w_lo(wv[r][1]), p0);
                                        p1 = __builtin_fmaf(xf3, bf16w_hi(wv[r][1]), p1);
                                        p0 = __builtin_fmaf(xf4, bf16w_lo(wv[r][2]), p0);
                                        p1 = __builtin_fmaf(xf5, bf16w_hi(wv[r][2]), p1);
                                        p0 = __builtin_fmaf(xf6, bf16w_lo(wv[r][3]), p0);
                                        p1 = __builtin_fmaf(xf7, bf16w_hi(wv[r][3]), p1);
                                        acc1[r] = p0 + p1;
                                    }
                                }
                            }
                        } else {
                            for (int k = tid; k < k1r->K_in; k += THR) {
                                const float xv = bf16w_lo(ldg_u16(x_row + k));
                                acc1[0] = __builtin_fmaf(xv, bf16w_lo(ldg_u16(wa + k)), acc1[0]);
#pragma unroll
                                for (int j = 0; j < kMaxNLoc; ++j)
                                    if (HN > 0 || j < n)
                                        acc1[1 + j] = __builtin_fmaf(
                                            xv, bf16w_lo(ldg_u16(wb0 + (long)j * k1r->ab_wp + k)),
                                            acc1[1 + j]);
                            }
                        }
#pragma unroll
                        for (int r = 0; r <= kMaxNLoc; ++r) {
                            if (HN > 0 || r <= n) {
                                const float ws = r4d_wave_sum(acc1[r]);
                                if (lane == 0) sm.ab_tmp[0][r][w] = ws;
                            }
                        }
                        lds_barrier();
                        if (tid <= n) {
                            const float* p = sm.ab_tmp[0][tid];
                            const float sum = (p[0] + p[1]) + (p[2] + p[3]);
                            const float ab_val = bfv(bf_rne(sum));
                            if (tid == 0) {
                                float gd = neg_ea * softplus20(ab_val + dtb);
                                if (k1r->has_decay_lb && gd < k1r->decay_lb) gd = k1r->decay_lb;
                                sm.s_gdec[ab_t]  = gd;
                                sm.s_alpha[ab_t] = gdp_expf(gd);
                            } else {
                                sm.s_bt[ab_t][tid - 1] = gdp_sigmoidf(ab_val);
                            }
                        }
                    }
                }
            }

            /* Fallback Super-Phase 2b: Replay accepted anchor records and commit state[anc]. */
            if (do_replay) {
                run_rep(rc0);
                for (int i0 = kRepChunk; i0 < na; i0 += kRepChunk) {
                    const int rc = (na - i0) < kRepChunk ? (na - i0) : kRepChunk;
                    lds_barrier();
                    stage_rep(i0, rc);
                    lds_barrier();
                    run_rep(rc);
                }
            }
            {
                const NemoGdpFusedKarg k2c = nemo_gdp_karg();
                if (k2c->anchor && (!warm || na > 0)) {
                    float* arow = k2c->state + (long)anc * k2c->ss0 + (long)h * k2c->ss1 + (long)e * kGkd;
#pragma unroll
                    for (int m = 0; m < kF4; ++m)
                        *(float4*)(arow + 4 * (part + kRowL * m)) =
                            make_float4(S[4 * m + 0], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
                }
            }

            lds_barrier();
            if (do_replay) {
                stage_upd_full(0, ct0);
                lds_barrier();
            }
        }

        /* Super-Phase 3: Own V_SLICE factor vv write + recurrence + gated u_gate -> vs_u. */
        for (int t0 = 0; t0 < len; t0 += kChunk) {
            const int ct = (len - t0) < kChunk ? (len - t0) : kChunk;
            if (t0 > 0) {
                lds_barrier();
                if (coop) {
                    load_kq_upd(t0, ct);
                    stage_v_upd(t0, ct);
                } else {
                    stage_upd_full(t0, ct);
                }
                lds_barrier();
            }

            {
                const NemoGdpFusedKarg kf = nemo_gdp_karg();
                if (kf->anchor) {
                    const int ct_fac = (t0 < max_rec) ? ((max_rec - t0) < ct ? (max_rec - t0) : ct) : 0;
                    if (ct_fac > 0) {
                        float* fb = kf->state + (long)fac * kf->ss0 + (long)h * kf->ss1;
                        const int total_v = ct_fac * n * kRows;
                        for (int idx = tid; idx < total_v; idx += THR) {
                            const int vl = idx & (kRows - 1);
                            const int cj = idx >> kRowsShift;
                            const int ti = gdp_divn<HN>(cj, n), j = cj - ti * n;
                            float* kb = fb + (long)(t0 + ti) * R + 1 + (long)j * (kGkd + 64 + 1);
                            kb[kGkd + v0 + vl] = bfv(sm.u.upd.vv[ti][j][vl]);
                        }
                    }
                }
            }

            {
                const NemoGdpFusedKarg kr = nemo_gdp_karg();
                for (int ti = 0; ti < ct; ++ti) {
                    const float alpha = sm.s_alpha[t0 + ti];
#pragma unroll
                    for (int d = 0; d < kCols; ++d) S[d] *= alpha;
                    if constexpr (HN > 0) {
#pragma unroll
                        for (int j = 0; j < HN; ++j) {
                            const float vj  = bfv(sm.u.upd.vv[ti][j][e_loc]);
                            const float btj = sm.s_bt[t0 + ti][j];
                            gdp_step_row_bf16<kCols, kRowL>(S, sm.u.upd.kq[ti][j],
                                                            sm.u.upd.r[ti][j], part, vj, btj);
                        }
                    } else {
                        for (int j = 0; j < n; ++j) {
                            const float vj  = bfv(sm.u.upd.vv[ti][j][e_loc]);
                            const float btj = sm.s_bt[t0 + ti][j];
                            gdp_step_row_bf16<kCols, kRowL>(S, sm.u.upd.kq[ti][j],
                                                            sm.u.upd.r[ti][j], part, vj, btj);
                        }
                    }
                    {
                        const uint16_t* qj = sm.u.upd.kq[ti][n];
                        const float rq = sm.u.upd.r[ti][n];
                        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
                        for (int m = 0; m < kF4; ++m) {
                            const uint2 raw = *(const uint2*)(qj + 4 * (part + kRowL * m));
                            p0 = __builtin_fmaf(S[4 * m + 0], bf16w_lo(raw.x), p0);
                            p1 = __builtin_fmaf(S[4 * m + 1], bf16w_hi(raw.x), p1);
                            p2 = __builtin_fmaf(S[4 * m + 2], bf16w_lo(raw.y), p2);
                            p3 = __builtin_fmaf(S[4 * m + 3], bf16w_hi(raw.y), p3);
                        }
                        const float o = rq * gdp_row_sum<kRowL>((p0 + p1) + (p2 + p3));
                        if (part == 0) {
                            const uint16_t ob = bf_rne(o);
                            const int t = b0 + t0 + ti;
                            const float z = bf16w_lo(
                                ldg_u16(kr->z_gate + (long)t * kr->zp + (long)h * 64 + e));
                            kr->vs_u[((long)t * kr->H + (long)h) * 64 + e] = gdp_siluf(z) * bfv(ob);
                        }
                    }
                    if (!kr->anchor && (kr->verify || (t0 + ti + 1 == len))) {
                        const int wcol = kr->verify ? (t0 + ti) : 0;
                        if (wcol < kr->iw) {
                            const int wr = kr->sidx[(long)s * kr->is0 + (long)wcol * kr->is1];
                            if (wr >= 0 && wr < kr->slots) {
                                float* sp = kr->state + (long)wr * kr->ss0 + (long)h * kr->ss1 +
                                            (long)e * kGkd;
#pragma unroll
                                for (int m = 0; m < kF4; ++m)
                                    *(float4*)(sp + 4 * (part + kRowL * m)) =
                                        make_float4(S[4 * m + 0], S[4 * m + 1],
                                                    S[4 * m + 2], S[4 * m + 3]);
                            }
                        }
                    }
                }
            }
        }
    }

    /* Super-Phase 4: Barrier-free atomic arrival on head_ctr (VS WGs/head) ->
     * commit cstate[q/k] + state[fac] shared fields + exact V=64 RMSNorm + o ->
     * pair_ctr (2 heads g=128 or 4 heads g=256) -> FWHT128 + o_q / o_scale. */
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
    lds_barrier();
    const NemoGdpFusedKarg k4 = nemo_gdp_karg();
    const int head_idx = s * k4->H + h;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &k4->head_ctr[3 * head_idx + 2], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int last = (prev + 1u == (unsigned)VS) ? 1 : 0;
        if (last)
            __hip_atomic_store(&k4->head_ctr[3 * head_idx + 2], 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        sm.s_flag = last;
    }
    lds_barrier();
    if (sm.s_flag) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (!dead) {
            const int n = (HN > 0) ? HN : k4->n;
            const bool has_acc = k4->acc != nullptr;
            const bool coop4 = (k4->vs_coop != 0);
            const long long th4 = (long long)k4->vs_T * k4->H;
            const uint16_t* hist_g4 =
                coop4 ? (const uint16_t*)(k4->vs_u + gdp_vs_coop_off_hist(th4)) : nullptr;
            const int q_dim = k4->H * kGkd;
            const int d0 = lane * 4;
            const int cs1 = k4->cs1, cs2 = k4->cs2;

            /* 4a. Commit cstate[q/k] now that all VS WGs of (s, h) finished reading it. */
            for (int v_idx = w; v_idx <= n; v_idx += kWaves) {
                const int qk_ch0 = (v_idx < n ? (q_dim + (h * n + v_idx) * kGkd) : (h * kGkd)) + d0;
                uint16_t* cs0 = k4->cstate + (long)cslot * k4->cs0 + (long)qk_ch0 * cs1;
                const int qk_pitch = (v_idx < n) ? k4->kp : k4->qp;
                const uint16_t* qk_src =
                    (v_idx < n ? k4->k + (long)(h * n + v_idx) * kGkd : k4->q + (long)h * kGkd) + d0;
                auto load_hist = [&](int tap) -> uint2 {
                    if (coop4) {
                        const long long hb = ((long long)head_idx * 3LL + tap) * kVsCoopMaxV + v_idx;
                        return *(const uint2*)(hist_g4 + hb * kGkd + d0);
                    }
                    return *(const uint2*)&sm.qk_hist[tap][v_idx][d0];
                };
                if (has_acc) {
                    const uint2 uh1 = load_hist(1);
                    const uint2 uh2 = load_hist(2);
                    cs0[0]               = (uint16_t)(uh1.x & 0xffffu);
                    cs0[cs2]             = (uint16_t)(uh2.x & 0xffffu);
                    cs0[cs1]             = (uint16_t)(uh1.x >> 16);
                    cs0[(long)cs1 + cs2] = (uint16_t)(uh2.x >> 16);
                    cs0[2L * cs1]        = (uint16_t)(uh1.y & 0xffffu);
                    cs0[2L * cs1 + cs2]  = (uint16_t)(uh2.y & 0xffffu);
                    cs0[3L * cs1]        = (uint16_t)(uh1.y >> 16);
                    cs0[3L * cs1 + cs2]  = (uint16_t)(uh2.y >> 16);
                    const int max_t = (k4->cslen - 2) < len ? (k4->cslen - 2) : len;
                    for (int ti = 0; ti < max_t; ++ti) {
                        const uint2 cur = *(const uint2*)(qk_src + (long)(b0 + ti) * qk_pitch);
                        const long wo = (long)(2 + ti) * cs2;
                        cs0[wo]            = (uint16_t)(cur.x & 0xffffu);
                        cs0[cs1 + wo]      = (uint16_t)(cur.x >> 16);
                        cs0[2L * cs1 + wo] = (uint16_t)(cur.y & 0xffffu);
                        cs0[3L * cs1 + wo] = (uint16_t)(cur.y >> 16);
                    }
                } else {
                    auto tap_at = [&](int idx) -> uint2 {
                        if (idx < 3) return load_hist(idx);
                        return *(const uint2*)(qk_src + (long)(b0 + idx - 3) * qk_pitch);
                    };
                    const uint2 f0 = tap_at(len + 0);
                    const uint2 f1 = tap_at(len + 1);
                    const uint2 f2 = tap_at(len + 2);
                    cs0[0]                    = (uint16_t)(f0.x & 0xffffu);
                    cs0[cs2]                  = (uint16_t)(f1.x & 0xffffu);
                    cs0[2L * cs2]             = (uint16_t)(f2.x & 0xffffu);
                    cs0[cs1]                  = (uint16_t)(f0.x >> 16);
                    cs0[(long)cs1 + cs2]      = (uint16_t)(f1.x >> 16);
                    cs0[(long)cs1 + 2L * cs2] = (uint16_t)(f2.x >> 16);
                    cs0[2L * cs1]             = (uint16_t)(f0.y & 0xffffu);
                    cs0[2L * cs1 + cs2]       = (uint16_t)(f1.y & 0xffffu);
                    cs0[2L * cs1 + 2L * cs2]  = (uint16_t)(f2.y & 0xffffu);
                    cs0[3L * cs1]             = (uint16_t)(f0.y >> 16);
                    cs0[3L * cs1 + cs2]       = (uint16_t)(f1.y >> 16);
                    cs0[3L * cs1 + 2L * cs2]  = (uint16_t)(f2.y >> 16);
                }
            }

            /* 4b. Commit state[fac] shared fields (gdec, bt, kn) if anchor. */
            if (k4->anchor) {
                const int R = 1 + n * (kGkd + 64 + 1);
                const int max_rec = (int)((long)64 * kGkd / R);
                const int n_fac = len < max_rec ? len : max_rec;
                const int total_k = n_fac * n;
                float* fb = k4->state + (long)fac * k4->ss0 + (long)h * k4->ss1;
                for (int idx = tid; idx < n_fac; idx += THR)
                    fb[(long)idx * R] = sm.s_gdec[idx];
                for (int idx = tid; idx < total_k; idx += THR) {
                    const int ti = gdp_divn<HN>(idx, n), j = idx - ti * n;
                    fb[(long)ti * R + 1 + (long)j * (kGkd + 64 + 1) + kGkd + 64] = sm.s_bt[ti][j];
                }
                if (len <= kChunk) {
                    for (int idx = 0; idx < total_k; ++idx) {
                        const int ti = gdp_divn<HN>(idx, n), j = idx - ti * n;
                        float* kb = fb + (long)ti * R + 1 + (long)j * (kGkd + 64 + 1);
                        kb[kd] = bfv(sm.u.upd.kq[ti][j][kd]) * sm.u.upd.r[ti][j];
                    }
                } else if (coop4) {
                    const uint16_t* kq_g4 = (const uint16_t*)(k4->vs_u + gdp_vs_coop_off_kq(th4));
                    const float* r_g4     = k4->vs_u + gdp_vs_coop_off_r(th4);
                    for (int idx = 0; idx < total_k; ++idx) {
                        const int ti = gdp_divn<HN>(idx, n), j = idx - ti * n;
                        const long long base_idx = ((long long)(b0 + ti) * k4->H + h) * kVsCoopMaxV + j;
                        const float rj = __hip_atomic_load(&r_g4[base_idx], __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_AGENT);
                        float* kb = fb + (long)ti * R + 1 + (long)j * (kGkd + 64 + 1);
                        kb[kd] = bfv(kq_g4[base_idx * kGkd + kd]) * rj;
                    }
                } else {
                    for (int v_idx = w; v_idx < n; v_idx += kWaves) {
                        const int qk_ch0 = q_dim + (h * n + v_idx) * kGkd + d0;
                        const uint2 cw0 = *(const uint2*)(k4->cw + (long)(qk_ch0 + 0) * k4->cw_ld);
                        const uint2 cw1 = *(const uint2*)(k4->cw + (long)(qk_ch0 + 1) * k4->cw_ld);
                        const uint2 cw2 = *(const uint2*)(k4->cw + (long)(qk_ch0 + 2) * k4->cw_ld);
                        const uint2 cw3 = *(const uint2*)(k4->cw + (long)(qk_ch0 + 3) * k4->cw_ld);
                        const uint16_t* qk_src = k4->k + (long)(h * n + v_idx) * kGkd + d0;
                        uint2 uh0 = *(const uint2*)&sm.qk_hist[0][v_idx][d0];
                        uint2 uh1 = *(const uint2*)&sm.qk_hist[1][v_idx][d0];
                        uint2 uh2 = *(const uint2*)&sm.qk_hist[2][v_idx][d0];
                        uint2 cur = *(const uint2*)(qk_src + (long)b0 * k4->kp);
                        for (int ti = 0; ti < n_fac; ++ti) {
                            const uint2 nxt =
                                (ti + 1 < n_fac)
                                    ? *(const uint2*)(qk_src + (long)(b0 + ti + 1) * k4->kp)
                                    : make_uint2(0u, 0u);
                            const float a0 = bf16w_lo(uh0.x) * bf16w_lo(cw0.x) + bf16w_lo(uh1.x) * bf16w_hi(cw0.x) +
                                             bf16w_lo(uh2.x) * bf16w_lo(cw0.y) + bf16w_lo(cur.x) * bf16w_hi(cw0.y);
                            const float a1 = bf16w_hi(uh0.x) * bf16w_lo(cw1.x) + bf16w_hi(uh1.x) * bf16w_hi(cw1.x) +
                                             bf16w_hi(uh2.x) * bf16w_lo(cw1.y) + bf16w_hi(cur.x) * bf16w_hi(cw1.y);
                            const float a2 = bf16w_lo(uh0.y) * bf16w_lo(cw2.x) + bf16w_lo(uh1.y) * bf16w_hi(cw2.x) +
                                             bf16w_lo(uh2.y) * bf16w_lo(cw2.y) + bf16w_lo(cur.y) * bf16w_hi(cw2.y);
                            const float a3 = bf16w_hi(uh0.y) * bf16w_lo(cw3.x) + bf16w_hi(uh1.y) * bf16w_hi(cw3.x) +
                                             bf16w_hi(uh2.y) * bf16w_lo(cw3.y) + bf16w_hi(cur.y) * bf16w_hi(cw3.y);
                            const float f0 = bfv(bf_rne(gdp_siluf(a0)));
                            const float f1 = bfv(bf_rne(gdp_siluf(a1)));
                            const float f2 = bfv(bf_rne(gdp_siluf(a2)));
                            const float f3 = bfv(bf_rne(gdp_siluf(a3)));
                            const float ss = r4d_wave_sum((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3));
                            const float r  = rsqrtf(ss + k4->eps);
                            float* kb = fb + (long)ti * R + 1 + (long)v_idx * (kGkd + 64 + 1) + d0;
                            kb[0] = f0 * r;
                            kb[1] = f1 * r;
                            kb[2] = f2 * r;
                            kb[3] = f3 * r;
                            uh0 = uh1; uh1 = uh2; uh2 = cur; cur = nxt;
                        }
                    }
                }
            }

            /* 4c. Exact V=64 RMSNorm + gain -> BF16 o (bit-exact with VS=1 wave reduction). */
            for (int ti = w; ti < len; ti += kWaves) {
                const int t = b0 + ti;
                const int c0 = lane * 2;
                const float2 u01 =
                    *(const float2*)(k4->vs_u + ((long)t * k4->H + (long)h) * 64 + c0);
                const float ss = r4d_wave_sum(u01.x * u01.x + u01.y * u01.y);
                const float rs = rsqrtf(ss * (1.0f / 64.0f) + k4->norm_eps);
                const float* gw_p = k4->o_norm_w + (long)h * 64 + c0;
                float gw0, gw1;
                if (((uintptr_t)k4->o_norm_w & 7u) == 0u) {
                    const float2 gw = *(const float2*)gw_p;
                    gw0 = gw.x;
                    gw1 = gw.y;
                } else {
                    gw0 = gw_p[0];
                    gw1 = gw_p[1];
                }
                const uint16_t ho0 = bf_rne(u01.x * rs * gw0);
                const uint16_t ho1 = bf_rne(u01.y * rs * gw1);
                uint16_t* dst = k4->o + (long)t * k4->op + (long)h * 64 + c0;
                if (k4->o_aligned) {
                    *(uint32_t*)dst = (uint32_t)ho0 | ((uint32_t)ho1 << 16);
                } else {
                    dst[0] = ho0;
                    dst[1] = ho1;
                }
            }
        }

        /* 4d. Head-pair (g=128) or head-quad (g=256) FWHT128 + symmetric int8 quant. */
        if (k4->oq && k4->os) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
            lds_barrier();
            const int g_heads  = k4->oq_g256 ? 4 : 2;
            const int grp      = k4->oq_g256 ? (h >> 2) : (h >> 1);
            const int n_grps   = k4->oq_g256 ? (k4->H >> 2) : (k4->H >> 1);
            const int pair_idx = s * n_grps + grp;
            if (tid == 0) {
                const unsigned prev = __hip_atomic_fetch_add(
                    &k4->pair_ctr[pair_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const int last = (prev + 1u == (unsigned)g_heads) ? 1 : 0;
                if (last)
                    __hip_atomic_store(&k4->pair_ctr[pair_idx], 0u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
                sm.s_flag = last;
            }
            lds_barrier();
            if (sm.s_flag) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                nemo_gdp_fwht_quant_o(k4, h, b0, len, w, kWaves, lane);
            }
        }
    }
}

template <int VS, int HN, class CH>
__global__ __launch_bounds__(128)
void nemo_gdp_anchor_v64_vs_kernel(NemoGdpFusedArgs g) {
    if constexpr (CH::on) r4d_chain_wait();
    nemo_gdp_anchor_v64_vs_body<VS, HN>(g);
    if constexpr (CH::on) r4d_chain_done();
}

struct FallbackPairEntry {
    int dev;
    hipStream_t stream;
    unsigned int* ptr;
    int cap;
};

std::mutex g_fb_pair_mu;
std::vector<FallbackPairEntry> g_fb_pairs;

unsigned int* nemo_gdp_pair_ctr(GdpSyncInst* inst, int npairs, hipStream_t stream) {
    if (npairs < 1) npairs = 1;
    if (inst) {
        if (inst->pair_ctr && npairs <= inst->pair_cap) return inst->pair_ctr;
        std::lock_guard<std::mutex> lk(inst->pair_mu);
        if (inst->pair_ctr && npairs <= inst->pair_cap) return inst->pair_ctr;
        int new_cap = inst->pair_cap > 0 ? inst->pair_cap : (256 * 64);
        while (new_cap < npairs) new_cap *= 2;
        unsigned int* np = nullptr;
        const size_t bytes = (size_t)new_cap * sizeof(unsigned int);
        if (hipMalloc(&np, bytes) != hipSuccess) return nullptr;
        if (hipMemsetAsync(np, 0, bytes, stream) != hipSuccess) {
            (void)hipFree(np);
            return nullptr;
        }
        if (inst->pair_ctr) inst->old_pair_ctrs.push_back(inst->pair_ctr);
        inst->pair_ctr = np;
        inst->pair_cap = new_cap;
        return np;
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_fb_pair_mu);
    for (auto& e : g_fb_pairs) {
        if (e.dev == dev && e.stream == stream && e.cap >= npairs) return e.ptr;
    }
    int new_cap = 256 * 64;
    while (new_cap < npairs) new_cap *= 2;
    unsigned int* np = nullptr;
    const size_t bytes = (size_t)new_cap * sizeof(unsigned int);
    if (hipMalloc(&np, bytes) != hipSuccess) return nullptr;
    if (hipMemsetAsync(np, 0, bytes, stream) != hipSuccess) {
        (void)hipFree(np);
        return nullptr;
    }
    g_fb_pairs.push_back({ dev, stream, np, new_cap });
    return np;
}

struct FallbackHeadEntry {
    int dev;
    hipStream_t stream;
    unsigned int* ptr;
    int cap;
};
struct FallbackVsUEntry {
    int dev;
    hipStream_t stream;
    float* ptr;
    long long cap;
};

std::mutex g_fb_head_mu;
std::vector<FallbackHeadEntry> g_fb_heads;
std::mutex g_fb_vsu_mu;
std::vector<FallbackVsUEntry> g_fb_vsu;

unsigned int* nemo_gdp_head_ctr(GdpSyncInst* inst, int nheads, hipStream_t stream) {
    if (nheads < 1) nheads = 1;
    if (inst) {
        if (inst->head_ctr && nheads <= inst->head_cap) return inst->head_ctr;
        std::lock_guard<std::mutex> lk(inst->head_mu);
        if (inst->head_ctr && nheads <= inst->head_cap) return inst->head_ctr;
        int new_cap = inst->head_cap > 0 ? inst->head_cap : (256 * 64);
        while (new_cap < nheads) new_cap *= 2;
        unsigned int* np = nullptr;
        const size_t bytes = (size_t)new_cap * sizeof(unsigned int);
        if (hipMalloc(&np, bytes) != hipSuccess) return nullptr;
        if (hipMemsetAsync(np, 0, bytes, stream) != hipSuccess) {
            (void)hipFree(np);
            return nullptr;
        }
        if (inst->head_ctr) inst->old_head_ctrs.push_back(inst->head_ctr);
        inst->head_ctr = np;
        inst->head_cap = new_cap;
        return np;
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_fb_head_mu);
    for (auto& e : g_fb_heads) {
        if (e.dev == dev && e.stream == stream && e.cap >= nheads) return e.ptr;
    }
    int new_cap = 256 * 64;
    while (new_cap < nheads) new_cap *= 2;
    unsigned int* np = nullptr;
    const size_t bytes = (size_t)new_cap * sizeof(unsigned int);
    if (hipMalloc(&np, bytes) != hipSuccess) return nullptr;
    if (hipMemsetAsync(np, 0, bytes, stream) != hipSuccess) {
        (void)hipFree(np);
        return nullptr;
    }
    g_fb_heads.push_back({ dev, stream, np, new_cap });
    return np;
}

float* nemo_gdp_vs_u(GdpSyncInst* inst, long long nfloats, hipStream_t stream) {
    if (nfloats < 64) nfloats = 64;
    if (inst) {
        if (inst->vs_u && nfloats <= inst->vs_u_cap) return inst->vs_u;
        std::lock_guard<std::mutex> lk(inst->vs_u_mu);
        if (inst->vs_u && nfloats <= inst->vs_u_cap) return inst->vs_u;
        long long new_cap = inst->vs_u_cap > 0 ? inst->vs_u_cap : (16LL * 40LL * 64LL);
        while (new_cap < nfloats) new_cap *= 2;
        float* np = nullptr;
        const size_t bytes = (size_t)new_cap * sizeof(float);
        if (hipMalloc(&np, bytes) != hipSuccess) return nullptr;
        if (inst->vs_u) inst->old_vs_u.push_back(inst->vs_u);
        inst->vs_u = np;
        inst->vs_u_cap = new_cap;
        return np;
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_fb_vsu_mu);
    for (auto& e : g_fb_vsu) {
        if (e.dev == dev && e.stream == stream && e.cap >= nfloats) return e.ptr;
    }
    long long new_cap = 16LL * 40LL * 64LL;
    while (new_cap < nfloats) new_cap *= 2;
    float* np = nullptr;
    const size_t bytes = (size_t)new_cap * sizeof(float);
    if (hipMalloc(&np, bytes) != hipSuccess) return nullptr;
    g_fb_vsu.push_back({ dev, stream, np, new_cap });
    return np;
}

int query_safe_max_wgs_vs() {
    int dev = 0, num_cus = 0;
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetAttribute(&num_cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        num_cus <= 0) {
        return 0;
    }
    int b83_c = 0, b83_u = 0, b43_c = 0, b43_u = 0;
    int b80_c = 0, b80_u = 0, b40_c = 0, b40_u = 0;
    if (r4d_gfx12_occupancy_max_blocks(
            &b83_c, nemo_gdp_anchor_v64_vs_kernel<8, 3, r4dchain>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b83_u, nemo_gdp_anchor_v64_vs_kernel<8, 3, R4dUnchained>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b43_c, nemo_gdp_anchor_v64_vs_kernel<4, 3, r4dchain>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b43_u, nemo_gdp_anchor_v64_vs_kernel<4, 3, R4dUnchained>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b80_c, nemo_gdp_anchor_v64_vs_kernel<8, 0, r4dchain>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b80_u, nemo_gdp_anchor_v64_vs_kernel<8, 0, R4dUnchained>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b40_c, nemo_gdp_anchor_v64_vs_kernel<4, 0, r4dchain>, 128, 0) != hipSuccess ||
        r4d_gfx12_occupancy_max_blocks(
            &b40_u, nemo_gdp_anchor_v64_vs_kernel<4, 0, R4dUnchained>, 128, 0) != hipSuccess) {
        return 0;
    }
    int m = b83_c;
    if (b83_u < m) m = b83_u;
    if (b43_c < m) m = b43_c;
    if (b43_u < m) m = b43_u;
    if (b80_c < m) m = b80_c;
    if (b80_u < m) m = b80_u;
    if (b40_c < m) m = b40_c;
    if (b40_u < m) m = b40_u;
    return m > 0 ? num_cus * m : 0;
}

struct FallbackVsSafeEntry {
    int dev;
    int safe_wgs;
};
std::mutex g_fb_vs_safe_mu;
std::vector<FallbackVsSafeEntry> g_fb_vs_safe;

int nemo_gdp_safe_max_wgs_vs(GdpSyncInst* inst) {
    if (inst) return inst->safe_max_wgs_vs;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    std::lock_guard<std::mutex> lk(g_fb_vs_safe_mu);
    for (const auto& e : g_fb_vs_safe) {
        if (e.dev == dev) return e.safe_wgs;
    }
    const int sw = query_safe_max_wgs_vs();
    g_fb_vs_safe.push_back({ dev, sw });
    return sw;
}

bool fits_i32(long long x) { return x >= 0 && x <= 0x7fffffffLL; }
bool al_n(const void* p, unsigned bytes) { return (((uintptr_t)p) & (bytes - 1u)) == 0u; }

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
    inst->safe_max_wgs_h10 = 0;
    inst->safe_max_wgs_h5 = 0;
    inst->safe_max_wgs_vs = query_safe_max_wgs_vs();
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
        int bh10_ch = 0, bh10_un = 0, bh5_ch = 0, bh5_un = 0;
        if (r4d_gfx12_occupancy_max_blocks(
                &bh10_ch, nemo_gdp_anchor_fused_flat_kernel<10, r4dchain>, 10 * kRowL, 0) == hipSuccess &&
            r4d_gfx12_occupancy_max_blocks(
                &bh10_un, nemo_gdp_anchor_fused_flat_kernel<10, R4dUnchained>, 10 * kRowL, 0) == hipSuccess &&
            bh10_ch > 0 && bh10_un > 0) {
            inst->safe_max_wgs_h10 = num_cus * (bh10_ch < bh10_un ? bh10_ch : bh10_un);
        }
        if (r4d_gfx12_occupancy_max_blocks(
                &bh5_ch, nemo_gdp_anchor_fused_flat_r32_kernel<5, r4dchain>, 5 * 32, 0) == hipSuccess &&
            r4d_gfx12_occupancy_max_blocks(
                &bh5_un, nemo_gdp_anchor_fused_flat_r32_kernel<5, R4dUnchained>, 5 * 32, 0) == hipSuccess &&
            bh5_ch > 0 && bh5_un > 0) {
            inst->safe_max_wgs_h5 = num_cus * (bh5_ch < bh5_un ? bh5_ch : bh5_un);
        }
    }
    const size_t ctr_bytes = (size_t)inst->cap * 5u * sizeof(unsigned int);
    if (hipMalloc(&inst->ctr, ctr_bytes) != hipSuccess) {
        delete inst;
        return RAD_E_NOMEM;
    }
    inst->pair_cap = 256 * 64;
    const size_t pair_bytes = (size_t)inst->pair_cap * sizeof(unsigned int);
    if (hipMalloc(&inst->pair_ctr, pair_bytes) != hipSuccess) {
        (void)hipFree(inst->ctr);
        delete inst;
        return RAD_E_NOMEM;
    }
    inst->head_cap = 256 * 64;
    const size_t head_bytes = (size_t)inst->head_cap * sizeof(unsigned int);
    if (hipMalloc(&inst->head_ctr, head_bytes) != hipSuccess) {
        (void)hipFree(inst->pair_ctr);
        (void)hipFree(inst->ctr);
        delete inst;
        return RAD_E_NOMEM;
    }
    inst->vs_u_cap = 16LL * 40LL * 64LL;
    const size_t vsu_bytes = (size_t)inst->vs_u_cap * sizeof(float);
    if (hipMalloc(&inst->vs_u, vsu_bytes) != hipSuccess) {
        (void)hipFree(inst->head_ctr);
        (void)hipFree(inst->pair_ctr);
        (void)hipFree(inst->ctr);
        delete inst;
        return RAD_E_NOMEM;
    }
    if (hipMemset(inst->ctr, 0, ctr_bytes) != hipSuccess ||
        hipMemset(inst->pair_ctr, 0, pair_bytes) != hipSuccess ||
        hipMemset(inst->head_ctr, 0, head_bytes) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess) {
        (void)hipFree(inst->vs_u);
        (void)hipFree(inst->head_ctr);
        (void)hipFree(inst->pair_ctr);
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
    if (p->pair_ctr) (void)hipFree(p->pair_ctr);
    for (unsigned int* old_p : p->old_pair_ctrs) {
        if (old_p) (void)hipFree(old_p);
    }
    if (p->head_ctr) (void)hipFree(p->head_ctr);
    for (unsigned int* old_h : p->old_head_ctrs) {
        if (old_h) (void)hipFree(old_h);
    }
    if (p->vs_u) (void)hipFree(p->vs_u);
    for (float* old_u : p->old_vs_u) {
        if (old_u) (void)hipFree(old_u);
    }
    delete p;
}

/* what the LEAN body takes for granted: a chunk of rows at most, a running or new sequence with records and a window, everything aligned, a transform of 128 at the end */
static bool gdp_step_served(const NemoGdpFusedArgs& g) {
    const auto al = [](const void* p, uintptr_t n) { return ((uintptr_t)p & (n - 1)) == 0; };
    return g.n == 3 && g.cs2 == 1 && g.cslen >= 8 && g.anchor && g.acc && g.ab_aligned && g.K_in > 0 && g.K_in <= kGdpAbIn && (g.K_in & 255) == 0 &&
           al(g.z_gate, 4) && (g.zp & 1) == 0 && al(g.o_norm_w, 8) && g.o_aligned && g.oq && g.os && !g.oq_g256;
}
static bool gdp_step_lean(const NemoGdpFusedArgs& g, long long T) { return T <= NemoAnchorSmem<true, true, 512, 3>::kChunk && g.seq_rows > 0 && gdp_step_served(g); }

extern "C" int r4d_rad_nemo_gdp_update_rsplit(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 13) return R4D_NO(RAD_E_INVAL);
    bool has_extra_opds = false;
    for (int i = 13; i < a->n_t && i < 22; ++i) {
        if (r4d_opt(a, i)) { has_extra_opds = true; break; }
    }
    const RadTensor* oq_t = (a->n_t > 20) ? r4d_opt(a, 20) : nullptr;
    const RadTensor* os_t = (a->n_t > 21) ? r4d_opt(a, 21) : nullptr;
    const bool want_oq = (oq_t && oq_t->data && os_t && os_t->data);
    const bool half_oq = ((oq_t && oq_t->data) != (os_t && os_t->data));
    const bool has_f22_opds =
        a->n_t >= 20 && !half_oq && r4d_opt(a, 13) && r4d_opt(a, 14) && r4d_opt(a, 16) &&
        r4d_opt(a, 17) && r4d_opt(a, 18) && r4d_opt(a, 19);
    if (has_extra_opds && !has_f22_opds) return R4D_NO(RAD_E_UNSUPPORTED);

    if (has_f22_opds) {
        for (int i = 0; i < 10; ++i) {
            if (i == GP_A || i == GP_B) continue;
            if (!r4d_opt(a, i)) return R4D_NO(RAD_E_INVAL);
        }
        const RadTensor* o    = r4d_opt(a, 12);
        const RadTensor* acc  = r4d_opt(a, 10);
        const RadTensor* init = r4d_opt(a, 11);
        const RadTensor* cw   = r4d_opt(a, 13);
        const RadTensor* cs   = r4d_opt(a, 14);
        const RadTensor* cidx = r4d_opt(a, 15);
        const RadTensor* in_x = r4d_opt(a, 16);
        const RadTensor* ab_w = r4d_opt(a, 17);
        const RadTensor* zg   = r4d_opt(a, 18);
        const RadTensor* gw   = r4d_opt(a, 19);
        const RadTensor* oq   = want_oq ? oq_t : nullptr;
        const RadTensor* os   = want_oq ? os_t : nullptr;
        if (!o || !cw || !cs || !in_x || !ab_w || !zg || !gw)
            return R4D_NO(RAD_E_INVAL);

        NemoGdpFusedArgs fg;
        std::memset(&fg, 0, sizeof(fg));
        const long long H = r4d_geti_or(a, "heads", 0);
        const long long K = r4d_geti_or(a, "head_k", 0);
        const long long V = r4d_geti_or(a, "head_v", 0);
        const long long n = r4d_geti_or(a, "householder", 0);
        if (K != kGkd || V != 64 || H < 1 || H > 65535 || n < 1 || n > kMaxN)
            return R4D_NO(RAD_E_SHAPE);
        if (want_oq && ((H & 1) != 0 || H < 2))
            return R4D_NO(RAD_E_SHAPE);

        const char* mode = r4d_gets(a, "mode");
        if (!mode) return R4D_NO(RAD_E_INVAL);
        if (!std::strcmp(mode, "verify")) fg.verify = 1;
        else if (std::strcmp(mode, "prefill")) return R4D_NO(RAD_E_INVAL);
        const char* form = r4d_gets(a, "state_form");
        if (form && std::strcmp(form, "anchor") && std::strcmp(form, "per_candidate"))
            return R4D_NO(RAD_E_INVAL);
        fg.anchor = fg.verify && form && !std::strcmp(form, "anchor");

        fg.scale    = (float)r4d_getf(a, "scale", 1.0);
        fg.eps      = (float)r4d_getf(a, "l2_eps", 1e-6);
        fg.norm_eps = (float)r4d_getf(a, "norm_eps", 1e-5);
        if (!std::isfinite(fg.scale) || !std::isfinite(fg.eps) || fg.eps <= 0.0f ||
            !std::isfinite(fg.norm_eps) || fg.norm_eps <= 0.0f)
            return R4D_NO(RAD_E_SHAPE);
        const double dlb = r4d_getf(a, "decay_lower_bound", 1.0);
        if (dlb == 1.0 || (!std::isfinite(dlb) && dlb < 0.0) || (std::isfinite(dlb) && dlb < -1e20)) {
            fg.decay_lb     = 0.0f;
            fg.has_decay_lb = 0;
        } else if (std::isfinite(dlb) && dlb < 0.0) {
            fg.decay_lb     = (float)dlb;
            fg.has_decay_lb = 1;
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }

        const RadTensor *q   = r4d_opt(a, GP_Q),    *k  = r4d_opt(a, GP_K),
                        *v   = r4d_opt(a, GP_V),    *al = r4d_opt(a, GP_ALOG),
                        *dt  = r4d_opt(a, GP_DTB),  *st = r4d_opt(a, GP_STATE),
                        *idx = r4d_opt(a, GP_IDX),  *cu = r4d_opt(a, GP_CU);
        if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
            o->dtype != RAD_BF16 || al->dtype != RAD_F32 || dt->dtype != RAD_F32 ||
            st->dtype != RAD_F32 || idx->dtype != RAD_I32 ||
            (acc && acc->dtype != RAD_I32) || (init && init->dtype != RAD_I32) ||
            cw->dtype != RAD_BF16 || cs->dtype != RAD_BF16 ||
            (cidx && cidx->dtype != RAD_I32) || in_x->dtype != RAD_BF16 ||
            ab_w->dtype != RAD_BF16 || zg->dtype != RAD_BF16 || gw->dtype != RAD_F32 ||
            (want_oq && (oq->dtype != RAD_I8 || os->dtype != RAD_F32)))
            return R4D_NO(RAD_E_DTYPE);

        int N = 0;
        if (const int rc = seqs_of(cu, &N); rc != RAD_OK) return rc;
        const long long T = q->rank >= 1 ? q->shape[0] : 0;
        if (T < 1 || T * n >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);

        long long og8 = 128;
        long long os_cols = 0;
        long long oqp = 0, osp = 0;
        if (want_oq) {
            long long os_inner = 1;
            for (uint32_t i = 1; i < os->rank; ++i) os_inner *= os->shape[i];
            og8 = r4d_geti_or(a, "group", 0);
            if (og8 == 0) {
                if (os->rank >= 2 && (H & 3) == 0 && os_inner == (H >> 2)) og8 = 256;
                else og8 = 128;
            }
            if ((og8 != 128 && og8 != 256) || (og8 == 256 && (H & 3) != 0))
                return R4D_NO(RAD_E_SHAPE);
            os_cols = (og8 == 256) ? (H >> 2) : (H >> 1);
            oqp = gdp_rows(oq, T, H * V);
            osp = gdp_rows(os, T, os_cols);
            if (!fits_i32(oqp) || !fits_i32(osp)) return R4D_NO(RAD_E_STRIDE);
        }

        const long long qp  = gdp_rows(q, T, H * K);
        const long long kp  = gdp_rows(k, T, H * n * K);
        const long long vp  = gdp_rows(v, T, H * n * V);
        const long long op  = gdp_rows(o, T, H * V);
        const long long zp  = gdp_rows(zg, T, H * V);
        if (!fits_i32(qp) || !fits_i32(kp) || !fits_i32(vp) || !fits_i32(op) || !fits_i32(zp))
            return R4D_NO(RAD_E_STRIDE);
        if (!al16(q->data) || !al16(k->data) || (qp & 7) || (kp & 7))
            return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
            return R4D_NO(RAD_E_SHAPE);
        if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K ||
            !fits_i32(st->shape[0]))
            return R4D_NO(RAD_E_SHAPE);
        if (st->stride[3] != 1 || st->stride[2] != K || (st->stride[0] & 3) || (st->stride[1] & 3) ||
            !fits_i32(st->stride[0]) || !fits_i32(st->stride[1]) || !al16(st->data))
            return R4D_NO(RAD_E_STRIDE);
        if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1 || !fits_i32(idx->shape[1]))
            return R4D_NO(RAD_E_SHAPE);
        if (!fits_i32(idx->stride[0]) || !fits_i32(idx->stride[1])) return R4D_NO(RAD_E_STRIDE);
        if ((acc && (r4d_numel(acc) < N || acc->stride[acc->rank - 1] != 1)) ||
            (init && (r4d_numel(init) < N || init->stride[init->rank - 1] != 1)))
            return R4D_NO(RAD_E_SHAPE);

        const long long conv_dim = H * K + H * n * K + H * n * V;
        if (cw->rank != 2 || cw->shape[0] < conv_dim || cw->shape[1] != 4 || cw->stride[1] != 1)
            return R4D_NO(RAD_E_SHAPE);
        if (!al_n(cw->data, 8u) || (cw->stride[0] % 4) != 0 || !fits_i32(cw->stride[0]))
            return R4D_NO(RAD_E_STRIDE);
        if (cs->rank != 3 || cs->shape[1] < conv_dim || cs->shape[2] < 3 ||
            !fits_i32(cs->shape[0]) || !fits_i32(cs->shape[2]))
            return R4D_NO(RAD_E_SHAPE);
        if (!fits_i32(cs->stride[0]) || !fits_i32(cs->stride[1]) || !fits_i32(cs->stride[2]))
            return R4D_NO(RAD_E_STRIDE);
        if (cidx && (r4d_numel(cidx) < N || cidx->stride[cidx->rank - 1] != 1))
            return R4D_NO(RAD_E_SHAPE);

        if (in_x->rank != 2 || in_x->shape[0] != T || in_x->shape[1] < 8 ||
            (in_x->shape[1] % 8) != 0 || in_x->stride[1] != 1)
            return R4D_NO(RAD_E_SHAPE);
        const long long K_in = in_x->shape[1];
        if (K_in >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
        if (ab_w->rank != 2 || ab_w->shape[0] != H + H * n || ab_w->shape[1] != K_in ||
            ab_w->stride[1] != 1)
            return R4D_NO(RAD_E_SHAPE);
        if (!fits_i32(in_x->stride[0]) || !fits_i32(ab_w->stride[0]))
            return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(gw) != H * V || !r4d_contig(gw)) return R4D_NO(RAD_E_SHAPE);

        fg.q = (const uint16_t*)q->data;
        fg.k = (const uint16_t*)k->data;
        fg.v = (const uint16_t*)v->data;
        fg.a = nullptr;
        fg.b = nullptr;
        fg.alog = (const float*)al->data;
        fg.dtb  = (const float*)dt->data;
        fg.state = (float*)st->data;
        fg.sidx = (const int*)idx->data;
        fg.cu   = (const int*)cu->data;
        fg.acc  = acc  ? (const int*)acc->data  : nullptr;
        fg.init = init ? (const int*)init->data : nullptr;
        fg.o    = (uint16_t*)o->data;
        fg.cw     = (const uint16_t*)cw->data;
        fg.cstate = (uint16_t*)cs->data;
        fg.cidx   = cidx ? (const int*)cidx->data : nullptr;
        fg.in_x   = (const uint16_t*)in_x->data;
        fg.ab_w   = (const uint16_t*)ab_w->data;
        fg.z_gate   = (const uint16_t*)zg->data;
        fg.o_norm_w = (const float*)gw->data;
        fg.oq = want_oq ? (int8_t*)oq->data : nullptr;
        fg.os = want_oq ? (float*)os->data : nullptr;
        fg.qp = (int)qp; fg.kp = (int)kp; fg.vp = (int)vp;
        fg.ap = 0; fg.bp = 0; fg.op = (int)op;
        fg.ss0 = (int)st->stride[0]; fg.ss1 = (int)st->stride[1]; fg.slots = (int)st->shape[0];
        fg.is0 = (int)idx->stride[0]; fg.is1 = (int)idx->stride[1]; fg.iw = (int)idx->shape[1];
        fg.H = (int)H; fg.V = (int)V; fg.n = (int)n; fg.N = N;
        fg.cw_ld  = (int)cw->stride[0];
        fg.cs0    = (int)cs->stride[0]; fg.cs1 = (int)cs->stride[1]; fg.cs2 = (int)cs->stride[2];
        fg.cslots = (int)cs->shape[0];  fg.cslen = (int)cs->shape[2];
        fg.in_xp  = (int)in_x->stride[0];
        fg.ab_wp  = (int)ab_w->stride[0];
        fg.K_in   = (int)K_in;
        fg.ab_aligned = (al16(in_x->data) && al16(ab_w->data) &&
                         (in_x->stride[0] % 8) == 0 && (ab_w->stride[0] % 8) == 0) ? 1 : 0;
        fg.zp  = (int)zp;
        fg.oqp = (int)oqp;
        fg.osp = (int)osp;
        fg.o_aligned = (al_n(o->data, 8u) && (op % 4) == 0 &&
                        (!want_oq || (al_n(oq->data, 4u) && (oqp % 4) == 0))) ? 1 : 0;
        fg.oq_g256   = (want_oq && og8 == 256) ? 1 : 0;
        fg.seq_rows  = (int)(T / N);

        if (fg.anchor && (fg.iw < 4 || 6 * (1 + n * (kGkd + V + 1)) > V * kGkd))
            return R4D_NO(RAD_E_SHAPE);

        const hipStream_t stream = (hipStream_t)s;
        auto* inst = static_cast<GdpSyncInst*>(a->instance);
        if (want_oq) {
            const long long npairs = (long long)N * os_cols;
            if (npairs >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
            fg.pair_ctr = nemo_gdp_pair_ctr(inst, (int)(gdp_step_lean(fg, T) ? gdp_meet_words(npairs) : npairs), stream);
            if (!fg.pair_ctr) return R4D_NO(RAD_E_DEVICE);
        } else {
            fg.pair_ctr = nullptr;
        }

        const long long nh_tot = (long long)N * H;
        const long long M_eff  = std::min<long long>(T, r4d_geti_or(a, "M", T));
        const bool ch_req = r4d_geti_or(a, "chain", 0) != 0;
        const bool ch_unb = gdp_chain_unbounded();

        const int vs_env = gdp_vs_pref();
        int vs = 1;
        if (vs_env == 1 || vs_env == 4 || vs_env == 8) {
            vs = vs_env;
        } else if (n == 3 && H == 12) {
            /* Nano on two ranks: whole heads (gdp_step_lean, gdp_step_served) are quicker than slices. Other shapes keep the split below: not measured. */
        } else {
            const int vsp = gdp_fused22_vsplit_pref();
            if (vsp == 4 || vsp == 8) {
                if (T <= 48) vs = vsp;
            } else if (vsp == 1 && T <= 48) {
                if (nh_tot <= 16 && (nh_tot * 8 <= 128)) {
                    /* Flash TP4 (H=10, N=1 -> 80 WGs, 0 idle CUs), Nano TP2 (H=12, N=1 -> 96 WGs),
                     * Nano TP4 (H=6, N=1..2 -> 48..96 WGs), and Flash TP8 (H=5, N=1..3 -> 40..120 WGs). */
                    vs = 8;
                } else if (nh_tot <= 32 && (nh_tot * 4 <= 128)) {
                    vs = 4;
                }
            }
        }
        (void)M_eff;
        if (vs > 1) {
            if (3LL * nh_tot >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
            const long long vs_wgs = (long long)vs * nh_tot;
            const int safe_vs_wgs = nemo_gdp_safe_max_wgs_vs(inst);
            fg.vs_coop = (gdp_vs_coop_enabled() && safe_vs_wgs > 0 && vs_wgs <= safe_vs_wgs) ? 1 : 0;
            fg.vs_T    = (int)T;
            const long long vsu_floats =
                fg.vs_coop ? gdp_vs_coop_total_floats(T * H, nh_tot) : (T * H * 64LL);
            fg.head_ctr = nemo_gdp_head_ctr(inst, (int)(3LL * nh_tot), stream);
            fg.vs_u     = nemo_gdp_vs_u(inst, vsu_floats, stream);
            if (!fg.head_ctr || !fg.vs_u) return R4D_NO(RAD_E_DEVICE);
            const bool use_ch = ch_req && (ch_unb || vs_wgs * 4 <= 384);
            const dim3 vgrid((unsigned)vs, (unsigned)H, (unsigned)N);
            auto emit_vs = [&](auto vs_c, auto hn_c) -> int {
                constexpr int VS_ = decltype(vs_c)::value;
                constexpr int N_  = decltype(hn_c)::value;
                return use_ch
                    ? R4D_EMIT(stream, (nemo_gdp_anchor_v64_vs_kernel<VS_, N_, r4dchain>),
                               vgrid, dim3(128u), 0, fg)
                    : R4D_EMIT(stream, (nemo_gdp_anchor_v64_vs_kernel<VS_, N_, R4dUnchained>),
                               vgrid, dim3(128u), 0, fg);
            };
            if (n == 3) {
                if (vs == 8) return emit_vs(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{});
                return emit_vs(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{});
            }
            if (vs == 8) return emit_vs(std::integral_constant<int, 8>{}, std::integral_constant<int, 0>{});
            return emit_vs(std::integral_constant<int, 4>{}, std::integral_constant<int, 0>{});
        }

        int thr = 128;
        bool use_ch = ch_req;
        if (nh_tot <= 20) {
            thr = 512;
        } else if (nh_tot <= 47) {
            thr = 256;
        } else if (nh_tot <= 96) {      /* 96: three workgroups of 256 lanes a WGP, six waves of up to 256 registers a SIMD */
            thr = (ch_req && !ch_unb) ? 128 : 256;
        } else {
            thr = 128;
            if (!ch_unb && nh_tot * 4 > 384) use_ch = false;
        }
        const dim3 fgrid((unsigned)H, (unsigned)N, 1u);

        auto emit_f22 = [&](auto thr_c, auto hn_c, auto lean_c, auto ct_c, auto served_c) -> int {
            constexpr int T_ = decltype(thr_c)::value;
            constexpr int N_ = decltype(hn_c)::value;
            constexpr bool L_ = decltype(lean_c)::value;
            constexpr int C_ = decltype(ct_c)::value;
            constexpr bool S_ = decltype(served_c)::value;
            return use_ch
                ? R4D_EMIT(stream, (nemo_gdp_anchor_v64_kernel<true, true, true, T_, N_, r4dchain, L_, C_, S_>),
                           fgrid, dim3((unsigned)T_), 0, fg)
                : R4D_EMIT(stream, (nemo_gdp_anchor_v64_kernel<true, true, true, T_, N_, R4dUnchained, L_, C_, S_>),
                           fgrid, dim3((unsigned)T_), 0, fg);
        };
        const std::integral_constant<int, 6> k6{};
        const std::false_type no{};
        if (n == 3) {
            if (thr == 512 && gdp_step_lean(fg, T))
                return T == 1 ? emit_f22(std::integral_constant<int, 512>{}, std::integral_constant<int, 3>{}, std::true_type{}, std::integral_constant<int, 1>{}, no)
                              : emit_f22(std::integral_constant<int, 512>{}, std::integral_constant<int, 3>{}, std::true_type{}, k6, no);
            if (thr == 512) return emit_f22(std::integral_constant<int, 512>{}, std::integral_constant<int, 3>{}, std::false_type{}, k6, no);
            if (thr <= 256 && gdp_step_served(fg))
                return thr == 256 ? emit_f22(std::integral_constant<int, 256>{}, std::integral_constant<int, 3>{}, no, k6, std::true_type{})
                                  : emit_f22(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{}, no, k6, std::true_type{});
            if (thr == 256) return emit_f22(std::integral_constant<int, 256>{}, std::integral_constant<int, 3>{}, std::false_type{}, k6, no);
            return emit_f22(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{}, std::false_type{}, k6, no);
        }
        if (thr == 512) return emit_f22(std::integral_constant<int, 512>{}, std::integral_constant<int, 0>{}, std::false_type{}, k6, no);
        if (thr == 256) return emit_f22(std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{}, std::false_type{}, k6, no);
        return emit_f22(std::integral_constant<int, 128>{}, std::integral_constant<int, 0>{}, std::false_type{}, k6, no);
    }

    for (int i = 0; i < 10; ++i)
        if (!r4d_opt(a, i)) return R4D_NO(RAD_E_INVAL);
    const RadTensor* o = r4d_opt(a, 12);
    if (!o) return R4D_NO(RAD_E_INVAL);
    const RadTensor* acc  = r4d_opt(a, 10);
    const RadTensor* init = r4d_opt(a, 11);

    NemoGdpArgs g;
    std::memset(&g, 0, sizeof(g));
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
    const double dlb = r4d_getf(a, "decay_lower_bound", 1.0);
    if (dlb == 1.0 || (!std::isfinite(dlb) && dlb < 0.0) || (std::isfinite(dlb) && dlb < -1e20)) {
        g.decay_lb = 0.0f;
        g.has_decay_lb = 0;
    } else if (std::isfinite(dlb) && dlb < 0.0) {
        g.decay_lb = (float)dlb;
        g.has_decay_lb = 1;
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }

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

    /* Flash TP4 (H=10, V=64, H*V=640): exact 64 WGs x 160 thr (5 full waves/WG = 320 waves <= 384). */
    if (N == 1 && H == 10 && V == 64 && (dec_wgs == 64 || dec_wgs == 128)) {
        const dim3 fgrid(64u, 1u, 1u);
        const dim3 fblk(10u * kRowL);
        if (g.anchor && inst && inst->ctr && N <= inst->cap &&
            64 <= inst->safe_max_wgs_h10 && want_gdp_fuse_replay()) {
            g.sync_ctr = inst->ctr + 3 * inst->cap;
            g.sync_cap = inst->cap;
            return ch
                ? R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_kernel<10, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_kernel<10, R4dUnchained>), fgrid, fblk, 0, g);
        }
        if (g.anchor) {
            const int rcr = ch
                ? R4D_EMIT(stream, (nemo_gdp_replay_flat_kernel<10, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_replay_flat_kernel<10, R4dUnchained>), fgrid, fblk, 0, g);
            if (rcr != RAD_OK) return rcr;
        }
        return ch
            ? R4D_EMIT(stream, (nemo_gdp_update_flat_kernel<10, r4dchain>), fgrid, fblk, 0, g)
            : R4D_EMIT(stream, (nemo_gdp_update_flat_kernel<10, R4dUnchained>), fgrid, fblk, 0, g);
    }
    /* Flash TP8 (H=5, V=64, H*V=320): exact 64 WGs x 160 thr (5 full wave32 rows/WG = 320 waves). */
    if (N == 1 && H == 5 && V == 64 && (dec_wgs == 64 || dec_wgs == 128)) {
        const dim3 fgrid(64u, 1u, 1u);
        const dim3 fblk(5u * 32u);
        if (g.anchor && inst && inst->ctr && N <= inst->cap &&
            64 <= inst->safe_max_wgs_h5 && want_gdp_fuse_replay()) {
            g.sync_ctr = inst->ctr + 4 * inst->cap;
            g.sync_cap = inst->cap;
            return ch
                ? R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_r32_kernel<5, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_anchor_fused_flat_r32_kernel<5, R4dUnchained>), fgrid, fblk, 0, g);
        }
        if (g.anchor) {
            const int rcr = ch
                ? R4D_EMIT(stream, (nemo_gdp_replay_flat_r32_kernel<5, r4dchain>), fgrid, fblk, 0, g)
                : R4D_EMIT(stream, (nemo_gdp_replay_flat_r32_kernel<5, R4dUnchained>), fgrid, fblk, 0, g);
            if (rcr != RAD_OK) return rcr;
        }
        return ch
            ? R4D_EMIT(stream, (nemo_gdp_update_flat_r32_kernel<5, r4dchain>), fgrid, fblk, 0, g)
            : R4D_EMIT(stream, (nemo_gdp_update_flat_r32_kernel<5, R4dUnchained>), fgrid, fblk, 0, g);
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
