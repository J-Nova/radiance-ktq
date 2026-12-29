// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// Derived from StillDeadcode/radiance kernels/libr4d/r4d_moe.hip and r4d_moe_sort.h (v2.9.0).
// r4d_router_f32.hip -- level-2 chained f32-logit MoE router kernels for RDNA4 (gfx12xx):
//   - router_topk_f32:               f32 logits -> i32 ids + bf16 routing weights
//   - router_topk_scatter_f32:       fused f32 top-k + stable single-workgroup counting sort
//   - router_gemm_topk_scatter_f32:  fused bf16 router GEMM (+ optional bf16 shared gate)
//                                    -> f32 logits -> exact f32 top-k + stable counting sort
//
// All three kernels keep router logits in IEEE-754 f32 through softmax and top-k selection
// (eliminating bf16 logit truncation ties) while emitting bf16 routing weights (and optional
// bf16 shared gate) so downstream MoE gather and expert kernels stay unchanged.

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr uint32_t  kWave         = 32;
constexpr uint32_t  kMaxExpert    = 512;
constexpr uint32_t  kMaxProtect   = 8;
constexpr uint32_t  kScatterSmall = 1024;
constexpr long long kRgMaxM       = 64;
constexpr int       kRgKU         = 8;
constexpr int       kFlatTileTarget = 128;

#define R4D_ROUTER_CHK() do {                                                       \
    hipError_t e_ = hipGetLastError();                                              \
    if (e_ != hipSuccess) return -100 - (int)e_;                                    \
} while (0)

/* ------------------------------------------------------------------ protected experts & small sort */

struct Protect {
    uint32_t n;
    uint16_t e[kMaxProtect];
};

__device__ __forceinline__ int32_t sort_place(int32_t e, uint32_t n_local, const Protect& p) {
    if (p.n == 0u) return e;
    int32_t below = 0;
    int32_t hit = -1;
#pragma unroll
    for (uint32_t j = 0; j < kMaxProtect; ++j) {
        if (j < p.n) {
            if ((int32_t)p.e[j] == e) hit = (int32_t)(n_local - p.n + j);
            below += (int32_t)p.e[j] < e;
        }
    }
    return hit >= 0 ? hit : (e - below);
}

inline int protect_of(const RadArgs* a, long long n_local, Protect* p) {
    *p = Protect{};
    const char* s = r4d_gets(a, "protect");
    if (!s) return RAD_OK;
    long long prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_local || p->n >= kMaxProtect)
            return R4D_NO(RAD_E_SHAPE);
        p->e[p->n++] = (uint16_t)v;
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return R4D_NO(RAD_E_SHAPE);
    }
    return RAD_OK;
}

template <uint32_t NW>
struct ScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1) / (NW * kWave);
    int32_t e[kScatterSmall];
    int32_t tk[kScatterSmall];
    int32_t run[kScatterSmall];
    int32_t cnt[kMaxExpert + 1];
    int32_t off[kMaxExpert + 1];
    int32_t wt[kTiles][NW];
};

__device__ __forceinline__ int32_t wave_incl_scan_i32(int32_t x, uint32_t lane) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, true);  /* row_shr:1 */
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, true);  /* row_shr:2 */
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, true);  /* row_shr:4 */
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, true);  /* row_shr:8 */
    const int32_t lo = __builtin_amdgcn_readlane(x, 15);
    return lane >= 16u ? x + lo : x;
}

template <uint32_t NW>
__device__ __forceinline__ void scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_expert, ScatterLds<NW>& sl) {
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.tk[i] = atomicAdd(&sl.cnt[e], 1);
    }
    lds_barrier();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_expert; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_expert) ? sl.cnt[e] : 0;
        const int32_t  x = wave_incl_scan_i32(v, lane);
        if (lane == kWave - 1) sl.wt[t][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_expert) {
            const int32_t o = carry + below + x - v;  /* inclusive -> exclusive */
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_expert] = carry;
    lds_barrier();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + sl.tk[i]] = (int32_t)i;
    }
    lds_barrier();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) continue;
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += sl.run[o + k] < (int32_t)i;
        sorted[o + rank] = (int32_t)i;
    }
}

/* ------------------------------------------------------------------ f32 sortable top-k keys */

/* Order-preserving u64 key for (f32 logit, expert id): top 32 bits hold the monotone IEEE-754
 * float order map (-0.0 folded to +0.0, NaN -> key 0), low 16 bits hold (~e & 0xFFFF) so ties
 * break to the lower expert id. */
__device__ __forceinline__ uint64_t topk_key_f32(float val, uint32_t e) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, val);
    const bool nan = ((bits & 0x7F800000u) == 0x7F800000u) && (bits & 0x007FFFFFu);
    const uint32_t u = (bits == 0x80000000u) ? 0u : bits;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return nan ? 0ull : (((uint64_t)k << 32) | (uint64_t)(~e & 0xFFFFu));
}

__device__ __forceinline__ float topk_key_f32_val(uint64_t key) {
    const uint32_t k = (uint32_t)(key >> 32);
    const uint32_t bits = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint64_t wave_min_u64(uint64_t b) {
    uint64_t o;
    o = r4d_xor_lane_u64<16>(b); b = b < o ? b : o;
    o = r4d_xor_lane_u64<8>(b);  b = b < o ? b : o;
    o = r4d_xor_lane_u64<4>(b);  b = b < o ? b : o;
    o = r4d_xor_lane_u64<2>(b);  b = b < o ? b : o;
    o = r4d_xor_lane_u64<1>(b);  b = b < o ? b : o;
    return b;
}

struct SlotSink {
    int32_t* e;
    int32_t  base;
    uint32_t n_local;
    Protect  prot;
};

template <uint32_t MAXOWN>
__device__ __forceinline__ void router_topk_row_f32(
    const float* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t m, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld, int norm, uint32_t lane,
    SlotSink snk) {
    const float* row = lg + (size_t)m * lg_ld;
    float v[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kWave;
        v[i] = row[e < n_expert ? e : 0u];
    }
    uint64_t key[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e  = lane + i * kWave;
        const bool     ok = e < n_expert;
        key[i] = ok ? topk_key_f32(v[i], e) : 0ull;
        v[i]   = ok ? v[i] : -INFINITY;
    }

    float mx = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) mx = fmaxf(mx, v[i]);
    mx = fmaxf(mx, r4d_xor_lane<16>(mx));
    mx = fmaxf(mx, r4d_xor_lane<8>(mx));
    mx = fmaxf(mx, r4d_xor_lane<4>(mx));
    mx = fmaxf(mx, r4d_xor_lane<2>(mx));
    mx = fmaxf(mx, r4d_xor_lane<1>(mx));

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) sum += __expf(v[i] - mx);
    sum = r4d_wave_sum(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    uint64_t P     = ~0ull;
    uint64_t mykey = 0ull;
    uint32_t nsel  = 0;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint64_t d = ~0ull;
#pragma unroll
        for (uint32_t i = 0; i < MAXOWN; ++i) {
            const uint64_t t = P - key[i];
            d = d < t ? d : t;
        }
        const uint64_t best = P - wave_min_u64(d);
        if ((best & 0xFFFFull) == 0ull) break;
        if (lane == r) mykey = best;
        P = best - 1ull;
        ++nsel;
    }

    const float    p  = __expf(topk_key_f32_val(mykey) - mx) * inv;
    const uint16_t pb = f32_to_bf16(p);
    float wsum = 0.0f;
    for (uint32_t r = 0; r < nsel; ++r)
        wsum += __builtin_bit_cast(float,
                    __builtin_amdgcn_readlane(__builtin_bit_cast(int, p), (int)r));
    if (lane < nsel) {
        ids[(size_t)m * top_k + lane] = (int32_t)(~mykey & 0xFFFFull);
        w[(size_t)m * top_k + lane]   = (norm && wsum > 0.0f)
                                      ? f32_to_bf16(bf16_to_f32(pb) * (1.0f / wsum)) : pb;
    }
    if (snk.e && lane < top_k) {
        const int32_t e  = (int32_t)(~mykey & 0xFFFFull) - snk.base;
        const bool    ok = lane < nsel && e >= 0 && e < (int32_t)snk.n_local;
        snk.e[m * top_k + lane] = ok ? sort_place(e, snk.n_local, snk.prot) : -1;
    }
}

/* ------------------------------------------------------------------ 1. router_topk_f32 */

template <uint32_t NW, uint32_t MAXOWN>
__device__ __forceinline__ void router_topk_f32_body(
    const float* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t M, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld, int norm) {
    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const uint32_t m = blockIdx.x * NW + wave;
    if (m < M) {
        router_topk_row_f32<MAXOWN>(lg, ids, w, m, n_expert, top_k, lg_ld, norm,
                                    lane, SlotSink{nullptr, 0, 0, Protect{}});
    }
}

template <uint32_t NW, uint32_t MAXOWN, class CH>
__global__ __launch_bounds__(NW * kWave) void router_topk_f32_kernel(
    const float* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t M, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld, int norm) {
    if constexpr (CH::on) r4d_chain_wait();
    router_topk_f32_body<NW, MAXOWN>(lg, ids, w, M, n_expert, top_k, lg_ld, norm);
    if constexpr (CH::on) r4d_chain_done();
}

/* ------------------------------------------------------------------ 2. router_topk_scatter_f32 */

template <uint32_t MAXOWN, uint32_t NW>
__device__ __forceinline__ void router_topk_scatter_f32_body(
    const float* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld, int norm,
    int32_t base, Protect prot) {
    __shared__ ScatterLds<NW> sl;
    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (uint32_t e = threadIdx.x; e < n_local; e += blockDim.x) sl.cnt[e] = 0;
    const SlotSink snk{sl.e, base, n_local, prot};
    for (uint32_t m = wave; m < M; m += NW) {
        router_topk_row_f32<MAXOWN>(lg, ids, w, m, n_expert, top_k, lg_ld, norm, lane, snk);
    }
    lds_barrier();
    scatter_small_place(sorted, off, cnt, M * top_k, n_local, sl);
}

template <uint32_t MAXOWN, uint32_t NW, class CH>
__global__ __launch_bounds__(NW * kWave) void router_topk_scatter_f32_kernel(
    const float* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld, int norm,
    int32_t base, Protect prot) {
    if constexpr (CH::on) r4d_chain_wait();
    router_topk_scatter_f32_body<MAXOWN, NW>(lg, ids, w, sorted, off, cnt,
                                             M, n_expert, n_local, top_k, lg_ld, norm, base, prot);
    if constexpr (CH::on) r4d_chain_done();
}

/* ------------------------------------------------------------------ 3. router_gemm_topk_scatter_f32 */

typedef __bf16 rg_v8bf __attribute__((ext_vector_type(8)));
typedef float  rg_v8f  __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const unsigned long long* rg_gu2;

__device__ __forceinline__ rg_v8f rg_mma(rg_v8bf a, rg_v8bf b, rg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ rg_v8bf rg_fragU(rg_gu2 p, int u) {
    union { unsigned long long w[2]; rg_v8bf f; } x;
    x.w[0] = p[4 * u];
    x.w[1] = p[4 * u + 2];
    return x.f;
}

__device__ __forceinline__ unsigned rg_rowGo(unsigned rowstride, int row0, int lim, int lane) {
    int r = row0 + (lane & 15);
    r = r < lim ? r : lim;
    return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}

__device__ __forceinline__ rg_v8f rg_item(const uint16_t* __restrict__ A,
                                          const uint16_t* __restrict__ W, int M, int K, int N,
                                          int n0, int m0, int ks, int SK, int lane) {
    const int Ks = K / SK, ksteps = Ks / 16, kbase = ks * Ks;
    rg_v8f acc = (rg_v8f)(0.f);
    const unsigned woff = rg_rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
    const unsigned aoff = rg_rowGo((unsigned)K, m0, M - 1, lane) + (unsigned)kbase;
    if (n0 < N) {
        rg_gu2 pw = (rg_gu2)(const unsigned long long*)(W + woff);
        rg_gu2 pa = (rg_gu2)(const unsigned long long*)(A + aoff);
        int s = 0;
        for (; s + kRgKU <= ksteps; s += kRgKU) {
#pragma unroll
            for (int u = 0; u < kRgKU; u++) {
                const rg_v8bf b = rg_fragU(pw, u);
                acc = rg_mma(rg_fragU(pa, u), b, acc);
            }
            pw += kRgKU * 4;
            pa += kRgKU * 4;
        }
        for (; s < ksteps; s++) {
            const rg_v8bf b = rg_fragU(pw, 0);
            pw += 4;
            acc = rg_mma(rg_fragU(pa, 0), b, acc);
            pa += 4;
        }
    }
    return acc;
}

struct RgGeom {
    uint32_t M, K, n_expert, n_local, top_k, lg_ld;
    int32_t  norm, base;
    uint32_t sk, tpb, nrb, skg;
    uint32_t gx, total_blks;
};

template <uint32_t MAXOWN, uint32_t NW>
__device__ __forceinline__ void router_gemm_topk_scatter_f32_body(
    unsigned char* rg_smem,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ Wg, float* lg, uint16_t* __restrict__ gate,
    int32_t* __restrict__ ids, uint16_t* __restrict__ w, int32_t* __restrict__ sorted,
    int32_t* __restrict__ off, int32_t* __restrict__ cnt, unsigned int* __restrict__ ctr,
    RgGeom g, Protect prot) {
    float* const red = (float*)rg_smem;
    const uint32_t tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;

    const uint32_t lin = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t bx  = lin % g.gx;
    const uint32_t by  = lin / g.gx;

    const bool      gb  = g.skg > 0 && bx == g.nrb;
    const int       SK  = (int)(gb ? g.skg : g.sk);
    const uint32_t  nti = gb ? 1u : g.tpb;
    const int       N   = gb ? 1 : (int)g.n_expert;
    const uint32_t  nt0 = gb ? 0u : bx * g.tpb;
    const uint16_t* Wb  = gb ? Wg : W;
    const int       m0  = (int)(by * 16u);

    const uint32_t items = nti * (uint32_t)SK;
    for (uint32_t it = wave; it < items; it += NW) {
        const uint32_t j = it / (uint32_t)SK, ks = it % (uint32_t)SK;
        const rg_v8f acc = rg_item(A, Wb, (int)g.M, (int)g.K, N, (int)((nt0 + j) * 16u), m0,
                                   (int)ks, SK, (int)lane);
        float* const slot = red + (size_t)it * 256;
#pragma unroll
        for (int e = 0; e < 8; e++) slot[e * (int)kWave + (int)lane] = acc[e];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < nti * 256u; idx += NW * kWave) {
        const uint32_t j = idx >> 8, o = idx & 255u;
        float v = 0.f;
        for (int s = 0; s < SK; s++) v += red[((size_t)j * (size_t)SK + (size_t)s) * 256 + o];
        const uint32_t l = o & 31u;
        const int n = (int)((nt0 + j) * 16u + (l & 15u));
        const int m = m0 + (int)(8u * (l >> 4) + (o >> 5));
        if (n < N && m < (int)g.M) {
            if (gb) ((__hip_bfloat16*)gate)[m] = (__hip_bfloat16)v;
            else    lg[(size_t)m * g.lg_ld + (size_t)n] = v;
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u == g.total_blks) {
        if (tid == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();

        ScatterLds<NW>& sl = *reinterpret_cast<ScatterLds<NW>*>(rg_smem);
        for (uint32_t e = tid; e < g.n_local; e += blockDim.x) sl.cnt[e] = 0;
        const SlotSink snk{sl.e, g.base, g.n_local, prot};
        for (uint32_t m = wave; m < g.M; m += NW) {
            router_topk_row_f32<MAXOWN>(lg, ids, w, m, g.n_expert, g.top_k,
                                        g.lg_ld, g.norm, lane, snk);
        }
        lds_barrier();
        scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }
}

template <uint32_t MAXOWN, uint32_t NW, class CH>
__global__ __launch_bounds__(NW * kWave) void router_gemm_topk_scatter_f32_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ Wg, float* lg, uint16_t* __restrict__ gate,
    int32_t* __restrict__ ids, uint16_t* __restrict__ w, int32_t* __restrict__ sorted,
    int32_t* __restrict__ off, int32_t* __restrict__ cnt, unsigned int* __restrict__ ctr,
    RgGeom g, Protect prot) {
    if constexpr (CH::on) r4d_chain_wait();
    extern __shared__ __align__(16) unsigned char rg_smem[];
    router_gemm_topk_scatter_f32_body<MAXOWN, NW>(rg_smem, A, W, Wg, lg, gate,
                                                  ids, w, sorted, off, cnt, ctr, g, prot);
    if constexpr (CH::on) r4d_chain_done();
}

/* Split-K selection matching stock libr4d's BR_FLAT law (r4d_gemm_args.h pick_sk). */
inline int pick_sk_flat(long long n_tiles, long long K) {
    static const int ladder[] = { 1, 2, 4, 5, 8, 10, 16, 20 };
    int best = 1;
    for (int s : ladder) {
        if ((K % ((long long)s * 16LL)) != 0) continue;
        best = s;
        if (n_tiles > 0 && n_tiles * s >= (long long)kFlatTileTarget) return s;
    }
    return best;
}

/* Per-instance arrival counters for router_gemm_topk_scatter_f32 (64-byte slot per instance). */
constexpr uint32_t kRgCtrStride = 16;
constexpr uint32_t kRgCtrSlots  = 4096;

struct RgCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0;
    uint32_t live = 0;
};

struct RgInst {
    int dev = 0;
    unsigned int* ctr = nullptr;
};

std::mutex g_rg_mu;
std::map<int, RgCtrBlock> g_rg_blocks;

}  /* namespace */

/* ------------------------------------------------------------------ ABI entry points */

extern "C" int r4d_rad_router_topk_f32(const RadArgs* a, RadStream stream) {
    const RadTensor* lg  = r4d_opt(a, 0);
    const RadTensor* ids = r4d_opt(a, 1);
    const RadTensor* w   = r4d_opt(a, 2);
    if (!lg || !ids || !w || !lg->data || !ids->data || !w->data) return R4D_NO(RAD_E_INVAL);

    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long top_k    = r4d_geti_or(a, "top_k", 0);
    const long long norm     = r4d_geti_or(a, "norm", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert)
        return R4D_NO(RAD_E_SHAPE);
    if (top_k > (long long)kWave) return R4D_NO(RAD_E_SHAPE);
    if (lg->dtype != RAD_F32 || w->dtype != RAD_BF16 || ids->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    long long M = 0;
    const long long lg_ld = r4d_rows_pitch(lg, n_expert, &M);
    if (lg_ld < 0 || M <= 0 || M > 65535) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(ids) || !r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(ids) < M * top_k || r4d_numel(w) < M * top_k) return R4D_NO(RAD_E_SHAPE);

    constexpr uint32_t NW = 4;
    const dim3 grid((unsigned)((M + NW - 1) / NW)), blk(NW * kWave);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    int emit_rc = RAD_OK;

#define R4D_RT_E(OWN, CH_)                                                                      \
    emit_rc = R4D_EMIT(stream, (router_topk_f32_kernel<NW, OWN, CH_>), grid, blk, 0,            \
                       (const float*)lg->data, (int32_t*)ids->data, (uint16_t*)w->data,         \
                       (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k, (uint32_t)lg_ld,       \
                       (int)norm)
    if (n_expert <= (long long)(8 * kWave)) {
        if (chain) R4D_RT_E(8, r4dchain);
        else       R4D_RT_E(8, R4dUnchained);
    } else {
        if (chain) R4D_RT_E(16, r4dchain);
        else       R4D_RT_E(16, R4dUnchained);
    }
#undef R4D_RT_E

    if (emit_rc != RAD_OK) return emit_rc;
    R4D_ROUTER_CHK();
    return RAD_OK;
}

extern "C" int r4d_rad_router_topk_scatter_f32(const RadArgs* a, RadStream stream) {
    const RadTensor* lg     = r4d_opt(a, 0);
    const RadTensor* ids    = r4d_opt(a, 1);
    const RadTensor* w      = r4d_opt(a, 2);
    const RadTensor* sorted = r4d_opt(a, 3);
    const RadTensor* off    = r4d_opt(a, 4);
    const RadTensor* cnt    = r4d_opt(a, 5);
    if (!lg || !ids || !w || !sorted || !off || !cnt) return R4D_NO(RAD_E_INVAL);
    if (!lg->data || !ids->data || !w->data || !sorted->data || !off->data || !cnt->data)
        return R4D_NO(RAD_E_INVAL);

    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long n_local  = r4d_geti_or(a, "n_local", n_expert);
    const long long top_k    = r4d_geti_or(a, "top_k", 0);
    const long long norm     = r4d_geti_or(a, "norm", 0);
    const long long base     = r4d_geti_or(a, "expert_base", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert)
        return R4D_NO(RAD_E_SHAPE);
    if (top_k > (long long)kWave) return R4D_NO(RAD_E_SHAPE);
    if (n_local <= 0 || n_local > n_expert) return R4D_NO(RAD_E_SHAPE);
    if (base < 0 || base + n_local > n_expert) return R4D_NO(RAD_E_SHAPE);

    Protect prot;
    const int prc = protect_of(a, n_local, &prot);
    if (prc != RAD_OK) return prc;

    if (lg->dtype != RAD_F32 || w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    long long M = 0;
    const long long lg_ld = r4d_rows_pitch(lg, n_expert, &M);
    if (lg_ld < 0 || M <= 0 || M > 1024) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(ids) || !r4d_contig(w) || !r4d_contig(sorted) || !r4d_contig(off) ||
        !r4d_contig(cnt))
        return R4D_NO(RAD_E_STRIDE);

    const long long T = M * top_k;
    if (T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(ids) < T || r4d_numel(w) < T || r4d_numel(sorted) < T)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(off) < n_local + 1 || r4d_numel(cnt) < n_local) return R4D_NO(RAD_E_SHAPE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const int  nw    = M <= 8 ? 8 : M <= 16 ? 16 : 32;
    int emit_rc = RAD_OK;

#define R4D_RTS_E(OWN, NWV, CH_)                                                                \
    emit_rc = R4D_EMIT(stream, (router_topk_scatter_f32_kernel<OWN, NWV, CH_>), dim3(1),        \
                       dim3((NWV) * kWave), 0,                                                  \
                       (const float*)lg->data, (int32_t*)ids->data, (uint16_t*)w->data,         \
                       (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,        \
                       (uint32_t)M, (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k,     \
                       (uint32_t)lg_ld, (int)norm, (int32_t)base, prot)
#define R4D_RTS_L(OWN, NWV)                                                                     \
    do {                                                                                        \
        if (chain) R4D_RTS_E(OWN, NWV, r4dchain);                                               \
        else       R4D_RTS_E(OWN, NWV, R4dUnchained);                                           \
    } while (0)
    if (n_expert <= (long long)(8 * kWave)) {
        if      (nw == 8)  R4D_RTS_L(8, 8);
        else if (nw == 16) R4D_RTS_L(8, 16);
        else               R4D_RTS_L(8, 32);
    } else {
        if      (nw == 8)  R4D_RTS_L(16, 8);
        else if (nw == 16) R4D_RTS_L(16, 16);
        else               R4D_RTS_L(16, 32);
    }
#undef R4D_RTS_L
#undef R4D_RTS_E

    if (emit_rc != RAD_OK) return emit_rc;
    R4D_ROUTER_CHK();
    return RAD_OK;
}

extern "C" int r4d_rad_router_gemm_topk_scatter_f32_init(const RadParam*, int, int, int,
                                                         void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_rg_mu);
    RgCtrBlock& blk = g_rg_blocks[dev];
    if (!blk.base) {
        const size_t bytes = (size_t)kRgCtrSlots * kRgCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        blk.base = (unsigned int*)p;
        blk.next = 0;
    }
    if (blk.next >= kRgCtrSlots) return RAD_E_FULL;
    RgInst* in = new RgInst;
    in->dev = dev;
    in->ctr = blk.base + (size_t)blk.next * kRgCtrStride;
    ++blk.next;
    ++blk.live;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_router_gemm_topk_scatter_f32_fini(void* inst) {
    RgInst* in = (RgInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_rg_mu);
    auto it = g_rg_blocks.find(in->dev);
    if (it != g_rg_blocks.end() && it->second.live > 0 && --it->second.live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(it->second.base);
        if (moved) (void)hipSetDevice(prev);
        g_rg_blocks.erase(it);
    }
    delete in;
}

extern "C" int r4d_rad_router_gemm_topk_scatter_f32(const RadArgs* a, RadStream stream) {
    const RadTensor* x      = r4d_opt(a, 0);
    const RadTensor* wr     = r4d_opt(a, 1);
    const RadTensor* wg     = r4d_opt(a, 2);
    const RadTensor* lg     = r4d_opt(a, 3);
    const RadTensor* ids    = r4d_opt(a, 4);
    const RadTensor* w      = r4d_opt(a, 5);
    const RadTensor* sorted = r4d_opt(a, 6);
    const RadTensor* off    = r4d_opt(a, 7);
    const RadTensor* cnt    = r4d_opt(a, 8);
    const RadTensor* gate   = r4d_opt(a, 9);
    if (!x || !wr || !lg || !ids || !w || !sorted || !off || !cnt) return R4D_NO(RAD_E_INVAL);
    if ((wg != nullptr) != (gate != nullptr)) return R4D_NO(RAD_E_INVAL);

    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long n_local  = r4d_geti_or(a, "n_local", n_expert);
    const long long top_k    = r4d_geti_or(a, "top_k", 0);
    const long long norm     = r4d_geti_or(a, "norm", 0);
    const long long base     = r4d_geti_or(a, "expert_base", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert)
        return R4D_NO(RAD_E_SHAPE);
    if (top_k > (long long)kWave) return R4D_NO(RAD_E_SHAPE);
    if (n_local <= 0 || n_local > n_expert) return R4D_NO(RAD_E_SHAPE);
    if (base < 0 || base + n_local > n_expert) return R4D_NO(RAD_E_SHAPE);

    Protect prot;
    const int prc = protect_of(a, n_local, &prot);
    if (prc != RAD_OK) return prc;

    if (x->dtype != RAD_BF16 || wr->dtype != RAD_BF16 || lg->dtype != RAD_F32 ||
        w->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (wg && (wg->dtype != RAD_BF16 || gate->dtype != RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    if (ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(x)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_geti_or(a, "K", K) != K) return R4D_NO(RAD_E_SHAPE);
    if (M > kRgMaxM || K < 16 || (K % 16) != 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(wr->data, 16) ||
        (wg && !r4d_aligned(wg->data, 16)))
        return R4D_NO(RAD_E_ALIGN);
    if (r4d_numel(wr) < n_expert * K || (wg && r4d_numel(wg) < K)) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(lg) || r4d_numel(lg) < M * n_expert) return R4D_NO(RAD_E_STRIDE);
    if (gate && (!r4d_contig(gate) || r4d_numel(gate) < M)) return R4D_NO(RAD_E_STRIDE);

    const long long T = M * top_k;
    if (T > (long long)kScatterSmall) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids) || !r4d_contig(w) || !r4d_contig(sorted) || !r4d_contig(off) ||
        !r4d_contig(cnt))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(ids) < T || r4d_numel(w) < T || r4d_numel(sorted) < T)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(off) < n_local + 1 || r4d_numel(cnt) < n_local) return R4D_NO(RAD_E_SHAPE);

    const long long ntiles = (n_expert + 15) / 16;
    const int sk  = pick_sk_flat(ntiles, K);
    const int skg = wg ? pick_sk_flat(1, K) : 0;

    const RgInst* const inst = (const RgInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    unsigned int* const ctr = inst->ctr;

    const uint32_t nw = M <= 8 ? 8u : M <= 16 ? 16u : 32u;
    long long tpb = (long long)nw / (long long)sk;
    if (tpb < 1) tpb = 1;
    if (tpb > ntiles) tpb = ntiles;
    const long long nrb = (ntiles + tpb - 1) / tpb;
    size_t lds = (size_t)(tpb * sk) * 256 * sizeof(float);
    if (wg) lds = std::max(lds, (size_t)skg * 256 * sizeof(float));
    const size_t sort_lds = nw == 8 ? sizeof(ScatterLds<8>)
                          : nw == 16 ? sizeof(ScatterLds<16>) : sizeof(ScatterLds<32>);
    lds = std::max(lds, sort_lds);

    RgGeom g{};
    g.M        = (uint32_t)M;
    g.K        = (uint32_t)K;
    g.n_expert = (uint32_t)n_expert;
    g.n_local  = (uint32_t)n_local;
    g.top_k    = (uint32_t)top_k;
    g.lg_ld    = (uint32_t)n_expert;
    g.norm     = (int32_t)norm;
    g.base     = (int32_t)base;
    g.sk       = (uint32_t)sk;
    g.tpb      = (uint32_t)tpb;
    g.nrb      = (uint32_t)nrb;
    g.skg      = (uint32_t)skg;
    const long long gx  = nrb + (wg ? 1LL : 0LL);
    const long long gy  = (M + 15LL) / 16LL;
    const long long tot = gx * gy;
    if (tot < 1LL || tot > 0x7FFFFFFFLL) return R4D_NO(RAD_E_SHAPE);
    g.gx         = (uint32_t)gx;
    g.total_blks = (uint32_t)tot;
    const dim3 grid((unsigned)tot);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    int emit_rc = RAD_OK;

#define R4D_RG_E(OWN, NWV, CH_)                                                                 \
    emit_rc = R4D_EMIT(stream, (router_gemm_topk_scatter_f32_kernel<OWN, NWV, CH_>), grid,      \
                       dim3((NWV) * kWave), lds,                                                \
                       (const uint16_t*)x->data, (const uint16_t*)wr->data,                     \
                       wg ? (const uint16_t*)wg->data : (const uint16_t*)nullptr,               \
                       (float*)lg->data, gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,     \
                       (int32_t*)ids->data, (uint16_t*)w->data, (int32_t*)sorted->data,         \
                       (int32_t*)off->data, (int32_t*)cnt->data, ctr, g, prot)
#define R4D_RG_L(OWN, NWV)                                                                      \
    do {                                                                                        \
        if (chain) R4D_RG_E(OWN, NWV, r4dchain);                                                \
        else       R4D_RG_E(OWN, NWV, R4dUnchained);                                            \
    } while (0)
    if (n_expert <= (long long)(8 * kWave)) {
        if      (nw == 8)  R4D_RG_L(8, 8);
        else if (nw == 16) R4D_RG_L(8, 16);
        else               R4D_RG_L(8, 32);
    } else {
        if      (nw == 8)  R4D_RG_L(16, 8);
        else if (nw == 16) R4D_RG_L(16, 16);
        else               R4D_RG_L(16, 32);
    }
#undef R4D_RG_L
#undef R4D_RG_E

    if (emit_rc != RAD_OK) return emit_rc;
    R4D_ROUTER_CHK();
    return RAD_OK;
}
