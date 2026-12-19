// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_attn_paged_window.hip (v2.11.0), extended for
// Muse Glimmer gated attention, 16-node DFlash-2 tree verification, TP4 gqa=8, and DFlash-2 gqa=4.
/* r4d_muse_attn_gate.hip -- chained split-KV paged attention for Meta Muse Glimmer 1.0 / 1.5
 * (head_dim=128, block_size=16, bf16 and i8 KV caches, wave32 / gfx1201):
 *
 *   1. muse_attn_paged_gate      (gqa=16 TP1/TP2, gqa=8 TP4; causal=1, window >= 0, q_len <= 32):
 *      Closes all 52 trunk unchained attention drains, eliminates all 52 standalone sigmoid_mul
 *      launches + HBM round-trips, and replaces the unsplit 1-WG/2-WG prefill fallback on all 13
 *      full layers (and all 52 TP4 layers) at DFlash-2 verify (q_len=16) with split-KV.
 *   2. muse_attn_paged_gate_tree (gqa=16, gqa=8; causal=1, window >= 0, q_len <= 64):
 *      Same fused sigmoid output gate over a DFlash-2 tree verify block (spec_parent ancestor mask).
 *   3. attn_paged_qrow_tree      (gqa=16, gqa=8; causal=1, window >= 0, q_len <= 64):
 *      Stock-schema tree verify attention without output gate (used when fused gate is disabled
 *      or aq_o quantises the attention output).
 *   4. attn_paged                (gqa=4; causal=0|1, window >= 1, q_len <= 16):
 *      Chained windowed decode/verify for DFlash-2's 5 draft layers (closes the remaining 5
 *      unchained attention drains per step).
 *
 * Split-KV budget stays inside v2.11.0 chain_room() (<= 48 blocks / <= 384 waves; static LDS is
 * ~16.7 KiB on BF16 KV and ~8.7 KiB on i8 KV, fitting 3+ WGs per 64 KiB CU) on chained launches
 * so consecutive ops run with zero hardware barrier drains.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_muse_attn_gate.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace muse_attn {

constexpr int kHD         = 128;
constexpr int kR          = 32;   /* query rows per workgroup (kBQ positions x GQA heads) */
constexpr int kBK         = 32;   /* keys per tile (2 paged blocks of 16 tokens) */
constexpr int kThreads    = 256;
constexpr int kWaves      = kThreads / 32;
constexpr int kRW         = kR / kWaves;  /* 4 query rows per wave */
constexpr int kEL         = 4;            /* 128 / 32 = 4 dims per lane */
constexpr int kPartBudget = 192;
constexpr int kTinfoMax   = 128;
constexpr int kMaxSplit   = 64;

__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }

__device__ __forceinline__ float shfl_xor(float v, int m) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute((lane_id() ^ m) << 2, __float_as_int(v)));
}

__device__ __forceinline__ int shfl_up(int v, int d) {
    const int l = lane_id();
    return __builtin_amdgcn_ds_bpermute((l >= d ? l - d : l) << 2, v);
}

__device__ __forceinline__ float readlane(float v, int l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}

__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, d));
    return v;
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v += shfl_xor(v, d);
    return v;
}

__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

template <int I> struct Ic { static constexpr int value = I; };
template <int I, int N> struct StaticFor {
    template <typename F> __device__ __forceinline__ static void run(F& f) {
        if constexpr (I < N) {
            f(Ic<I>{});
            StaticFor<I + 1, N>::run(f);
        }
    }
};

__device__ __forceinline__ void bf16x4(uint2 w, float (&f)[4]) {
    f[0] = bf16w_lo(w.x);
    f[1] = bf16w_hi(w.x);
    f[2] = bf16w_lo(w.y);
    f[3] = bf16w_hi(w.y);
}

__device__ __forceinline__ void i8x4(unsigned w, float (&f)[4]) {
    f[0] = (float)(signed char)(w & 0xffu);
    f[1] = (float)(signed char)((w >> 8) & 0xffu);
    f[2] = (float)(signed char)((w >> 16) & 0xffu);
    f[3] = (float)(signed char)(w >> 24);
}

__device__ __forceinline__ float f16_at(const unsigned char* p) {
    return (float)__builtin_bit_cast(_Float16, *(const unsigned short*)p);
}

template <int KV8>
__device__ __forceinline__ void lds4(const unsigned char* row, int e, float (&f)[4]) {
    if constexpr (KV8) i8x4(*(const unsigned*)(row + e), f);
    else               bf16x4(*(const uint2*)(row + 2 * e), f);
}

__device__ __forceinline__ uint2 pack4(const float (&a)[4]) {
    return make_uint2(bf16x2_rne_nan(a[0], a[1]), bf16x2_rne_nan(a[2], a[3]));
}

/* Fused bf16(bf16(a) * bf16(sigmoid(g))) over 4 lane elements, matching attn_paged + sigmoid + mul. */
__device__ __forceinline__ uint2 gate_pack4(const float (&a)[4], uint2 gw) {
    float g[4];
    bf16x4(gw, g);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float ab = bf16_to_f32(f32_to_bf16(a[e]));
        const float sb = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + __expf(-g[e]))));
        y[e] = ab * sb;
    }
    return make_uint2(bf16x2_rne_nan(y[0], y[1]), bf16x2_rne_nan(y[2], y[3]));
}

template <int H, int N>
__device__ __forceinline__ void reduce_scatter(float (&v)[N], int lane) {
    if constexpr (H >= 1) {
        const bool up = (lane & H) != 0;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float lo = v[i], hi = v[i + H];
            const float keep = up ? hi : lo;
            const float send = up ? lo : hi;
            v[i] = keep + shfl_xor(send, H);
        }
        reduce_scatter<H / 2, N>(v, lane);
    }
}

struct MuseAttnArgs {
    const uint16_t*      q;      long long q_rs, q_hs;
    const unsigned char* kv;     long long kv_sb, kv_sh;
    const int*           bt;     long long bt_rs;
    const int*           seqused;
    const int*           cu;
    const float*         kdes;
    const float*         vdes;
    const uint16_t*      gate;   long long g_rs, g_hs;
    uint16_t*            out;    long long o_rs, o_hs;
    const int*           tpar;
    float*               part;
    int*                 tinfo;
    float qscale;
    int   max_blocks, n_seq, q_len, tps, kv_heads, window, causal, n_split;
};
static_assert(sizeof(MuseAttnArgs) <= RAD_CHAIN_KARG_OFF,
              "MuseAttnArgs must fit before RAD_CHAIN_KARG_OFF");

template <int BQ>
__device__ void find_tile(const int* cu, int n_seq, int tile, int* s_scan, int* s_res,
                          int& s_out, int& lt_out) {
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) { s_res[0] = -1; s_res[1] = 0; }
    __syncthreads();
    int base = 0;
    for (int c0 = 0; c0 < n_seq; c0 += kThreads) {
        const int s = c0 + tid;
        int nt = 0;
        if (s < n_seq) {
            const int ql = cu[s + 1] - cu[s];
            nt = ql > 0 ? (ql + BQ - 1) / BQ : 0;
        }
        int x = nt;
        for (int d = 1; d < 32; d <<= 1) {
            const int y = shfl_up(x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) s_scan[wave] = x;
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < kWaves; ++w) {
            const int v = s_scan[w];
            before += (w < wave) ? v : 0;
            total += v;
        }
        const int incl = base + before + x;
        if (nt > 0 && tile >= incl - nt && tile < incl) {
            s_res[0] = s;
            s_res[1] = tile - (incl - nt);
        }
        base += total;
        __syncthreads();
        if (s_res[0] >= 0 || base > tile) break;
    }
    s_out = s_res[0];
    lt_out = s_res[1];
}

template <int GQA, int KV8, bool TREE, bool GATED>
__device__ __forceinline__ void attn_body(MuseAttnArgs A) {
    constexpr int BQ        = kR / GQA;               /* 2 (gqa16), 4 (gqa8), 8 (gqa4) */
    constexpr int ESZ       = KV8 ? 1 : 2;
    constexpr int TAIL      = KV8 ? 4 : 0;
    constexpr int KEY_BYTES = 2 * kHD * ESZ + TAIL;   /* 512 (bf16) or 260 (i8) */
    constexpr int TILE_U4   = kBK * KEY_BYTES / 16;   /* 1024 (bf16) or 520 (i8) */
    constexpr int NPT       = (TILE_U4 + kThreads - 1) / kThreads;  /* 4 or 3 */
    constexpr int BLK_U4    = 16 * KEY_BYTES / 16;    /* 512 (bf16) or 260 (i8) */
    constexpr int NB        = kBK / 16;               /* 2 paged blocks per tile */

    __shared__ uint4 s_kv[NPT * kThreads];
    __shared__ int   s_scan[kWaves];
    __shared__ int   s_res[2];
    __shared__ int   s_tpar[TREE ? 64 : 1];

    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int tile = (int)blockIdx.x, kh = (int)blockIdx.y, z = (int)blockIdx.z;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    const int pfirst = lt * BQ;
    const int npos   = s >= 0 ? imax(0, imin(BQ, qlen - pfirst)) : 0;
    if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
        A.tinfo[2 * tile]     = tokb + pfirst;
        A.tinfo[2 * tile + 1] = npos;
    }
    if (npos <= 0) return;

    if constexpr (TREE) {
        if (A.tpar) {
            const int nst = imin(qlen, 64);
            for (int r = tid; r < nst; r += kThreads) s_tpar[r] = A.tpar[tokb + r];
            __syncthreads();
        }
    }

    const int tok0        = tokb + pfirst;
    const int qbase       = ctx - qlen + pfirst;
    const int plast       = qbase + npos - 1;
    const int causal      = A.causal;
    const int window      = A.window;
    const int tbase       = ctx - qlen;
    const int window_base = (TREE && A.tpar) ? tbase : qbase;

    int hi = causal ? (plast + 1) : ctx;
    if (!causal && window > 0) hi = imin(hi, plast + window);
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = window > 0 ? imax(0, window_base - window + 1) : 0;
    const int lo_a = lo & ~(kBK - 1);
    const int nkt  = hi > lo_a ? (hi - lo_a + kBK - 1) / kBK : 0;
    const int per  = (nkt + A.n_split - 1) / A.n_split;
    const int kt_lo = imin(nkt, z * per), kt_hi = imin(nkt, kt_lo + per);

    const float kds = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;

    float qf[kRW][kEL], o[kRW][kEL], m[kRW], l[kRW];
    int   pos[kRW];
    bool  val[kRW];
    uint64_t tm[kRW];
    int   wq[kRW];
    bool  tr[kRW];
#pragma unroll
    for (int i = 0; i < kRW; ++i) {
        const int r = wave * kRW + i, p = r / GQA, g = r - p * GQA;
        val[i] = p < npos;
        pos[i] = qbase + p;
        m[i]   = -__builtin_inff();
        l[i]   = 0.0f;
        tm[i]  = 0;
        wq[i]  = pos[i];
        tr[i]  = false;
        if constexpr (TREE) {
            const int rel = pfirst + p;
            if (A.tpar && val[i] && rel < 64) {
                int pj = s_tpar[rel];
                if (pj != -2) {
                    uint64_t mk = 1ull << rel;
                    int dep = 0;
                    for (int at = rel; pj >= 0 && pj < at; ) {
                        mk |= 1ull << pj;
                        ++dep;
                        at = pj;
                        pj = s_tpar[pj];
                    }
                    tr[i] = true;
                    tm[i] = mk;
                    wq[i] = tbase + dep;
                }
            }
        }
        const uint16_t* qp = A.q + (long long)(tok0 + (val[i] ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs;
        const float qs = A.qscale * kds;
        float f[kEL] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (val[i]) bf16x4(*(const uint2*)(qp + lane * 4), f);
#pragma unroll
        for (int e = 0; e < kEL; ++e) { qf[i][e] = f[e] * qs; o[i][e] = 0.0f; }
    }

    uint4 pre[NPT];
    bool  pre_ok[NB];
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * kBK;
        const unsigned char* src[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int lb = (k0 >> 4) + b;
            int blk = -1;
            if (lb < A.max_blocks && (lb << 4) < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
            pre_ok[b] = blk >= 0;
            src[b] = A.kv + ((long long)(blk >= 0 ? blk : 0) * A.kv_sb +
                             (long long)kh * A.kv_sh) * ESZ;
        }
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            if constexpr (TAIL) {
                const int gi  = tid + i * kThreads;
                const int b   = gi >= BLK_U4 ? NB - 1 : 0;
                const int off = gi - b * BLK_U4;
                pre[i] = make_uint4(0u, 0u, 0u, 0u);
                if (gi < TILE_U4 && pre_ok[b]) pre[i] = ((const uint4*)src[b])[off];
            } else {
                const int b   = (i * kThreads) / BLK_U4;
                const int off = tid + i * kThreads - b * BLK_U4;
                pre[i] = pre_ok[b] ? ((const uint4*)src[b])[off] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const unsigned char* sb = (const unsigned char*)s_kv;
    if (kt_lo < kt_hi) fetch(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPT; ++i) s_kv[tid + i * kThreads] = pre[i];
        const bool ok0 = pre_ok[0], ok1 = pre_ok[NB - 1];
        __syncthreads();
        const int k0 = lo_a + kt * kBK;
        if (kt + 1 < kt_hi) fetch(kt + 1);

        const int  jl  = lane;
        const int  kk  = k0 + jl;
        const bool kok = (jl < 16 ? ok0 : ok1) && kk >= lo && kk < hi;

        auto row_step = [&](auto ic) __attribute__((always_inline)) {
            constexpr int i = decltype(ic)::value;
            if (!val[i]) return;
            float sc[kBK];
#pragma unroll
            for (int j = 0; j < kBK; ++j) {
                const unsigned char* row = sb + j * KEY_BYTES;
                float k[kEL];
                lds4<KV8>(row, lane * 4, k);
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < kEL; ++e) acc = __builtin_fmaf(qf[i][e], k[e], acc);
                if constexpr (KV8) acc *= f16_at(row + 2 * kHD);
                sc[j] = acc;
            }
            reduce_scatter<16, kBK>(sc, lane);
            const int pq = pos[i];
            bool vis = kok && (causal ? kk <= pq : true);
            if constexpr (TREE)
                if (tr[i] && vis && kk >= tbase) vis = ((tm[i] >> (kk - tbase)) & 1ull) != 0;
            const int wpq = TREE ? wq[i] : pq;
            if (window > 0)
                vis = vis && (wpq - kk < window) && (causal || kk - wpq < window);
            const float sv = vis ? sc[0] : -__builtin_inff();
            const float mn = __builtin_fmaxf(m[i], wave_max(sv));
            if (mn == -__builtin_inff()) return;
            const float corr = ex2(m[i] - mn);
            const float p    = vis ? ex2(sv - mn) : 0.0f;
            l[i] = l[i] * corr + wave_sum(p);
#pragma unroll
            for (int e = 0; e < kEL; ++e) o[i][e] *= corr;
#pragma unroll
            for (int j = 0; j < kBK; ++j) {
                const float pj = readlane(p, j);
                if (pj != 0.0f) {
                    const unsigned char* row = sb + j * KEY_BYTES;
                    const float pv = KV8 ? pj * f16_at(row + 2 * kHD + 2) : pj;
                    float v[kEL];
                    lds4<KV8>(row, kHD + lane * 4, v);
#pragma unroll
                    for (int e = 0; e < kEL; ++e) o[i][e] = __builtin_fmaf(pv, v[e], o[i][e]);
                }
            }
            m[i] = mn;
        };
        StaticFor<0, kRW>::run(row_step);
    }

#pragma unroll
    for (int i = 0; i < kRW; ++i) {
        if (!val[i]) continue;
        const int r = wave * kRW + i, p = r / GQA, g = r - p * GQA;
        if (A.n_split == 1) {
            const float inv = l[i] > 0.0f ? vds / l[i] : 0.0f;
            uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;
            float aout[kEL];
#pragma unroll
            for (int e = 0; e < kEL; ++e) aout[e] = o[i][e] * inv;
            if constexpr (GATED) {
                const uint16_t* gp = A.gate + (long long)(tok0 + p) * A.g_rs +
                                     (long long)(kh * GQA + g) * A.g_hs;
                const uint2 gw = *(const uint2*)(gp + lane * 4);
                *(uint2*)(op + lane * 4) = gate_pack4(aout, gw);
            } else {
                *(uint2*)(op + lane * 4) = pack4(aout);
            }
        } else {
            const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * kR + r;
            float* pp = A.part + slot * (kHD + 4);
            if (lane == 0) { pp[kHD] = m[i]; pp[kHD + 1] = l[i]; }
            if (m[i] == -__builtin_inff()) continue;
            *(float4*)(pp + lane * 4) = make_float4(o[i][0] * vds, o[i][1] * vds,
                                                    o[i][2] * vds, o[i][3] * vds);
        }
    }
}

template <int GQA, bool GATED>
__device__ __forceinline__ void merge_body(MuseAttnArgs A) {
    const int tile = (int)blockIdx.x, kh = (int)blockIdx.y;
    const int lane = lane_id(), wave = (int)(threadIdx.x >> 5);
    const int tok0 = A.tinfo[2 * tile], npos = A.tinfo[2 * tile + 1];
    const int ns   = A.n_split;
    const float ninf = -__builtin_inff();

    for (int r = wave; r < npos * GQA; r += kWaves) {
        const int p = r / GQA, g = r - p * GQA;
        const long long base = ((long long)tile * A.kv_heads + kh) * ns * kR + r;
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;

        float m0 = ninf, m1 = ninf, l0 = 0.0f, l1 = 0.0f;
        if (lane < ns) {
            const float* pp = A.part + (base + (long long)lane * kR) * (kHD + 4);
            m0 = pp[kHD]; l0 = pp[kHD + 1];
        }
        if (lane + 32 < ns) {
            const float* pp = A.part + (base + (long long)(lane + 32) * kR) * (kHD + 4);
            m1 = pp[kHD]; l1 = pp[kHD + 1];
        }
        const float mt = wave_max(__builtin_fmaxf(m0, m1));
        if (mt == ninf) {
            *(uint2*)(op + lane * 4) = make_uint2(0u, 0u);
            continue;
        }
        const float w0  = ex2(m0 - mt), w1 = ex2(m1 - mt);
        const float lt  = wave_sum(__builtin_fmaf(l0, w0, l1 * w1));
        const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;

        float acc[kEL] = { 0.0f, 0.0f, 0.0f, 0.0f };
        uint64_t live = (uint64_t)__builtin_amdgcn_ballot_w32(w0 != 0.0f) |
                        ((uint64_t)__builtin_amdgcn_ballot_w32(w1 != 0.0f) << 32);

        auto take = [&](int (&zi)[4], float (&wj)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool have = live != 0;
                zi[j] = have ? __builtin_ctzll(live) : zi[0];
                live &= have ? live - 1 : live;
                wj[j] = readlane(zi[j] < 32 ? w0 : w1, zi[j] & 31);
                if (!have) wj[j] = 0.0f;
            }
        };
        auto load = [&](const int (&zi)[4], float4 (&v)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float* pp = A.part + (base + (long long)zi[j] * kR) * (kHD + 4);
                v[j] = *(const float4*)(pp + lane * 4);
            }
        };
        auto fold = [&](const float (&wj)[4], const float4 (&v)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[0] = __builtin_fmaf(wj[j], v[j].x, acc[0]);
                acc[1] = __builtin_fmaf(wj[j], v[j].y, acc[1]);
                acc[2] = __builtin_fmaf(wj[j], v[j].z, acc[2]);
                acc[3] = __builtin_fmaf(wj[j], v[j].w, acc[3]);
            }
        };

        if (live) {
            int za[4], zb[4];
            float wa[4], wb[4];
            float4 va[4], vb[4];
            take(za, wa);
            load(za, va);
            while (true) {
                const bool more_b = live != 0;
                if (more_b) { take(zb, wb); load(zb, vb); }
                fold(wa, va);
                if (!more_b) break;
                const bool more_a = live != 0;
                if (more_a) { take(za, wa); load(za, va); }
                fold(wb, vb);
                if (!more_a) break;
            }
        }
        float aout[kEL];
#pragma unroll
        for (int e = 0; e < kEL; ++e) aout[e] = acc[e] * inv;
        if constexpr (GATED) {
            const uint16_t* gp = A.gate + (long long)(tok0 + p) * A.g_rs +
                                 (long long)(kh * GQA + g) * A.g_hs;
            const uint2 gw = *(const uint2*)(gp + lane * 4);
            *(uint2*)(op + lane * 4) = gate_pack4(aout, gw);
        } else {
            *(uint2*)(op + lane * 4) = pack4(aout);
        }
    }
}

template <int GQA, int KV8, bool TREE, bool GATED>
__global__ __launch_bounds__(kThreads) void muse_attn_kernel(MuseAttnArgs A) {
    attn_body<GQA, KV8, TREE, GATED>(A);
}
template <int GQA, int KV8, bool TREE, bool GATED>
__global__ __launch_bounds__(kThreads) void r4dchain_muse_attn(MuseAttnArgs A) {
    r4d_chain_wait();
    attn_body<GQA, KV8, TREE, GATED>(A);
    r4d_chain_done();
}

template <int GQA, bool GATED>
__global__ __launch_bounds__(kThreads) void muse_merge_kernel(MuseAttnArgs A) {
    merge_body<GQA, GATED>(A);
}
template <int GQA, bool GATED>
__global__ __launch_bounds__(kThreads) void r4dchain_muse_merge(MuseAttnArgs A) {
    r4d_chain_wait();
    merge_body<GQA, GATED>(A);
    r4d_chain_done();
}

static bool head_view(const RadTensor* t, int64_t heads, int64_t hd,
                      int64_t* rows, int64_t* rs, int64_t* hs) {
    if (!t || !t->data) return false;
    if (t->rank >= 3) {
        const uint32_t k = t->rank;
        if (t->shape[k - 1] != hd || t->shape[k - 2] != heads || t->stride[k - 1] != 1)
            return false;
        int64_t n = 1;
        for (uint32_t i = 0; i + 2 < k; ++i) n *= t->shape[i];
        for (uint32_t i = 0; i + 3 < k; ++i)
            if (t->shape[i] > 1 && t->stride[i] != t->stride[i + 1] * t->shape[i + 1])
                return false;
        *rows = n; *rs = t->stride[k - 3]; *hs = t->stride[k - 2];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * hd || t->stride[1] != 1) return false;
        *rows = t->shape[0]; *rs = t->stride[0]; *hs = hd;
        return true;
    }
    if (t->rank == 1) {
        if (t->shape[0] % (heads * hd)) return false;
        *rows = t->shape[0] / (heads * hd); *rs = heads * hd; *hs = hd;
        return true;
    }
    return false;
}

static constexpr int64_t part_bytes() {
    return (int64_t)kPartBudget * kR * (kHD + 4) * (int64_t)sizeof(float);
}
static constexpr int64_t scratch_need() {
    return part_bytes() + (int64_t)kTinfoMax * 2 * (int64_t)sizeof(int);
}

static int env_attn_budget() {
    static const int v = [] {
        const char* s = std::getenv("R4D_MUSE_ATTN_BUDGET");
        if (!s || !*s) return 0;
        const int n = std::atoi(s);
        return n > 0 ? (n > kPartBudget ? kPartBudget : n) : 0;
    }();
    return v;
}

template <int GQA, int KV8, bool TREE, bool GATED>
static int launch_muse_attn(const RadArgs* a, RadStream stream) {
    constexpr int BQ     = kR / GQA;
    constexpr int ESZ    = KV8 ? 1 : 2;
    constexpr int SLOT_E = 2 * kHD + (KV8 ? 4 : 0);
    constexpr int kMinOpds = 8 + (GATED ? 1 : 0) + (TREE ? 1 : 0);
    if (!a || a->n_t < kMinOpds) return R4D_NO(RAD_E_INVAL);

    const RadTensor* q  = r4d_opt(a, 0);
    const RadTensor* kv = r4d_opt(a, 1);
    const RadTensor* bt = r4d_opt(a, 2);
    const RadTensor* su = r4d_opt(a, 3);
    const RadTensor* kd = r4d_opt(a, 4);
    const RadTensor* vd = r4d_opt(a, 5);
    const RadTensor* cu = r4d_opt(a, 6);
    const RadTensor* gt = GATED ? r4d_opt(a, 7) : nullptr;
    const RadTensor* o  = r4d_opt(a, GATED ? 8 : 7);
    const RadTensor* tp = TREE ? r4d_opt(a, GATED ? 9 : 8) : nullptr;
    if (!q || !kv || !bt || !su || !o) return R4D_NO(RAD_E_INVAL);
    if (GATED && (!gt || !gt->data)) return R4D_NO(RAD_E_INVAL);
    if (TREE && (!tp || !tp->data)) return R4D_NO(RAD_E_INVAL);

    const long long causal = r4d_geti_or(a, "causal", 1);
    if (r4d_geti_or(a, "head_dim", kHD) != kHD || r4d_geti_or(a, "gqa", GQA) != GQA ||
        r4d_geti_or(a, "block_size", 16) != 16)
        return R4D_NO(RAD_E_SHAPE);
    if ((GATED || TREE) ? (causal != 1) : (causal != 0 && causal != 1))
        return R4D_NO(RAD_E_SHAPE);
    const long long window = r4d_geti_or(a, "window", 0);
    if (window < 0 || window > (1ll << 30)) return R4D_NO(RAD_E_SHAPE);

    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (GATED && gt->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (kv->dtype != (uint32_t)(KV8 ? RAD_I8 : RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (TREE && (tp->dtype != RAD_I32 || !r4d_contig(tp))) return R4D_NO(RAD_E_DTYPE);
    if ((kd && kd->dtype != RAD_F32) || (vd && vd->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);

    if (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != SLOT_E) return R4D_NO(RAD_E_SHAPE);
    if (kv->stride[3] != 1 || kv->stride[2] != SLOT_E) return R4D_NO(RAD_E_STRIDE);
    const int64_t kvh = kv->shape[1];
    if (kvh <= 0 || kvh > 65535) return R4D_NO(RAD_E_SHAPE);
    const int64_t qh = kvh * GQA;

    int64_t rows = 0, q_rs = 0, q_hs = 0;
    int64_t grows = 0, g_rs = 0, g_hs = 0;
    int64_t orows = 0, o_rs = 0, o_hs = 0;
    if (!head_view(q, qh, kHD, &rows, &q_rs, &q_hs) ||
        !head_view(o, qh, kHD, &orows, &o_rs, &o_hs))
        return R4D_NO(RAD_E_SHAPE);
    if (GATED && !head_view(gt, qh, kHD, &grows, &g_rs, &g_hs))
        return R4D_NO(RAD_E_SHAPE);
    if ((GATED && grows < rows) || orows < rows) return R4D_NO(RAD_E_SHAPE);
    if (TREE && r4d_numel(tp) < rows) return R4D_NO(RAD_E_SHAPE);
    const int64_t n_seq = r4d_numel(su);
    if (rows == 0) return RAD_OK;
    if (n_seq <= 0 || n_seq > (1 << 24)) return R4D_NO(RAD_E_SHAPE);

    int64_t max_blocks = 0, bt_rs = 0;
    if (bt->rank >= 2) {
        if (bt->stride[bt->rank - 1] != 1) return R4D_NO(RAD_E_STRIDE);
        max_blocks = bt->shape[bt->rank - 1];
        bt_rs = bt->stride[bt->rank - 2];
        if (r4d_numel(bt) / max_blocks < n_seq) return R4D_NO(RAD_E_SHAPE);
    } else {
        max_blocks = r4d_numel(bt) / n_seq;
        bt_rs = max_blocks;
    }
    if (max_blocks <= 0 || max_blocks > (1 << 26)) return R4D_NO(RAD_E_SHAPE);
    if ((kd && r4d_numel(kd) < n_seq * kvh) || (vd && r4d_numel(vd) < n_seq * kvh))
        return R4D_NO(RAD_E_SHAPE);

    if (!rad_ptr_aligned(q->data, 8) || !rad_ptr_aligned(o->data, 8) ||
        ((q_rs | q_hs | o_rs | o_hs) & 3) != 0)
        return R4D_NO(RAD_E_ALIGN);
    if (GATED && (!rad_ptr_aligned(gt->data, 8) || ((g_rs | g_hs) & 3) != 0))
        return R4D_NO(RAD_E_ALIGN);
    if (!rad_ptr_aligned(kv->data, 16) ||
        ((kv->stride[0] * ESZ) & 15) != 0 || ((kv->stride[1] * ESZ) & 15) != 0)
        return R4D_NO(RAD_E_ALIGN);

    int64_t nt = 0, tps = 0, qlen_u = 0;
    if (!cu) {
        if (rows % n_seq) return R4D_NO(RAD_E_SHAPE);
        qlen_u = rows / n_seq;
        tps = (qlen_u + BQ - 1) / BQ;
        nt = n_seq * tps;
    } else {
        if (r4d_numel(cu) != n_seq + 1) return R4D_NO(RAD_E_SHAPE);
        int64_t qmax = r4d_geti_or(a, "q_len", rows);
        if (qmax <= 0 || qmax > rows) qmax = rows;
        const int64_t b1 = (rows + n_seq * (BQ - 1)) / BQ;
        const int64_t b2 = n_seq * ((qmax + BQ - 1) / BQ);
        nt = b1 < b2 ? b1 : b2;
    }
    if (nt <= 0) return RAD_OK;
    if (nt > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);

    /* Keep chained split-KV launches inside v2.11.0 chain_room() (<= 384 waves / <= 128 blocks
     * on 64-CU gfx1201): 32 blocks (256 waves) for sliding window chains with 0 barrier directly
     * behind 16-block muse_qk_norm_rope_kv (128 + 256 = 384 waves); 48 blocks (384 waves) for
     * full attention saturates 48..64 CUs while remaining chain_room()-legal. */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    int budget = env_attn_budget();
    if (budget <= 0) {
        if (chain) budget = (window > 0) ? 32 : 48;
        else       budget = kPartBudget;
    }

    int64_t ns = 1;
    const int64_t pairs = nt * kvh;
    if (nt <= kTinfoMax && pairs < budget) {
        ns = budget / pairs;
        if (ns > kMaxSplit) ns = kMaxSplit;
        const int64_t span = window > 0 ? window + BQ
                                        : r4d_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t nkt = (span + kBK - 1) / kBK + 1;
        if (ns > nkt / 2) ns = nkt / 2;
        if (ns < 1) ns = 1;
        if (ns > 1 && (!a->scratch || a->scratch_bytes < scratch_need() ||
                       !rad_ptr_aligned(a->scratch, 16)))
            ns = 1;
    }

    MuseAttnArgs A{};
    A.q       = (const uint16_t*)q->data;        A.q_rs  = q_rs;  A.q_hs  = q_hs;
    A.kv      = (const unsigned char*)kv->data;  A.kv_sb = kv->stride[0]; A.kv_sh = kv->stride[1];
    A.bt      = (const int*)bt->data;            A.bt_rs = bt_rs;
    A.seqused = (const int*)su->data;
    A.cu      = cu ? (const int*)cu->data : nullptr;
    A.kdes    = kd ? (const float*)kd->data : nullptr;
    A.vdes    = vd ? (const float*)vd->data : nullptr;
    A.gate    = GATED ? (const uint16_t*)gt->data : nullptr;
    A.g_rs    = GATED ? g_rs : 0;
    A.g_hs    = GATED ? g_hs : 0;
    A.out     = (uint16_t*)o->data;              A.o_rs  = o_rs;  A.o_hs  = o_hs;
    A.tpar    = TREE ? (const int*)tp->data : nullptr;
    A.part    = ns > 1 ? (float*)a->scratch : nullptr;
    A.tinfo   = ns > 1 ? (int*)((char*)a->scratch + part_bytes()) : nullptr;
    const double scale = r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHD));
    A.qscale     = (float)(scale * 1.4426950408889634);
    A.max_blocks = (int)max_blocks;
    A.n_seq      = (int)n_seq;
    A.q_len      = (int)qlen_u;
    A.tps        = (int)tps;
    A.kv_heads   = (int)kvh;
    A.window     = (int)window;
    A.causal     = (int)causal;
    A.n_split    = (int)ns;

    const dim3 grid((uint32_t)nt, (uint32_t)kvh, (uint32_t)ns);
    int rc = chain
        ? R4D_EMIT(stream, (r4dchain_muse_attn<GQA, KV8, TREE, GATED>), grid, dim3(kThreads), 0, A)
        : R4D_EMIT(stream, (muse_attn_kernel<GQA, KV8, TREE, GATED>),   grid, dim3(kThreads), 0, A);
    if (rc != RAD_OK) return rc;
    if (ns > 1) {
        const dim3 mgrid((uint32_t)nt, (uint32_t)kvh);
        rc = chain
            ? R4D_EMIT(stream, (r4dchain_muse_merge<GQA, GATED>), mgrid, dim3(kThreads), 0, A)
            : R4D_EMIT(stream, (muse_merge_kernel<GQA, GATED>),   mgrid, dim3(kThreads), 0, A);
    }
    return rc;
}

}  /* namespace muse_attn */

extern "C" int64_t r4d_rad_muse_attn_paged_gate_scratch(const RadArgs*) {
    return muse_attn::scratch_need();
}

/* Trunk fused sigmoid-gate attention (gqa=16 TP1/TP2, gqa=8 TP4). */
extern "C" int r4d_rad_muse_attn_paged_gate_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, false, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, false, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, false, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, false, true>(a, s);
}

/* Trunk fused sigmoid-gate DFlash-2 tree verify attention (gqa=16 TP1/TP2, gqa=8 TP4). */
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, true, true>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gate_tree_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, true, true>(a, s);
}

/* Stock-schema attn_paged_qrow_tree (non-gated fallback for --draft-tree, gqa=16 and gqa=8). */
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa16_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 0, true, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa16_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<16, 1, true, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa8_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 0, true, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_qrow_tree_gqa8_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<8, 1, true, false>(a, s);
}

/* Stock-schema attn_paged (chained windowed decode/verify for DFlash-2 gqa=4). */
extern "C" int r4d_rad_muse_attn_paged_gqa4w_bf16(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<4, 0, false, false>(a, s);
}
extern "C" int r4d_rad_muse_attn_paged_gqa4w_i8(const RadArgs* a, RadStream s) {
    return muse_attn::launch_muse_attn<4, 1, false, false>(a, s);
}
