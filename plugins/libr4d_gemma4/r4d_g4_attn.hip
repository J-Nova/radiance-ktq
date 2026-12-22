// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_attn.hip -- chained RDNA 4 (gfx1201) split-KV paged attention kernels for Gemma 4 Dense:
 *   1. g4_attn_h256_wmma (attn_paged & attn_paged_qrow, head_dim=256, gqa=4/8, window >= 1):
 *      0-spill NS=2 DQ=128 split-KV BF16/F16 WMMA decode/verify (256 threads = 8 waves,
 *      4 row groups x 2 head-dim slices = 64 query rows/WG, ~29 KiB LDS) + chained merge.
 *      Replaces unchained scalar attn_window on Gemma 4 E4B (gqa=4, W=512) & E2B (gqa=8, W=512).
 *   2. g4_attn_h512_scalar (attn_paged_qrow gqa=16 & attn_paged gqa=4/8/16, head_dim=512):
 *      Chained 0-spill scalar split-KV decode/verify (R=16, BK=16, 256 threads) + chained merge.
 *      Eliminates 12B TP1 gqa=16 qrow chain breaks and E4B/E2B global attn_paged drains.
 *
 * Uses ext_vector_type staging registers (g4_u32x4) to prevent LLVM 22/24 scratch promotion.
 * Must compile with -ffp-contract=off.
 */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_g4_attn.hip requires wave32 (RDNA)"
#endif

namespace g4_attn {

constexpr int kThreads       = 256;
constexpr int kWaves         = kThreads / 32;
constexpr int kTinfoMax      = 128;
constexpr int kMaxSplit      = 64;
constexpr int kH256R         = 64;   /* RG=4 x 16 query rows per WG (NS=2, DQ=128) */
constexpr int kH512R         = 16;   /* RW=2 x 8 waves = 16 query rows per WG */
constexpr int kH256PartCap   = 128;  /* unbounded split-KV block budget for h256 WMMA */
constexpr int kH256PartBound = 32;   /* bounded chain_room() budget (32 * 8 = 256 waves) */
constexpr int kH512PartCap   = 192;  /* unbounded split-KV block budget for h512 scalar */
constexpr int kH512PartBound = 48;   /* bounded chain_room() budget (48 * 8 = 384 waves) */

typedef short        v8s   __attribute__((ext_vector_type(8)));
typedef float        v8f   __attribute__((ext_vector_type(8)));
typedef _Float16     v8h   __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

struct G4AttnArgs {
    const uint16_t*      q;
    long long            q_rs;
    long long            q_hs;
    const unsigned char* kv;
    long long            kv_sb;
    long long            kv_sh;
    const int*           bt;
    long long            bt_rs;
    const int*           seqused;
    const int*           cu;
    const float*         kdes;
    const float*         vdes;
    uint16_t*            out;
    long long            o_rs;
    long long            o_hs;
    float*               part;
    int*                 tinfo;
    float                qscale;
    int                  max_blocks;
    int                  n_seq;
    int                  q_len;
    int                  tps;
    int                  kv_heads;
    int                  causal;
    int                  window;
    int                  n_split;
    int                  _pad0;
    int                  _pad1;
};
static_assert(std::is_trivially_copyable_v<G4AttnArgs>, "G4AttnArgs must be POD");
static_assert(sizeof(G4AttnArgs) <= RAD_CHAIN_KARG_OFF, "G4AttnArgs exceeds chain kernarg budget");

/* ================================================================== device helpers */

__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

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

__device__ __forceinline__ float wave_max_f(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, d));
    return v;
}

__device__ __forceinline__ float wave_sum_f(float v) {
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

__device__ __forceinline__ u32x4 ld_u32x4(const void* p) {
    return *reinterpret_cast<const u32x4*>(p);
}

__device__ __forceinline__ u32x4 zero_u32x4() {
    return (u32x4){ 0u, 0u, 0u, 0u };
}

__device__ __forceinline__ unsigned bf16_rtne(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ unsigned pack2(float a, float b) {
    return bf16_rtne(a) | (bf16_rtne(b) << 16);
}

__device__ __forceinline__ void bf16x4(uint2 w, float (&f)[4]) {
    f[0] = __uint_as_float(w.x << 16);
    f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16);
    f[3] = __uint_as_float(w.y & 0xffff0000u);
}

__device__ __forceinline__ void i8x4(unsigned w, float (&f)[4]) {
    f[0] = (float)(signed char)(w & 0xffu);
    f[1] = (float)(signed char)((w >> 8) & 0xffu);
    f[2] = (float)(signed char)((w >> 16) & 0xffu);
    f[3] = (float)(signed char)(w >> 24);
}

__device__ __forceinline__ float f16_at(const unsigned char* p) {
    return (float)__builtin_bit_cast(_Float16, *reinterpret_cast<const unsigned short*>(p));
}

__device__ __forceinline__ unsigned f16_bits(float f) {
    if (f == f) f = __builtin_fminf(__builtin_fmaxf(f, -65504.0f), 65504.0f);
    return (unsigned)__builtin_bit_cast(unsigned short, (_Float16)f);
}

__device__ __forceinline__ unsigned f16x2_exact(float a, float b) {
#if defined(__GFX12__)
    return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(a, b));
#else
    return f16_bits(a) | (f16_bits(b) << 16);
#endif
}

__device__ __forceinline__ void bf16x8_f16(u32x4 w, unsigned (&h)[8]) {
    const unsigned in[4] = { w[0], w[1], w[2], w[3] };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        h[2 * q]     = f16_bits(__uint_as_float(in[q] << 16));
        h[2 * q + 1] = f16_bits(__uint_as_float(in[q] & 0xffff0000u));
    }
}

__device__ __forceinline__ void i8x16_bf16(u32x4 w, unsigned (&h)[16]) {
    const unsigned in[4] = { w[0], w[1], w[2], w[3] };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float f[4];
        i8x4(in[q], f);
#pragma unroll
        for (int e = 0; e < 4; ++e) h[q * 4 + e] = __float_as_uint(f[e]) >> 16;
    }
}

template <int KV8>
__device__ __forceinline__ void lds4(const unsigned char* row, int e, float (&f)[4]) {
    if constexpr (KV8 == 2) i8x4(*reinterpret_cast<const unsigned*>(row + e), f);
    else                    bf16x4(*reinterpret_cast<const uint2*>(row + 2 * e), f);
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

template <int I> struct Ic { static constexpr int value = I; };
template <int I, int N> struct StaticFor {
    template <typename F> __device__ __forceinline__ static void run(F& f) {
        if constexpr (I < N) {
            f(Ic<I>{});
            StaticFor<I + 1, N>::run(f);
        }
    }
};

template <int BQ>
__device__ void find_tile(const int* cu, int n_seq, int tile, int* s_scan, int* s_res,
                          int& s_out, int& lt_out) {
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) { s_res[0] = -1; s_res[1] = 0; }
    lds_barrier();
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
        lds_barrier();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            const int v = s_scan[w];
            before += (w < wave) ? v : 0;
            total  += v;
        }
        const int incl = base + before + x;
        if (nt > 0 && tile >= incl - nt && tile < incl) {
            s_res[0] = s;
            s_res[1] = tile - (incl - nt);
        }
        base += total;
        lds_barrier();
        if (s_res[0] >= 0 || base > tile) break;
    }
    s_out  = s_res[0];
    lt_out = s_res[1];
}

/* ================================================================== h256 WMMA split-KV decode */

template <int GQA, int KV8>
__device__ __forceinline__ void g4_attn_h256_wmma_body(G4AttnArgs A) {
    constexpr int HD  = 256;
    constexpr int DQ  = 128;
    constexpr int NS  = 2;
    constexpr int RG  = kWaves / NS;  /* 4 row groups */
    constexpr int R   = RG * 16;      /* 64 query rows per WG */
    constexpr int BQ  = R / GQA;      /* 16 for gqa=4, 8 for gqa=8 */
    constexpr int KS  = HD * 2 + 16;  /* 528 B */
    constexpr int VS  = 48;           /* 16 f16 keys + 16 B pad */
    constexpr int ESZ = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT = 2 * HD * ESZ + (KV8 == 2 ? 4 : 0);
    constexpr int CW   = 16 / ESZ;
    constexpr int NCH  = HD / CW;
    constexpr int NKI  = 16 * NCH;
    constexpr int NVI  = 8 * NCH;
    constexpr int KPT  = (NKI + kThreads - 1) / kThreads;
    constexpr int VPT  = (NVI + kThreads - 1) / kThreads;
    static_assert(R == kH256R && R % GQA == 0, "h256 WMMA geometry mismatch");

    __shared__ u32x4    s_k[16 * KS / 16];
    __shared__ u32x4    s_vt[HD * VS / 16];
    __shared__ float4   s_x[kWaves * 32 * 2];
    __shared__ unsigned s_sc[KV8 == 2 ? 16 : 1];
    __shared__ int      s_scan[kWaves];
    __shared__ int      s_res[2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int rg   = wave / NS;
    const int sl   = wave - rg * NS;
    const int tile = (int)(uint32_t)blockIdx.x;
    const int kh   = (int)(uint32_t)blockIdx.y;
    const int z    = (int)(uint32_t)blockIdx.z;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s  = tile / A.tps;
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

    const int tok0  = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    int hi = A.causal ? plast + 1 : ctx;
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a = lo & ~15;
    const int nkt  = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    const int per   = (nkt + A.n_split - 1) / A.n_split;
    const int kt_lo = imin(nkt, z * per);
    const int kt_hi = imin(nkt, kt_lo + per);

    const float kds    = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = A.qscale * kds;

    const int n    = lane & 15;
    const int h    = lane >> 4;
    const int r    = rg * 16 + n;
    const int p    = r / GQA;
    const int g    = r - p * GQA;
    const bool rval = p < npos;
    const int pos  = qbase + p;

    v8s qf[DQ / 16];
    {
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int kc = 0; kc < DQ / 16; ++kc) {
            if (rval) {
                const uint2 q0 = *reinterpret_cast<const uint2*>(qp + kc * 16);
                const uint2 q1 = *reinterpret_cast<const uint2*>(qp + kc * 16 + 4);
                const u32x4 w  = (u32x4){ q0.x, q0.y, q1.x, q1.y };
                qf[kc] = __builtin_bit_cast(v8s, w);
            } else {
                qf[kc] = (v8s)(short)0;
            }
        }
    }

    v8f oacc[DQ / 16];
#pragma unroll
    for (int mc = 0; mc < DQ / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m = -__builtin_inff();
    float l = 0.0f;

    u32x4    pk[KPT];
    u32x4    pv[VPT][2];
    unsigned psc = 0u;
    bool     pre_ok = false;

    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = blk >= 0;
        const unsigned char* base =
            A.kv + ((long long)(blk >= 0 ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            const int idx = tid + j * kThreads;
            pk[j] = zero_u32x4();
            if (pre_ok && idx < NKI) {
                const int key = idx / NCH;
                const int ch  = idx - key * NCH;
                pk[j] = ld_u32x4(base + key * SLOT + ch * 16);
            }
        }
        if constexpr (KV8 == 2) {
            psc = 0u;
            if (pre_ok && tid < 16) psc = *reinterpret_cast<const unsigned*>(base + tid * SLOT + 2 * HD);
        }
#pragma unroll
        for (int j = 0; j < VPT; ++j) {
            const int idx = tid + j * kThreads;
            pv[j][0] = zero_u32x4();
            pv[j][1] = zero_u32x4();
            if (pre_ok && idx < NVI) {
                const int kp = idx & 7;
                const int ch = idx >> 3;
                const unsigned char* v0 = base + (2 * kp) * SLOT + HD * ESZ + ch * 16;
                pv[j][0] = ld_u32x4(v0);
                pv[j][1] = ld_u32x4(v0 + SLOT);
            }
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_vt);
    if (kt_lo < kt_hi) fetch(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int  k0  = lo_a + kt * 16;
        const bool tok = pre_ok;
        lds_barrier();

#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            const int idx = tid + j * kThreads;
            if (idx < NKI) {
                const int  key  = idx / NCH;
                const int  ch   = idx - key * NCH;
                const int  kk   = k0 + key;
                const bool keep = tok && kk >= lo && kk < hi;
                const u32x4 w   = keep ? pk[j] : zero_u32x4();
                if constexpr (KV8 == 2) {
                    unsigned hb[16];
                    i8x16_bf16(w, hb);
                    u32x4* dst = reinterpret_cast<u32x4*>(kb + key * KS + ch * 32);
                    dst[0] = (u32x4){ hb[0] | (hb[1] << 16), hb[2] | (hb[3] << 16),
                                      hb[4] | (hb[5] << 16), hb[6] | (hb[7] << 16) };
                    dst[1] = (u32x4){ hb[8] | (hb[9] << 16), hb[10] | (hb[11] << 16),
                                      hb[12] | (hb[13] << 16), hb[14] | (hb[15] << 16) };
                } else {
                    *reinterpret_cast<u32x4*>(kb + key * KS + ch * 16) = w;
                }
            }
        }
        if constexpr (KV8 == 2) {
            if (tid < 16) s_sc[tid] = psc;
        }
#pragma unroll
        for (int j = 0; j < VPT; ++j) {
            const int idx = tid + j * kThreads;
            if (idx < NVI) {
                const int kp  = idx & 7;
                const int ch  = idx >> 3;
                const int ka  = k0 + 2 * kp;
                const int kb1 = ka + 1;
                const u32x4 wa = (tok && ka >= lo && ka < hi) ? pv[j][0] : zero_u32x4();
                const u32x4 wb = (tok && kb1 >= lo && kb1 < hi) ? pv[j][1] : zero_u32x4();
                unsigned d[CW];
                if constexpr (KV8 == 2) {
                    const unsigned ia[4] = { wa[0], wa[1], wa[2], wa[3] };
                    const unsigned ib[4] = { wb[0], wb[1], wb[2], wb[3] };
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float fa[4], fb[4];
                        i8x4(ia[q], fa);
                        i8x4(ib[q], fb);
#pragma unroll
                        for (int e = 0; e < 4; ++e) d[q * 4 + e] = f16x2_exact(fa[e], fb[e]);
                    }
                } else {
                    unsigned ha[8], hb2[8];
                    bf16x8_f16(wa, ha);
                    bf16x8_f16(wb, hb2);
#pragma unroll
                    for (int e = 0; e < CW; ++e) d[e] = ha[e] | (hb2[e] << 16);
                }
                const int rot = 2 * ((lane >> 3) & 3);
                unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * VS) + kp;
#pragma unroll
                for (int t = 0; t < CW; ++t) {
                    const unsigned v0 = d[t];
                    const unsigned v2 = d[(t + 2) % CW];
                    const unsigned v4 = d[(t + 4) % CW];
                    const unsigned v6 = d[(t + 6) % CW];
                    const unsigned v  = rot == 0 ? v0 : rot == 2 ? v2 : rot == 4 ? v4 : v6;
                    const int e = (t + rot) % CW;
                    col[e * (VS / 4)] = v;
                }
            }
        }
        lds_barrier();
        if (kt + 1 < kt_hi) fetch(kt + 1);

        /* S^T = K * Q^T partial over this wave's 128-dim slice. */
        v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        {
            const unsigned char* ka = kb + n * KS + (sl * DQ + 8 * h) * 2;
#pragma unroll
            for (int kc = 0; kc < DQ / 16; ++kc) {
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    __builtin_bit_cast(v8s, *reinterpret_cast<const u32x4*>(ka + kc * 32)),
                    qf[kc], sacc);
            }
        }
        s_x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
        s_x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        lds_barrier();

        float tot[8];
        {
            const int other = rg * NS + (1 - sl);
            const float4 a0 = s_x[(other * 2 + 0) * 32 + lane];
            const float4 b0 = s_x[(other * 2 + 1) * 32 + lane];
            const float ov[8] = { a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w };
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = (sl == 0) ? (sacc[e] + ov[e]) : (ov[e] + sacc[e]);
        }

        if constexpr (KV8 == 2) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                tot[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
        }

        float sv[8];
        float mx = -__builtin_inff();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kk = k0 + 8 * h + e;
            bool vis = rval && tok && kk >= lo && kk < hi;
            if (A.causal) vis = vis && (kk <= pos);
            if (A.window > 0) vis = vis && (pos - kk < A.window);
            sv[e] = vis ? tot[e] * sscale : -__builtin_inff();
            mx = __builtin_fmaxf(mx, sv[e]);
        }
        mx = __builtin_fmaxf(mx, shfl_xor(mx, 16));
        const float mn   = __builtin_fmaxf(m, mx);
        const float corr = (mn == -__builtin_inff()) ? 1.0f : ex2(m - mn);

        float ps = 0.0f;
        v8h   pf;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float pe = (sv[e] == -__builtin_inff()) ? 0.0f : ex2(sv[e] - mn);
            pf[e] = (_Float16)pe;
            ps += (float)pf[e];
        }
        l = l * corr + ps;
        m = mn;
        if constexpr (KV8 == 2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = (float)pf[e];
                const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                pf[e] = pe != 0.0f ? (_Float16)(pe * vs) : (_Float16)0.0f;
            }
        }

        const unsigned char* va = vb + (sl * DQ + n) * VS + h * 16;
        if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
            for (int mc = 0; mc < DQ / 16; ++mc) oacc[mc] *= corr;
        }
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            oacc[mc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(v8h, *reinterpret_cast<const u32x4*>(va + mc * 16 * VS)),
                pf, oacc[mc]);
        }
    }

    const float lt2 = l + shfl_xor(l, 16);
    if (!rval) return;
    if (A.n_split == 1) {
        const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs +
                       (long long)(kh * GQA + g) * A.o_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            *reinterpret_cast<uint2*>(op + mc * 16) =
                make_uint2(pack2(oacc[mc][0] * inv, oacc[mc][1] * inv),
                           pack2(oacc[mc][2] * inv, oacc[mc][3] * inv));
            *reinterpret_cast<uint2*>(op + mc * 16 + 4) =
                make_uint2(pack2(oacc[mc][4] * inv, oacc[mc][5] * inv),
                           pack2(oacc[mc][6] * inv, oacc[mc][7] * inv));
        }
    } else {
        const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + r;
        float* pp = A.part + slot * (HD + 4);
        if (sl == 0 && h == 0) {
            pp[HD]     = m;
            pp[HD + 1] = lt2;
        }
        if (m == -__builtin_inff()) return;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            float* dst = pp + sl * DQ + mc * 16 + 8 * h;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(oacc[mc][0] * vds, oacc[mc][1] * vds,
                                                              oacc[mc][2] * vds, oacc[mc][3] * vds);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(oacc[mc][4] * vds, oacc[mc][5] * vds,
                                                              oacc[mc][6] * vds, oacc[mc][7] * vds);
        }
    }
}

template <int GQA, int KV8, class CH>
__global__ __launch_bounds__(kThreads) void g4_attn_h256_wmma_kernel(G4AttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_attn_h256_wmma_body<GQA, KV8>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== h512 scalar split-KV decode */

template <int GQA, int KV8>
__device__ __forceinline__ void g4_attn_h512_scalar_body(G4AttnArgs A) {
    constexpr int HD  = 512;
    constexpr int R   = kH512R;         /* 16 query rows per WG */
    constexpr int BK  = 16;             /* 1 paged block per tile */
    constexpr int RW  = R / kWaves;     /* 2 rows per wave */
    constexpr int BQ  = R / GQA;        /* 4/2/1 positions per tile */
    constexpr int EL  = 4;
    constexpr int NC  = HD / (32 * EL); /* 4 chunks per lane */
    constexpr int ESZ = (KV8 == 2) ? 1 : 2;
    constexpr int KEY_BYTES = 2 * HD * ESZ + (KV8 == 2 ? 4 : 0);
    constexpr int BLK_U4    = (16 * KEY_BYTES) / 16;
    constexpr int NPT       = (BLK_U4 + kThreads - 1) / kThreads;
    constexpr bool HAS_TAIL = (BLK_U4 % kThreads) != 0;
    static_assert(R % GQA == 0 && RW == 2 && NC == 4, "h512 scalar geometry mismatch");

    __shared__ u32x4 s_kv[NPT * kThreads];
    __shared__ int   s_scan[kWaves];
    __shared__ int   s_res[2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int tile = (int)(uint32_t)blockIdx.x;
    const int kh   = (int)(uint32_t)blockIdx.y;
    const int z    = (int)(uint32_t)blockIdx.z;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s  = tile / A.tps;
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

    const int tok0  = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    int hi = A.causal ? plast + 1 : ctx;
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a = lo & ~15;
    const int nkt  = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    const int per   = (nkt + A.n_split - 1) / A.n_split;
    const int kt_lo = imin(nkt, z * per);
    const int kt_hi = imin(nkt, kt_lo + per);

    const float kds = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;

    float qf[RW][NC][EL];
    float o[RW][NC][EL];
    float m[RW];
    float l[RW];
    int   pos[RW];
    bool  val[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int r = wave * RW + i;
        const int p = r / GQA;
        const int g = r - p * GQA;
        val[i] = p < npos;
        pos[i] = qbase + p;
        m[i]   = -__builtin_inff();
        l[i]   = 0.0f;
        const uint16_t* qp = A.q + (long long)(tok0 + (val[i] ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs;
        const float qs = A.qscale * kds;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float f[EL] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (val[i]) bf16x4(*reinterpret_cast<const uint2*>(qp + c * 128 + lane * 4), f);
#pragma unroll
            for (int e = 0; e < EL; ++e) {
                qf[i][c][e] = f[e] * qs;
                o[i][c][e]  = 0.0f;
            }
        }
    }

    u32x4 pre[NPT];
    bool  pre_ok = false;
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * BK;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && (lb << 4) < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = blk >= 0;
        const unsigned char* src =
            A.kv + ((long long)(blk >= 0 ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int gi = tid + i * kThreads;
            if constexpr (HAS_TAIL) {
                pre[i] = (pre_ok && gi < BLK_U4) ? ld_u32x4(src + (size_t)gi * 16u) : zero_u32x4();
            } else {
                pre[i] = pre_ok ? ld_u32x4(src + (size_t)gi * 16u) : zero_u32x4();
            }
        }
    };

    const unsigned char* sb = reinterpret_cast<const unsigned char*>(s_kv);
    if (kt_lo < kt_hi) fetch(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        lds_barrier();
#pragma unroll
        for (int i = 0; i < NPT; ++i) s_kv[tid + i * kThreads] = pre[i];
        const bool ok0 = pre_ok;
        lds_barrier();
        const int k0 = lo_a + kt * BK;
        if (kt + 1 < kt_hi) fetch(kt + 1);

        const int  jl  = lane & 15;
        const int  kk  = k0 + jl;
        const bool kok = ok0 && kk >= lo && kk < hi;

        auto row_step = [&](auto ic) __attribute__((always_inline)) {
            constexpr int i = decltype(ic)::value;
            if (!val[i]) return;
            float sc[BK];
#pragma unroll
            for (int j = 0; j < BK; ++j) {
                const unsigned char* row = sb + j * KEY_BYTES;
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float k[EL];
                    lds4<KV8>(row, c * 128 + lane * 4, k);
#pragma unroll
                    for (int e = 0; e < EL; ++e) acc = __builtin_fmaf(qf[i][c][e], k[e], acc);
                }
                if constexpr (KV8 == 2) acc *= f16_at(row + 2 * HD);
                sc[j] = acc;
            }
#pragma unroll
            for (int j = 0; j < BK; ++j) sc[j] += shfl_xor(sc[j], 16);
            reduce_scatter<8, BK>(sc, lane);

            const int pq = pos[i];
            bool vis = kok && (A.causal ? kk <= pq : true);
            if (A.window > 0) vis = vis && (pq - kk < A.window);
            const float sv = vis ? sc[0] : -__builtin_inff();
            const float mn = __builtin_fmaxf(m[i], wave_max_f(sv));
            if (mn == -__builtin_inff()) return;
            const float corr = ex2(m[i] - mn);
            const float p    = vis ? ex2(sv - mn) : 0.0f;
            l[i] = l[i] * corr + wave_sum_f((lane >= 16) ? 0.0f : p);
            m[i] = mn;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int e = 0; e < EL; ++e) o[i][c][e] *= corr;

#pragma unroll
            for (int j = 0; j < BK; ++j) {
                float pj = readlane(p, j);
                if constexpr (KV8 == 2) pj *= f16_at(sb + j * KEY_BYTES + 2 * HD + 2);
                const unsigned char* vrow = sb + j * KEY_BYTES + HD * ESZ;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float v[EL];
                    lds4<KV8>(vrow, c * 128 + lane * 4, v);
#pragma unroll
                    for (int e = 0; e < EL; ++e) o[i][c][e] = __builtin_fmaf(pj, v[e], o[i][c][e]);
                }
            }
        };
        StaticFor<0, RW>::run(row_step);
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {
        if (!val[i]) continue;
        const int r = wave * RW + i;
        const int p = r / GQA;
        const int g = r - p * GQA;
        if (A.n_split == 1) {
            const float inv = l[i] > 0.0f ? vds / l[i] : 0.0f;
            uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                *reinterpret_cast<uint2*>(op + c * 128 + lane * 4) =
                    make_uint2(pack2(o[i][c][0] * inv, o[i][c][1] * inv),
                               pack2(o[i][c][2] * inv, o[i][c][3] * inv));
            }
        } else {
            const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + r;
            float* pp = A.part + slot * (HD + 4);
            if (lane == 0) {
                pp[HD]     = m[i];
                pp[HD + 1] = l[i];
            }
            if (m[i] == -__builtin_inff()) continue;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                *reinterpret_cast<float4*>(pp + c * 128 + lane * 4) =
                    make_float4(o[i][c][0] * vds, o[i][c][1] * vds,
                                o[i][c][2] * vds, o[i][c][3] * vds);
            }
        }
    }
}

template <int GQA, int KV8, class CH>
__global__ __launch_bounds__(kThreads) void g4_attn_h512_scalar_kernel(G4AttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_attn_h512_scalar_body<GQA, KV8>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== shared split-KV merge */

template <int HD, int GQA, int R_TILE>
__device__ __forceinline__ void g4_attn_merge_body(G4AttnArgs A) {
    constexpr int EL = 4;
    constexpr int NC = HD / (32 * EL);  /* 2 for h256, 4 for h512 */
    static_assert(kMaxSplit <= 64, "two splits per lane");

    const int tile = (int)(uint32_t)blockIdx.x;
    const int kh   = (int)(uint32_t)blockIdx.y;
    const int lane = lane_id();
    const int wave = (int)(threadIdx.x >> 5);
    const int tok0 = A.tinfo[2 * tile];
    const int npos = A.tinfo[2 * tile + 1];
    const int ns   = A.n_split;
    const float ninf = -__builtin_inff();

    for (int r = wave; r < npos * GQA; r += kWaves) {
        const int p = r / GQA;
        const int g = r - p * GQA;
        const long long base = ((long long)tile * A.kv_heads + kh) * ns * R_TILE + r;
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;

        float m0 = ninf, m1 = ninf, l0 = 0.0f, l1 = 0.0f;
        if (lane < ns) {
            const float* pp = A.part + (base + (long long)lane * R_TILE) * (HD + 4);
            m0 = pp[HD]; l0 = pp[HD + 1];
        }
        if (lane + 32 < ns) {
            const float* pp = A.part + (base + (long long)(lane + 32) * R_TILE) * (HD + 4);
            m1 = pp[HD]; l1 = pp[HD + 1];
        }
        const float mt = wave_max_f(__builtin_fmaxf(m0, m1));
        if (mt == ninf) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                *reinterpret_cast<uint2*>(op + c * 128 + lane * 4) = make_uint2(0u, 0u);
            continue;
        }
        const float w0  = ex2(m0 - mt);
        const float w1  = ex2(m1 - mt);
        const float lt  = wave_sum_f(__builtin_fmaf(l0, w0, l1 * w1));
        const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;

        float acc[NC][EL];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int e = 0; e < EL; ++e) acc[c][e] = 0.0f;

        uint64_t live = (uint64_t)__builtin_amdgcn_ballot_w32(w0 != 0.0f) |
                        ((uint64_t)__builtin_amdgcn_ballot_w32(w1 != 0.0f) << 32);

        auto take = [&](int (&zi)[4], float (&wj)[4]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool have = live != 0;
                zi[j] = have ? __builtin_ctzll(live) : zi[0];
                live &= have ? (live - 1) : live;
                wj[j] = readlane(zi[j] < 32 ? w0 : w1, zi[j] & 31);
                if (!have) wj[j] = 0.0f;
            }
        };
        auto load = [&](const int (&zi)[4], float4 (&v)[4][NC]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float* pp = A.part + (base + (long long)zi[j] * R_TILE) * (HD + 4);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    v[j][c] = *reinterpret_cast<const float4*>(pp + c * 128 + lane * 4);
            }
        };
        auto fold = [&](const float (&wj)[4], const float4 (&v)[4][NC]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[c][0] = __builtin_fmaf(wj[j], v[j][c].x, acc[c][0]);
                    acc[c][1] = __builtin_fmaf(wj[j], v[j][c].y, acc[c][1]);
                    acc[c][2] = __builtin_fmaf(wj[j], v[j][c].z, acc[c][2]);
                    acc[c][3] = __builtin_fmaf(wj[j], v[j][c].w, acc[c][3]);
                }
        };

        if (live) {
            int    za[4], zb[4];
            float  wa[4], wb[4];
            float4 va[4][NC], vb[4][NC];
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

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            *reinterpret_cast<uint2*>(op + c * 128 + lane * 4) =
                make_uint2(pack2(acc[c][0] * inv, acc[c][1] * inv),
                           pack2(acc[c][2] * inv, acc[c][3] * inv));
        }
    }
}

template <int HD, int GQA, int R_TILE, class CH>
__global__ __launch_bounds__(kThreads) void g4_attn_merge_kernel(G4AttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_attn_merge_body<HD, GQA, R_TILE>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== host validation & launch */

bool head_view(const RadTensor* t, int64_t qh, int64_t hd,
               int64_t* rows, int64_t* rs, int64_t* hs) {
    if (!t || !t->data) return false;
    if (t->rank == 2) {
        if (t->shape[1] != qh * hd || t->stride[1] != 1) return false;
        *rows = t->shape[0];
        *rs   = t->stride[0];
        *hs   = hd;
        return *rs >= qh * hd;
    }
    if (t->rank == 3) {
        if (t->shape[1] != qh || t->shape[2] != hd || t->stride[2] != 1) return false;
        *rows = t->shape[0];
        *rs   = t->stride[0];
        *hs   = t->stride[1];
        return *hs >= hd && *rs >= qh * hd;
    }
    return false;
}

template <int HD>
int64_t part_bytes_for(int part_cap) {
    constexpr int R = (HD == 256) ? kH256R : kH512R;
    return (int64_t)part_cap * R * (HD + 4) * (int64_t)sizeof(float);
}

template <int HD>
int64_t scratch_need_for() {
    const int cap = (HD == 256)
        ? (r4d_chain_unbounded() ? kH256PartCap : kH256PartBound)
        : (r4d_chain_unbounded() ? kH512PartCap : kH512PartBound);
    return part_bytes_for<HD>(cap) + (int64_t)kTinfoMax * 2 * (int64_t)sizeof(int);
}

template <int HD, int GQA, int KV8>
int launch_g4_attn(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q  = r4d_opt(a, 0);
    const RadTensor* kv = r4d_opt(a, 1);
    const RadTensor* bt = r4d_opt(a, 2);
    const RadTensor* su = r4d_opt(a, 3);
    const RadTensor* kd = r4d_opt(a, 4);
    const RadTensor* vd = r4d_opt(a, 5);
    const RadTensor* cu = r4d_opt(a, 6);
    const RadTensor* o  = r4d_opt(a, 7);
    if (!q || !kv || !bt || !su || !o) return R4D_NO(RAD_E_INVAL);

    if (r4d_geti_or(a, "head_dim", HD) != HD || r4d_geti_or(a, "gqa", GQA) != GQA ||
        r4d_geti_or(a, "block_size", 16) != 16)
        return R4D_NO(RAD_E_SHAPE);
    const long long causal = r4d_geti_or(a, "causal", 1);
    const long long window = r4d_geti_or(a, "window", 0);
    if (causal != 1 || window < 0 || window > (1ll << 30)) return R4D_NO(RAD_E_SHAPE);

    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (kv->dtype != (uint32_t)(KV8 == 2 ? RAD_I8 : RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if ((kd && kd->dtype != RAD_F32) || (vd && vd->dtype != RAD_F32)) return R4D_NO(RAD_E_DTYPE);

    constexpr int ESZ    = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT_E = 2 * HD + (KV8 == 2 ? 4 : 0);
    if (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != SLOT_E) return R4D_NO(RAD_E_SHAPE);
    if (kv->stride[3] != 1 || kv->stride[2] != SLOT_E) return R4D_NO(RAD_E_STRIDE);
    const int64_t kvh = kv->shape[1];
    if (kvh <= 0 || kvh > 65535) return R4D_NO(RAD_E_SHAPE);
    const int64_t qh = kvh * GQA;

    int64_t rows = 0, q_rs = 0, q_hs = 0, orows = 0, o_rs = 0, o_hs = 0;
    if (!head_view(q, qh, HD, &rows, &q_rs, &q_hs) || !head_view(o, qh, HD, &orows, &o_rs, &o_hs))
        return R4D_NO(RAD_E_SHAPE);
    if (orows < rows) return R4D_NO(RAD_E_SHAPE);
    if (rows == 0) return RAD_OK;
    const int64_t n_seq = r4d_numel(su);
    if (n_seq <= 0 || n_seq > (1 << 24)) return R4D_NO(RAD_E_SHAPE);

    int64_t max_blocks = 0, bt_rs = 0;
    if (bt->rank >= 2) {
        if (bt->stride[bt->rank - 1] != 1) return R4D_NO(RAD_E_STRIDE);
        max_blocks = bt->shape[bt->rank - 1];
        bt_rs      = bt->stride[bt->rank - 2];
        if (r4d_numel(bt) / max_blocks < n_seq) return R4D_NO(RAD_E_SHAPE);
    } else {
        max_blocks = r4d_numel(bt) / n_seq;
        bt_rs      = max_blocks;
    }
    if (max_blocks <= 0 || max_blocks > (1 << 26)) return R4D_NO(RAD_E_SHAPE);
    if ((kd && r4d_numel(kd) < n_seq * kvh) || (vd && r4d_numel(vd) < n_seq * kvh))
        return R4D_NO(RAD_E_SHAPE);

    if (!r4d_aligned(q->data, 8) || !r4d_aligned(o->data, 8) || ((q_rs | q_hs | o_rs | o_hs) & 3) != 0)
        return R4D_NO(RAD_E_ALIGN);
    if (!r4d_aligned(kv->data, 16) || ((kv->stride[0] * ESZ) & 15) != 0 || ((kv->stride[1] * ESZ) & 15) != 0)
        return R4D_NO(RAD_E_ALIGN);

    constexpr int R  = (HD == 256) ? kH256R : kH512R;
    constexpr int BQ = R / GQA;
    int64_t nt = 0, tps = 0, qlen_u = 0;
    if (!cu) {
        if ((rows % n_seq) != 0) return R4D_NO(RAD_E_SHAPE);
        qlen_u = rows / n_seq;
        tps    = (qlen_u + BQ - 1) / BQ;
        nt     = n_seq * tps;
    } else {
        if (r4d_numel(cu) != n_seq + 1) return R4D_NO(RAD_E_SHAPE);
        int64_t qmax = r4d_geti_or(a, "q_len", rows);
        if (qmax <= 0 || qmax > rows) qmax = rows;
        const int64_t b1 = (rows + n_seq * (BQ - 1)) / BQ;
        const int64_t b2 = n_seq * ((qmax + BQ - 1) / BQ);
        nt = (b1 < b2) ? b1 : b2;
    }
    if (nt <= 0) return RAD_OK;
    if (nt > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);

    const bool unbounded = r4d_chain_unbounded();
    const bool chain     = (r4d_geti_or(a, "chain", 0) != 0) && (rows <= 64);
    const int  part_cap  = (HD == 256)
        ? (unbounded ? kH256PartCap : kH256PartBound)
        : (unbounded ? kH512PartCap : kH512PartBound);
    int budget = part_cap;
    if (chain && !unbounded)
        budget = (HD == 256) ? kH256PartBound : kH512PartBound;

    int64_t ns = 1;
    const int64_t pairs = nt * kvh;
    if (nt <= kTinfoMax && pairs < budget) {
        ns = budget / pairs;
        if (ns > kMaxSplit) ns = kMaxSplit;
        const int64_t span = window > 0 ? window + BQ
                                        : r4d_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t nkt = (span + 15) / 16 + 1;
        if (ns > nkt / 2) ns = nkt / 2;
        if (ns < 1) ns = 1;
        if (ns > 1 && (!a->scratch || a->scratch_bytes < scratch_need_for<HD>() ||
                       !r4d_aligned(a->scratch, 16)))
            ns = 1;
    }

    G4AttnArgs ka;
    std::memset(&ka, 0, sizeof(ka));
    ka.q          = static_cast<const uint16_t*>(q->data);
    ka.q_rs       = q_rs;
    ka.q_hs       = q_hs;
    ka.kv         = static_cast<const unsigned char*>(kv->data);
    ka.kv_sb      = kv->stride[0];
    ka.kv_sh      = kv->stride[1];
    ka.bt         = static_cast<const int*>(bt->data);
    ka.bt_rs      = bt_rs;
    ka.seqused    = static_cast<const int*>(su->data);
    ka.cu         = cu ? static_cast<const int*>(cu->data) : nullptr;
    ka.kdes       = kd ? static_cast<const float*>(kd->data) : nullptr;
    ka.vdes       = vd ? static_cast<const float*>(vd->data) : nullptr;
    ka.out        = static_cast<uint16_t*>(o->data);
    ka.o_rs       = o_rs;
    ka.o_hs       = o_hs;
    ka.part       = ns > 1 ? static_cast<float*>(a->scratch) : nullptr;
    ka.tinfo      = ns > 1 ? reinterpret_cast<int*>(static_cast<char*>(a->scratch) + part_bytes_for<HD>(part_cap)) : nullptr;
    const double scale = r4d_getf(a, "scale", 1.0 / std::sqrt((double)HD));
    ka.qscale     = (float)(scale * 1.4426950408889634);
    ka.max_blocks = (int)max_blocks;
    ka.n_seq      = (int)n_seq;
    ka.q_len      = (int)qlen_u;
    ka.tps        = (int)tps;
    ka.kv_heads   = (int)kvh;
    ka.causal     = (int)causal;
    ka.window     = (int)window;
    ka.n_split    = (int)ns;

    const dim3 grid((uint32_t)nt, (uint32_t)kvh, (uint32_t)ns);
    int rc = RAD_OK;
    if constexpr (HD == 256) {
        rc = chain ? R4D_EMIT(stream, (g4_attn_h256_wmma_kernel<GQA, KV8, r4dchain>),
                              grid, dim3(kThreads), 0, ka)
                   : R4D_EMIT(stream, (g4_attn_h256_wmma_kernel<GQA, KV8, R4dUnchained>),
                              grid, dim3(kThreads), 0, ka);
    } else {
        rc = chain ? R4D_EMIT(stream, (g4_attn_h512_scalar_kernel<GQA, KV8, r4dchain>),
                              grid, dim3(kThreads), 0, ka)
                   : R4D_EMIT(stream, (g4_attn_h512_scalar_kernel<GQA, KV8, R4dUnchained>),
                              grid, dim3(kThreads), 0, ka);
    }
    if (rc != RAD_OK) return rc;
    if (ns > 1) {
        const dim3 mgrid((uint32_t)nt, (uint32_t)kvh);
        rc = chain ? R4D_EMIT(stream, (g4_attn_merge_kernel<HD, GQA, R, r4dchain>),
                              mgrid, dim3(kThreads), 0, ka)
                   : R4D_EMIT(stream, (g4_attn_merge_kernel<HD, GQA, R, R4dUnchained>),
                              mgrid, dim3(kThreads), 0, ka);
    }
    return rc;
}

}  /* namespace g4_attn */

extern "C" {

int64_t r4d_rad_g4_attn_h256_scratch(const RadArgs*) {
    return g4_attn::scratch_need_for<256>();
}

int64_t r4d_rad_g4_attn_h512_scratch(const RadArgs*) {
    return g4_attn::scratch_need_for<512>();
}

int r4d_rad_g4_attn_h256_gqa4_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 4, 0>(a, s);
}
int r4d_rad_g4_attn_h256_gqa4_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 4, 2>(a, s);
}
int r4d_rad_g4_attn_h256_gqa8_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 8, 0>(a, s);
}
int r4d_rad_g4_attn_h256_gqa8_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 8, 2>(a, s);
}

int r4d_rad_g4_attn_h512_gqa4_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 4, 0>(a, s);
}
int r4d_rad_g4_attn_h512_gqa4_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 4, 2>(a, s);
}
int r4d_rad_g4_attn_h512_gqa8_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 8, 0>(a, s);
}
int r4d_rad_g4_attn_h512_gqa8_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 8, 2>(a, s);
}
int r4d_rad_g4_attn_h512_gqa16_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 16, 0>(a, s);
}
int r4d_rad_g4_attn_h512_gqa16_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 16, 2>(a, s);
}

}  /* extern "C" */
