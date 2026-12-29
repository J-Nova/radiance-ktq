// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_g4_attn.hip -- chained RDNA 4 (gfx1201) split-KV paged attention kernels for Gemma 4 Dense:
 *   1. g4_attn_h256_wmma (attn_paged, attn_paged_qrow, attn_paged_qrow_tree, head_dim=256, gqa=4/8, window >= 1):
 *      0-spill NS=2 DQ=128 split-KV BF16/F16 WMMA decode/verify (256 threads = 8 waves,
 *      4 row groups x 2 head-dim slices = 64 query rows/WG, ~29 KiB LDS) + chained merge.
 *      Replaces unchained scalar attn_window on Gemma 4 E4B (gqa=4, W=512) & E2B (gqa=8, W=512).
 *   2. g4_attn_h512_wmma (attn_paged, attn_paged_qrow, attn_paged_qrow_tree, head_dim=512, gqa=2/4/8/16):
 *      0-spill NS=4 DQ=128 split-KV BF16/F16 WMMA decode/verify (256 threads = 8 waves,
 *      2 row groups x 4 head-dim slices = 32 query rows/WG) + chained merge.
 *      Replaces unchained 2-WG scalar attn_window on Gemma 4 31B/12B and E4B/E2B global layers.
 *
 * Uses ext_vector_type staging registers (u32x4) to prevent LLVM 22/24 scratch promotion.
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

constexpr int kThreads        = 256;
constexpr int kWaves          = kThreads / 32;
constexpr int kFlashPrefillNW = 32;   /* 32 waves (1024 threads) for h256 windowed flash prefill */
constexpr int kH512PrefillNW  = 16;   /* 16 waves (512 threads = 2 WGs/WGP = 8 waves/SIMD = 64 WGs/GPU) */
constexpr int kTinfoMax       = 1024;
constexpr int kMaxSplit       = 128;
constexpr int kH256R          = 64;   /* RG=4 x 16 query rows per WG (NS=2, DQ=128) */
constexpr int kH512R          = 32;   /* RG=2 x 16 query rows per WG (NS=4, DQ=128 WMMA) */
constexpr int kH256FlashR     = 256;  /* RG=16 x 16 query rows per WG (2.0x KV reuse, 44.2 KiB LDS) */
constexpr int kH512FlashR     = 128;  /* RG=8 x 16 query rows per WG (NS=2, DQ=256, BK=16, 2.0x KV reuse) */
constexpr int kH256PartCap    = 256;  /* unbounded split-KV block budget for h256 WMMA (64 prefill splits) */
constexpr int kH256PartBound  = 32;   /* bounded chain_room() budget (32 * 8 = 256 waves) */
constexpr int kH512PartCap    = 384;  /* unbounded split-KV block budget for h512 WMMA (96 prefill splits) */
constexpr int kH512PartBound  = 48;   /* bounded chain_room() budget (48 * 8 = 384 waves) */

typedef short        v8s   __attribute__((ext_vector_type(8)));
typedef float        v8f   __attribute__((ext_vector_type(8)));
typedef _Float16     v8h   __attribute__((ext_vector_type(8)));
typedef _Float16     v2h   __attribute__((ext_vector_type(2)));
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
    const int*           tpar;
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
    int                  n_blocks;
    int                  n_tiles;
};
static_assert(std::is_trivially_copyable_v<G4AttnArgs>, "G4AttnArgs must be POD");
static_assert(sizeof(G4AttnArgs) <= RAD_CHAIN_KARG_OFF, "G4AttnArgs exceeds chain kernarg budget");

__device__ __forceinline__ void unpack_grid3(const G4AttnArgs& A, int& tile, int& kh, int& z) {
    const uint32_t lin  = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t nt_u = (uint32_t)A.n_tiles;
    const uint32_t kh_u = (uint32_t)A.kv_heads;
    uint32_t bx_u = lin % nt_u;
    const uint32_t q = lin / nt_u;
    uint32_t by_u = q % kh_u;
    uint32_t bz_u = q / kh_u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(bx_u), "+s"(by_u), "+s"(bz_u));
#endif
    tile = (int)bx_u;
    kh   = (int)by_u;
    z    = (int)bz_u;
}

__device__ __forceinline__ void unpack_grid2(const G4AttnArgs& A, int& tile, int& kh) {
    const uint32_t lin  = __builtin_amdgcn_readfirstlane((uint32_t)blockIdx.x);
    const uint32_t nt_u = (uint32_t)A.n_tiles;
    uint32_t bx_u = lin % nt_u;
    uint32_t by_u = lin / nt_u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(bx_u), "+s"(by_u));
#endif
    tile = (int)bx_u;
    kh   = (int)by_u;
}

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

__device__ __forceinline__ unsigned f16x2_clamped(float a, float b) {
    if (a == a) a = __builtin_fminf(__builtin_fmaxf(a, -65504.0f), 65504.0f);
    if (b == b) b = __builtin_fminf(__builtin_fmaxf(b, -65504.0f), 65504.0f);
    return f16x2_exact(a, b);
}

__device__ __forceinline__ unsigned bf16w_to_f16x2(unsigned w) {
    return f16x2_clamped(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

/* Two int8 codes (byte b of raw_lo, byte b of raw_hi) -> packed f16x2 in 3 VALU instructions. */
__device__ __forceinline__ unsigned i8_pair_to_f16x2(unsigned u_lo, unsigned u_hi, unsigned b0, unsigned b1) {
#if defined(__GFX12__)
    const unsigned sel = b0 | 0x0c00u | ((4u + b1) << 16) | 0x0c000000u;
    const unsigned x   = __builtin_amdgcn_perm(u_hi, u_lo, sel) | 0x64006400u;
    const v2h      bi  = { (_Float16)1152.0f, (_Float16)1152.0f };
    return __builtin_bit_cast(unsigned, __builtin_bit_cast(v2h, x) - bi);
#else
    const int c0 = (int)(signed char)(((u_lo ^ 0x80808080u) >> (b0 * 8u)) & 0xffu);
    const int c1 = (int)(signed char)(((u_hi ^ 0x80808080u) >> (b1 * 8u)) & 0xffu);
    return f16x2_exact((float)c0, (float)c1);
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

template <int BQ, int NW = kWaves>
__device__ void find_tile(const int* cu, int n_seq, int tile, int* s_scan, int* s_res,
                          int& s_out, int& lt_out) {
    constexpr int NTHR = NW * 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) { s_res[0] = -1; s_res[1] = 0; }
    lds_barrier();
    int base = 0;
    for (int c0 = 0; c0 < n_seq; c0 += NTHR) {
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
        for (int w = 0; w < NW; ++w) {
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

/* ================================================================== h256 & h512 WMMA split-KV + MT_Q=2 R=128 prefill */

template <int HD, int KV8, int NW, int MT_Q, bool TREE>
struct G4AttnWmmaSmem {
    static constexpr int NTHR   = NW * 32;
    static constexpr int KS     = HD * 2 + 16;
    static constexpr int VS     = 48;
    static constexpr int kQ0Lds = (HD == 512) ? 1 : 0;
    union SharedStage {
        u32x4  k[16 * KS / 16];
        float4 x[NW * 32 * 2];
        u32x4  vt[HD * VS / 16];
    };
    SharedStage u;
    u32x4       q0[kQ0Lds > 0 ? kQ0Lds * NTHR : 1];
    u32x4       q1[MT_Q > 1 ? 6 : 1][MT_Q > 1 ? NTHR : 1];
    unsigned    sc[KV8 == 2 ? 16 : 1];
    int         scan[NW];
    int         res[2];
    int         tpar[TREE ? 64 : 1];
};

template <int HD, int GQA, int KV8, int NW = kWaves, int MT_Q = 1, bool TREE = false>
__device__ __forceinline__ void g4_attn_wmma_body(G4AttnArgs A) {
    constexpr int NTHR = NW * 32;
    constexpr int DQ   = 128;
    constexpr int NS   = HD / DQ;          /* 2 for h256, 4 for h512 */
    constexpr int RG   = NW / NS;          /* 4 for h256 & h512 prefill, 2 for h512 decode */
    constexpr int R    = MT_Q * RG * 16;   /* 64 for h256, 32 for h512 decode, 128 for h512 prefill */
    constexpr int BQ   = R / GQA;
    constexpr int KS   = HD * 2 + 16;      /* 528 B for h256, 1040 B for h512 */
    constexpr int VS   = 48;               /* 16 f16 keys + 16 B pad */
    constexpr int ESZ  = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT = 2 * HD * ESZ + (KV8 == 2 ? 4 : 0);
    constexpr int CW   = 16 / ESZ;
    constexpr int NCH  = HD / CW;
    constexpr int NKI  = 16 * NCH;
    constexpr int NVI  = 8 * NCH;
    constexpr int KPT  = (NKI + NTHR - 1) / NTHR;
    constexpr int VPT  = (NVI + NTHR - 1) / NTHR;
    constexpr bool kPrefetchKV = (MT_Q == 1) && (HD < 512);
    static_assert((HD == 256 || HD == 512) && (NS == 2 || NS == 4), "WMMA head_dim must be 256 or 512");
    static_assert((MT_Q == 1 || MT_Q == 2) && RG >= 1 && (NW % NS) == 0 && R % GQA == 0, "WMMA geometry mismatch");
    static_assert(!TREE || MT_Q == 1, "tree mask requires MT_Q == 1");

    /* Dynamic LDS keeps static group_segment_fixed_size at 0 so LLVM honors amdgpu_waves_per_eu(8). */
    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm     = *reinterpret_cast<G4AttnWmmaSmem<HD, KV8, NW, MT_Q, TREE>*>(sm_raw);
    auto& s_u    = sm.u;
    auto& s_q0   = sm.q0;
    auto& s_q1   = sm.q1;
    auto& s_sc   = sm.sc;
    auto& s_scan = sm.scan;
    auto& s_res  = sm.res;
    auto& s_tpar = sm.tpar;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int rg   = wave / NS;
    const int sl   = wave - rg * NS;
    int tile = 0, kh = 0, z = 0;
    unpack_grid3(A, tile, kh, z);

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ, NW>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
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
    if constexpr (MT_Q == 1) {
        if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
            A.tinfo[2 * tile]     = tokb + pfirst;
            A.tinfo[2 * tile + 1] = npos;
        }
    }
    if (npos <= 0) return;

    if constexpr (TREE) {
        if (A.tpar) {
            const int nst = imin(qlen, 64);
            for (int r = tid; r < nst; r += NTHR) s_tpar[r] = A.tpar[tokb + r];
            lds_barrier();
        }
    }

    const int tok0        = tokb + pfirst;
    const int qbase       = ctx - qlen + pfirst;
    const int plast       = qbase + npos - 1;
    const int tbase       = ctx - qlen;
    const int window_base = (TREE && A.tpar) ? tbase : qbase;
    int hi = A.causal ? plast + 1 : ctx;
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = A.window > 0 ? imax(0, window_base - A.window + 1) : 0;
    const int lo_a = lo & ~15;
    const int nkt  = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    int kt_lo = 0, kt_hi = nkt;
    if constexpr (MT_Q == 1) {
        const int per = (nkt + A.n_split - 1) / A.n_split;
        kt_lo = imin(nkt, z * per);
        kt_hi = imin(nkt, kt_lo + per);
    }

    const float kds    = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = A.qscale * kds;

    const int n = lane & 15;
    const int h = lane >> 4;
    const bool q16_ok = (((uintptr_t)A.q & 15u) == 0u) && (((A.q_rs | A.q_hs) & 7ll) == 0ll);
    const bool o16_ok = (((uintptr_t)A.out & 15u) == 0u) && (((A.o_rs | A.o_hs) & 7ll) == 0ll);

    constexpr int Q0_NLDS = G4AttnWmmaSmem<HD, KV8, NW, MT_Q, TREE>::kQ0Lds;
    constexpr int Q0_NREG = (DQ / 16) - Q0_NLDS;
    constexpr int Q1_NLDS = (MT_Q > 1) ? 6 : 0;
    constexpr int Q1_NREG = (MT_Q > 1) ? ((DQ / 16) - Q1_NLDS) : 1;
    v8s      qf0[Q0_NREG];
    v8s      qf1[Q1_NREG];
    v8f      oacc[MT_Q][DQ / 16];
    float    m[MT_Q], l[MT_Q];
    bool     tr0 = false;
    uint64_t tm0 = 0;
    int      wq0 = qbase;

#pragma unroll
    for (int qt = 0; qt < MT_Q; ++qt) {
        const int rg_abs = qt * RG + rg;
        const int rq     = rg_abs * 16 + n;
        const int pq     = rq / GQA;
        const int gq     = rq - pq * GQA;
        const bool rval  = pq < npos;
        m[qt] = -__builtin_inff();
        l[qt] = 0.0f;
        if constexpr (TREE) {
            if (qt == 0) {
                const int rel = pfirst + pq;
                wq0 = qbase + pq;
                if (A.tpar && rval && rel < 64) {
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
                        tr0 = true;
                        tm0 = mk;
                        wq0 = tbase + dep;
                    }
                }
            }
        }
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc)
#pragma unroll
            for (int e = 0; e < 8; ++e) oacc[qt][mc][e] = 0.0f;

        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? pq : 0)) * A.q_rs +
                             (long long)(kh * GQA + gq) * A.q_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int kc = 0; kc < DQ / 16; ++kc) {
            u32x4 qw = zero_u32x4();
            if (rval) {
                if (q16_ok) {
                    qw = ld_u32x4(qp + kc * 16);
                } else {
                    const uint2 q0 = *reinterpret_cast<const uint2*>(qp + kc * 16);
                    const uint2 q1 = *reinterpret_cast<const uint2*>(qp + kc * 16 + 4);
                    qw = (u32x4){ q0.x, q0.y, q1.x, q1.y };
                }
            }
            if (qt == 0) {
                if constexpr (Q0_NLDS > 0) {
                    if (kc < Q0_NLDS) s_q0[kc * NTHR + tid] = qw;
                    else              qf0[kc - Q0_NLDS] = __builtin_bit_cast(v8s, qw);
                } else {
                    qf0[kc] = __builtin_bit_cast(v8s, qw);
                }
            } else if constexpr (MT_Q > 1) {
                if (kc < Q1_NLDS) s_q1[kc][tid] = qw;
                else              qf1[kc - Q1_NLDS] = __builtin_bit_cast(v8s, qw);
            }
        }
    }

    u32x4    pk[kPrefetchKV ? KPT : 1];
    unsigned psc     = 0u;
    int      pre_blk = -1;
    bool     pre_ok  = false;

    auto fetch_k = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok  = (blk >= 0 && blk < A.n_blocks);
        pre_blk = pre_ok ? blk : 0;
        if constexpr (kPrefetchKV) {
            const unsigned char* base =
                A.kv + ((long long)pre_blk * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const int idx = tid + j * NTHR;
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
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_u.k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_u.vt);
    if (kt_lo < kt_hi) fetch_k(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int  k0      = lo_a + kt * 16;
        const bool tok     = pre_ok;
        const int  cur_blk = pre_blk;
        lds_barrier();

        if constexpr (kPrefetchKV) {
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const int idx = tid + j * NTHR;
                if (idx < NKI) {
                    const int  key  = idx / NCH;
                    const int  ch   = idx - key * NCH;
                    const int  kk   = k0 + key;
                    const bool keep = tok && kk >= lo && kk < hi;
                    const u32x4 w   = keep ? pk[j] : zero_u32x4();
                    if constexpr (KV8 == 2) {
                        u32x4* dst = reinterpret_cast<u32x4*>(kb + key * KS + ch * 32);
                        float f0[4], f1[4];
                        i8x4(w[0], f0); i8x4(w[1], f1);
                        dst[0] = (u32x4){ (__float_as_uint(f0[0]) >> 16) | (__float_as_uint(f0[1]) & 0xffff0000u),
                                          (__float_as_uint(f0[2]) >> 16) | (__float_as_uint(f0[3]) & 0xffff0000u),
                                          (__float_as_uint(f1[0]) >> 16) | (__float_as_uint(f1[1]) & 0xffff0000u),
                                          (__float_as_uint(f1[2]) >> 16) | (__float_as_uint(f1[3]) & 0xffff0000u) };
                        i8x4(w[2], f0); i8x4(w[3], f1);
                        dst[1] = (u32x4){ (__float_as_uint(f0[0]) >> 16) | (__float_as_uint(f0[1]) & 0xffff0000u),
                                          (__float_as_uint(f0[2]) >> 16) | (__float_as_uint(f0[3]) & 0xffff0000u),
                                          (__float_as_uint(f1[0]) >> 16) | (__float_as_uint(f1[1]) & 0xffff0000u),
                                          (__float_as_uint(f1[2]) >> 16) | (__float_as_uint(f1[3]) & 0xffff0000u) };
                    } else {
                        *reinterpret_cast<u32x4*>(kb + key * KS + ch * 16) = w;
                    }
                }
            }
            if constexpr (KV8 == 2) {
                if (tid < 16) s_sc[tid] = psc;
            }
        } else {
            const unsigned char* base =
                A.kv + ((long long)cur_blk * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                asm volatile("" ::: "memory");
                const int idx = tid + j * NTHR;
                if (idx < NKI) {
                    const int  key  = idx / NCH;
                    const int  ch   = idx - key * NCH;
                    const int  kk   = k0 + key;
                    const bool keep = tok && kk >= lo && kk < hi;
                    const u32x4 w   = keep ? ld_u32x4(base + key * SLOT + ch * 16) : zero_u32x4();
                    if constexpr (KV8 == 2) {
                        u32x4* dst = reinterpret_cast<u32x4*>(kb + key * KS + ch * 32);
                        float f0[4], f1[4];
                        i8x4(w[0], f0); i8x4(w[1], f1);
                        dst[0] = (u32x4){ (__float_as_uint(f0[0]) >> 16) | (__float_as_uint(f0[1]) & 0xffff0000u),
                                          (__float_as_uint(f0[2]) >> 16) | (__float_as_uint(f0[3]) & 0xffff0000u),
                                          (__float_as_uint(f1[0]) >> 16) | (__float_as_uint(f1[1]) & 0xffff0000u),
                                          (__float_as_uint(f1[2]) >> 16) | (__float_as_uint(f1[3]) & 0xffff0000u) };
                        i8x4(w[2], f0); i8x4(w[3], f1);
                        dst[1] = (u32x4){ (__float_as_uint(f0[0]) >> 16) | (__float_as_uint(f0[1]) & 0xffff0000u),
                                          (__float_as_uint(f0[2]) >> 16) | (__float_as_uint(f0[3]) & 0xffff0000u),
                                          (__float_as_uint(f1[0]) >> 16) | (__float_as_uint(f1[1]) & 0xffff0000u),
                                          (__float_as_uint(f1[2]) >> 16) | (__float_as_uint(f1[3]) & 0xffff0000u) };
                    } else {
                        *reinterpret_cast<u32x4*>(kb + key * KS + ch * 16) = w;
                    }
                }
            }
            if constexpr (KV8 == 2) {
                if (tid < 16)
                    s_sc[tid] = tok ? *reinterpret_cast<const unsigned*>(base + tid * SLOT + 2 * HD) : 0u;
            }
        }
        lds_barrier();

        u32x4 pv[kPrefetchKV ? VPT : 1][2];
        if constexpr (kPrefetchKV) {
            const unsigned char* base =
                A.kv + ((long long)cur_blk * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
            for (int j = 0; j < VPT; ++j) {
                const int idx = tid + j * NTHR;
                pv[j][0] = zero_u32x4();
                pv[j][1] = zero_u32x4();
                if (tok && idx < NVI) {
                    const int kp = idx & 7;
                    const int ch = idx >> 3;
                    const unsigned char* v0 = base + (2 * kp) * SLOT + HD * ESZ + ch * 16;
                    pv[j][0] = ld_u32x4(v0);
                    pv[j][1] = ld_u32x4(v0 + SLOT);
                }
            }
        }

        v8h  pf[MT_Q];
        bool qt_pv[MT_Q];
        const unsigned char* ka = kb + n * KS + (sl * DQ + 8 * h) * 2;
#pragma unroll
        for (int qt = 0; qt < MT_Q; ++qt) {
            const int  rg_abs  = qt * RG + rg;
            const int  rq      = rg_abs * 16 + n;
            const int  pq      = rq / GQA;
            const bool rval    = pq < npos;
            const int  posq    = qbase + pq;
            const int  prg_lo  = (rg_abs * 16) / GQA;
            const int  prg_hi  = imin(npos - 1, (rg_abs * 16 + 15) / GQA);
            const int  wq_lo   = (TREE && A.tpar) ? tbase : (qbase + prg_lo);
            const bool qt_vis  = (prg_lo < npos) &&
                                 (!A.causal || k0 <= qbase + prg_hi) &&
                                 (A.window <= 0 || wq_lo - (k0 + 15) < A.window);
            qt_pv[qt] = false;

            v8f sacc;
#pragma unroll
            for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
            if (qt_vis) {
#pragma unroll
                for (int kc = 0; kc < DQ / 16; ++kc) {
                    const v8s kf = __builtin_bit_cast(v8s, *reinterpret_cast<const u32x4*>(ka + kc * 32));
                    v8s qv;
                    if (qt == 0) {
                        if constexpr (Q0_NLDS > 0) {
                            if (kc < Q0_NLDS) qv = __builtin_bit_cast(v8s, s_q0[kc * NTHR + tid]);
                            else              qv = qf0[kc - Q0_NLDS];
                        } else {
                            qv = qf0[kc];
                        }
                    } else if constexpr (MT_Q > 1) {
                        if (kc < Q1_NLDS) qv = __builtin_bit_cast(v8s, s_q1[kc][tid]);
                        else              qv = qf1[kc - Q1_NLDS];
                    }
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qv, sacc);
                    if constexpr (MT_Q > 1) {
                        asm volatile("" : "+v"(sacc));
                    }
                }
            }
            lds_barrier();
            if (qt_vis) {
                s_u.x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
                s_u.x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
            }
            lds_barrier();

            if (qt_vis) {
                if constexpr (NS == 2) {
                    const int other = rg * 2 + (1 - sl);
                    const float4 a0 = s_u.x[(other * 2 + 0) * 32 + lane];
                    const float4 b0 = s_u.x[(other * 2 + 1) * 32 + lane];
                    sacc[0] = (sl == 0) ? (sacc[0] + a0.x) : (a0.x + sacc[0]);
                    sacc[1] = (sl == 0) ? (sacc[1] + a0.y) : (a0.y + sacc[1]);
                    sacc[2] = (sl == 0) ? (sacc[2] + a0.z) : (a0.z + sacc[2]);
                    sacc[3] = (sl == 0) ? (sacc[3] + a0.w) : (a0.w + sacc[3]);
                    sacc[4] = (sl == 0) ? (sacc[4] + b0.x) : (b0.x + sacc[4]);
                    sacc[5] = (sl == 0) ? (sacc[5] + b0.y) : (b0.y + sacc[5]);
                    sacc[6] = (sl == 0) ? (sacc[6] + b0.z) : (b0.z + sacc[6]);
                    sacc[7] = (sl == 0) ? (sacc[7] + b0.w) : (b0.w + sacc[7]);
                } else {
                    const int w0 = rg * 4;
                    float4 a0 = s_u.x[((w0 + 0) * 2 + 0) * 32 + lane];
                    float4 a1 = s_u.x[((w0 + 1) * 2 + 0) * 32 + lane];
                    a0.x += a1.x; a0.y += a1.y; a0.z += a1.z; a0.w += a1.w;
                    float4 a2 = s_u.x[((w0 + 2) * 2 + 0) * 32 + lane];
                    a1 = s_u.x[((w0 + 3) * 2 + 0) * 32 + lane];
                    a2.x += a1.x; a2.y += a1.y; a2.z += a1.z; a2.w += a1.w;
                    sacc[0] = a0.x + a2.x; sacc[1] = a0.y + a2.y;
                    sacc[2] = a0.z + a2.z; sacc[3] = a0.w + a2.w;

                    a0 = s_u.x[((w0 + 0) * 2 + 1) * 32 + lane];
                    a1 = s_u.x[((w0 + 1) * 2 + 1) * 32 + lane];
                    a0.x += a1.x; a0.y += a1.y; a0.z += a1.z; a0.w += a1.w;
                    a2 = s_u.x[((w0 + 2) * 2 + 1) * 32 + lane];
                    a1 = s_u.x[((w0 + 3) * 2 + 1) * 32 + lane];
                    a2.x += a1.x; a2.y += a1.y; a2.z += a1.z; a2.w += a1.w;
                    sacc[4] = a0.x + a2.x; sacc[5] = a0.y + a2.y;
                    sacc[6] = a0.z + a2.z; sacc[7] = a0.w + a2.w;
                }

                if constexpr (KV8 == 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        sacc[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
                }

                float mx = -__builtin_inff();
                const int  wpq      = (TREE && A.tpar) ? wq0 : posq;
                const bool tree_ok  = !TREE || !tr0 || ((k0 + 15) < tbase);
                const bool interior = rval && tok && k0 >= lo && (k0 + 16) <= hi && tree_ok &&
                                      (!A.causal || (k0 + 15) <= posq) &&
                                      (A.window <= 0 || (wpq - k0) < A.window);
                if (interior) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sacc[e] *= sscale;
                        mx = __builtin_fmaxf(mx, sacc[e]);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int kk = k0 + 8 * h + e;
                        bool vis = rval && tok && kk >= lo && kk < hi;
                        if (A.causal) vis = vis && (kk <= posq);
                        if constexpr (TREE)
                            if (tr0 && vis && kk >= tbase) vis = ((tm0 >> (kk - tbase)) & 1ull) != 0;
                        if (A.window > 0) vis = vis && (wpq - kk < A.window);
                        sacc[e] = vis ? sacc[e] * sscale : -__builtin_inff();
                        mx = __builtin_fmaxf(mx, sacc[e]);
                    }
                }
                mx = __builtin_fmaxf(mx, shfl_xor(mx, 16));
                const float mn   = __builtin_fmaxf(m[qt], mx);
                const float corr = (mn == -__builtin_inff()) ? 1.0f : ex2(m[qt] - mn);

                float ps = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pe = (sacc[e] == -__builtin_inff()) ? 0.0f : ex2(sacc[e] - mn);
                    pf[qt][e] = (_Float16)pe;
                    ps += (float)pf[qt][e];
                }
                l[qt] = l[qt] * corr + ps;
                m[qt] = mn;
                if constexpr (KV8 == 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float pe = (float)pf[qt][e];
                        const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                        pf[qt][e] = pe != 0.0f ? (_Float16)(pe * vs) : (_Float16)0.0f;
                    }
                }
                if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                    for (int mc = 0; mc < DQ / 16; ++mc) oacc[qt][mc] *= corr;
                }
                qt_pv[qt] = __builtin_amdgcn_ballot_w32(rval && mx != -__builtin_inff()) != 0;
            }
            lds_barrier();
        }

        if constexpr (kPrefetchKV) {
#pragma unroll
            for (int j = 0; j < VPT; ++j) {
                const int idx = tid + j * NTHR;
                if (idx < NVI) {
                    const int kp  = idx & 7;
                    const int ch  = idx >> 3;
                    const int ka2 = k0 + 2 * kp;
                    const int kb1 = ka2 + 1;
                    const u32x4 wa = (tok && ka2 >= lo && ka2 < hi) ? pv[j][0] : zero_u32x4();
                    const u32x4 wb = (tok && kb1 >= lo && kb1 < hi) ? pv[j][1] : zero_u32x4();
                    const int rot_q = (lane >> 3) & 3;
                    unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * VS) + kp;
                    if constexpr (KV8 == 2) {
#pragma unroll
                        for (int q_i = 0; q_i < 4; ++q_i) {
                            const int q  = (q_i + rot_q) & 3;
                            const unsigned ua = (q == 0 ? wa[0] : q == 1 ? wa[1] : q == 2 ? wa[2] : wa[3]) ^ 0x80808080u;
                            const unsigned ub = (q == 0 ? wb[0] : q == 1 ? wb[1] : q == 2 ? wb[2] : wb[3]) ^ 0x80808080u;
                            col[(q * 4 + 0) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 0u, 0u);
                            col[(q * 4 + 1) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 1u, 1u);
                            col[(q * 4 + 2) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 2u, 2u);
                            col[(q * 4 + 3) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 3u, 3u);
                        }
                    } else {
#pragma unroll
                        for (int q_i = 0; q_i < 4; ++q_i) {
                            const int q  = (q_i + rot_q) & 3;
                            const unsigned aw = (q == 0 ? wa[0] : q == 1 ? wa[1] : q == 2 ? wa[2] : wa[3]);
                            const unsigned bw = (q == 0 ? wb[0] : q == 1 ? wb[1] : q == 2 ? wb[2] : wb[3]);
                            const unsigned a_lo = f16_bits(__uint_as_float(aw << 16));
                            const unsigned a_hi = f16_bits(__uint_as_float(aw & 0xffff0000u));
                            const unsigned b_lo = f16_bits(__uint_as_float(bw << 16));
                            const unsigned b_hi = f16_bits(__uint_as_float(bw & 0xffff0000u));
                            col[(2 * q + 0) * (VS / 4)] = a_lo | (b_lo << 16);
                            col[(2 * q + 1) * (VS / 4)] = a_hi | (b_hi << 16);
                        }
                    }
                }
            }
        } else {
            asm volatile("" ::: "memory");
            const unsigned char* base =
                A.kv + ((long long)cur_blk * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
            for (int j = 0; j < VPT; ++j) {
                asm volatile("" ::: "memory");
                const int idx = tid + j * NTHR;
                if (idx < NVI) {
                    const int kp  = idx & 7;
                    const int ch  = idx >> 3;
                    const int ka2 = k0 + 2 * kp;
                    const int kb1 = ka2 + 1;
                    const unsigned char* v0 = base + (2 * kp) * SLOT + HD * ESZ + ch * 16;
                    const u32x4 wa = (tok && ka2 >= lo && ka2 < hi) ? ld_u32x4(v0) : zero_u32x4();
                    const u32x4 wb = (tok && kb1 >= lo && kb1 < hi) ? ld_u32x4(v0 + SLOT) : zero_u32x4();
                    unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * VS) + kp;
                    if constexpr (KV8 == 2) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const unsigned ua = wa[q] ^ 0x80808080u;
                            const unsigned ub = wb[q] ^ 0x80808080u;
                            col[(q * 4 + 0) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 0u, 0u);
                            col[(q * 4 + 1) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 1u, 1u);
                            col[(q * 4 + 2) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 2u, 2u);
                            col[(q * 4 + 3) * (VS / 4)] = i8_pair_to_f16x2(ua, ub, 3u, 3u);
                        }
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const unsigned a_lo = f16_bits(__uint_as_float(wa[q] << 16));
                            const unsigned a_hi = f16_bits(__uint_as_float(wa[q] & 0xffff0000u));
                            const unsigned b_lo = f16_bits(__uint_as_float(wb[q] << 16));
                            const unsigned b_hi = f16_bits(__uint_as_float(wb[q] & 0xffff0000u));
                            col[(2 * q + 0) * (VS / 4)] = a_lo | (b_lo << 16);
                            col[(2 * q + 1) * (VS / 4)] = a_hi | (b_hi << 16);
                        }
                    }
                }
            }
        }
        if (kt + 1 < kt_hi) fetch_k(kt + 1);
        lds_barrier();

        const unsigned char* va = vb + (sl * DQ + n) * VS + h * 16;
        bool any_pv = false;
#pragma unroll
        for (int qt = 0; qt < MT_Q; ++qt) any_pv = any_pv || qt_pv[qt];
        if (any_pv) {
#pragma unroll
            for (int mc = 0; mc < DQ / 16; ++mc) {
                const v8h vf = __builtin_bit_cast(v8h, *reinterpret_cast<const u32x4*>(va + mc * 16 * VS));
#pragma unroll
                for (int qt = 0; qt < MT_Q; ++qt) {
                    if (qt_pv[qt])
                        oacc[qt][mc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf[qt], oacc[qt][mc]);
                }
                if constexpr (MT_Q > 1) {
                    if (mc & 1) asm volatile("" : "+v"(oacc[0][mc]), "+v"(oacc[1][mc]));
                }
            }
        }
    }

#pragma unroll
    for (int qt = 0; qt < MT_Q; ++qt) {
        const int  rg_abs = qt * RG + rg;
        const int  rq     = rg_abs * 16 + n;
        const int  pq     = rq / GQA;
        const int  gq     = rq - pq * GQA;
        const bool rval   = pq < npos;
        const float lt2   = l[qt] + shfl_xor(l[qt], 16);
        asm volatile("" : "+v"(oacc[qt][0]));
        if (!rval) continue;
        if (MT_Q > 1 || A.n_split == 1) {
            const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
            uint16_t* op = A.out + (long long)(tok0 + pq) * A.o_rs +
                           (long long)(kh * GQA + gq) * A.o_hs + sl * DQ + 8 * h;
#pragma unroll
            for (int mc = 0; mc < DQ / 16; ++mc) {
                const unsigned w0 = pack2(oacc[qt][mc][0] * inv, oacc[qt][mc][1] * inv);
                const unsigned w1 = pack2(oacc[qt][mc][2] * inv, oacc[qt][mc][3] * inv);
                const unsigned w2 = pack2(oacc[qt][mc][4] * inv, oacc[qt][mc][5] * inv);
                const unsigned w3 = pack2(oacc[qt][mc][6] * inv, oacc[qt][mc][7] * inv);
                if (o16_ok) {
                    *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(w0, w1, w2, w3);
                } else {
                    *reinterpret_cast<uint2*>(op + mc * 16)     = make_uint2(w0, w1);
                    *reinterpret_cast<uint2*>(op + mc * 16 + 4) = make_uint2(w2, w3);
                }
            }
        } else if constexpr (MT_Q == 1) {
            const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + rq;
            float* pp = A.part + slot * (HD + 4);
            if (sl == 0 && h == 0) {
                pp[HD]     = m[qt];
                pp[HD + 1] = lt2;
            }
            if (m[qt] == -__builtin_inff()) continue;
#pragma unroll
            for (int mc = 0; mc < DQ / 16; ++mc) {
                float* dst = pp + sl * DQ + mc * 16 + 8 * h;
                *reinterpret_cast<float4*>(dst + 0) = make_float4(oacc[qt][mc][0] * vds, oacc[qt][mc][1] * vds,
                                                                  oacc[qt][mc][2] * vds, oacc[qt][mc][3] * vds);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(oacc[qt][mc][4] * vds, oacc[qt][mc][5] * vds,
                                                                  oacc[qt][mc][6] * vds, oacc[qt][mc][7] * vds);
            }
        }
    }
}

template <int HD, int GQA, int KV8, bool TREE, class CH>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8)))
void g4_attn_wmma_kernel(G4AttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_attn_wmma_body<HD, GQA, KV8, kWaves, 1, TREE>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== 32-wave (1024-thread) RDNA 4 FlashAttention prefill
 *
 * Designed for Gemma 4 h512 global layers (gqa=2/4/8/16, R=128 rows/WG = 2.0x KV reuse over stock R=64)
 * and E4B/E2B h256 windowed layers (gqa=4/8, R=256 rows/WG = 2.0x KV reuse over stock R=128):
 *   - 32 waves (1024 threads = 8 waves/SIMD, 1 full WGP) sharing one 56.2 KiB (h512) / 44.2 KiB (h256) LDS tile
 *   - Single-pass KPT=1, VPT=1 16-byte global register prefetch overlapped behind 16 WMMAs
 *   - 3-VALU v_perm_b32 + v_pk_add_f16 int8->f16x2 unpacking (4x fewer unpack VALU instructions on i8 KV)
 *   - Reference-max LAZY online softmax (rescaling 64 oacc VGPRs only on >=6/14-octave growth) + v_dot2_f32_f16
 *   - LDS-scoped barriers (lds_barrier) with zero L0 vector-cache invalidations
 *   - Reverse LPT causal tile scheduling + multi-split prefill KV partition when pairs < 96/64
 */
template <int HD, int GQA, int KV8>
__device__ __forceinline__ void g4_attn_flash_prefill_body(G4AttnArgs A) {
    constexpr int NW     = kFlashPrefillNW;
    constexpr int NTHR   = NW * 32;
    constexpr int DQ     = 128;
    constexpr int NS     = HD / DQ;
    constexpr int RG     = NW / NS;
    constexpr int R      = RG * 16;
    constexpr int BQ     = R / GQA;
    constexpr int KS     = HD * 2 + 16;
    constexpr int VS     = 48;
    constexpr int ESZ    = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT   = 2 * HD * ESZ + (KV8 == 2 ? 4 : 0);
    constexpr int CW     = 16 / ESZ;
    constexpr int NCH    = HD / CW;
    constexpr int NKI    = 16 * NCH;
    constexpr int NVI    = 8 * NCH;
    constexpr float PSHIFT = (KV8 == 2) ? -6.0f : 0.0f;
    constexpr float PGROW  = (KV8 == 2) ?  6.0f : 14.0f;
    static_assert((HD == 256 || HD == 512) && NKI <= NTHR && NVI <= NTHR, "single-pass prefetch geometry");
    static_assert(R % GQA == 0 && (NW % NS) == 0, "rows must divide cleanly across GQA and slices");

    union SharedKX {
        u32x4  k[16 * KS / 16];
        float4 x[NW * 32 * 2];
    };
    __shared__ SharedKX s_kx;
    __shared__ u32x4    s_vt[HD * VS / 16];
    __shared__ unsigned s_sc[KV8 == 2 ? 16 : 1];
    __shared__ int      s_scan[NW];
    __shared__ int      s_res[2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int rg   = wave / NS;
    const int sl   = wave - rg * NS;
    int raw_tile = 0, kh = 0, z = 0;
    unpack_grid3(A, raw_tile, kh, z);
    /* LPT reverse causal tile scheduling when unsplit: heaviest tiles run first across all WGPs. */
    const int tile = (A.n_split == 1 && A.causal != 0) ? (A.n_tiles - 1 - raw_tile) : raw_tile;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ, NW>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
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
    const int lo    = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a  = lo & ~15;
    const int nkt   = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    int kt_lo = 0, kt_hi = nkt;
    if (A.n_split > 1) {
        const int per = (nkt + A.n_split - 1) / A.n_split;
        kt_lo = imin(nkt, z * per);
        kt_hi = imin(nkt, kt_lo + per);
    }

    const float kds    = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = A.qscale * kds;

    const int  n      = lane & 15;
    const int  h      = lane >> 4;
    const int  rq     = rg * 16 + n;
    const int  pq     = rq / GQA;
    const int  gq     = rq - pq * GQA;
    const bool rval   = pq < npos;
    const int  posq   = qbase + pq;
    const int  prg_lo = (rg * 16) / GQA;
    const int  prg_hi = imin(npos - 1, (rg * 16 + 15) / GQA);
    const bool rg_ok  = prg_lo < npos;

    using QFrag = typename std::conditional<KV8 == 2, v8h, v8s>::type;
    QFrag qf[DQ / 16];
    {
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? pq : 0)) * A.q_rs +
                             (long long)(kh * GQA + gq) * A.q_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int kc = 0; kc < DQ / 16; ++kc) {
            const u32x4 qw = rval ? ld_u32x4(qp + kc * 16) : zero_u32x4();
            if constexpr (KV8 == 2) {
                const u32x4 qh = { bf16w_to_f16x2(qw[0]), bf16w_to_f16x2(qw[1]),
                                   bf16w_to_f16x2(qw[2]), bf16w_to_f16x2(qw[3]) };
                qf[kc] = __builtin_bit_cast(v8h, qh);
            } else {
                qf[kc] = __builtin_bit_cast(v8s, qw);
            }
        }
    }

    v8f oacc[DQ / 16];
#pragma unroll
    for (int mc = 0; mc < DQ / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m_ref = -__builtin_inff();
    float l     = 0.0f;

    u32x4    pk     = zero_u32x4();
    u32x4    pv0    = zero_u32x4();
    u32x4    pv1    = zero_u32x4();
    unsigned psc    = 0u;
    bool     pre_ok = false;

    auto fetch_kv = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = (blk >= 0 && blk < A.n_blocks);
        const unsigned char* base =
            A.kv + ((long long)(pre_ok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
        pk = zero_u32x4();
        if (pre_ok && tid < NKI) {
            const int key = tid / NCH;
            const int ch  = tid - key * NCH;
            pk = ld_u32x4(base + key * SLOT + ch * 16);
        }
        if constexpr (KV8 == 2) {
            psc = 0u;
            if (pre_ok && tid < 16)
                psc = *reinterpret_cast<const unsigned*>(base + tid * SLOT + 2 * HD);
        }
        pv0 = zero_u32x4();
        pv1 = zero_u32x4();
        if (pre_ok && tid < NVI) {
            const int kp = tid & 7;
            const int ch = tid >> 3;
            const unsigned char* v0 = base + (2 * kp) * SLOT + HD * ESZ + ch * 16;
            pv0 = ld_u32x4(v0);
            pv1 = ld_u32x4(v0 + SLOT);
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_kx.k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_vt);
    if (kt_lo < kt_hi) fetch_kv(kt_lo);

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int  k0  = lo_a + kt * 16;
        const bool tok = pre_ok;
        lds_barrier();

        /* Stage K into s_kx.k (bf16 for KV8==0, exact f16 via 3-VALU perm+bias for KV8==2). */
        if (tid < NKI) {
            const int   key  = tid / NCH;
            const int   ch   = tid - key * NCH;
            const int   kk   = k0 + key;
            const bool  keep = tok && kk >= lo && kk < hi;
            const u32x4 w    = keep ? pk : zero_u32x4();
            if constexpr (KV8 == 2) {
                const unsigned u0 = w[0] ^ 0x80808080u, u1 = w[1] ^ 0x80808080u;
                const unsigned u2 = w[2] ^ 0x80808080u, u3 = w[3] ^ 0x80808080u;
                u32x4* dst = reinterpret_cast<u32x4*>(kb + key * KS + ch * 32);
                dst[0] = (u32x4){ i8_pair_to_f16x2(u0, u0, 0u, 1u), i8_pair_to_f16x2(u0, u0, 2u, 3u),
                                  i8_pair_to_f16x2(u1, u1, 0u, 1u), i8_pair_to_f16x2(u1, u1, 2u, 3u) };
                dst[1] = (u32x4){ i8_pair_to_f16x2(u2, u2, 0u, 1u), i8_pair_to_f16x2(u2, u2, 2u, 3u),
                                  i8_pair_to_f16x2(u3, u3, 0u, 1u), i8_pair_to_f16x2(u3, u3, 2u, 3u) };
            } else {
                *reinterpret_cast<u32x4*>(kb + key * KS + ch * 16) = w;
            }
        }
        if constexpr (KV8 == 2) {
            if (tid < 16) s_sc[tid] = psc;
        }

        /* Stage V transposed into s_vt ([dim][key] f16 pairs, bank-rotated across 32 LDS banks). */
        if (tid < NVI) {
            const int   kp  = tid & 7;
            const int   ch  = tid >> 3;
            const int   ka2 = k0 + 2 * kp;
            const int   kb1 = ka2 + 1;
            const u32x4 wa  = (tok && ka2 >= lo && ka2 < hi) ? pv0 : zero_u32x4();
            const u32x4 wb  = (tok && kb1 >= lo && kb1 < hi) ? pv1 : zero_u32x4();
            unsigned d[CW];
            if constexpr (KV8 == 2) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned ua = wa[q] ^ 0x80808080u;
                    const unsigned ub = wb[q] ^ 0x80808080u;
                    d[q * 4 + 0] = i8_pair_to_f16x2(ua, ub, 0u, 0u);
                    d[q * 4 + 1] = i8_pair_to_f16x2(ua, ub, 1u, 1u);
                    d[q * 4 + 2] = i8_pair_to_f16x2(ua, ub, 2u, 2u);
                    d[q * 4 + 3] = i8_pair_to_f16x2(ua, ub, 3u, 3u);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[2 * q + 0] = f16x2_clamped(__uint_as_float(wa[q] << 16),
                                                 __uint_as_float(wb[q] << 16));
                    d[2 * q + 1] = f16x2_clamped(__uint_as_float(wa[q] & 0xffff0000u),
                                                 __uint_as_float(wb[q] & 0xffff0000u));
                }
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
        lds_barrier();
        if (kt + 1 < kt_hi) fetch_kv(kt + 1);

        const bool rg_vis = rg_ok &&
                            (!A.causal || k0 <= qbase + prg_hi) &&
                            (A.window <= 0 || (qbase + prg_lo) - (k0 + 15) < A.window);

        v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        if (rg_vis) {
            const unsigned char* ka = kb + n * KS + (sl * DQ + 8 * h) * 2;
#pragma unroll
            for (int kc = 0; kc < DQ / 16; ++kc) {
                const u32x4 kw = *reinterpret_cast<const u32x4*>(ka + kc * 32);
                if constexpr (KV8 == 2) {
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        __builtin_bit_cast(v8h, kw), qf[kc], sacc);
                } else {
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        __builtin_bit_cast(v8s, kw), qf[kc], sacc);
                }
            }
        }
        /* All slice waves finish reading s_kx.k before s_kx.x overwrites the union. */
        lds_barrier();
        if (rg_vis) {
            s_kx.x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
            s_kx.x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        }
        lds_barrier();

        if (rg_vis) {
            if constexpr (NS == 2) {
                const int other = rg * 2 + (1 - sl);
                const float4 a0 = s_kx.x[(other * 2 + 0) * 32 + lane];
                const float4 b0 = s_kx.x[(other * 2 + 1) * 32 + lane];
                sacc[0] = (sl == 0) ? (sacc[0] + a0.x) : (a0.x + sacc[0]);
                sacc[1] = (sl == 0) ? (sacc[1] + a0.y) : (a0.y + sacc[1]);
                sacc[2] = (sl == 0) ? (sacc[2] + a0.z) : (a0.z + sacc[2]);
                sacc[3] = (sl == 0) ? (sacc[3] + a0.w) : (a0.w + sacc[3]);
                sacc[4] = (sl == 0) ? (sacc[4] + b0.x) : (b0.x + sacc[4]);
                sacc[5] = (sl == 0) ? (sacc[5] + b0.y) : (b0.y + sacc[5]);
                sacc[6] = (sl == 0) ? (sacc[6] + b0.z) : (b0.z + sacc[6]);
                sacc[7] = (sl == 0) ? (sacc[7] + b0.w) : (b0.w + sacc[7]);
            } else {
                const int w0 = rg * 4;
                float4 a0 = s_kx.x[((w0 + 0) * 2 + 0) * 32 + lane];
                float4 a1 = s_kx.x[((w0 + 1) * 2 + 0) * 32 + lane];
                a0.x += a1.x; a0.y += a1.y; a0.z += a1.z; a0.w += a1.w;
                float4 a2 = s_kx.x[((w0 + 2) * 2 + 0) * 32 + lane];
                a1 = s_kx.x[((w0 + 3) * 2 + 0) * 32 + lane];
                a2.x += a1.x; a2.y += a1.y; a2.z += a1.z; a2.w += a1.w;
                sacc[0] = a0.x + a2.x; sacc[1] = a0.y + a2.y;
                sacc[2] = a0.z + a2.z; sacc[3] = a0.w + a2.w;

                a0 = s_kx.x[((w0 + 0) * 2 + 1) * 32 + lane];
                a1 = s_kx.x[((w0 + 1) * 2 + 1) * 32 + lane];
                a0.x += a1.x; a0.y += a1.y; a0.z += a1.z; a0.w += a1.w;
                a2 = s_kx.x[((w0 + 2) * 2 + 1) * 32 + lane];
                a1 = s_kx.x[((w0 + 3) * 2 + 1) * 32 + lane];
                a2.x += a1.x; a2.y += a1.y; a2.z += a1.z; a2.w += a1.w;
                sacc[4] = a0.x + a2.x; sacc[5] = a0.y + a2.y;
                sacc[6] = a0.z + a2.z; sacc[7] = a0.w + a2.w;
            }

            if constexpr (KV8 == 2) {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sacc[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
            }

            float mx = -__builtin_inff();
            const bool interior = rval && tok && k0 >= lo && (k0 + 16) <= hi &&
                                  (!A.causal || (k0 + 15) <= posq) &&
                                  (A.window <= 0 || (posq - k0) < A.window);
            if (interior) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sacc[e] *= sscale;
                    mx = __builtin_fmaxf(mx, sacc[e]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int kk = k0 + 8 * h + e;
                    bool vis = rval && tok && kk >= lo && kk < hi;
                    if (A.causal) vis = vis && (kk <= posq);
                    if (A.window > 0) vis = vis && (posq - kk < A.window);
                    sacc[e] = vis ? sacc[e] * sscale : -__builtin_inff();
                    mx = __builtin_fmaxf(mx, sacc[e]);
                }
            }
            mx = __builtin_fmaxf(mx, shfl_xor(mx, 16));

            if (__builtin_amdgcn_ballot_w32(rval && mx != -__builtin_inff()) != 0) {
                const bool grow = rval && (mx != -__builtin_inff()) &&
                                  (m_ref == -__builtin_inff() || mx > m_ref + PGROW);
                if (__builtin_amdgcn_ballot_w32(grow) != 0) {
                    const float corr = !grow ? 1.0f : (m_ref == -__builtin_inff() ? 0.0f : ex2(m_ref - mx));
                    if (grow) m_ref = mx;
                    l *= corr;
#pragma unroll
                    for (int mc = 0; mc < DQ / 16; ++mc) oacc[mc] *= corr;
                }

                const float off = (m_ref == -__builtin_inff()) ? 0.0f : (PSHIFT - m_ref);
                float pe[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    pe[e] = (sacc[e] == -__builtin_inff()) ? 0.0f : ex2(sacc[e] + off);

                unsigned pw[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) pw[q] = f16x2_exact(pe[2 * q], pe[2 * q + 1]);

#if defined(__GFX12__)
                const v2h one = { (_Float16)1.0f, (_Float16)1.0f };
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    l = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, pw[q]), one, l, false);
#else
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const v2h ph = __builtin_bit_cast(v2h, pw[q]);
                    l += (float)ph[0] + (float)ph[1];
                }
#endif

                v8h pf = __builtin_bit_cast(v8h, (u32x4){ pw[0], pw[1], pw[2], pw[3] });
                if constexpr (KV8 == 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float p0 = (float)pf[e];
                        const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                        pf[e] = p0 != 0.0f ? (_Float16)(p0 * vs) : (_Float16)0.0f;
                    }
                }

                const unsigned char* va = vb + (sl * DQ + n) * VS + h * 16;
#pragma unroll
                for (int mc = 0; mc < DQ / 16; ++mc) {
                    const v8h vf = __builtin_bit_cast(v8h, *reinterpret_cast<const u32x4*>(va + mc * 16 * VS));
                    oacc[mc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, oacc[mc]);
                }
            }
        }
    }

    const float lt2 = l + shfl_xor(l, 16);
    if (!rval) return;
    if (A.n_split == 1) {
        const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
        uint16_t* op = A.out + (long long)(tok0 + pq) * A.o_rs +
                       (long long)(kh * GQA + gq) * A.o_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            const unsigned w0 = pack2(oacc[mc][0] * inv, oacc[mc][1] * inv);
            const unsigned w1 = pack2(oacc[mc][2] * inv, oacc[mc][3] * inv);
            const unsigned w2 = pack2(oacc[mc][4] * inv, oacc[mc][5] * inv);
            const unsigned w3 = pack2(oacc[mc][6] * inv, oacc[mc][7] * inv);
            *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(w0, w1, w2, w3);
        }
    } else {
        const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + rq;
        float* pp = A.part + slot * (HD + 4);
        const float m_eff = (m_ref == -__builtin_inff()) ? -__builtin_inff() : (m_ref - PSHIFT);
        if (sl == 0 && h == 0) {
            pp[HD]     = m_eff;
            pp[HD + 1] = lt2;
        }
        if (m_ref == -__builtin_inff()) return;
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

template <int HD, int GQA, int KV8, class CH>
__global__ __launch_bounds__(kFlashPrefillNW * 32) void g4_attn_flash_prefill_kernel(G4AttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_attn_flash_prefill_body<HD, GQA, KV8>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== 16-wave NS=2 DQ=256 RDNA 4 h512 prefill v2
 *
 * Designed for Gemma 4 31B/12B/E4B/E2B global layers (head_dim=512, gqa in {2, 4, 8, 16}):
 *   - NW=16 (512 threads = 1 WG/WGP = 4 waves/SIMD, 256 VGPR budget, 0 spills, 0 scratch)
 *   - NS=2, DQ=256, RG=8, R=128 (2.0x KV reuse, 16 QK^T + 16 PV WMMAs per wave per 16-key tile,
 *     only 1 cross-wave partner sum in s_x instead of 3)
 *   - Disjoint XOR-swizzled s_k (16 KiB) + s_v (16 KiB) + s_x (16 KiB) + s_sc (64 B) = 48.1 KiB LDS:
 *     0 LDS bank conflicts, 3 barriers per 16 keys (down from 4), 100% 512-thread K and V staging
 *   - Wave-uniform SGPR hoisting (__builtin_amdgcn_readfirstlane) + overlapped K/V global loads
 *   - Smooth live-range Split-KV bounded by hi_sp = min(hi, lo_a + kt_hi * 16)
 */
struct G4AttnH512PrefillV2Smem {
    static constexpr int NW    = kH512PrefillNW;
    static constexpr int NTHR  = NW * 32;
    static constexpr int HD    = 512;
    static constexpr int kQLds = 2;
    union SharedKU {
        u32x4 k[16 * 64];                    /* 16,384 B: c_swiz = c ^ (key & 7), 0 bank conflicts */
        struct {
            int scan[NW];
            int res[2];
        } init;
    };
    SharedKU ku;
    u32x4    v[HD * 2];                      /* 16,384 B: col_swiz = col ^ ((dim >> 2) & 1), 0 conflicts */
    float4   x[NW * 2 * 32];                 /* 16,384 B: disjoint from s_k and s_v -> 3 barriers/tile */
    u32x4    q[kQLds * NTHR];                /* 16,384 B: 2 pre-converted Q chunks */
};
static_assert(sizeof(G4AttnH512PrefillV2Smem) == 65536u, "64 KiB exact LDS layout");

template <int HD, int GQA, int KV8>
__device__ __forceinline__ void g4_attn_h512_prefill_v2_body(G4AttnArgs A) {
    static_assert(HD == 512, "g4_attn_h512_prefill_v2_body requires HD == 512");
    constexpr int NW     = kH512PrefillNW;
    constexpr int NTHR   = NW * 32;
    constexpr int DQ     = 256;
    constexpr int NS     = HD / DQ;          /* 2 */
    constexpr int RG     = NW / NS;          /* 8 */
    constexpr int R      = RG * 16;          /* 128 */
    constexpr int BQ     = R / GQA;          /* 64, 32, 16, 8 for GQA=2, 4, 8, 16 */
    constexpr int ESZ    = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT   = 2 * HD * ESZ + (KV8 == 2 ? 4 : 0);
    constexpr float PSHIFT = (KV8 == 2) ? -6.0f : 0.0f;
    constexpr float PGROW  = (KV8 == 2) ?  6.0f : 14.0f;
    static_assert(R == kH512FlashR && (R % GQA) == 0 && (NW % NS) == 0 && NTHR == 512,
                  "h512 v2 prefill geometry");

    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm   = *reinterpret_cast<G4AttnH512PrefillV2Smem*>(sm_raw);
    auto& s_ku = sm.ku;
    auto& s_v  = sm.v;
    auto& s_x  = sm.x;
    auto& s_q  = sm.q;

    /* Hold kQReg chunks in VGPRs, 2 pre-converted chunks in dynamic LDS s_q (16 KiB), and
     * 2-stage software-pipeline the remaining kQL1 chunks from L1 so all h512 prefill v2
     * instantiations stay <= 192 used/reserved VGPRs with 0 spills and 0 scratch. */
    constexpr int kQReg = (KV8 == 2) ? 0 : 1;
    constexpr int kQLds = G4AttnH512PrefillV2Smem::kQLds;
    constexpr int kQL1  = (DQ / 16) - kQReg - kQLds;
    static_assert(kQReg + kQLds + kQL1 == (DQ / 16) && kQLds == 2, "h512 Q staging split");

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    /* Keep wave-uniform indices in SGPRs to prevent LICM VGPR bloat above the 256-VGPR budget. */
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int rg   = wave >> 1;
    const int sl   = wave & 1;
    const int other = rg * 2 + (1 - sl);
    int raw_tile = 0, kh = 0, z = 0;
    unpack_grid3(A, raw_tile, kh, z);
    const int tile = __builtin_amdgcn_readfirstlane(
        (A.n_split == 1 && A.causal != 0) ? (A.n_tiles - 1 - raw_tile) : raw_tile);

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ, NW>(A.cu, A.n_seq, tile, s_ku.init.scan, s_ku.init.res, s, lt);
        s  = __builtin_amdgcn_readfirstlane(s);
        lt = __builtin_amdgcn_readfirstlane(lt);
        lds_barrier(); /* Free s_ku.init before the first K staging into s_ku.k. */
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
    /* Scalar-loaded sequence bounds are wave-uniform; hoist to SGPRs to save ~15 VGPRs across loop. */
    tokb = __builtin_amdgcn_readfirstlane(tokb);
    qlen = __builtin_amdgcn_readfirstlane(qlen);
    ctx  = __builtin_amdgcn_readfirstlane(ctx);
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
    const int lo    = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a  = lo & ~15;
    const int nkt   = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    int kt_lo = 0, kt_hi = nkt;
    if (A.n_split > 1) {
        const int per = (nkt + A.n_split - 1) / A.n_split;
        kt_lo = imin(nkt, z * per);
        kt_hi = imin(nkt, kt_lo + per);
    }
    const int hi_sp = imin(hi, lo_a + kt_hi * 16);

    const float kds    = __uint_as_float(__builtin_amdgcn_readfirstlane(
        __float_as_uint(A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f)));
    const float vds    = __uint_as_float(__builtin_amdgcn_readfirstlane(
        __float_as_uint(A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f)));
    const float sscale = A.qscale * kds;

    const int  prg_lo = (rg * 16) / GQA;
    const int  prg_hi = imin(npos - 1, (rg * 16 + 15) / GQA);
    const bool rg_ok  = prg_lo < npos;

    using QFrag = typename std::conditional<KV8 == 2, v8h, v8s>::type;
    [[maybe_unused]] QFrag qf[kQReg > 0 ? kQReg : 1];
    const uint16_t* qp_tail = nullptr;
    {
        const int  n    = lane & 15;
        const int  h    = lane >> 4;
        const int  rq   = rg * 16 + n;
        const int  pq   = rq / GQA;
        const int  gq   = rq - pq * GQA;
        const bool rval = pq < npos;
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? pq : 0)) * A.q_rs +
                             (long long)(kh * GQA + gq) * A.q_hs + sl * DQ + 8 * h;
        if constexpr (kQL1 > 0) qp_tail = qp + (kQReg + kQLds) * 16;
#pragma unroll
        for (int kc = 0; kc < kQReg + kQLds; ++kc) {
            const u32x4 qw = rval ? ld_u32x4(qp + kc * 16) : zero_u32x4();
            if constexpr (KV8 == 2) {
                const u32x4 qh = { bf16w_to_f16x2(qw[0]), bf16w_to_f16x2(qw[1]),
                                   bf16w_to_f16x2(qw[2]), bf16w_to_f16x2(qw[3]) };
                if constexpr (kQReg > 0) {
                    if (kc < kQReg) qf[kc] = __builtin_bit_cast(v8h, qh);
                    else            s_q[(kc - kQReg) * NTHR + tid] = qh;
                } else {
                    s_q[kc * NTHR + tid] = qh;
                }
            } else {
                if constexpr (kQReg > 0) {
                    if (kc < kQReg) qf[kc] = __builtin_bit_cast(v8s, qw);
                    else            s_q[(kc - kQReg) * NTHR + tid] = qw;
                } else {
                    s_q[kc * NTHR + tid] = qw;
                }
            }
        }
    }

    v8f oacc[DQ / 16];
#pragma unroll
    for (int mc = 0; mc < DQ / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m_ref = -__builtin_inff();
    float l     = 0.0f;

    /* Pack rval into a wave-uniform SGPR mask; keep only posq in a VGPR across the loop. */
    const int      pq_init   = (rg * 16 + (lane & 15)) / GQA;
    const uint32_t rval_mask = __builtin_amdgcn_ballot_w32(pq_init < npos);
    const int      posq      = qbase + pq_init;
    unsigned*      s_vu      = reinterpret_cast<unsigned*>(s_v);

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi_sp) blk = A.bt[(long long)s * A.bt_rs + lb];
        blk = __builtin_amdgcn_readfirstlane(blk);
        const bool tok = (blk >= 0 && blk < A.n_blocks);
        const unsigned char* base =
            A.kv + ((long long)(tok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;

        if constexpr (KV8 == 2) {
            /* Stage K first, then V so pk and pv0/pv1 do not overlap live VGPR ranges. */
            {
                const int   key  = wave;
                const int   ch   = lane;
                const int   kk   = k0 + key;
                const u32x4 pk   = (tok && kk >= lo && kk < hi_sp)
                    ? ld_u32x4(base + key * SLOT + ch * 16) : zero_u32x4();
                const int c0 = (2 * ch) ^ (key & 7), c1 = c0 ^ 1;
                const unsigned u0 = pk[0] ^ 0x80808080u, u1 = pk[1] ^ 0x80808080u;
                s_ku.k[key * 64 + c0] = (u32x4){ i8_pair_to_f16x2(u0, u0, 0u, 1u),
                                                 i8_pair_to_f16x2(u0, u0, 2u, 3u),
                                                 i8_pair_to_f16x2(u1, u1, 0u, 1u),
                                                 i8_pair_to_f16x2(u1, u1, 2u, 3u) };
                asm volatile("" ::: "memory");
                const unsigned u2 = pk[2] ^ 0x80808080u, u3 = pk[3] ^ 0x80808080u;
                s_ku.k[key * 64 + c1] = (u32x4){ i8_pair_to_f16x2(u2, u2, 0u, 1u),
                                                 i8_pair_to_f16x2(u2, u2, 2u, 3u),
                                                 i8_pair_to_f16x2(u3, u3, 0u, 1u),
                                                 i8_pair_to_f16x2(u3, u3, 2u, 3u) };
            }
            asm volatile("" ::: "memory");
            {
                const int   kp   = lane & 7;
                const int   chv  = wave * 4 + (lane >> 3);
                const int   ka2  = k0 + 2 * kp;
                const int   kb1  = ka2 + 1;
                const unsigned char* vp = base + (2 * kp) * SLOT + HD * ESZ + chv * 8;
                const uint2 pv0  = (tok && ka2 >= lo && ka2 < hi_sp)
                    ? *reinterpret_cast<const uint2*>(vp) : make_uint2(0u, 0u);
                const uint2 pv1  = (tok && kb1 >= lo && kb1 < hi_sp)
                    ? *reinterpret_cast<const uint2*>(vp + SLOT) : make_uint2(0u, 0u);
                const int base_dim = chv * 8, kp_lo = kp & 3, col0 = kp >> 2;
                const int csw0 = col0 ^ ((base_dim >> 2) & 1);
                const unsigned ua0 = pv0.x ^ 0x80808080u, ub0 = pv1.x ^ 0x80808080u;
                s_vu[(base_dim + 0) * 8 + csw0 * 4 + kp_lo] = i8_pair_to_f16x2(ua0, ub0, 0u, 0u);
                s_vu[(base_dim + 1) * 8 + csw0 * 4 + kp_lo] = i8_pair_to_f16x2(ua0, ub0, 1u, 1u);
                s_vu[(base_dim + 2) * 8 + csw0 * 4 + kp_lo] = i8_pair_to_f16x2(ua0, ub0, 2u, 2u);
                s_vu[(base_dim + 3) * 8 + csw0 * 4 + kp_lo] = i8_pair_to_f16x2(ua0, ub0, 3u, 3u);
                asm volatile("" ::: "memory");
                const int csw1 = col0 ^ (((base_dim + 4) >> 2) & 1);
                const unsigned ua1 = pv0.y ^ 0x80808080u, ub1 = pv1.y ^ 0x80808080u;
                s_vu[(base_dim + 4) * 8 + csw1 * 4 + kp_lo] = i8_pair_to_f16x2(ua1, ub1, 0u, 0u);
                s_vu[(base_dim + 5) * 8 + csw1 * 4 + kp_lo] = i8_pair_to_f16x2(ua1, ub1, 1u, 1u);
                s_vu[(base_dim + 6) * 8 + csw1 * 4 + kp_lo] = i8_pair_to_f16x2(ua1, ub1, 2u, 2u);
                s_vu[(base_dim + 7) * 8 + csw1 * 4 + kp_lo] = i8_pair_to_f16x2(ua1, ub1, 3u, 3u);
            }
        } else {
            /* BF16 K: 16 keys x 64 u32x4 chunks (512 threads, 2 chunks/thread, XOR-swizzled). */
            const int  key  = wave;
            const int  ch   = lane;
            const int  kk   = k0 + key;
            const bool k_ok = tok && kk >= lo && kk < hi_sp;
            const u32x4 k0w = k_ok ? ld_u32x4(base + key * SLOT + (2 * ch + 0) * 16) : zero_u32x4();
            const u32x4 k1w = k_ok ? ld_u32x4(base + key * SLOT + (2 * ch + 1) * 16) : zero_u32x4();
            const int c0 = (2 * ch) ^ (key & 7), c1 = c0 ^ 1;
            s_ku.k[key * 64 + c0] = k0w;
            s_ku.k[key * 64 + c1] = k1w;

            /* BF16 V: 8 key-pairs x 64 chunks of 8 dims (16 B = u32x4 per key, XOR-swizzled). */
            const int kp  = lane & 7;
            const int chv = wave * 4 + (lane >> 3);
            const int ka2 = k0 + 2 * kp;
            const int kb1 = ka2 + 1;
            const unsigned char* vp = base + (2 * kp) * SLOT + HD * ESZ + chv * 16;
            const u32x4 va = (tok && ka2 >= lo && ka2 < hi_sp) ? ld_u32x4(vp)        : zero_u32x4();
            const u32x4 vb = (tok && kb1 >= lo && kb1 < hi_sp) ? ld_u32x4(vp + SLOT) : zero_u32x4();
            const int base_dim = chv * 8, kp_lo = kp & 3, col0 = kp >> 2;
            const int csw0 = col0 ^ ((base_dim >> 2) & 1);
            const int csw1 = col0 ^ (((base_dim + 4) >> 2) & 1);
            s_vu[(base_dim + 0) * 8 + csw0 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[0] << 16),         __uint_as_float(vb[0] << 16));
            s_vu[(base_dim + 1) * 8 + csw0 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[0] & 0xffff0000u), __uint_as_float(vb[0] & 0xffff0000u));
            s_vu[(base_dim + 2) * 8 + csw0 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[1] << 16),         __uint_as_float(vb[1] << 16));
            s_vu[(base_dim + 3) * 8 + csw0 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[1] & 0xffff0000u), __uint_as_float(vb[1] & 0xffff0000u));
            s_vu[(base_dim + 4) * 8 + csw1 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[2] << 16),         __uint_as_float(vb[2] << 16));
            s_vu[(base_dim + 5) * 8 + csw1 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[2] & 0xffff0000u), __uint_as_float(vb[2] & 0xffff0000u));
            s_vu[(base_dim + 6) * 8 + csw1 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[3] << 16),         __uint_as_float(vb[3] << 16));
            s_vu[(base_dim + 7) * 8 + csw1 * 4 + kp_lo] = f16x2_clamped(__uint_as_float(va[3] & 0xffff0000u), __uint_as_float(vb[3] & 0xffff0000u));
        }
        lds_barrier(); /* Barrier 1: s_k, s_v, s_sc ready */

        const int  n      = lane & 15;
        const int  h      = lane >> 4;
        const bool rval   = ((rval_mask >> lane) & 1u) != 0u;
        const bool rg_vis = rg_ok &&
                            (!A.causal || k0 <= qbase + prg_hi) &&
                            (A.window <= 0 || (qbase + prg_lo) - (k0 + 15) < A.window);

        v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        if (rg_vis) {
            const int ksw   = n & 7;
            const int cbase = sl * 32 + h;
            if constexpr (kQReg > 0) {
#pragma unroll
                for (int kc = 0; kc < kQReg; ++kc) {
                    const u32x4 kw = s_ku.k[n * 64 + ((cbase + kc * 2) ^ ksw)];
                    if constexpr (KV8 == 2) {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            __builtin_bit_cast(v8h, kw), qf[kc], sacc);
                    } else {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                            __builtin_bit_cast(v8s, kw), qf[kc], sacc);
                    }
                    if ((kc & 1) == 1) asm volatile("" : "+v"(sacc));
                }
            }
            if constexpr (kQL1 > 0) {
                /* 2-stage pipeline: prefetch the first tail L1 chunk behind the 2 LDS s_q WMMAs,
                 * then overlap each subsequent L1 Q load behind the current WMMA with only 2
                 * u32x4 staging registers live at a time. */
                u32x4 qw_cur = rval ? ld_u32x4(qp_tail) : zero_u32x4();
#pragma unroll
                for (int lc = 0; lc < kQLds; ++lc) {
                    const u32x4 kw = s_ku.k[n * 64 + ((cbase + (kQReg + lc) * 2) ^ ksw)];
                    const u32x4 qv = s_q[lc * NTHR + tid];
                    if constexpr (KV8 == 2) {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            __builtin_bit_cast(v8h, kw), __builtin_bit_cast(v8h, qv), sacc);
                    } else {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                            __builtin_bit_cast(v8s, kw), __builtin_bit_cast(v8s, qv), sacc);
                    }
                    asm volatile("" : "+v"(sacc));
                }
#pragma unroll 1
                for (int t = 0; t < kQL1; ++t) {
                    const int   kc      = kQReg + kQLds + t;
                    const u32x4 kw      = s_ku.k[n * 64 + ((cbase + kc * 2) ^ ksw)];
                    const u32x4 qw_next = (t + 1 < kQL1 && rval)
                        ? ld_u32x4(qp_tail + (t + 1) * 16) : zero_u32x4();
                    if constexpr (KV8 == 2) {
                        const u32x4 qh = { bf16w_to_f16x2(qw_cur[0]), bf16w_to_f16x2(qw_cur[1]),
                                           bf16w_to_f16x2(qw_cur[2]), bf16w_to_f16x2(qw_cur[3]) };
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            __builtin_bit_cast(v8h, kw), __builtin_bit_cast(v8h, qh), sacc);
                    } else {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                            __builtin_bit_cast(v8s, kw), __builtin_bit_cast(v8s, qw_cur), sacc);
                    }
                    qw_cur = qw_next;
                    asm volatile("" : "+v"(sacc));
                }
            } else {
#pragma unroll
                for (int kc = kQReg; kc < kQReg + kQLds; ++kc) {
                    const u32x4 kw = s_ku.k[n * 64 + ((cbase + kc * 2) ^ ksw)];
                    const u32x4 qv = s_q[(kc - kQReg) * NTHR + tid];
                    if constexpr (KV8 == 2) {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            __builtin_bit_cast(v8h, kw), __builtin_bit_cast(v8h, qv), sacc);
                    } else {
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                            __builtin_bit_cast(v8s, kw), __builtin_bit_cast(v8s, qv), sacc);
                    }
                    asm volatile("" : "+v"(sacc));
                }
            }
            /* s_x is disjoint from s_k and s_v: no barrier needed before writing partial scores. */
            s_x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
            s_x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        }
        lds_barrier(); /* Barrier 2: partner slice score ready in s_x */

        if (rg_vis) {
            unsigned sc_lane = 0u;
            if constexpr (KV8 == 2) {
                if (lane < 16) {
                    const int kks = k0 + lane;
                    sc_lane = (tok && kks >= lo && kks < hi_sp)
                        ? *reinterpret_cast<const unsigned*>(base + lane * SLOT + 2 * HD) : 0u;
                }
            }
            {
                const float4 a0 = s_x[(other * 2 + 0) * 32 + lane];
                sacc[0] = (sl == 0) ? (sacc[0] + a0.x) : (a0.x + sacc[0]);
                sacc[1] = (sl == 0) ? (sacc[1] + a0.y) : (a0.y + sacc[1]);
                sacc[2] = (sl == 0) ? (sacc[2] + a0.z) : (a0.z + sacc[2]);
                sacc[3] = (sl == 0) ? (sacc[3] + a0.w) : (a0.w + sacc[3]);
            }
            {
                const float4 b0 = s_x[(other * 2 + 1) * 32 + lane];
                sacc[4] = (sl == 0) ? (sacc[4] + b0.x) : (b0.x + sacc[4]);
                sacc[5] = (sl == 0) ? (sacc[5] + b0.y) : (b0.y + sacc[5]);
                sacc[6] = (sl == 0) ? (sacc[6] + b0.z) : (b0.z + sacc[6]);
                sacc[7] = (sl == 0) ? (sacc[7] + b0.w) : (b0.w + sacc[7]);
            }

            /* Wave-uniform K-scale broadcast and score scaling BEFORE lane-divergent if(interior)
             * so RDNA 4 ds_bpermute (__shfl) never reads inactive lanes (EXEC=0 -> 0.0f scale). */
            if constexpr (KV8 == 2) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const unsigned scw = __shfl(sc_lane, 8 * h + e, 32);
                    const float ks = (float)__builtin_bit_cast(
                        _Float16, (unsigned short)(scw & 0xffffu));
                    sacc[e] *= (ks * sscale);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) sacc[e] *= sscale;
            }

            float mx = -__builtin_inff();
            const bool interior = rval && tok && k0 >= lo && (k0 + 16) <= hi_sp &&
                                  (!A.causal || (k0 + 15) <= posq) &&
                                  (A.window <= 0 || (posq - k0) < A.window);
            if (interior) {
#pragma unroll
                for (int e = 0; e < 8; ++e) mx = __builtin_fmaxf(mx, sacc[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int kk = k0 + 8 * h + e;
                    bool vis = rval && tok && kk >= lo && kk < hi_sp;
                    if (A.causal) vis = vis && (kk <= posq);
                    if (A.window > 0) vis = vis && (posq - kk < A.window);
                    if (!vis) sacc[e] = -__builtin_inff();
                    mx = __builtin_fmaxf(mx, sacc[e]);
                }
            }
            mx = __builtin_fmaxf(mx, shfl_xor(mx, 16));

            if (__builtin_amdgcn_ballot_w32(rval && mx != -__builtin_inff()) != 0) {
                const bool grow = rval && (mx != -__builtin_inff()) &&
                                  (m_ref == -__builtin_inff() || mx > m_ref + PGROW);
                if (__builtin_amdgcn_ballot_w32(grow) != 0) {
                    const float corr = !grow ? 1.0f : (m_ref == -__builtin_inff() ? 0.0f : ex2(m_ref - mx));
                    if (grow) m_ref = mx;
                    l *= corr;
#pragma unroll
                    for (int mc = 0; mc < DQ / 16; ++mc) oacc[mc] *= corr;
                }

                const float off = (m_ref == -__builtin_inff()) ? 0.0f : (PSHIFT - m_ref);
                const v2h   one = { (_Float16)1.0f, (_Float16)1.0f };
                u32x4       pw;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float p0 = (sacc[2 * q + 0] == -__builtin_inff()) ? 0.0f : ex2(sacc[2 * q + 0] + off);
                    const float p1 = (sacc[2 * q + 1] == -__builtin_inff()) ? 0.0f : ex2(sacc[2 * q + 1] + off);
                    const unsigned pr = f16x2_exact(p0, p1);
#if defined(__GFX12__)
                    l = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, pr), one, l, false);
#else
                    const v2h ph = __builtin_bit_cast(v2h, pr);
                    l += (float)ph[0] + (float)ph[1];
#endif
                    if constexpr (KV8 == 2) {
                        const unsigned sc0 = __shfl(sc_lane, 8 * h + 2 * q + 0, 32);
                        const unsigned sc1 = __shfl(sc_lane, 8 * h + 2 * q + 1, 32);
                        const float vs0 = (float)__builtin_bit_cast(_Float16, (unsigned short)(sc0 >> 16));
                        const float vs1 = (float)__builtin_bit_cast(_Float16, (unsigned short)(sc1 >> 16));
                        pw[q] = f16x2_exact(p0 * vs0, p1 * vs1);
                        asm volatile("" : "+v"(l));
                    } else {
                        pw[q] = pr;
                    }
                }
                const v8h pf   = __builtin_bit_cast(v8h, pw);
                const int vcol = h ^ ((n >> 2) & 1);
#pragma unroll
                for (int mc = 0; mc < DQ / 16; ++mc) {
                    const int dim = sl * DQ + mc * 16 + n;
                    const v8h vf  = __builtin_bit_cast(v8h, s_v[dim * 2 + vcol]);
                    oacc[mc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, oacc[mc]);
                    if ((mc & 1) == 1) asm volatile("" : "+v"(oacc[mc]));
                }
            }
        }
        if (kt + 1 < kt_hi) lds_barrier(); /* Barrier 3: s_k, s_v, s_x free for next tile */
    }

    const float lt2 = l + shfl_xor(l, 16);
    const int   n   = lane & 15;
    const int   h   = lane >> 4;
    const int   rq  = rg * 16 + n;
    const int   pq  = rq / GQA;
    const int   gq  = rq - pq * GQA;
    if (pq >= npos) return;
    if (A.n_split == 1) {
        const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
        uint16_t* op = A.out + (long long)(tok0 + pq) * A.o_rs +
                       (long long)(kh * GQA + gq) * A.o_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            const unsigned w0 = pack2(oacc[mc][0] * inv, oacc[mc][1] * inv);
            const unsigned w1 = pack2(oacc[mc][2] * inv, oacc[mc][3] * inv);
            const unsigned w2 = pack2(oacc[mc][4] * inv, oacc[mc][5] * inv);
            const unsigned w3 = pack2(oacc[mc][6] * inv, oacc[mc][7] * inv);
            *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(w0, w1, w2, w3);
        }
    } else {
        const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + rq;
        float* pp = A.part + slot * (HD + 4);
        const float m_eff = (m_ref == -__builtin_inff()) ? -__builtin_inff() : (m_ref - PSHIFT);
        if (sl == 0 && h == 0) {
            pp[HD]     = m_eff;
            pp[HD + 1] = lt2;
        }
        if (m_ref == -__builtin_inff()) return;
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

template <int HD, int GQA, int KV8, class CH>
__global__ __launch_bounds__(kH512PrefillNW * 32) __attribute__((amdgpu_waves_per_eu(8)))
void g4_attn_h512_prefill_v2_kernel(G4AttnArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    g4_attn_h512_prefill_v2_body<HD, GQA, KV8>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== shared split-KV merge */

template <int HD, int GQA, int R_TILE>
__device__ __forceinline__ void g4_attn_merge_body(G4AttnArgs A) {
    constexpr int EL = 4;
    constexpr int NC = HD / (32 * EL);  /* 2 for h256, 4 for h512 */
    constexpr int KB = (HD >= 512) ? 2 : 4;
    static_assert(kMaxSplit <= 128, "four splits per lane");

    int tile = 0, kh = 0;
    unpack_grid2(A, tile, kh);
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

        float ms[4] = { ninf, ninf, ninf, ninf };
        float ls[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            const int idx = lane + sp * 32;
            if (idx < ns) {
                const float* pp = A.part + (base + (long long)idx * R_TILE) * (HD + 4);
                ms[sp] = pp[HD];
                ls[sp] = pp[HD + 1];
            }
        }
        const float mt = wave_max_f(__builtin_fmaxf(__builtin_fmaxf(ms[0], ms[1]),
                                                    __builtin_fmaxf(ms[2], ms[3])));
        if (mt == ninf) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                *reinterpret_cast<uint2*>(op + c * 128 + lane * 4) = make_uint2(0u, 0u);
            continue;
        }
        const float ws[4] = { ex2(ms[0] - mt), ex2(ms[1] - mt), ex2(ms[2] - mt), ex2(ms[3] - mt) };
        const float lt = wave_sum_f(__builtin_fmaf(ls[0], ws[0],
                                    __builtin_fmaf(ls[1], ws[1],
                                    __builtin_fmaf(ls[2], ws[2], ls[3] * ws[3]))));
        const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;

        float acc[NC][EL];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int e = 0; e < EL; ++e) acc[c][e] = 0.0f;

        uint64_t live0 = (uint64_t)__builtin_amdgcn_ballot_w32(ws[0] != 0.0f) |
                         ((uint64_t)__builtin_amdgcn_ballot_w32(ws[1] != 0.0f) << 32);
        uint64_t live1 = (uint64_t)__builtin_amdgcn_ballot_w32(ws[2] != 0.0f) |
                         ((uint64_t)__builtin_amdgcn_ballot_w32(ws[3] != 0.0f) << 32);

        auto take = [&](int (&zi)[KB], float (&wj)[KB]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                if (live0 != 0) {
                    const int b = __builtin_ctzll(live0);
                    live0 &= (live0 - 1);
                    zi[j] = b;
                    wj[j] = readlane(b < 32 ? ws[0] : ws[1], b & 31);
                } else if (live1 != 0) {
                    const int b = __builtin_ctzll(live1);
                    live1 &= (live1 - 1);
                    zi[j] = 64 + b;
                    wj[j] = readlane(b < 32 ? ws[2] : ws[3], b & 31);
                } else {
                    zi[j] = zi[0];
                    wj[j] = 0.0f;
                }
            }
        };
        auto load = [&](const int (&zi)[KB], float4 (&v)[KB][NC]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const float* pp = A.part + (base + (long long)zi[j] * R_TILE) * (HD + 4);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    v[j][c] = *reinterpret_cast<const float4*>(pp + c * 128 + lane * 4);
            }
        };
        auto fold = [&](const float (&wj)[KB], const float4 (&v)[KB][NC]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < KB; ++j)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[c][0] = __builtin_fmaf(wj[j], v[j][c].x, acc[c][0]);
                    acc[c][1] = __builtin_fmaf(wj[j], v[j][c].y, acc[c][1]);
                    acc[c][2] = __builtin_fmaf(wj[j], v[j][c].z, acc[c][2]);
                    acc[c][3] = __builtin_fmaf(wj[j], v[j][c].w, acc[c][3]);
                }
        };

        if ((live0 | live1) != 0) {
            int    za[KB], zb[KB];
            float  wa[KB], wb[KB];
            float4 va[KB][NC], vb[KB][NC];
            take(za, wa);
            load(za, va);
            while (true) {
                const bool more_b = (live0 | live1) != 0;
                if (more_b) { take(zb, wb); load(zb, vb); }
                fold(wa, va);
                if (!more_b) break;
                const bool more_a = (live0 | live1) != 0;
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
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8)))
void g4_attn_merge_kernel(G4AttnArgs A) {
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

template <int HD, int GQA, int KV8, bool TREE = false>
int launch_g4_attn(const RadArgs* a, RadStream stream) {
    if (!a || (TREE && a->n_t < 9)) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q  = r4d_opt(a, 0);
    const RadTensor* kv = r4d_opt(a, 1);
    const RadTensor* bt = r4d_opt(a, 2);
    const RadTensor* su = r4d_opt(a, 3);
    const RadTensor* kd = r4d_opt(a, 4);
    const RadTensor* vd = r4d_opt(a, 5);
    const RadTensor* cu = r4d_opt(a, 6);
    const RadTensor* o  = r4d_opt(a, 7);
    const RadTensor* tp = TREE ? r4d_opt(a, 8) : nullptr;
    if (!q || !kv || !bt || !su || !o) return R4D_NO(RAD_E_INVAL);
    if (TREE && (!tp || !tp->data)) return R4D_NO(RAD_E_INVAL);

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
    if (TREE && tp->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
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
    if (TREE && r4d_numel(tp) < rows) return R4D_NO(RAD_E_SHAPE);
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

    const bool unbounded = r4d_chain_unbounded();
    int64_t qmax_est = cu ? r4d_geti_or(a, "q_len", rows) : (rows / n_seq);
    if (qmax_est <= 0 || qmax_est > rows) qmax_est = rows;
    if (TREE && qmax_est > 64) return R4D_NO(RAD_E_SHAPE);
    const bool q16_ok   = r4d_aligned(q->data, 16) && ((q_rs | q_hs) & 7) == 0;
    const bool o16_ok   = r4d_aligned(o->data, 16) && ((o_rs | o_hs) & 7) == 0;
    const bool pf_flash = !TREE && (qmax_est > 64) && (rows >= n_seq * 32) && q16_ok && o16_ok;
    const bool chain    = !pf_flash && (r4d_geti_or(a, "chain", 0) != 0) && (rows <= (unbounded ? 128 : 64));

    constexpr int R_DEC  = (HD == 256) ? kH256R      : kH512R;
    constexpr int R_PF   = (HD == 256) ? kH256FlashR : kH512FlashR;
    constexpr int BQ_DEC = R_DEC / GQA;
    constexpr int BQ_PF  = R_PF / GQA;
    const int     bq_cur = pf_flash ? BQ_PF : BQ_DEC;

    int64_t nt = 0, tps = 0, qlen_u = 0;
    if (!cu) {
        if ((rows % n_seq) != 0) return R4D_NO(RAD_E_SHAPE);
        qlen_u = rows / n_seq;
        tps    = (qlen_u + bq_cur - 1) / bq_cur;
        nt     = n_seq * tps;
    } else {
        if (r4d_numel(cu) != n_seq + 1) return R4D_NO(RAD_E_SHAPE);
        int64_t qmax = r4d_geti_or(a, "q_len", rows);
        if (qmax <= 0 || qmax > rows) qmax = rows;
        const int64_t b1 = (rows + n_seq * (bq_cur - 1)) / bq_cur;
        const int64_t b2 = n_seq * ((qmax + bq_cur - 1) / bq_cur);
        nt = (b1 < b2) ? b1 : b2;
    }
    if (nt <= 0) return RAD_OK;
    if (nt > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);

    const int part_cap = (HD == 256)
        ? (unbounded ? kH256PartCap : kH256PartBound)
        : (unbounded ? kH512PartCap : kH512PartBound);
    int budget = pf_flash ? (part_cap / (R_PF / R_DEC)) : part_cap;
    if (chain && !unbounded)
        budget = (HD == 256) ? kH256PartBound : kH512PartBound;

    int64_t ns = 1;
    const int64_t pairs = nt * kvh;
    /* Split-KV on decode/verify, and smoothly on low-tile-count full-attention prefill chunks
     * (e.g. 12B TP1 kvh=1 or 31B TP2/TP4 short/medium chunks) without a hard pairs < 64 cliff. */
    const int64_t pf_target = (HD == 512) ? (int64_t)budget : 64;
    if ((!pf_flash || (window == 0 && pairs < pf_target)) && nt <= kTinfoMax && pairs < budget) {
        const int64_t cap_wgs = pf_flash ? pf_target : (int64_t)budget;
        ns = cap_wgs / pairs;
        if (ns > kMaxSplit) ns = kMaxSplit;
        const int64_t span = window > 0 ? window + bq_cur
                                        : r4d_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t min_tiles_per_split = pf_flash ? ((HD == 512 && KV8 == 2) ? 32 : 16) : 2;
        const int64_t nkt = (span + 15) / 16 + 1;
        if (ns > nkt / min_tiles_per_split) ns = nkt / min_tiles_per_split;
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
    ka.tpar       = TREE ? static_cast<const int*>(tp->data) : nullptr;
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
    ka.n_blocks   = (int)kv->shape[0];
    ka.n_tiles    = (int)nt;

    const int64_t total_blocks = pairs * ns;
    if (pairs > 0x7fffffff || total_blocks > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)total_blocks);
    const dim3 mgrid((uint32_t)pairs);
    if (pf_flash) {
        int rc = RAD_OK;
        if constexpr (HD == 512) {
            constexpr uint32_t v2_lds = (uint32_t)sizeof(G4AttnH512PrefillV2Smem);
            rc = R4D_EMIT(stream, (g4_attn_h512_prefill_v2_kernel<HD, GQA, KV8, R4dUnchained>),
                          grid, dim3(kH512PrefillNW * 32), v2_lds, ka);
        } else {
            rc = R4D_EMIT(stream, (g4_attn_flash_prefill_kernel<HD, GQA, KV8, R4dUnchained>),
                          grid, dim3(kFlashPrefillNW * 32), 0, ka);
        }
        if (rc != RAD_OK) return rc;
        if (ns > 1) {
            rc = R4D_EMIT(stream, (g4_attn_merge_kernel<HD, GQA, R_PF, R4dUnchained>),
                          mgrid, dim3(kThreads), 0, ka);
        }
        return rc;
    }
    constexpr uint32_t wmma_lds = (uint32_t)sizeof(G4AttnWmmaSmem<HD, KV8, kWaves, 1, TREE>);
    int rc = chain ? R4D_EMIT(stream, (g4_attn_wmma_kernel<HD, GQA, KV8, TREE, r4dchain>),
                              grid, dim3(kThreads), wmma_lds, ka)
                   : R4D_EMIT(stream, (g4_attn_wmma_kernel<HD, GQA, KV8, TREE, R4dUnchained>),
                              grid, dim3(kThreads), wmma_lds, ka);
    if (rc != RAD_OK) return rc;
    if (ns > 1) {
        rc = chain ? R4D_EMIT(stream, (g4_attn_merge_kernel<HD, GQA, R_DEC, r4dchain>),
                              mgrid, dim3(kThreads), 0, ka)
                   : R4D_EMIT(stream, (g4_attn_merge_kernel<HD, GQA, R_DEC, R4dUnchained>),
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

int r4d_rad_g4_attn_h512_gqa2_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 2, 0>(a, s);
}
int r4d_rad_g4_attn_h512_gqa2_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 2, 2>(a, s);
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

int r4d_rad_g4_attn_tree_h256_gqa4_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 4, 0, true>(a, s);
}
int r4d_rad_g4_attn_tree_h256_gqa4_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 4, 2, true>(a, s);
}
int r4d_rad_g4_attn_tree_h256_gqa8_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 8, 0, true>(a, s);
}
int r4d_rad_g4_attn_tree_h256_gqa8_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<256, 8, 2, true>(a, s);
}

int r4d_rad_g4_attn_tree_h512_gqa2_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 2, 0, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa2_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 2, 2, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa4_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 4, 0, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa4_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 4, 2, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa8_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 8, 0, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa8_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 8, 2, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa16_bf16(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 16, 0, true>(a, s);
}
int r4d_rad_g4_attn_tree_h512_gqa16_i8(const RadArgs* a, RadStream s) {
    return g4_attn::launch_g4_attn<512, 16, 2, true>(a, s);
}

}  /* extern "C" */
