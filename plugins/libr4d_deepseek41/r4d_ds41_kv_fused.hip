// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ds41_elem.hip (v2.10.1), modified for KTQ.
/* r4d_ds41_kv_fused.hip -- chained `rmsnorm_rope_roundtrip_kv_store` for DeepSeek-V4.1 window KV.
 * Fuses rmsnorm -> gptj/neox rope_rows -> fp8_e4m3/fp4_e2m1 block roundtrip -> paged bf16 kv_store
 * into one chained workgroup-per-row launch, eliminating `m.kvn` HBM traffic across all 40 trunk
 * layers + 3 DSpark context + 3 DSpark query stages (46 launches saved per step). */

#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

enum { kKvFp8 = 0, kKvFp4 = 1 };
enum { kKvUe8m0 = 0, kKvE4m3 = 1, kKvScaleF32 = 2 };
constexpr uint32_t kKvWave = 32;
constexpr int      kKvCols = 4;

__device__ __forceinline__ float kv_max(float a, float b) { return (a < b) ? b : a; }
__device__ __forceinline__ float kv_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (hi < v ? hi : v);
}

__device__ __forceinline__ float kv_e4m3_to_f32(uint32_t b) {
    const uint32_t s = (b >> 7) << 31;
    const uint32_t e = (b >> 3) & 0xfu;
    uint32_t m = b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((uint32_t)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t kv_f32_to_e4m3(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        uint32_t q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    int ee = e + 7;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

__device__ __forceinline__ int kv_ceil_log2(float v) {
    const uint32_t u = __float_as_uint(v);
    return (int)((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
}

__device__ __forceinline__ float kv_pow2(int e) {
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ float kv_block_scale(float amax, int fmt, int sc) {
    if (fmt == kKvFp8) {
        amax = kv_max(amax, 1e-4f);
        const float inv = 1.0f / 448.0f;
        return sc == kKvUe8m0 ? kv_pow2(kv_ceil_log2(amax * inv)) : amax * inv;
    }
    if (sc == kKvE4m3) {
        amax = kv_max(amax, 6.0f * 0x1p-9f);
        return kv_e4m3_to_f32(kv_f32_to_e4m3(amax / 6.0f));
    }
    amax = kv_max(amax, 6.0f * 0x1p-126f);
    const float inv = 1.0f / 6.0f;
    return sc == kKvUe8m0 ? kv_pow2(kv_ceil_log2(amax * inv)) : amax * inv;
}

__device__ __forceinline__ float kv_e2m1_rt(float v) {
    if (v != v) return 0.0f;
    const bool neg = (__float_as_uint(v) >> 31) != 0u;
    const float a = fabsf(v);
    const float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float bm = 0.0f;
#pragma unroll
    for (int c = 1; c < 8; ++c) {
        const float d = fabsf(mag[c] - a), db = fabsf(bm - a);
        if (d < db || (d == db && (c & 1) == 0)) bm = mag[c];
    }
    return neg ? -bm : bm;
}

__device__ __forceinline__ float kv_roundtrip(float v, float scale, int fmt) {
    if (fmt == kKvFp8)
        return kv_e4m3_to_f32(kv_f32_to_e4m3(kv_clamp(v / scale, -448.0f, 448.0f))) * scale;
    return kv_e2m1_rt(kv_clamp(v / scale, -6.0f, 6.0f)) * scale;
}

template <uint32_t NW>
__device__ __forceinline__ float kv_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kKvWave - 1u), wave = threadIdx.x / kKvWave;
    if (lane == 0u) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

struct KvRope {
    const float*   cs;
    long           cp, cst;
    const int32_t* pos;
    long           ps, tab_rows;
    int            hd, half, off, pairs, gptj;
    float          sign;
};

template <int B>
__device__ __forceinline__ void kv_quant_group_store(const uint16_t* buf, uint16_t* dst, int n,
                                                     uint32_t width, int fmt, int sc) {
    for (int base = 0; base < n; base += (int)width) {
        const int col = base + (int)threadIdx.x;
        const bool in = col < n;
        const float v = in ? bf16_to_f32(buf[col]) : 0.0f;
        float a = fabsf(v);
        a = a == a ? a : 0.0f;
        const float amax = r4d_xor_max<B>(a);
        if (in) dst[col] = ds_bf16_rne(kv_roundtrip(v, kv_block_scale(amax, fmt, sc), fmt));
    }
}

__device__ __forceinline__ void kv_quant_serial_store(const uint16_t* buf, uint16_t* dst, int n,
                                                      int block, uint32_t width, int fmt, int sc) {
    for (int b = (int)threadIdx.x; b < n / block; b += (int)width) {
        const uint16_t* p = buf + (long)b * block;
        float amax = 0.0f;
        for (int i = 0; i < block; ++i) amax = kv_max(amax, fabsf(bf16_to_f32(p[i])));
        const float s = kv_block_scale(amax, fmt, sc);
        for (int i = 0; i < block; ++i)
            dst[(long)b * block + i] = ds_bf16_rne(kv_roundtrip(bf16_to_f32(p[i]), s, fmt));
    }
}

#define DS41_KVF_PARAMS                                                                            \
    const uint16_t* __restrict__ x, uint32_t x_ld, const void* __restrict__ w,                     \
    const int32_t* __restrict__ slots, long slot_st, uint16_t* __restrict__ kv_cache,              \
    long n_blocks, int block_size, uint32_t n, float eps, float wadd, float mult, uint32_t M,      \
    KvRope r, int block, int fmt, int sc

template <bool WF32, uint32_t THR>
__device__ __forceinline__ void norm_rope_rt_store_run(DS41_KVF_PARAMS) {
    extern __shared__ uint16_t kv_row[];
    __shared__ float lds[THR / kKvWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const long slot = (long)slots[(long)m * slot_st];
    if (slot < 0) return;
    const long blk = slot / (long)block_size;
    if (blk >= n_blocks) return;
    const long off_in_blk = slot - blk * (long)block_size;

    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    const bool one = n <= (uint32_t)kKvCols * THR;
    float xv[kKvCols], gv[kKvCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kKvCols * THR) {
        uint16_t xb[kKvCols];
#pragma unroll
        for (int c = 0; c < kKvCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1u);
            xb[c] = xr[i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kKvCols; ++c) {
            xv[c] = bf16_to_f32(xb[c]);
            if (i0 + (uint32_t)c * THR < n) ss += xv[c] * xv[c];
        }
    }
    ss = kv_block_sum<THR / kKvWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    if (one) {
#pragma unroll
        for (int c = 0; c < kKvCols; ++c) {
            const uint32_t i = threadIdx.x + (uint32_t)c * THR;
            if (i < n) kv_row[i] = f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
            kv_row[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s * (g + wadd) * mult);
        }
    }
    __syncthreads();

    const long p = (long)r.pos[(long)m * r.ps];
    if (p >= 0 && p < r.tab_rows) {
        for (int q = (int)threadIdx.x; q < r.pairs; q += (int)THR) {
            const int hh = q / r.half, i = q - hh * r.half;
            const long ia = (long)hh * r.hd + r.off + (r.gptj ? 2 * i : i);
            const long ib = r.gptj ? ia + 1 : ia + r.half;
            const float c = r.cs[p * r.cp + (long)i * r.cst];
            const float sn = r.sign * r.cs[p * r.cp + (long)(r.half + i) * r.cst];
            const float va = bf16_to_f32(kv_row[ia]), vb = bf16_to_f32(kv_row[ib]);
            kv_row[ia] = ds_bf16_rne(va * c - vb * sn);
            kv_row[ib] = ds_bf16_rne(va * sn + vb * c);
        }
    }
    __syncthreads();

    /* kv_cache layout: [n_blocks, 1, block_size, n] bf16 (two halves K/V contiguous across n). */
    uint16_t* __restrict__ dst = kv_cache + ((size_t)blk * (size_t)block_size + (size_t)off_in_blk) * (size_t)n;
    switch (block) {
        case 1:  kv_quant_group_store<1>(kv_row, dst, (int)n, THR, fmt, sc);  break;
        case 2:  kv_quant_group_store<2>(kv_row, dst, (int)n, THR, fmt, sc);  break;
        case 4:  kv_quant_group_store<4>(kv_row, dst, (int)n, THR, fmt, sc);  break;
        case 8:  kv_quant_group_store<8>(kv_row, dst, (int)n, THR, fmt, sc);  break;
        case 16: kv_quant_group_store<16>(kv_row, dst, (int)n, THR, fmt, sc); break;
        case 32: kv_quant_group_store<32>(kv_row, dst, (int)n, THR, fmt, sc); break;
        default: kv_quant_serial_store(kv_row, dst, (int)n, block, THR, fmt, sc); break;
    }
}

template <bool WF32, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void norm_rope_rt_store_kernel(DS41_KVF_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    norm_rope_rt_store_run<WF32, THR>(x, x_ld, w, slots, slot_st, kv_cache, n_blocks, block_size,
                                      n, eps, wadd, mult, M, r, block, fmt, sc);
    if constexpr (CH::on) r4d_chain_done();
}

#undef DS41_KVF_PARAMS

bool kv_lin_step(const RadTensor& t, long* step) {
    if (t.rank == 1) { *step = (long)t.stride[0]; return true; }
    if (rad_tensor_is_contiguous(&t)) { *step = 1; return true; }
    return false;
}

}  // namespace

extern "C" int r4d_rad_ds41_rmsnorm_rope_rt_kv_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx   = r4d_opt(a, 0);
    const RadTensor* tw   = r4d_opt(a, 1);
    const RadTensor* tcs  = r4d_opt(a, 2);
    const RadTensor* tpos = r4d_opt(a, 3);
    const RadTensor* tsl  = r4d_opt(a, 4);
    const RadTensor* tkv  = r4d_opt(a, 5);
    if (!tx || !tw || !tcs || !tpos || !tsl || !tkv ||
        !tx->data || !tw->data || !tcs->data || !tpos->data || !tsl->data || !tkv->data)
        return R4D_NO(RAD_E_INVAL);

    const long n  = (long)r4d_geti_or(a, "n", 0);
    const long nh = (long)r4d_geti_or(a, "n_head", 0);
    const long hd = (long)r4d_geti_or(a, "head_dim", 0);
    const long rot = (long)r4d_geti_or(a, "rot", 0);
    const long off = (long)r4d_geti_or(a, "off", -1);
    const long inv = (long)r4d_geti_or(a, "inverse", -1);
    const long block = (long)r4d_geti_or(a, "block", 0);
    const long bs = (long)r4d_geti_or(a, "block_size", 0);
    const char* mode = r4d_gets(a, "mode");
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "scale");
    const char* kvdt = r4d_gets(a, "kv_dtype");
    if (!mode || !fs || !ss || !kvdt || std::strcmp(kvdt, "bf16") != 0)
        return R4D_NO(RAD_E_UNSUPPORTED);

    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    int fmt = 0, sc = 0;
    if (!std::strcmp(fs, "fp8_e4m3")) fmt = kKvFp8;
    else if (!std::strcmp(fs, "fp4_e2m1")) fmt = kKvFp4;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    if (!std::strcmp(ss, "ue8m0")) sc = kKvUe8m0;
    else if (!std::strcmp(ss, "e4m3") && fmt == kKvFp4) sc = kKvE4m3;
    else if (!std::strcmp(ss, "f32") && fmt == kKvFp8) sc = kKvScaleF32;
    else return R4D_NO(RAD_E_UNSUPPORTED);

    if (n < 2 || n > 16384 || nh < 1 || hd < 2 || nh * hd != n || rot < 2 || (rot & 1) ||
        off < 0 || off + rot > hd || (inv != 0 && inv != 1) || block < 1 || (n % block) != 0 ||
        bs < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (tx->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tcs->dtype != RAD_F32 || tpos->dtype != RAD_I32 || tsl->dtype != RAD_I32 ||
        tkv->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);

    long long M_rows = 0;
    const long long x_ld = r4d_rows_pitch(tx, n, &M_rows);
    if (x_ld < n || x_ld > UINT32_MAX || M_rows < 1 || M_rows > 65535 ||
        !r4d_contig(tw) || r4d_numel(tw) < n ||
        tcs->rank != 2 || tcs->shape[1] != rot || tkv->rank != 4 || !r4d_contig(tkv) ||
        tkv->shape[1] != 1 || tkv->shape[2] != bs || tkv->shape[3] != n)
        return R4D_NO(RAD_E_SHAPE);

    const long M = (long)M_rows;
    long ps = 0, ss_st = 0;
    if (r4d_numel(tpos) < M || !kv_lin_step(*tpos, &ps) ||
        r4d_numel(tsl) < M || !kv_lin_step(*tsl, &ss_st))
        return R4D_NO(RAD_E_SHAPE);

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    KvRope r{};
    r.cs = (const float*)tcs->data;
    r.cp = (long)tcs->stride[0];
    r.cst = (long)tcs->stride[1];
    r.pos = (const int32_t*)tpos->data;
    r.ps = ps;
    r.tab_rows = (long)tcs->shape[0];
    r.hd = (int)hd;
    r.half = (int)(rot / 2);
    r.off = (int)off;
    r.pairs = (int)(nh * (rot / 2));
    r.gptj = gptj ? 1 : 0;
    r.sign = inv ? -1.0f : 1.0f;

    const bool want_chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const bool unb = want_chain && r4d_ds41_chain_unbounded();
    int thr = r4d_act_threads((int)M, (int)n);
    /* Avoid idle threads at n <= 1024 and stay within AQL chain_room() (<= 384 waves) on decode/
     * verify heights M = 13..32 by stepping down workgroup size instead of overflowing 384 waves
     * (lifted when RADIANCE_CHAIN_UNBOUNDED=1). */
    if (n <= 1024 && M > 12) thr = 256;
    if (want_chain && !unb && (long long)M * (long long)(thr / 32) > 384LL) {
        if ((long long)M * 16LL <= 384LL) thr = 512;
        else if ((long long)M * 8LL <= 384LL) thr = 256;
    }
    const uint32_t lds_bytes = (uint32_t)((size_t)n * sizeof(uint16_t));
    const uint32_t grid_m = r4d_cliff_rows((uint32_t)M, 1u, (uint32_t)(thr / kKvWave));
    const bool chain = want_chain &&
                       (unb || (((long long)grid_m * (long long)(thr / kKvWave) <= 384LL) &&
                                grid_m <= 128u));

#define DS41_KVF_GO(WF, T)                                                                         \
    return R4D_CH_EMIT(chain, stream, (norm_rope_rt_store_kernel<WF, T, CH>),                      \
                       dim3(grid_m), dim3(T), lds_bytes,                                           \
                       (const uint16_t*)tx->data, (uint32_t)x_ld, tw->data,                        \
                       (const int32_t*)tsl->data, ss_st, (uint16_t*)tkv->data,                     \
                       (long)tkv->shape[0], (int)bs, (uint32_t)n, eps, wadd, mult, (uint32_t)M,    \
                       r, (int)block, fmt, sc)
#define DS41_KVF_T(WF)                                                                             \
    do {                                                                                           \
        if (thr == 1024) DS41_KVF_GO(WF, 1024);                                                    \
        if (thr == 512)  DS41_KVF_GO(WF, 512);                                                     \
        DS41_KVF_GO(WF, 256);                                                                      \
    } while (0)

    if (tw->dtype == RAD_F32) DS41_KVF_T(true);
    DS41_KVF_T(false);
#undef DS41_KVF_T
#undef DS41_KVF_GO
}
