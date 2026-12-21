// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ds41_elem.hip and libgeneric/gen_glm.hip (PR #1431), modified for KTQ.
/* r4d_ds41_prefill.hip -- RDNA 4 prefill fast path for DeepSeek-V4.1:
 *   Vectorized uint4 `rope_rows_roundtrip` (M >= 64, block=32, gptj, fp8_e4m3|fp4_e2m1):
 *   each thread processes 8 adjacent bf16 columns (16-byte load/store), 4 lanes per 32-element
 *   quantization group. Falls back cleanly to a scalar-safe path on unaligned runtime strides. */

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

enum { kPfFp8 = 0, kPfFp4 = 1 };
enum { kPfUe8m0 = 0, kPfE4m3 = 1, kPfScaleF32 = 2 };

__device__ __forceinline__ float pf_max(float a, float b) { return (a < b) ? b : a; }
__device__ __forceinline__ float pf_clamp(float v, float lo, float hi) {
    return v < lo ? lo : (hi < v ? hi : v);
}

__device__ __forceinline__ float pf_e4m3_to_f32(uint32_t b) {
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

__device__ __forceinline__ uint32_t pf_f32_to_e4m3(float f) {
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

__device__ __forceinline__ int pf_ceil_log2(float v) {
    const uint32_t u = __float_as_uint(v);
    return (int)((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
}

__device__ __forceinline__ float pf_pow2(int e) {
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ float pf_block_scale(float amax, int fmt, int sc) {
    if (fmt == kPfFp8) {
        amax = pf_max(amax, 1e-4f);
        const float inv = 1.0f / 448.0f;
        return sc == kPfUe8m0 ? pf_pow2(pf_ceil_log2(amax * inv)) : amax * inv;
    }
    if (sc == kPfE4m3) {
        amax = pf_max(amax, 6.0f * 0x1p-9f);
        return pf_e4m3_to_f32(pf_f32_to_e4m3(amax / 6.0f));
    }
    amax = pf_max(amax, 6.0f * 0x1p-126f);
    const float inv = 1.0f / 6.0f;
    return sc == kPfUe8m0 ? pf_pow2(pf_ceil_log2(amax * inv)) : amax * inv;
}

__device__ __forceinline__ float pf_e2m1_rt(float v) {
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

__device__ __forceinline__ float pf_roundtrip(float v, float scale, int fmt) {
    if (fmt == kPfFp8)
        return pf_e4m3_to_f32(pf_f32_to_e4m3(pf_clamp(v / scale, -448.0f, 448.0f))) * scale;
    return pf_e2m1_rt(pf_clamp(v / scale, -6.0f, 6.0f)) * scale;
}

struct PfRope {
    const float*   cs;
    long           cp, cst;
    const int32_t* pos;
    long           ps, tab_rows;
    int            hd, half, off;
    float          sign;
};

template <class CH>
__global__ __launch_bounds__(256) void ds41_rope_rt_vec_kernel(
    uint16_t* x, long xp, int n, long rows, PfRope r, int fmt, int sc) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint64_t tid = (uint64_t)blockIdx.x * 256ull + (uint64_t)threadIdx.x;
    const uint64_t col0 = tid * 8ull;
    const bool in = col0 < (uint64_t)(uint32_t)n;
    const uint32_t u_hd = (uint32_t)r.hd;
    const uint32_t hh = (uint32_t)(col0 / (uint64_t)u_hd);
    const int d0 = (int)(col0 - (uint64_t)hh * (uint64_t)u_hd) - r.off;
    const bool rot = in && d0 >= 0 && d0 < 2 * r.half;
    const uint64_t u_rows = rows > 0 ? (uint64_t)rows : 0ull;
    for (uint64_t g = (uint64_t)blockIdx.y; g * 8ull < u_rows; g += (uint64_t)gridDim.y) {
        const uint64_t m0 = g * 8ull;
#pragma unroll 1
        for (uint32_t rr = 0u; rr < 8u; ++rr) {
            const uint64_t m = m0 + (uint64_t)rr;
            if (m >= u_rows) break;
            uint16_t* row = x + m * (uint64_t)xp;
            const long p = (long)r.pos[(long)m * r.ps];
            if (in) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row + col0);
                const uint16_t h[8] = {
                    (uint16_t)(raw.x & 0xffffu), (uint16_t)(raw.x >> 16),
                    (uint16_t)(raw.y & 0xffffu), (uint16_t)(raw.y >> 16),
                    (uint16_t)(raw.z & 0xffffu), (uint16_t)(raw.z >> 16),
                    (uint16_t)(raw.w & 0xffffu), (uint16_t)(raw.w >> 16),
                };
                float v[8];
                if (rot && p >= 0 && p < r.tab_rows) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int i = (d0 >> 1) + j;
                        const float c = r.cs[p * r.cp + (long)i * r.cst];
                        const float sn = r.sign * r.cs[p * r.cp + (long)(r.half + i) * r.cst];
                        const float va = bf16_to_f32(h[2 * j]), vb = bf16_to_f32(h[2 * j + 1]);
                        v[2 * j]     = ds_round_bf16(va * c - vb * sn);
                        v[2 * j + 1] = ds_round_bf16(va * sn + vb * c);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = bf16_to_f32(h[j]);
                }
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float a = fabsf(v[j]);
                    a = a == a ? a : 0.0f;
                    amax = j == 0 ? a : fmaxf(amax, a);
                }
                amax = fmaxf(amax, r4d_xor_lane<1>(amax));
                amax = fmaxf(amax, r4d_xor_lane<2>(amax));
                const float scale = pf_block_scale(amax, fmt, sc);
                uint16_t o[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = ds_bf16_rne(pf_roundtrip(v[j], scale, fmt));
                uint4 out;
                out.x = (uint32_t)o[0] | ((uint32_t)o[1] << 16);
                out.y = (uint32_t)o[2] | ((uint32_t)o[3] << 16);
                out.z = (uint32_t)o[4] | ((uint32_t)o[5] << 16);
                out.w = (uint32_t)o[6] | ((uint32_t)o[7] << 16);
                *reinterpret_cast<uint4*>(row + col0) = out;
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(256) void ds41_rope_rt_scalar32_kernel(
    uint16_t* x, long xp, int n, long rows, PfRope r, int fmt, int sc) {
    if constexpr (CH::on) r4d_chain_wait();
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const bool in = col < (uint32_t)n;
    const uint32_t u_hd = (uint32_t)r.hd;
    const uint32_t hh = col / u_hd;
    const int d = (int)(col - hh * u_hd) - r.off;
    const bool rot = in && d >= 0 && d < 2 * r.half;
    const int i = d >> 1;
    const bool is_a = (d & 1) == 0;
    const uint64_t u_rows = rows > 0 ? (uint64_t)rows : 0ull;
    for (uint64_t m = (uint64_t)blockIdx.y; m < u_rows; m += (uint64_t)gridDim.y) {
        uint16_t* row = x + m * (uint64_t)xp;
        const uint32_t h = in ? (uint32_t)row[col] : 0u;
        const uint32_t hp = r4d_xor_lane_u32<1>(h);
        float v = bf16_to_f32((uint16_t)h);
        const long p = (long)r.pos[(long)m * r.ps];
        if (rot && p >= 0 && p < r.tab_rows) {
            const float c = r.cs[p * r.cp + (long)i * r.cst];
            const float sn = r.sign * r.cs[p * r.cp + (long)(r.half + i) * r.cst];
            const float va = is_a ? v : bf16_to_f32((uint16_t)hp);
            const float vb = is_a ? bf16_to_f32((uint16_t)hp) : v;
            v = ds_round_bf16(is_a ? (va * c - vb * sn) : (va * sn + vb * c));
        }
        float a = fabsf(v);
        a = a == a ? a : 0.0f;
        const float amax = r4d_xor_max<32>(a);
        if (in) row[col] = ds_bf16_rne(pf_roundtrip(v, pf_block_scale(amax, fmt, sc), fmt));
    }
    if constexpr (CH::on) r4d_chain_done();
}

unsigned pf_grid_rows(long m) { return (unsigned)(m < 65535 ? m : 65535); }

bool pf_lin_step(const RadTensor& t, long* step) {
    if (t.rank == 1) { *step = (long)t.stride[0]; return true; }
    if (rad_tensor_is_contiguous(&t)) { *step = 1; return true; }
    return false;
}

}  // namespace

extern "C" int r4d_rad_ds41_rope_rt_prefill(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx   = r4d_opt(a, 0);
    const RadTensor* tcs  = r4d_opt(a, 1);
    const RadTensor* tpos = r4d_opt(a, 2);
    if (!tx || !tcs || !tpos || !tx->data || !tcs->data || !tpos->data) return R4D_NO(RAD_E_INVAL);

    const long nh = (long)r4d_geti_or(a, "n_head", 0);
    const long hd = (long)r4d_geti_or(a, "head_dim", 0);
    const long rot = (long)r4d_geti_or(a, "rot", 0);
    const long off = (long)r4d_geti_or(a, "off", -1);
    const long inv = (long)r4d_geti_or(a, "inverse", -1);
    const long block = (long)r4d_geti_or(a, "block", 0);
    const char* mode = r4d_gets(a, "mode");
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "scale");
    if (!mode || !fs || !ss || std::strcmp(mode, "gptj") != 0 || block != 32)
        return R4D_NO(RAD_E_UNSUPPORTED);

    int fmt = 0, sc = 0;
    if (!std::strcmp(fs, "fp8_e4m3")) fmt = kPfFp8;
    else if (!std::strcmp(fs, "fp4_e2m1")) fmt = kPfFp4;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    if (!std::strcmp(ss, "ue8m0")) sc = kPfUe8m0;
    else if (!std::strcmp(ss, "e4m3") && fmt == kPfFp4) sc = kPfE4m3;
    else if (!std::strcmp(ss, "f32") && fmt == kPfFp8) sc = kPfScaleF32;
    else return R4D_NO(RAD_E_UNSUPPORTED);

    if (nh < 1 || hd < 2 || (hd & 1) || rot < 2 || (rot & 1) || off < 0 || (off & 1) ||
        off + rot > hd || (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);
    const long n = nh * hd;
    if ((n % 32) != 0) return R4D_NO(RAD_E_SHAPE);
    if (tx->dtype != RAD_BF16 || tcs->dtype != RAD_F32 || tpos->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    long long M_rows = 0;
    const long long x_ld = r4d_rows_pitch(tx, n, &M_rows);
    if (x_ld < n || M_rows < 1 || tcs->rank != 2 || tcs->shape[1] != rot)
        return R4D_NO(RAD_E_SHAPE);
    const long M = (long)M_rows;
    long ps = 0;
    if (r4d_numel(tpos) < M || !pf_lin_step(*tpos, &ps)) return R4D_NO(RAD_E_SHAPE);

    PfRope r{};
    r.cs = (const float*)tcs->data;
    r.cp = (long)tcs->stride[0];
    r.cst = (long)tcs->stride[1];
    r.pos = (const int32_t*)tpos->data;
    r.ps = ps;
    r.tab_rows = (long)tcs->shape[0];
    r.hd = (int)hd;
    r.half = (int)(rot / 2);
    r.off = (int)off;
    r.sign = inv ? -1.0f : 1.0f;

    uint16_t* xd = (uint16_t*)tx->data;
    const long xp = (long)x_ld;

    /* Prefill-only row (M >= 64): always emit plain unchained kernels so spinning blocks cannot
     * starve wide predecessors on gfx12xx (rad_kernel_chain returns 0 for this row). */
    if (M >= 64 && (n % 8) == 0 && (r.hd % 8) == 0 && (r.off % 8) == 0 &&
        ((2 * r.half) % 8) == 0 && (xp % 8) == 0 && (((uintptr_t)xd) & 15u) == 0u) {
        const dim3 vg((unsigned)((n + 2047) / 2048), pf_grid_rows((M + 7) / 8));
        return R4D_EMIT(stream, (ds41_rope_rt_vec_kernel<R4dUnchained>), vg, dim3(256), 0,
                        xd, xp, (int)n, M, r, fmt, sc);
    }
    const dim3 sg((unsigned)((n + 255) / 256), pf_grid_rows(M));
    return R4D_EMIT(stream, (ds41_rope_rt_scalar32_kernel<R4dUnchained>), sg, dim3(256), 0,
                    xd, xp, (int)n, M, r, fmt, sc);
}
