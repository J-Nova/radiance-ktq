// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_mla_expand_wmma.hip -- RDNA 4 (gfx1201) BF16 WMMA MLA prefill expansion kernels.
 *
 * Implements high-throughput replacements for stock libr4d's scalar mla_expand_paged and
 * mla_expand_rows ops used by decompressed MLA prefill (Bailing / Ling models):
 *
 *   Scratch layout: [pages, heads, block_size, 512] bf16 (one slot of pps = pages/slots per seq)
 *   Per expanded row:
 *     K = [K_nope (128) | RoPE (64) | zero pad (64)]
 *     V = [V      (128) | zero pad (128)]
 *
 * Architecture:
 *   - 256 threads (8 wave32 waves) per workgroup, covering all 256 output GEMM columns for a
 *     head (waves 0..3 -> K_nope[0..127], waves 4..7 -> V[0..127], NC = 2 16-col tiles/wave).
 *   - MB = 4 (64 rows/WG) for aligned fast path at rows >= 48; MB = 1 (16 rows/WG) for small
 *     batches or pitched/unaligned views.
 *   - LDS-staged X tile of 128 K-elements (16 KiB for MB=4, 4 KiB for MB=1) with XOR bank
 *     swizzle `xs[t][p ^ (t & 15)]` for zero LDS bank conflicts on both write and read.
 *   - Ascending k = 0..511 in 32 gfx12 BF16 WMMA steps (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`),
 *     FP32 accumulation, single RTNE quiet-NaN-preserving BF16 rounding at store (batch-invariant
 *     across MB=1/MB=4 and aligned/pitched).
 *   - Fused RoPE copy ([128..191]) and zero-pad stores ([192..255], [384..511]) in the same
 *     workgroup, eliminating the separate expand_fill / expand_rows_fill launch.
 */

#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <climits>
#include <cstdint>

namespace {

constexpr int kLatent = 512;
constexpr int kRope   = 64;

struct ExpandPagedMeta {
    long kp, kt, wp, spg, hs, rr, bp;
    int rows, heads, bs, pages, bt_blocks, bc, offset, seq, pps;
    int* eo;
};

struct ExpandRowsMeta {
    long xr, wp, spg, hs, rr;
    int rows, heads, bs, nslot, pps;
    long rps;
    const int* cu;
};

__device__ __forceinline__ v8f wmma_bf16(v8s a, v8s b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template <bool VEC>
__device__ __forceinline__ v8s ld8(const uint16_t* p) {
    if constexpr (VEC) {
        return *(const v8s*)p;
    } else {
        v8s v;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (short)p[e];
        return v;
    }
}

template <bool VEC>
__device__ __forceinline__ void st8(uint16_t* p, r4d_u32x4 v) {
    if constexpr (VEC) {
        *(r4d_u32x4*)p = v;
    } else {
        p[0] = (uint16_t)(v[0] & 0xffffu);
        p[1] = (uint16_t)(v[0] >> 16);
        p[2] = (uint16_t)(v[1] & 0xffffu);
        p[3] = (uint16_t)(v[1] >> 16);
        p[4] = (uint16_t)(v[2] & 0xffffu);
        p[5] = (uint16_t)(v[2] >> 16);
        p[6] = (uint16_t)(v[3] & 0xffffu);
        p[7] = (uint16_t)(v[3] >> 16);
    }
}

template <int MB>
struct ExpandShared {
    static constexpr int kTok = 16 * MB;
    alignas(16) v8s xs[kTok][16];
    const uint16_t* xptr[kTok];
    long ooff[kTok];
    uint8_t ok[kTok];
    uint8_t write[kTok];
};

/* Shared WMMA contraction + coalesced store + fused RoPE copy and zero-pad store.
 *
 * Caller has already populated sm.xptr, sm.ooff, sm.ok, and sm.write in LDS and executed
 * lds_barrier().
 *
 * gfx12 wave32 WMMA fragment mapping (verified against r4d_mla_kv_bf16.hip):
 *   A [16 out cols, 16 k]: lane l holds out col (l & 15), k = k0 + 8 * (l >> 4) + e (e = 0..7)
 *   B [16 tokens,   16 k]: lane l holds token   (l & 15), k = k0 + 8 * (l >> 4) + e (e = 0..7)
 *   C [16 out cols, 16 t]: lane l holds token   (l & 15), out cols 8 * (l >> 4) + e (e = 0..7)
 */
template <int MB, bool VEC>
__device__ __forceinline__ void mla_expand_wmma_core(
    const uint16_t* __restrict__ w, long wp, uint16_t* __restrict__ ob, int head,
    ExpandShared<MB>& sm) {
    constexpr int kTok = 16 * MB;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int lhi  = lane >> 4;

    /* Waves 0..3 -> K_nope[0..127] (out col 0..127); waves 4..7 -> V[0..127] (out col 256..383). */
    const uint16_t* const wb  = w + ((long)head * 256 + (long)wave * 32) * wp;
    const uint16_t* const wp0 = wb + (long)l16 * wp + 8 * lhi;
    const uint16_t* const wp1 = wb + (long)(16 + l16) * wp + 8 * lhi;
    const int out_col0        = (wave < 4) ? (wave * 32) : (256 + (wave - 4) * 32);

    v8f acc[2][MB];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int r = 0; r < MB; ++r) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[n][r][e] = 0.0f;
        }
    }

    /* Four 128-wide K tiles covering k = 0..511 in ascending 16-wide WMMA steps. */
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const int k_base = kt * 128;

        /* Stage X[kTok, k_base .. k_base + 127] into LDS with XOR bank swizzle. */
#pragma unroll
        for (int i = 0; i < MB; ++i) {
            const int idx = i * 256 + tid;
            const int t   = idx >> 4;
            const int p   = idx & 15;
            const uint16_t* const xp = sm.xptr[t];
            v8s v = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (xp) v = ld8<VEC>(xp + k_base + 8 * p);
            sm.xs[t][p ^ (t & 15)] = v;
        }

        /* Overlap step-0 weight load with the LDS staging barrier. */
        v8s a0[2];
        a0[0] = ld8<VEC>(wp0 + k_base);
        a0[1] = ld8<VEC>(wp1 + k_base);
        lds_barrier();

#pragma unroll
        for (int s = 0; s < 8; s += 2) {
            const int k0 = k_base + 16 * s;

            v8s a1[2];
            a1[0] = ld8<VEC>(wp0 + k0 + 16);
            a1[1] = ld8<VEC>(wp1 + k0 + 16);

            v8s b0[MB];
#pragma unroll
            for (int r = 0; r < MB; ++r) {
                b0[r] = sm.xs[16 * r + l16][(2 * s + lhi) ^ l16];
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int r = 0; r < MB; ++r) {
                    acc[n][r] = wmma_bf16(a0[n], b0[r], acc[n][r]);
                }
            }

            if (s + 2 < 8) {
                a0[0] = ld8<VEC>(wp0 + k0 + 32);
                a0[1] = ld8<VEC>(wp1 + k0 + 32);
            }

            v8s b1[MB];
#pragma unroll
            for (int r = 0; r < MB; ++r) {
                b1[r] = sm.xs[16 * r + l16][(2 * s + 2 + lhi) ^ l16];
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int r = 0; r < MB; ++r) {
                    acc[n][r] = wmma_bf16(a1[n], b1[r], acc[n][r]);
                }
            }
        }

        if (kt < 3) lds_barrier();
    }

    /* Store K_nope[0..127] and V[256..383] (8 contiguous bf16 per lane -> 16-byte coalesced). */
    const r4d_u32x4 zero4 = { 0u, 0u, 0u, 0u };
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        const int t = 16 * r + l16;
        if (!sm.write[t]) continue;
        const bool ok = (sm.ok[t] != 0);
        uint16_t* const orow = ob + sm.ooff[t] + out_col0 + 8 * lhi;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            r4d_u32x4 v = zero4;
            if (ok) {
                v[0] = bf16x2_rne_nan(acc[n][r][0], acc[n][r][1]);
                v[1] = bf16x2_rne_nan(acc[n][r][2], acc[n][r][3]);
                v[2] = bf16x2_rne_nan(acc[n][r][4], acc[n][r][5]);
                v[3] = bf16x2_rne_nan(acc[n][r][6], acc[n][r][7]);
            }
            st8<VEC>(orow + 16 * n, v);
        }
    }

    /* Fused RoPE copy [128..191] and zero-pad stores [192..255], [384..511].
     * 8 consecutive threads (v = 0..7) write one contiguous 128-byte line per region. */
    const int v_idx  = tid & 7;
    const int r_lane = tid >> 3;
#pragma unroll
    for (int t = r_lane; t < kTok; t += 32) {
        if (!sm.write[t]) continue;
        uint16_t* const orow     = ob + sm.ooff[t];
        const uint16_t* const xp = sm.xptr[t];
        r4d_u32x4 rv             = zero4;
        if (xp) {
            const v8s r8 = ld8<VEC>(xp + kLatent + 8 * v_idx);
            rv           = __builtin_bit_cast(r4d_u32x4, r8);
        }
        st8<VEC>(orow + 128 + 8 * v_idx, rv);
        st8<VEC>(orow + 192 + 8 * v_idx, zero4);
        st8<VEC>(orow + 384 + 8 * v_idx, zero4);
        st8<VEC>(orow + 448 + 8 * v_idx, zero4);
    }
}

template <int MB, bool VEC>
__global__ __launch_bounds__(256) void expand_paged_wmma_kernel(
    const uint16_t* __restrict__ kv, const int* __restrict__ bt, const int* __restrict__ su,
    const uint16_t* __restrict__ w, uint16_t* __restrict__ out, ExpandPagedMeta m) {
    constexpr int kTok = 16 * MB;
    __shared__ ExpandShared<MB> sm;

    const int tid  = (int)threadIdx.x;
    const int r0   = (int)blockIdx.x * kTok;
    const int head = (int)blockIdx.y;
    const int seq  = (int)blockIdx.z;

    const int* const bt_s = bt + (long)seq * m.bp;
    const int su_s        = su[seq];

    /* Write per-sequence block extent once. */
    if (tid == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        m.eo[seq] = su_s > m.offset ? (su_s - m.offset < m.rows ? su_s - m.offset : m.rows) : 0;
    }

    if (tid < kTok) {
        const int row   = r0 + tid;
        const bool bs16 = (m.bs == 16);
        if (row < m.rows) {
            const int srow   = m.offset + row;
            const int blk    = bs16 ? (srow >> 4) : (srow / m.bs);
            const int in_blk = bs16 ? (srow & 15) : (srow % m.bs);
            const int page =
                (srow < su_s && blk < m.bt_blocks) ? bt_s[(long)blk * m.bc] : -1;
            const bool ok  = (srow < su_s && page >= 0 && page < m.pages);
            const int opg  = bs16 ? (row >> 4) : (row / m.bs);
            const int orw  = bs16 ? (row & 15) : (row % m.bs);
            sm.write[tid]  = 1;
            sm.ok[tid]     = ok ? 1 : 0;
            sm.xptr[tid]   = ok ? (kv + (long)page * m.kp + (long)in_blk * m.kt) : nullptr;
            sm.ooff[tid]   = (long)opg * m.spg + (long)orw * m.rr;
        } else {
            sm.write[tid] = 0;
            sm.ok[tid]    = 0;
            sm.xptr[tid]  = nullptr;
            sm.ooff[tid]  = 0;
        }
    }
    lds_barrier();

    uint16_t* const ob = out + (long)seq * m.pps * m.spg + (long)head * m.hs;
    mla_expand_wmma_core<MB, VEC>(w, m.wp, ob, head, sm);
}

template <int MB, bool VEC>
__global__ __launch_bounds__(256) void expand_rows_wmma_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
    ExpandRowsMeta m) {
    constexpr int kTok = 16 * MB;
    __shared__ ExpandShared<MB> sm;

    const int tid  = (int)threadIdx.x;
    const int r0   = (int)blockIdx.x * kTok;
    const int head = (int)blockIdx.y;

    if (tid < kTok) {
        const int row   = r0 + tid;
        const bool bs16 = (m.bs == 16);
        if (row < m.rows) {
            /* Binary search for the last sequence s in [0, nslot) with cu[s] <= row,
             * matching stock linear scan even across empty sequences (cu[s] == cu[s + 1]). */
            int lo = 0;
            int hi = m.nslot;
            while (hi - lo > 1) {
                const int mid = (lo + hi) >> 1;
                if (m.cu[mid] <= row) lo = mid;
                else hi = mid;
            }
            const int s   = lo;
            const long j  = (long)row - (long)m.cu[s];
            const bool on = (j >= 0 && j < m.rps);
            sm.write[tid] = on ? 1 : 0;
            sm.ok[tid]    = on ? 1 : 0;
            sm.xptr[tid]  = on ? (x + (long)row * m.xr) : nullptr;
            if (on) {
                const long opg = bs16 ? (j >> 4) : (j / m.bs);
                const long orw = bs16 ? (j & 15) : (j % m.bs);
                sm.ooff[tid]   = (long)s * m.pps * m.spg + opg * m.spg + orw * m.rr;
            } else {
                sm.ooff[tid] = 0;
            }
        } else {
            sm.write[tid] = 0;
            sm.ok[tid]    = 0;
            sm.xptr[tid]  = nullptr;
            sm.ooff[tid]  = 0;
        }
    }
    lds_barrier();

    uint16_t* const ob = out + (long)head * m.hs;
    mla_expand_wmma_core<MB, VEC>(w, m.wp, ob, head, sm);
}

/* Scratch identity page table: entry (s, p) = s * pps + p for p < pps, else -1. */
__global__ __launch_bounds__(256) void pages_fill_kernel(int* __restrict__ tbl, long n, long P,
                                                         int pps) {
    const long i = (long)blockIdx.x * 256 + (long)threadIdx.x;
    if (i < n) {
        const long p = i % P;
        tbl[i]       = p < pps ? (int)((i / P) * pps + p) : -1;
    }
}

int expand_paged_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const auto &kv = a->t[0], &bt = a->t[1], &su = a->t[2], &w = a->t[3], &o = a->t[4],
               &off = a->t[5], &eo = a->t[6];
    const long heads = r4d_geti_or(a, "heads", 0);
    const long bs    = r4d_geti_or(a, "block_size", 0);
    const long M     = r4d_geti_or(a, "M", 0);

    if (kv.dtype != RAD_BF16 || bt.dtype != RAD_I32 || su.dtype != RAD_I32 ||
        w.dtype != RAD_BF16 || o.dtype != RAD_BF16 || off.dtype != RAD_I32 ||
        eo.dtype != RAD_I32) {
        return R4D_NO(RAD_E_DTYPE);
    }
    if (!kv.data || !bt.data || !su.data || !w.data || !o.data || !off.data || !eo.data) {
        return R4D_NO(RAD_E_INVAL);
    }
    if (off.rank != 1 || off.shape[0] != 2 || !r4d_contig(&off)) return R4D_NO(RAD_E_SHAPE);

    const int32_t* const offp = (const int32_t*)off.data;
    const long offset         = offp[0];
    const long rows           = offp[1];

    if (o.rank != 4) return R4D_NO(RAD_E_SHAPE);
    const int64_t P   = o.shape[0];
    const long spg    = o.stride[0];
    const long hs     = o.stride[1];
    const long rr     = o.stride[2];
    const int64_t ns  = bt.shape[0];
    const int64_t slots = r4d_geti_or(a, "slots", 0);
    if (ns < 1 || slots < 1 || slots > 65535 || ns > slots || P % slots) return R4D_NO(RAD_E_SHAPE);
    const int64_t pps = P / slots;

    if (M < 1 || M > 65535 || rows < 1 || rows > M ||
        r4d_geti_or(a, "latent_dim", 0) != kLatent || r4d_geti_or(a, "rope_dim", 0) != kRope ||
        heads < 1 || heads > 64 || bs < 1 || bs > 256 || offset < 0 ||
        offset > (long)INT_MAX - rows || ns > 65535 ||
        kv.rank != 4 || kv.shape[0] < 1 || kv.shape[0] > INT_MAX || kv.shape[1] != 1 ||
        kv.shape[2] != bs || kv.shape[3] < kLatent + kRope || kv.stride[3] != 1 ||
        kv.stride[2] < kLatent + kRope || kv.stride[0] < bs * kv.stride[2] ||
        bt.rank != 2 || bt.shape[1] < 1 || bt.shape[1] > INT_MAX / bs || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        (int64_t)bt.shape[1] * bs < (int64_t)offset + rows ||
        su.rank != 1 || su.shape[0] != ns || !r4d_contig(&su) ||
        w.rank != 2 || w.shape[0] != heads * 256 || w.shape[1] != kLatent || w.stride[1] != 1 ||
        w.stride[0] < kLatent ||
        eo.rank != 1 || eo.shape[0] != ns || !r4d_contig(&eo) ||
        o.shape[1] != heads || o.shape[2] != bs || o.shape[3] != 512 || o.stride[3] != 1 ||
        rr < 512 || hs < bs * rr || spg < (int64_t)heads * hs ||
        pps < (rows + bs - 1) / bs || pps > INT_MAX) {
        return R4D_NO(RAD_E_SHAPE);
    }

    const ExpandPagedMeta m{ kv.stride[0], kv.stride[2], w.stride[0], spg, hs, rr, bt.stride[0],
                             (int)rows, (int)heads, (int)bs, (int)kv.shape[0], (int)bt.shape[1],
                             (int)bt.stride[1], (int)offset, (int)ns, (int)pps, (int*)eo.data };

    const bool vec = r4d_aligned(kv.data, 16) && (kv.stride[0] % 8 == 0) &&
                     (kv.stride[2] % 8 == 0) && r4d_aligned(w.data, 16) &&
                     (w.stride[0] % 8 == 0) && r4d_aligned(o.data, 16) && (spg % 8 == 0) &&
                     (hs % 8 == 0) && (rr % 8 == 0);

    if (vec && rows >= 48) {
        const unsigned ng = (unsigned)((rows + 63) / 64);
        return R4D_EMIT(stream, (expand_paged_wmma_kernel<4, true>),
                        dim3(ng, (unsigned)heads, (unsigned)ns), dim3(256), 0,
                        (const uint16_t*)kv.data, (const int*)bt.data, (const int*)su.data,
                        (const uint16_t*)w.data, (uint16_t*)o.data, m);
    }
    const unsigned ng = (unsigned)((rows + 15) / 16);
    if (vec) {
        return R4D_EMIT(stream, (expand_paged_wmma_kernel<1, true>),
                        dim3(ng, (unsigned)heads, (unsigned)ns), dim3(256), 0,
                        (const uint16_t*)kv.data, (const int*)bt.data, (const int*)su.data,
                        (const uint16_t*)w.data, (uint16_t*)o.data, m);
    }
    return R4D_EMIT(stream, (expand_paged_wmma_kernel<1, false>),
                    dim3(ng, (unsigned)heads, (unsigned)ns), dim3(256), 0,
                    (const uint16_t*)kv.data, (const int*)bt.data, (const int*)su.data,
                    (const uint16_t*)w.data, (uint16_t*)o.data, m);
}

int expand_rows_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R4D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &w = a->t[1], &cu = a->t[2], &o = a->t[3];
    const RadTensor* tbl = r4d_opt(a, 4);
    const long heads     = r4d_geti_or(a, "heads", 0);
    const long bs        = r4d_geti_or(a, "block_size", 0);
    const long band      = r4d_geti_or(a, "M", 0);

    if (x.dtype != RAD_BF16 || w.dtype != RAD_BF16 || cu.dtype != RAD_I32 || o.dtype != RAD_BF16) {
        return R4D_NO(RAD_E_DTYPE);
    }
    if (tbl && tbl->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    if (!x.data || !w.data || !cu.data || !o.data) return R4D_NO(RAD_E_INVAL);

    if (cu.rank != 1 || cu.shape[0] < 2 || !r4d_contig(&cu)) return R4D_NO(RAD_E_SHAPE);
    const int64_t ns = cu.shape[0] - 1;
    if (o.rank != 4) return R4D_NO(RAD_E_SHAPE);
    const int64_t P    = o.shape[0];
    const long spg     = o.stride[0];
    const long hs      = o.stride[1];
    const long rr      = o.stride[2];
    const long slots   = r4d_geti_or(a, "slots", 0);
    if (ns > 65535 || slots < 1 || slots > 65535 || ns > slots || P % slots) {
        return R4D_NO(RAD_E_SHAPE);
    }
    const int64_t pps = P / slots;

    if (x.rank != 2 || x.shape[0] < 1 || x.shape[0] > 65535 || x.shape[1] < kLatent + kRope ||
        x.stride[1] != 1) {
        return R4D_NO(RAD_E_SHAPE);
    }
    const long M = x.shape[0];
    if ((band > 0 && M > band) || r4d_geti_or(a, "latent_dim", 0) != kLatent ||
        r4d_geti_or(a, "rope_dim", 0) != kRope || heads < 1 || heads > 64 || bs < 1 || bs > 256 ||
        w.rank != 2 || w.shape[0] != heads * 256 || w.shape[1] != kLatent || w.stride[1] != 1 ||
        w.stride[0] < kLatent ||
        o.shape[1] != heads || o.shape[2] != bs || o.shape[3] != 512 || o.stride[3] != 1 ||
        rr < 512 || hs < bs * rr || spg < (int64_t)heads * hs ||
        pps < (M + bs - 1) / bs || pps > INT_MAX ||
        (tbl &&
         (tbl->rank != 2 || tbl->shape[0] != ns || tbl->shape[1] != P || !r4d_contig(tbl)))) {
        return R4D_NO(RAD_E_SHAPE);
    }

    const ExpandRowsMeta m{ x.stride[0], w.stride[0], spg, hs, rr, (int)M, (int)heads, (int)bs,
                            (int)ns, (int)pps, (long)pps * bs, (const int*)cu.data };

    const bool vec = r4d_aligned(x.data, 16) && (x.stride[0] % 8 == 0) &&
                     r4d_aligned(w.data, 16) && (w.stride[0] % 8 == 0) &&
                     r4d_aligned(o.data, 16) && (spg % 8 == 0) && (hs % 8 == 0) && (rr % 8 == 0);

    int rc = RAD_OK;
    if (vec && M >= 48) {
        const unsigned ng = (unsigned)((M + 63) / 64);
        rc = R4D_EMIT(stream, (expand_rows_wmma_kernel<4, true>), dim3(ng, (unsigned)heads),
                      dim3(256), 0, (const uint16_t*)x.data, (const uint16_t*)w.data,
                      (uint16_t*)o.data, m);
    } else if (vec) {
        const unsigned ng = (unsigned)((M + 15) / 16);
        rc = R4D_EMIT(stream, (expand_rows_wmma_kernel<1, true>), dim3(ng, (unsigned)heads),
                      dim3(256), 0, (const uint16_t*)x.data, (const uint16_t*)w.data,
                      (uint16_t*)o.data, m);
    } else {
        const unsigned ng = (unsigned)((M + 15) / 16);
        rc = R4D_EMIT(stream, (expand_rows_wmma_kernel<1, false>), dim3(ng, (unsigned)heads),
                      dim3(256), 0, (const uint16_t*)x.data, (const uint16_t*)w.data,
                      (uint16_t*)o.data, m);
    }
    if (rc != RAD_OK) return rc;

    if (tbl) {
        const long total = (long)ns * P;
        return R4D_EMIT(stream, pages_fill_kernel, dim3((unsigned)((total + 255) / 256)),
                        dim3(256), 0, (int*)tbl->data, total, (long)P, (int)pps);
    }
    return RAD_OK;
}

} /* namespace */

extern "C" int r4d_rad_mla_expand_paged_wmma(const RadArgs* a, RadStream stream) {
    return expand_paged_body(a, stream);
}

extern "C" int r4d_rad_mla_expand_rows_wmma(const RadArgs* a, RadStream stream) {
    return expand_rows_body(a, stream);
}
