// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Derived from StillDeadcode/radiance libr4d/r4d_moe_mxfp4.hip (v2.12.1, the wide prefill form), cut to one geometry and given HEPH weights.
/* r4d_heph_prefill.hip -- the routed expert GEMMs of prefill chunks (above 64 rows) on HEPH weights. Jobs of BM rows of one expert, blocks of 128 columns, eight waves as WR row waves times WC column
 * waves; the job's activations and weights are staged in LDS 128 of K at a time, the next stage loading while the current one computes. A thread stages one 64-weight block a stage and decodes it on
 * the way into LDS; from there on it is radiance's kernel, operation for operation, so an expert's outputs are those of its MXFP4 form.
 * One launch a run of one rate. The last zeroes the rows past the last expert's. */
#include "heph_decode.hip.h"
#include "r4d_q8.h"

namespace {

typedef int   i2v __attribute__((ext_vector_type(2)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef unsigned short hs2 __attribute__((ext_vector_type(2)));
constexpr int kCols = 128, kStage = 128, kPitch = kStage + 8;      /* the padded pitch puts the sixteen rows of a fragment on different LDS banks */

/* the eight E2M1 magnitudes times 2^-d as E4M3 bytes (exact to d = 8) */
__device__ __constant__ uint32_t kMag[9][2] = { { 0x3c383000u, 0x4c484440u }, { 0x34302800u, 0x44403c38u }, { 0x2c282000u, 0x3c383430u }, { 0x24201800u, 0x34302c28u }, { 0x1c181000u, 0x2c282420u },
                                                { 0x14100800u, 0x24201c18u }, { 0x0c080400u, 0x1c181410u }, { 0x06040200u, 0x14100c08u }, { 0x03020100u, 0x0c080604u } };

__device__ __forceinline__ hu4 ldg16(const uint8_t* p) { return *(HEPH_G(hu4))p; }
__device__ __forceinline__ f8v zero8() { return f8v{ 0, 0, 0, 0, 0, 0, 0, 0 }; }
__device__ __forceinline__ f8v mma(i2v a, i2v b, f8v c) { return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); }
__device__ __forceinline__ i2v frag(const uint8_t* lds, int row0, int k0, int lane) { const uint2 v = *(const uint2*)(lds + (row0 + (lane & 15)) * kPitch + k0 + (lane >> 4) * 8); return i2v{ (int)v.x, (int)v.y }; }
/* eight packed nibbles -> eight E4M3 bytes in order, magnitudes from a row of kMag */
__device__ __forceinline__ uint2 nibbles_e4m3(uint32_t v, uint2 mag) {
    const uint32_t ev = v & 0x0F0F0F0Fu, od = v >> 4 & 0x0F0F0F0Fu;
    const uint32_t be = __builtin_amdgcn_perm(mag.y, mag.x, ev & 0x07070707u) | (ev & 0x08080808u) << 4, bo = __builtin_amdgcn_perm(mag.y, mag.x, od & 0x07070707u) | (od & 0x08080808u) << 4;
    return uint2{ __builtin_amdgcn_perm(bo, be, 0x05010400u), __builtin_amdgcn_perm(bo, be, 0x07030602u) };
}
__device__ __forceinline__ float tanh_limit(float v, float limit, float neg_k, float small) {
    const float e = __builtin_amdgcn_exp2f(v * neg_k), big = fmaf(-limit, e, limit) * __builtin_amdgcn_rcpf(1.0f + e);
    return v < small ? v : big;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

/* clamped relu^2 and the E4M3 codes of a job's outputs, from bf16 rows in LDS that are already clamped at 0 (dword d of row r lies at d ^ (r & 1) << 3 ^ (r & 8) << 1) */
__device__ __forceinline__ void relu2_out(const uint32_t* ob, int rows, int first, int col0, uint8_t* q_out, float* s_out, const HephMeta& m) {
    const int tid = threadIdx.x, sg = tid >> 2, sl = tid & 3;
    const float neg_k = m.inv_limit != 0.0f ? m.inv_limit * -2.8853900817779268147f : -2.8853900817779268147f / m.limit, small = 0.004f * m.limit;
    for (int idx = sg; idx < rows * (kCols / 32); idx += 64) {
        const int r = idx / (kCols / 32), g = idx % (kCols / 32), n0 = col0 + g * 32;
        if (n0 >= m.N) continue;
        const hu4 in = *reinterpret_cast<const hu4*>(ob + r * (kCols / 2) + ((g * 16 + sl * 4) ^ (r & 1) << 3 ^ (r & 8) << 1));
        const long row = first + r;
        uint2* const dst = reinterpret_cast<uint2*>(q_out + row * m.yr + n0 + sl * 8);
        if (__builtin_amdgcn_ballot_w32((in[0] | in[1] | in[2] | in[3]) != 0u) == 0u) {
            if (sl == 0) s_out[row * m.qsr + (n0 >> 5)] = 1.0f;
            *dst = uint2{ 0u, 0u };
            continue;
        }
        float v[8] = { bf_lo(in[0]), bf_hi(in[0]), bf_lo(in[1]), bf_hi(in[1]), bf_lo(in[2]), bf_hi(in[2]), bf_lo(in[3]), bf_hi(in[3]) };
        for (int h = 0; h < 8; h += 4) {
#pragma unroll
            for (int k = h; k < h + 4; ++k) v[k] = tanh_limit(v[k], m.limit, neg_k, small);
            if (m.round)
#pragma unroll
                for (int k = h; k < h + 4; ++k) v[k] = bf_hi(bf16_hi_rne(v[k]));
#pragma unroll
            for (int k = h; k < h + 4; ++k) v[k] = bf_hi(bf16_hi_rne(v[k] * v[k]));
            sched_barrier();
        }
        float am = fmaxf(fmaxf(fmaxf(fmaxf(v[0], v[1]), v[2]), fmaxf(fmaxf(v[3], v[4]), v[5])), fmaxf(v[6], v[7]));
        am = fmaxf(am, r4d_xor_lane<2>(am));
        am = fmaxf(am, r4d_xor_lane<1>(am));
        const float sc = am > 0.0f ? ue8m0_ceil(am * (1.0f / 448.0f)) : 1.0f, inv = ue8m0_inv(sc);
        if (sl == 0) s_out[row * m.qsr + (n0 >> 5)] = sc;
        *dst = uint2{ q8_pack4<false>(v[0], v[1], v[2], v[3], inv), q8_pack4<false>(v[4], v[5], v[6], v[7], inv) };
    }
}

/* CT column blocks a workgroup, one after the other; TR row tiles a wave */
template <int BM, int CT, int TR> struct Tile {
    static constexpr int WR = BM / (16 * TR), WC = 8 / WR, TC = kCols / (16 * WC), TA = 256 / BM, AN = 8 / TA;      /* row waves, column waves, 16-column tiles a wave, threads an activation row, their loads */
    static constexpr int IN = (BM + kCols) * kPitch, OUT = BM * 2 * kCols, STAGE = IN > OUT ? IN : OUT, LDS = STAGE + 16 * kCols + 128 + 16 + 16 * BM + 4 * BM, ALLOC = (LDS + 511) & ~511;
    static constexpr int WAVES = 2 * (131072 / ALLOC > 8 ? 8 : 131072 / ALLOC);      /* the waves a SIMD the LDS admits */
};
template <int BM, int CT, int TR, bool UP, int R4>
__global__ __launch_bounds__(256) R4D_WAVES((Tile<BM, CT, TR>::WAVES)) void heph_prefill_kernel(const uint8_t* a, const float* as, const int* sorted, const int* offset, void* y_out, float* s_out,
                                                                                               int run, int experts, int last, HephMeta m) {
    using G = Tile<BM, CT, TR>;
    constexpr int WC = G::WC, TC = G::TC, TA = G::TA, SHIFT = __builtin_ctz(BM);
    union Stage { struct { uint8_t a[BM * kPitch], b[kCols * kPitch]; } in; uint8_t out[BM * 2 * kCols]; };
    __shared__ __align__(16) Stage s_t;
    __shared__ __align__(16) float s_ws[4 * kCols];
    __shared__ uint32_t s_mag[32];
    __shared__ __align__(16) uint8_t s_fold[16];
    __shared__ __align__(16) float s_as[4 * BM];
    __shared__ int s_src[BM];
    const int tid = threadIdx.x, lane = tid & 31, wave = uni(tid >> 5), wave_row = wave / WC, wave_col = wave % WC;
    const int off0 = offset[0], colb = blockIdx.x * (kCols * CT), job = blockIdx.y, jobs = (int)((uint32_t)(offset[experts] - off0) >> SHIFT) + experts;
    if (job >= jobs) {
        const int r0 = offset[experts] + (job - jobs) * BM, rows = last ? min(r0 + BM, m.T) - r0 : 0, cols = min(colb + kCols * CT, m.N) - colb;
        if constexpr (UP) {
            for (int i = tid; i < rows * (cols / 8); i += 256) *reinterpret_cast<uint2*>((uint8_t*)y_out + (long)(r0 + i / (cols / 8)) * m.yr + colb + i % (cols / 8) * 8) = uint2{ 0u, 0u };
            for (int i = tid; i < rows * (cols / 32); i += 256) s_out[(long)(r0 + i / (cols / 32)) * m.qsr + (colb >> 5) + i % (cols / 32)] = 1.0f;
        } else
            for (int i = tid; i < rows * (cols / 8); i += 256) *reinterpret_cast<hu4*>((uint16_t*)y_out + (long)(r0 + i / (cols / 8)) * m.yr + colb + i % (cols / 8) * 8) = hu4{ 0, 0, 0, 0 };
        return;
    }
    int lo = 0, hi = experts;
    while (lo + 1 < hi) { const int mid = (lo + hi) >> 1; if ((int)((uint32_t)(offset[mid] - off0) >> SHIFT) + mid <= job) lo = mid; else hi = mid; }
    const int off_lo = offset[lo], first = uni(off_lo + (job - ((int)((uint32_t)(off_lo - off0) >> SHIFT) + lo)) * BM), end = uni(min(first + BM, offset[lo + 1]));
    if (first >= end) return;
    lo = uni(lo) + m.lo[run];
    const int wrow = m.wrow[run];
    const uint8_t *w = entry(m.w, m.wstep, m.at, lo), *ws = entry(m.e, m.estep, m.at, lo);
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1, ar = flat < 0 ? -1 : UP ? flat / m.topk : r;
        s_src[tid] = ar < (UP ? m.M : m.T) ? ar : -1;
    }
    if (tid < 18) s_mag[tid] = (&kMag[0][0])[tid];
    lds_barrier();
    /* a thread's activation loads share one row, its weight block one column; lanes 0 .. 15 of a half wave take 16 neighbouring columns at one place of K, so their LDS writes hit different banks */
    const int arow = tid / TA, a0 = tid % TA, a_src = s_src[arow], wcol = tid / 32 * 16 + (tid & 15), wb = tid >> 4 & 1;
    const int a_to = arow * kPitch + a0 * 16;
    const bool a_valid = a_src >= 0;
    const uint32_t ap = (uint32_t)max(a_src, 0) * (uint32_t)m.ar + a0 * 16;      /* 32-bit offsets on shared bases: a register each less, and the wide form has none to spare */
    const int s_row = tid < BM ? s_src[tid] : -1;
    const bool s_valid = s_row >= 0;
    const uint32_t asp = (uint32_t)max(s_row, 0) * (uint32_t)m.asr * 4;
    const int colw = wave_col * 16 * TC, rows = end - first;
    const bool a_load = wave * (32 / TA) < rows, a_store = wave * (32 / TA) < ((rows + 15) & ~15), s_load = wave * 32 < rows;
    bool live[TR], any = false;
#pragma unroll
    for (int t = 0; t < TR; ++t) { live[t] = first + (t * G::WR + wave_row) * 16 < end; any = any || live[t]; }
    const uint8_t *w0c = w, *e0c = ws;
    uint32_t wp = 0, ep = 0;
    auto columns = [&](int col0) { wp = (uint32_t)(wcol * wrow + Rate<R4>::at(wb)); ep = (uint32_t)(wcol * m.erow); w0c = w + (long)col0 * wrow; e0c = ws + (long)col0 * m.erow; };
    hu4 ra[G::AN];
    float4 rs = make_float4(0.f, 0.f, 0.f, 0.f);
    Block<R4> rw;
    hs2 rx = { 0, 0 };      /* the exponents in one register: the segment's byte, the stage's 2-bit fields */
    auto load = [&](int k0) {
        if (a_load)
#pragma unroll
            for (int i = 0; i < G::AN; ++i) ra[i] = ldg16(a + (k0 + i * TA * 16) + ap);
        if (s_load) { const hu4 v = *(HEPH_G(hu4))((const uint8_t*)as + (k0 >> 5) * 4 + asp); rs = make_float4(__uint_as_float(v[0]), __uint_as_float(v[1]), __uint_as_float(v[2]), __uint_as_float(v[3])); }
        load_block<R4>(w0c + Rate<R4>::at(k0 >> 6) + wp, rw, wb);
        const uint8_t* const p = e0c + (k0 / HEPH_SEG) * (1 + HEPH_SEG / 128) + ep;
        rx[0] = *(HEPH_G(uint8_t))p; rx[1] = *(HEPH_G(uint8_t))(p + 1 + (k0 % HEPH_SEG >> 7));
    };
    auto store = [&]() {
        if (a_store)
#pragma unroll
            for (int i = 0; i < G::AN; ++i) *reinterpret_cast<hu4*>(s_t.in.a + a_to + i * TA * 16) = a_valid ? ra[i] : hu4{ 0, 0, 0, 0 };
        if (s_load && tid < BM) {
            const float4 v = s_valid ? rs : make_float4(0.f, 0.f, 0.f, 0.f);
            s_as[tid] = v.x; s_as[BM + tid] = v.y; s_as[2 * BM + tid] = v.z; s_as[3 * BM + tid] = v.w;
        }
        uint32_t w8[8], q[4];
        tail_of_row_before<R4, UP ? HEPH_UP_RING : HEPH_DOWN_RING, 1>(rw, q);
        block_nibbles<R4>(rw.v, q, w8);
        /* A column's four groups lie at most 3 steps below their row's exponent byte: that difference goes into the staged E4M3 codes, exactly, and the byte is the one weight scale of the 128. NaN (255)
         * keeps a scale a group. */
        const uint32_t eb = rx[0], ef = rx[1];
        const bool fold = eb != 255u;
        const uint32_t odd = __builtin_amdgcn_ballot_w32(wb == 0 && !fold);
        if (wb == 0) {
            if ((lane & 15) == 0) s_fold[wcol >> 4] = ((lane < 16 ? odd & 0xffffu : odd >> 16) == 0u) ? 1 : 0;
#pragma unroll
            for (int g = 0; g < 4; ++g) { const uint32_t e = eb - (fold ? 0u : ef >> 2 * g & 3u); s_ws[g * kCols + wcol] = __uint_as_float(e == 255u ? kNaN : e ? e << 23 : 0x00400000u); }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * wb + h;
            const uint2 mag = *reinterpret_cast<const uint2*>(&s_mag[2 * (fold ? ef >> 2 * g & 3u : 0u)]);
#pragma unroll
            for (int t = 0; t < 4; ++t) *reinterpret_cast<uint2*>(s_t.in.b + wcol * kPitch + g * 32 + 8 * t) = nibbles_e4m3(w8[4 * h + t], mag);
            sched_barrier();
        }
    };
    f8v total[TR][TC];
    auto clear = [&]() {
#pragma unroll
        for (int t = 0; t < TR; ++t)
#pragma unroll
            for (int c = 0; c < TC; ++c) total[t][c] = zero8();
    };
    clear();
    auto compute = [&]() {
        uint32_t f;
        if constexpr (TC == 4) f = (uint32_t)uni((int)*reinterpret_cast<const uint32_t*>(&s_fold[wave_col * TC])) ^ 0x01010101u;
        else { static_assert(TC == 2); f = (uint32_t)uni((int)*reinterpret_cast<const uint16_t*>(&s_fold[wave_col * TC])) ^ 0x0101u; }
        /* one weight scale a column for the whole stage (nearly always), or one a group: two loops, not a branch in one */
        auto groups = [&](auto ONE) {
            constexpr bool one = decltype(ONE)::value != 0;
            if constexpr (one) asm volatile("// one scale a column"); else asm volatile("// a scale a group");      /* so that nothing both begin with moves in front of the branch */
            f8v acc[TR][TC];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                i2v fb0[TC], fb1[TC];
                if constexpr (TR > 1)
#pragma unroll
                    for (int c = 0; c < TC; ++c) { fb0[c] = frag(s_t.in.b, colw + c * 16, g * 32, lane); fb1[c] = frag(s_t.in.b, colw + c * 16, g * 32 + 16, lane); }
#pragma unroll
                for (int t = 0; t < TR; ++t) {
                    if constexpr (TR > 1) if (!live[t]) continue;
                    const int row0 = (t * G::WR + wave_row) * 16;
                    const float* const sar = s_as + g * BM + row0 + (lane >> 4) * 8;
                    const float4 s0 = *reinterpret_cast<const float4*>(sar), s1 = *reinterpret_cast<const float4*>(sar + 4);
                    const float sa[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
                    const i2v fa0 = frag(s_t.in.a, row0, g * 32, lane), fa1 = frag(s_t.in.a, row0, g * 32 + 16, lane);
#pragma unroll
                    for (int c = 0; c < TC; ++c) {
                        if constexpr (TR == 1) { fb0[c] = frag(s_t.in.b, colw + c * 16, g * 32, lane); fb1[c] = frag(s_t.in.b, colw + c * 16, g * 32 + 16, lane); }
                        const f8v raw = mma(fa1, fb1[c], mma(fa0, fb0[c], zero8()));
                        if constexpr (one) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) acc[t][c][r] = g == 0 ? raw[r] * sa[r] : fmaf(raw[r], sa[r], acc[t][c][r]);
                            asm volatile("" : "+v"(acc[t][c]));      /* a tile's sums stay with its products: the compiler otherwise runs all products first, and spills */
                        } else {
                            const float ws1 = s_ws[g * kCols + colw + c * 16 + (lane & 15)];
#pragma unroll
                            for (int r = 0; r < 8; ++r) total[t][c][r] = fmaf(raw[r], sa[r] * ws1, total[t][c][r]);
                        }
                        if (TC == 4 ? (c & 1) == 1 : G::WAVES >= 10) sched_barrier();
                    }
                    if constexpr (TC == 2 && G::WAVES < 10) sched_barrier();
                }
            }
            if constexpr (one)
#pragma unroll
                for (int c = 0; c < TC; ++c) {
                    const float ws1 = s_ws[colw + c * 16 + (lane & 15)];
#pragma unroll
                    for (int t = 0; t < TR; ++t) {
                        if constexpr (TR > 1) if (!live[t]) continue;
#pragma unroll
                        for (int r = 0; r < 8; ++r) total[t][c][r] = fmaf(acc[t][c][r], ws1, total[t][c][r]);
                    }
                }
        };
        if (f == 0u) groups(Int<1>{}); else groups(Int<0>{});
    };
    auto finish = [&](int col0) {
        uint32_t* const ob = reinterpret_cast<uint32_t*>(s_t.out);
        if (any) {
            const int c = lane & 15, h = lane >> 4, sw = (c & 1) << 3 ^ h << 4;
#pragma unroll
            for (int t = 0; t < TR; ++t) {
                if constexpr (TR > 1) if (!live[t]) continue;
                const int rb = (t * G::WR + wave_row) * 16 + h * 8;
                uint32_t keep = 0u;
#pragma unroll
                for (int r = 0; r < 8; ++r) keep |= (uint32_t)(s_src[rb + r] >= 0) << r;
#pragma unroll
                for (int k = 0; k < TC; ++k) {
                    const int d = ((colw >> 1) + k * 8 + (c >> 1)) ^ sw;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float f0 = total[t][k][2 * p], f1 = total[t][k][2 * p + 1];
                        const bool k0 = keep >> 2 * p & 1u, k1 = keep >> (2 * p + 1) & 1u;
                        const uint32_t h0 = k0 && !(UP && f0 <= 0.0f) ? bf16_hi_rne_nan(f0) : 0u, h1 = k1 && !(UP && f1 <= 0.0f) ? bf16_hi_rne_nan(f1) : 0u;
                        const uint32_t recv = r4d_xor_lane_u32<1>((c & 1) ? h0 : h1);
                        ob[(rb + 2 * p + (c & 1)) * (kCols / 2) + d] = (c & 1) ? bf16_pack_hi(recv, h1) : bf16_pack_hi(h0, recv);
                    }
                    sched_barrier();
                }
            }
        }
        lds_barrier();
        if constexpr (UP) relu2_out(ob, rows, first, col0, reinterpret_cast<uint8_t*>(y_out), s_out, m);
        else
            for (int j = tid; j < rows * (kCols / 8); j += 256) {
                const int r = j / (kCols / 8), c8 = j % (kCols / 8) * 8;
                *reinterpret_cast<hu4*>(reinterpret_cast<uint16_t*>(y_out) + (long)(first + r) * m.yr + col0 + c8) = *reinterpret_cast<const hu4*>(ob + r * (kCols / 2) + ((c8 >> 1) ^ (r & 1) << 3 ^ (r & 8) << 1));
            }
    };
    const int stages = m.K / kStage, tiles = min(CT, (m.N - colb) / kCols), S = tiles * stages;
    columns(colb);
    load(0);
    for (int s = 0, k = 0, c = 0; s < S; ++s) {
        store();
        lds_barrier();
        const bool done = k + 1 == stages;
        if (s + 1 < S) { if (done) columns(colb + (c + 1) * kCols); load(done ? 0 : (k + 1) * kStage); }
        if (any) compute();
        lds_barrier();
        if (done) {
            finish(colb + c * kCols);
            if (s + 1 < S) { lds_barrier(); clear(); }
            ++c; k = 0;
        } else ++k;
    }
}

template <bool UP, int R4> int launch(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, void* y, float* s, const HephMeta& m, int b, hipStream_t st) {
    const int n = m.lo[b + 1] - m.lo[b], rows = m.T / m.experts, last = b + 1 == m.runs;
#define HEPH_PF(BM, CT, TR) R4D_EMIT(st, (heph_prefill_kernel<BM, CT, TR, UP, R4>), dim3((unsigned)((m.N + kCols * CT - 1) / (kCols * CT)), (unsigned)((m.T + BM - 1) / BM + n)), dim3(256), 0, \
                                     a, as, sorted, offset + m.lo[b], y, s, b, n, last, m)
    if constexpr (!(UP && R4 >= 15)) if (rows >= 64) return HEPH_PF(128, 1, 2);      /* up at K 3.75 and 4 needs one register more than there are in 128-row jobs */
    if (rows >= 24) return HEPH_PF(64, (UP ? 2 : 1), 1);
    return HEPH_PF(32, (UP ? 2 : 1), 1);
#undef HEPH_PF
}
}  // namespace

int heph_launch_prefill(bool up, const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, void* y, float* s, const HephMeta& m, void* stream) {
    for (int b = 0; b < m.runs; ++b) {
        int rc = RAD_E_UNSUPPORTED;
#define X(R) if (m.r4[b] == R) rc = up ? launch<true, R>(a, as, sorted, offset, y, s, m, b, (hipStream_t)stream) : launch<false, R>(a, as, sorted, offset, y, s, m, b, (hipStream_t)stream);
        HEPH_PREFILL_RATES(X)
#undef X
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}
