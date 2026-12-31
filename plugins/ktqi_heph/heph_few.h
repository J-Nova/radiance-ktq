// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_few.h -- prefill jobs of at most four rows, done as the decode kernels do them (r4d_heph_decode.hip): one read and one decode of the weights in registers for all rows of the job, dot products on bytes,
 * no staging and no barrier a 128 of K. The eight waves of the job's workgroup take 16 columns each of every 128. */
#pragma once
#include "heph_decode.hip.h"

namespace {
enum { kFewRows = 4 };      /* rows a job. FC below: columns a wave of a block of 128, 16 for eight waves and 8 for sixteen */

/* lanes with bit X clear end with u + u[lane ^ X], the others with v + v[lane ^ X] */
template <int X> __device__ __forceinline__ float few_merge(bool hi, float u, float v) {
    const float a = hi ? v : u, b = hi ? u : v;
    return a + __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, b), 0x160 | X, 0xF, 0xF, true));
}
/* 16 activation bytes in the order of heph_circuit.h: evens and odds of each eight */
__device__ __forceinline__ hu4 few_order(hu4 v) {
    return hu4{ __builtin_amdgcn_perm(v[1], v[0], 0x06040200u), __builtin_amdgcn_perm(v[1], v[0], 0x07050301u), __builtin_amdgcn_perm(v[3], v[2], 0x06040200u), __builtin_amdgcn_perm(v[3], v[2], 0x07050301u) };
}

/* down, K up to 2048 / side: lane l owns block l of a column, two columns (a ring) a turn, the next two in flight; narrower columns lie side by side in the wave, as in the decode kernels.
 * nblk: 64-column blocks in K (may be less than 32 / side for K = 1792 or 896). blk_seg_sh / seg_b: exponent segment shift in 64-col blocks and bytes per segment. */
template <int R4> struct FewColumn { Block<R4> r; uint32_t e, f; };
template <int NR, int R4, int FC>
__device__ __forceinline__ void few_down(const uint8_t* w, const uint8_t* ws, int wrow, int erow, const uint8_t* a, const float* as, long ar, long asr, const int* src, uint16_t* y, long yr, int tiles, int side,
                                         int nblk, int blk_seg_sh, int seg_b) {
    constexpr int PR = HEPH_DOWN_RING;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = uni(tid >> 5), cols = tiles * FC, lanes = 32 / side, turn = PR * side, block = lane & (lanes - 1), mine = (lane & -lanes) / lanes * PR;      /* mine: this lane's ring's first column in a turn */
    const int blk_seg_mask = (1 << blk_seg_sh) - 1;
    const bool live_blk = block < nblk;
    const uint32_t side_m = side == 1 ? 0xffffffffu : (lane < 16 ? 0x0000ffffu : 0xffff0000u);
    const uint32_t wv = (uint32_t)(mine * wrow + Rate<R4>::at(block)), ev = (uint32_t)(mine * erow), fsh = 4 * (lane & 1);
    auto column = [&](int c) { return (c / FC) * 128 + wave * FC + c % FC; };
    auto fetch = [&](FewColumn<R4>& b, int c) {
        if (!live_blk) { b = FewColumn<R4>{}; return; }
        const int col = column(min(c, cols - 1 - (turn - PR)));
        load_block<R4>(w + (uint32_t)(col * wrow) + wv, b.r, lane & 1);
        const uint8_t* const p = ws + (uint32_t)(col * erow + (block >> blk_seg_sh) * seg_b) + ev;
        b.e = *(HEPH_G(uint8_t))p; b.f = *(HEPH_G(uint8_t))(p + 1 + ((block & blk_seg_mask) >> 1));
    };
    FewColumn<R4> b[PR];
    each<PR>([&](auto Q) { fetch(b[decltype(Q)::value], decltype(Q)::value); });
    hu4 at[NR][4]; hf2 sa[NR]; uint32_t dead = 0;
    each<NR>([&](auto I) {
        constexpr int r = decltype(I)::value;
        if (live_blk) {
            each<4>([&](auto G) { constexpr int g = decltype(G)::value; at[r][g] = *(HEPH_G(hu4))(a + r * ar + (uint32_t)(block * 64) + 16 * g); });
            sa[r] = *(HEPH_G(hf2))(as + r * asr + (uint32_t)(block * 2));
        } else {
            each<4>([&](auto G) { constexpr int g = decltype(G)::value; at[r][g] = hu4{ 0, 0, 0, 0 }; });
            sa[r] = hf2{ 0.0f, 0.0f };
        }
        dead |= (uint32_t)(src[r] < 0) << r;
    });
    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; each<4>([&](auto G) { constexpr int g = decltype(G)::value; at[r][g] = few_order(at[r][g]); }); });
    const int row = (lane >> 1) & 3;
    for (int c0 = 0; c0 < cols; c0 += turn) {
        uint32_t qt[PR][4]; float acc[PR][NR]; bool nan[PR]; int sh[PR];
        if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; tail<R4>(b[q ^ 1].r.v, qt[q]); });
        each<PR>([&](auto Q) {
            constexpr int q = decltype(Q)::value;
            sh[q] = ((__ballot(live_blk && b[q].e >= 240u && b[q].e < 255u) & side_m) != 0u) ? 20 : 0;
        });
        each<PR>([&](auto Q) {
            constexpr int q = decltype(Q)::value;
            if (live_blk) {
                uint32_t v[16];
                block_bytes<R4>(b[q].r.v, qt[q], v);
                const uint32_t f = b[q].f >> fsh;
                const int eb = (int)b[q].e - 127 + kByteShift - sh[q], ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
                nan[q] = b[q].e == 255u;
                each<NR>([&](auto I) {
                    constexpr int r = decltype(I)::value;
                    acc[q][r] = 0.0f;
                    each<2>([&](auto H) {
                        constexpr int h = decltype(H)::value;
                        float g = 0.0f;
                        each<8>([&](auto K) { constexpr int k = decltype(K)::value; g = dot4(v[8 * h + k], at[r][2 * h + (k >> 2)][k & 3], g); });
                        acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), sa[r][h], acc[q][r]);
                    });
                });
            } else {
                nan[q] = false;
                each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
            }
            fetch(b[q], c0 + q + turn);
        });
        /* the sums over a column's lanes, two columns and up to four rows at once: a lane keeps one of the 2 NR sums */
        float v[4] = { 0, 0, 0, 0 }, z;
        each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = few_merge<1>(lane & 1, acc[0][r], acc[1][r]); });
        if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
        else if constexpr (NR == 2) { z = few_merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
        else { const float t = few_merge<2>(lane & 2, v[0], v[1]), u = few_merge<2>(lane & 2, v[2], v[3]); z = few_merge<4>(lane & 4, t, u); }
        z = r4d_dpp_xor_add<0x168>(z);
        if (side == 1) z += swap16_fi(z);
        const int zsh = (lane & 1) ? sh[1] : sh[0];
        if (zsh) z = __builtin_amdgcn_ldexpf(z, zsh);
        const bool nan0 = (__ballot(nan[0]) & side_m) != 0u, nan1 = (__ballot(nan[1]) & side_m) != 0u;
        if ((lane & 1) ? nan1 : nan0) z = __uint_as_float(kNaN);
        const uint16_t o = (dead >> row & 1u) ? 0 : (uint16_t)(bf16_hi_rne_nan(z) >> 16);
        if (block < 2 * NR) ((HEPH_GW(uint16_t))y)[row * yr + column(c0) + mine + (lane & 1)] = o;
    }
}

/* up, K 768 or 1536: 8 columns a turn, 4 lanes a column, lane s on blocks s, s + 4 and s + 8 of each 768-col half. The job's activations are in LDS, in order: act [4][K/4], scl [4][K/32]. out: 4 rows of 64 dwords a block of
 * 128 columns, sums clamped at 0 as bf16 pairs, as relu2_out takes them. */
template <int R4> struct FewUp { Block<R4> r[3]; uint32_t e[2]; };
template <int K = HEPH_UP_K, int THREADS = 256>
__device__ __forceinline__ void few_up_stage(const uint8_t* a, const float* as, long ar, long asr, const int* src, int rows, uint32_t* act, float* scl) {
    constexpr int Q_PER_ROW = K / 16, G_PER_ROW = K / 32;
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < rows * Q_PER_ROW; i += THREADS) {
        const int r = i / Q_PER_ROW, q = i - r * Q_PER_ROW;
        *reinterpret_cast<hu4*>(act + (K / 4) * r + 4 * q) = few_order(*(HEPH_G(hu4))(a + (long)max(src[r], 0) * ar + q * 16));
    }
    for (int i = tid; i < rows * G_PER_ROW; i += THREADS) {
        const int r = i / G_PER_ROW, sg = i - r * G_PER_ROW;
        scl[G_PER_ROW * r + sg] = *(HEPH_G(float))(as + (long)max(src[r], 0) * asr + sg);
    }
}
template <int NR, int R4, int FC, int K = HEPH_UP_K, bool UNROLL_HALVES = false>
__device__ __forceinline__ void few_up(const uint8_t* w, const uint8_t* ws, int wrow, int erow, const int* src, const uint32_t* act, const float* scl, uint32_t* out, int tiles) {
    constexpr int SETS = 3, TT = FC / 8, HALVES = K / 768;      /* TT: turns a block */
    constexpr int ACT_ROW = K / 4, SCL_ROW = K / 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = uni(tid >> 5), sub4 = lane & 3, col8 = lane >> 2, turns = tiles * TT;
    const uint32_t wv = (uint32_t)(col8 * wrow + Rate<R4>::at(sub4)), ev = (uint32_t)(col8 * erow);
    auto column = [&](int t) { t = min(t, turns - 1); return t / TT * 128 + wave * FC + t % TT * 8; };
    auto fetch_half = [&](FewUp<R4>& b, int c, int half, int t) { load_block<R4>(w + (uint32_t)(column(c) * wrow) + Rate<R4>::at(12 * half + 4 * t) + wv, b.r[t], sub4 & 1); };
    auto fetch_exps_half = [&](FewUp<R4>& b, uint32_t& eb_out, int c, int half) {
        typedef uint32_t a1 __attribute__((aligned(1)));
        const uint8_t* const p = ws + (uint32_t)(column(c) * erow) + ev;
        eb_out = *(HEPH_G(uint8_t))p;
        b.e[0] = *(HEPH_G(a1))(p + 6 * half); b.e[1] = *(HEPH_G(a1))(p + 3 + 6 * half);
    };
    FewUp<R4> S;
    uint32_t eb = 0;
    each<SETS>([&](auto T) { fetch_half(S, 0, 0, decltype(T)::value); });
    fetch_exps_half(S, eb, 0, 0);
    const bool mine = sub4 < NR, dead = mine ? src[sub4] < 0 : true;      /* lane s of a column keeps row s */
    for (int c = 0; c < turns; ++c) {
        float acc[4] = { 0, 0, 0, 0 };
        const uint32_t cur_eb = eb;
        const bool nan = cur_eb == 255u;
        auto run_half = [&](int half) {
            const int next_c = (half + 1 == HALVES) ? c + 1 : c, next_half = (half + 1 == HALVES) ? 0 : half + 1;
            const uint32_t f01 = __builtin_amdgcn_perm(S.e[1], S.e[0], 0x05030201u) >> (4 * sub4), f2 = (S.e[1] >> 16) >> (4 * sub4);
            each<SETS>([&](auto T) {
                constexpr int t = decltype(T)::value;
                uint32_t v[16], q[4];
                tail_of_row_before<R4, HEPH_UP_RING, 4>(S.r[t], q);
                block_bytes<R4>(S.r[t].v, q, v);
                fetch_half(S, next_c, next_half, t);
                if constexpr (t == 0) fetch_exps_half(S, eb, next_c, next_half);
                const uint32_t f = t == 2 ? f2 : f01 >> (16 * (t & 1));
                const int ex[2] = { (int)cur_eb - 127 + kByteShift - (int)(f & 3u), (int)cur_eb - 127 + kByteShift - (int)(f >> 2 & 3u) };
                each<NR>([&](auto I) {
                    constexpr int r = decltype(I)::value;
                    if constexpr (r % 2 == 0) lds_fence();      /* as in heph_up_kernel: not every row's activations at once */
                    const float2 s = *(const float2*)(scl + SCL_ROW * r + 24 * half + 2 * sub4 + 8 * t);
                    each<2>([&](auto H) {
                        constexpr int h = decltype(H)::value;
                        const uint4 a0 = *(const uint4*)(act + ACT_ROW * r + 192 * half + 16 * sub4 + 64 * t + 8 * h), a1 = *(const uint4*)(act + ACT_ROW * r + 192 * half + 16 * sub4 + 64 * t + 8 * h + 4);
                        const uint32_t* const u = v + 8 * h;
                        float g = dot4(u[0], a0.x, 0.0f);
                        g = dot4(u[1], a0.y, g); g = dot4(u[2], a0.z, g); g = dot4(u[3], a0.w, g);
                        g = dot4(u[4], a1.x, g); g = dot4(u[5], a1.y, g); g = dot4(u[6], a1.z, g); g = dot4(u[7], a1.w, g);
                        acc[r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), h ? s.y : s.x, acc[r]);
                    });
                });
            });
        };
        if constexpr (HALVES == 1) {
            run_half(0);
        } else if constexpr (UNROLL_HALVES) {
            each<HALVES>([&](auto HF) { run_half(decltype(HF)::value); });
        } else {
#pragma clang loop unroll(disable)
            for (int half = 0; half < HALVES; ++half) run_half(half);
        }
        float z;
        if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x161>(acc[0]); z = r4d_dpp_xor_add<0x162>(z); }
        else { const float p = few_merge<1>(lane & 1, acc[0], acc[1]); if constexpr (NR == 2) z = r4d_dpp_xor_add<0x162>(p); else z = few_merge<2>(lane & 2, p, few_merge<1>(lane & 1, acc[2], acc[3])); }
        if (nan) z = __uint_as_float(kNaN);
        const uint32_t h0 = dead || z <= 0.0f ? 0u : bf16_hi_rne_nan(z), h1 = r4d_xor_lane_u32<4>(h0);      /* the neighbouring column's */
        const int col = wave * FC + c % TT * 8 + col8;
        if (mine && !(col8 & 1)) out[c / TT * 256 + sub4 * 64 + ((col >> 1) ^ (sub4 & 1) << 3)] = bf16_pack_hi(h0, h1);
    }
}
}  // namespace
