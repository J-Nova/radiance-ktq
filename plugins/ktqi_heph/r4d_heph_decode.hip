// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_heph_decode.hip -- the routed expert GEMMs of decode and verify steps (up to 64 rows) on HEPH weights, decoded in registers inside the loop.
 *
 * At these heights a step touches most of its experts for one to four rows, and reading their weights is what takes the time. So up to four rows of an expert share one read and one decode of its weights,
 * the work is cut over persistent waves by cost (weights + rows) instead of by columns, a wave always has its next weights in flight, and neither loop has a barrier.
 * Weights meet the activations as E4M3 bytes in v_dot4_f32_fp8_fp8 (heph_circuit.h), so nothing is converted to a wider type.
 *
 * Both write every row in [0, T): rows of slots without an expert here (past the last expert's, or a negative entry of `sorted`) are zero. */
#include "heph_decode.hip.h"
#include "heph_row_loops.h"
#include "heph_share.h"

namespace {

/* ---- up: x [M, 768] bf16; a wave quantises the rows of its own part, a group of 32 at a time, into its own corner of LDS, beside the trip of the part's first weights; weights [N, 768]; clamped relu^2; E4M3 out under a scale a 32 columns.
 * A wave takes 32 columns at a time, 8 of them in flight: 4 lanes a column, lane s on blocks s, s + 4 and s + 8 of its row. A block's registers get their next load right after use.
 * Above 8 rows (LINES) outputs wait in registers until their 128-byte line is done (four groups of q, 32 scales): stored group by group, the weights streaming through L2 push the lines out half written.
 * There an expert of more rows than one pass takes also goes in blocks of one line of q (128 columns), every pass over a block before the next one: the later passes then find the weights in the caches.
 * SHARE: the waves of a workgroup have parts from all over the launch and help one another at the end (heph_share.h): a wave claims its units one by one, the next one a turn before it asks for its weights.
 * From K 3.25 to 3.75 above 8 rows, and above 32 at every rate but K 3 (at K 3 with 48 rows and K 4 with 32 the claims cost about 1 %); to K 3 the loops wait for instructions, not for memory, and at 9 to 32 rows the claims cost more there than the even end gives. */
template <int R4> struct UpSet { Block<R4> r[3]; uint32_t e[2]; };

template <int MAXM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) HEPH_CODE_AT(MAXM <= 8 ? 65536 : 256) void heph_up_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, uint8_t* __restrict__ q_out,
                                                                  float* __restrict__ s_out, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int RM = 4, GROUPS = HEPH_UP_K / 32, SETS = 3;
    constexpr bool LINES = MAXM > 8, SHARE = LINES && (MAXM > 32 ? !RATES::has(12) : !(RATES::has(8) || RATES::has(9) || RATES::has(10) || RATES::has(12) || RATES::has(16)));
    /* three rows of an expert run in the loop for four, whose last row is then not written: one loop less in the instruction cache. Not above 32 rows at K 2.5
     * (64 rows 3 % slower) */
    constexpr bool THREE_IN_FOUR = !(MAXM > 32 && RATES::has(10));
    __shared__ __align__(16) uint32_t s_a[8][RM][HEPH_UP_K / 4];      /* [wave]: no wave reads another's, so no barrier */
    __shared__ __align__(8) float s_as[8][RM][GROUPS];
    constexpr int kGone = 255, SLOTS = MAXM * 32 / 256, TOKS = MAXM <= 32 ? MAXM * 32 : 1888;      /* top_k <= 32. All LDS stays within 32 KB: 4 workgroups a WGP, and the compiler keeps to 192 registers */
    __shared__ uint8_t s_tok[TOKS];      /* a slot's row of x, kGone without an expert */
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, sub8 = tid & 7;
    const Offs offs = load_offsets(off, m.experts);
    /* the slots beside the offsets: a part then knows its rows of x before it asks for weights. live_list's barriers come after the stores. */
    int sl[SLOTS];
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; sl[k] = 0; if (tid + 256 * k < m.T) sl[k] = vload(&sorted[tid + 256 * k]); });
    const float per = __builtin_amdgcn_rcpf((float)m.topk);      /* (s + 1/2) / top_k is 1/64 or more from an integer: the product rounds down to s / top_k */
    auto row_of = [&](int s) { return s < 0 ? kGone : (int)(((float)s + 0.5f) * per); };
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; if (tid + 256 * k < min(m.T, TOKS)) s_tok[tid + 256 * k] = (uint8_t)row_of(sl[k]); });
    const uint32_t psel = (sub8 & 1) ? 0x07050301u : 0x02000604u;      /* activation bytes in the order of heph_circuit.h */
    const int live = live_list(offs, s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N >> 5;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    const int sub4 = lane & 3, col8 = lane >> 2, outcol = 8 * sub4 + col8, wv8 = tid >> 5;
    auto by_rows = [&](int n, auto&& f) { if constexpr (THREE_IN_FOUR) with_rows_124(n, f); else with_rows<RM>(n, [&](auto N) { f(N, decltype(N)::value); }); };
    /* units [u0, u1) of live expert i; returns the new u1: `share` may add units while the loop runs */
    auto part = [&](int i, int u0, int u1, Share* share) {
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk];
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (long)(u0 * 32) * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (long)(u0 * 32) * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            const uint32_t wv = (uint32_t)(col8 * wrow + Rate<R4>::at(sub4)), ev = (uint32_t)(col8 * m.erow);
            int ce = (u1 - u0) * 4;      /* the end of the columns at hand */
            auto fetch = [&](UpSet<R4>& b, int cg, int t) { cg = min(cg, ce - 1); load_block<R4>(wbase + (uint32_t)(cg * 8 * wrow) + Rate<R4>::at(4 * t) + wv, b.r[t], sub4 & 1); };
            auto fetch_exps = [&](UpSet<R4>& b, int cg) {      /* 7 bytes a row: 0 .. 3 and 3 .. 6 */
                typedef uint32_t a1 __attribute__((aligned(1)));
                const uint8_t* const p = ebase + (uint32_t)(min(cg, ce - 1) * 8 * m.erow) + ev;
                b.e[0] = *(HEPH_G(a1))p; b.e[1] = *(HEPH_G(a1))(p + 3);
            };
            for (int rs = ra; rs < rb; rs += RM) by_rows(min(RM, rb - rs), [&](auto NRR, int have) {
                constexpr int NR = decltype(NRR)::value;
                /* the part's rows of x go out ahead of its first weights: loads come back in order, so x is there first and is quantised during the weights' trip */
                constexpr int PASSES = GROUPS / 4;
                const uint32_t* ap[NR]; const float* sp[NR]; float keep[NR]; bool gone[NR]; hu2 xu[NR * PASSES];
                each<NR>([&](auto I) {
                    constexpr int r = decltype(I)::value;
                    int tok;
                    if (THREE_IN_FOUR && r == 3 && have < 4) tok = kGone; else if (TOKS == MAXM * 32 || rs + r < TOKS) tok = uni((int)s_tok[rs + r]); else tok = uni(row_of(vload(&sorted[rs + r])));      /* the last slots of 60 to 64 rows at top_k 32 */
                    gone[r] = tok == kGone; ap[r] = &s_a[wv8][r][16 * sub4]; sp[r] = &s_as[wv8][r][2 * sub4]; keep[r] = 0.0f;
                    const uint16_t* const xr = x + (long)(tok == kGone ? 0 : tok) * m.ar;
                    each<PASSES>([&](auto P) { constexpr int p = decltype(P)::value; xu[r * PASSES + p] = *(HEPH_G(hu2))(xr + (uint32_t)(lane * 4) + 128 * p); });
                });
                lds_fence();      /* keeps that order */
                UpSet<R4> S;
                each<SETS>([&](auto T) { fetch(S, 0, decltype(T)::value); });
                fetch_exps(S, 0);
                /* 8 lanes a group, 4 groups a pass; the registers move up instead of the loops being unrolled: code size */
#pragma clang loop unroll(disable)
                for (int r = 0; r < NR; ++r) {
#pragma clang loop unroll(disable)
                    for (int p = 0; p < PASSES; ++p) {
                        const int g = 4 * p + (lane >> 3);
                        const float v0 = bf16_to_f32((uint16_t)xu[0][0]), v1 = bf16_to_f32((uint16_t)(xu[0][0] >> 16)), v2 = bf16_to_f32((uint16_t)xu[0][1]), v3 = bf16_to_f32((uint16_t)(xu[0][1] >> 16));
                        const float mx = r4d_xor_max<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                        if (sub8 == 0) s_as[wv8][r][g] = sc;
                        const uint32_t pk = fp8_4(v0, v1, v2, v3, ue8m0_inv(sc)), ot = r4d_xor_lane_u32<1>(pk);
                        s_a[wv8][r][8 * g + sub8] = __builtin_amdgcn_perm(pk, ot, psel);
                        each<PASSES - 1>([&](auto P) { constexpr int k = decltype(P)::value; xu[k] = xu[k + 1]; });
                    }
                    each<(NR - 1) * PASSES>([&](auto P) { constexpr int k = decltype(P)::value; xu[k] = xu[k + PASSES]; });
                }
                uint32_t hq[NR]; float hs[NR];      /* LINES: a lane's bytes of the last four groups, the newest on top; the scale of group `lane` of 32 */
                if constexpr (LINES) each<NR>([&](auto I) { hq[decltype(I)::value] = 0; hs[decltype(I)::value] = 0.0f; });
                for (int cg = 0; cg < ce; ++cg) {
                    if constexpr (SHARE) if (cg + 1 == ce && share->own && rb - ra <= RM && u1 < units) {      /* the last turn: another unit, before the next turn's weights are asked for */
                        int at;
                        if (share->take(1, at)) { ++u1; ce += 4; }
                    }
                    float acc[NR];
                    each<NR>([&](auto I) { acc[decltype(I)::value] = 0.0f; });
                    const uint32_t eb = S.e[0] & 0xffu, f01 = __builtin_amdgcn_perm(S.e[1], S.e[0], 0x05030201u) >> (4 * sub4), f2 = (S.e[1] >> 16) >> (4 * sub4);
                    const bool nan = eb == 255u;
                    each<SETS>([&](auto T) {
                        constexpr int t = decltype(T)::value;
                        uint32_t w[16], q[4];
                        tail_of_row_before<R4, HEPH_UP_RING, 4>(S.r[t], q);
                        block_bytes<R4>(S.r[t].v, q, w);
                        fetch(S, cg + 1, t);
                        if constexpr (t == 0) fetch_exps(S, cg + 1);
                        const uint32_t f = t == 2 ? f2 : f01 >> (16 * (t & 1));
                        const int ex[2] = { (int)eb - 127 + kByteShift - (int)(f & 3u), (int)eb - 127 + kByteShift - (int)(f >> 2 & 3u) };
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            if constexpr (r % 2 == 0) lds_fence();      /* or the compiler reads every row's activations of three blocks first, and spills */
                            const float2 as = *(const float2*)(sp[r] + 8 * t);
                            each<2>([&](auto H) {
                                constexpr int h = decltype(H)::value;
                                const uint4 a0 = *(const uint4*)(ap[r] + 64 * t + 8 * h), a1 = *(const uint4*)(ap[r] + 64 * t + 8 * h + 4);
                                const uint32_t* const v = w + 8 * h;
                                float g = dot4(v[0], a0.x, 0.0f);
                                g = dot4(v[1], a0.y, g); g = dot4(v[2], a0.z, g); g = dot4(v[3], a0.w, g);
                                g = dot4(v[4], a1.x, g); g = dot4(v[5], a1.y, g); g = dot4(v[6], a1.z, g); g = dot4(v[7], a1.w, g);
                                acc[r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), h ? as.y : as.x, acc[r]);
                            });
                        });
                    });
                    const int cgl = cg & 3;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; float v = r4d_dpp_xor_add<0x161>(acc[r]); v = r4d_dpp_xor_add<0x162>(v); if (sub4 == cgl) keep[r] = nan ? __uint_as_float(kNaN) : v; });
                    if (cgl == 3) {
                        const int u = u0 + (cg >> 2), n0 = 32 * u;
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            if constexpr (!LINES && THREE_IN_FOUR) if (r == 3 && have < 4) return;
                            const float fv = gone[r] ? 0.0f : bf16r(relu2_clamped(bf16r(keep[r]), m.limit, m.inv_limit, m.round)), mx = r4d_wave_max(fabsf(fv)), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                            const uint8_t o = fp8_1(fv, ue8m0_inv(sc));
                            if constexpr (LINES) { hq[r] = hq[r] >> 8 | (uint32_t)o << 24; if (lane == (u & 31)) hs[r] = sc; }
                            else {
                                ((HEPH_GW(uint8_t))q_out)[(long)(rs + r) * m.yr + n0 + outcol] = o;
                                if (lane == 0) ((HEPH_GW(float))s_out)[(long)(rs + r) * m.qsr + (n0 >> 5)] = sc;
                            }
                        });
                        if constexpr (LINES) {      /* a line's or the part's last group: only what this part made */
                            const int lo = u0;
                            const bool last = cg + 1 == ce;
                            if ((u & 3) == 3 || last) {
#pragma clang loop unroll(disable)
                                for (int v = u; v >= max(lo, u & ~3); --v) each<NR>([&](auto I) { constexpr int r = decltype(I)::value; if (r == 3 && have < 4) return; ((HEPH_GW(uint8_t))q_out)[(long)(rs + r) * m.yr + 32 * v + outcol] = (uint8_t)(hq[r] >> 24); hq[r] <<= 8; });
                            }
                            if ((u & 31) == 31 || last) {
                                const int v = (u & ~31) + lane;
                                if (v >= lo && v <= u) each<NR>([&](auto I) { constexpr int r = decltype(I)::value; if (r == 3 && have < 4) return; ((HEPH_GW(float))s_out)[(long)(rs + r) * m.qsr + v] = hs[r]; });
                            }
                        }
                    }
                }
            });
        });
        return u1;
    };
    if constexpr (SHARE) {
        Share share(s_p, wv8, A.i * units + A.u, Z.i * units + Z.u);
        int at = 0, have = 0;      /* units claimed and not done: [at, at + have) */
        for (int n = live * units; n > 0; --n) {      /* a turn does one unit or more */
            if (have == 0 && share.own) have = share.take(1, at);
            for (int k = 0; k < 2 && have == 0; ++k) have = share.help(at);      /* a second try where another wave was quicker */
            if (have == 0) break;
            const int i = quotient(at, units), u0 = at - i * units;
            int to = units, more;
            if (uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM) {      /* to the end of q's line, claimed as a whole */
                to = (u0 | 3) + 1;
                if (share.own && u0 + have < to) have += share.take(to - u0 - have, more);
            }
            const int u1 = part(i, u0, min(u0 + have, to), &share);
            have = max(have - (u1 - u0), 0); at += u1 - u0;
        }
    } else
        for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
            const int u1 = i == Z.i ? Z.u : units; const bool blocks = LINES && uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM;
            for (int u = u0, to; u < u1; u = to) { to = blocks ? min((u | 3) + 1, u1) : u1; part(i, u, to, nullptr); }
        }
    /* rows past the last expert's */
    const int q16 = m.N >> 4;
    for (int j = wave * 32 + lane; j < (m.T - end) * q16; j += waves * 32) *(HEPH_GW(hu4))(q_out + (long)(end + j / q16) * m.yr + j % q16 * 16) = hu4{ 0, 0, 0, 0 };
    for (int j = wave * 32 + lane; j < (m.T - end) * units; j += waves * 32) ((HEPH_GW(float))s_out)[(long)(end + j / units) * m.qsr + j % units] = 1.0f;
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- down: weights [N, K], K = 2048 BL or 2048 / SIDE. A lane owns block `lane` of a column (and block lane + 32 at K 4096), so a wave holds a whole column; the rows' activations stay in registers over a run of columns.
 * Narrower columns lie side by side in the wave, SIDE rings of them: lane l has block l % (32 / SIDE) of ring l / (32 / SIDE), and the rest is the same with SIDE times as many columns a turn.
 * Two columns, one ring, a turn, and the next two in flight.
 * Above 32 rows, and from K 3.25 on above 20 (SHARE), the waves of a workgroup have parts from all over the launch and help one another at the end, as in up (heph_share.h): a wave claims kClaim turns at a time, before it asks for their weights,
 * and an expert of more rows than one pass takes goes in blocks of kBlock turns, every pass over a block before the next one. */
template <int R4> struct Column { Block<R4> r; uint32_t e, f; };      /* the segment's exponent byte, the 2-bit fields of this lane's block and its neighbour */

/* Lanes with bit X clear end with u + u[lane ^ X], the others with v + v[lane ^ X]. */
template <int X> __device__ __forceinline__ float merge(bool hi, float u, float v) {
    const float a = hi ? v : u, b = hi ? u : v;
    return a + __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, b), 0x160 | X, 0xF, 0xF, true));
}

template <class RATES> constexpr int share_above() { return RATES::has(8) || RATES::has(9) || RATES::has(10) || RATES::has(12) ? 32 : 20; }
/* Which steps tell the caches that a weight is read once (load_block's ONCE): above 8 rows, where L2 would otherwise give up lines that are still wanted; at K 3.25 and 3.75, whose blocks lie across lines, only from where the waves share.
 * To 8 rows the hint costs up to 1.5 %. */
template <class RATES> constexpr bool once_from_9() { return !(RATES::has(13) || RATES::has(15)); }
/* FORM: 0 to 8 rows, 1 above, 2 SHARE */
template <int BL, int SIDE, int FORM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_kernel(const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
                                                                    uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr bool SHARE = FORM == 2, ONCE = SHARE || (FORM == 1 && once_from_9<RATES>());
    constexpr int RM = BL == 1 ? 4 : 2, PR = HEPH_DOWN_RING, TURN = PR * SIDE, LANES = 32 / SIDE, kClaim = 2, kBlock = 16;      /* LANES: a column */
    static_assert(BL == 1 || SIDE == 1);
    static_assert(LANES >= 8, "the sums of four rows of two columns take 8 lanes");
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / TURN;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    /* units [u0, u1) of live expert i; returns the new u1: `share` may add units while the loop runs */
    auto part = [&](int i, int u0, int u1, Share* share) {
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], col0 = TURN * u0, block = lane % LANES, side = lane / LANES * PR;      /* side: this lane's ring's first column in a turn */
        int cols = TURN * (u1 - u0);
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (long)col0 * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (long)col0 * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            typedef Column<R4> Col;
            const uint32_t wv = (uint32_t)(side * wrow + Rate<R4>::at(block)), ev = (uint32_t)(side * m.erow), fsh = 4 * (lane & 1);
            auto fetch = [&](auto O, Col (&b)[BL], int c) {
                c = min(c, cols - 1 - (TURN - PR));
                each<BL>([&](auto L) {
                    constexpr int l = decltype(L)::value;
                    load_block<R4, decltype(O)::value != 0>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(32 * l) + wv, b[l].r, lane & 1);
                    const uint8_t* const p = ebase + (uint32_t)(c * m.erow) + l * (1 + HEPH_SEG / 128) + ev;
                    b[l].e = *(HEPH_G(uint8_t))p; b[l].f = *(HEPH_G(uint8_t))(p + 1 + (block >> 1));
                });
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                typedef Int<(ONCE && NR < RM)> Once;      /* behind a full pass another one may come over the same weights, behind a shorter one none does */
                Col b[PR][BL];
                each<PR>([&](auto Q) { fetch(Once{}, b[decltype(Q)::value], decltype(Q)::value); });
                uint32_t a[NR][BL][16]; float sa[NR][BL][2]; bool gone[NR];
                {
                    hu4 raw[NR][BL][4]; int slot[NR];
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            const uint8_t* const ar = aq + (long)(rs + r) * m.ar + 2048 * l + (uint32_t)(block * 64);
                            each<4>([&](auto G) { raw[r][l][decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                            const hf2 s2 = *(HEPH_G(hf2))(as + (long)(rs + r) * m.asr + 64 * l + (uint32_t)(block * 2));
                            sa[r][l][0] = s2[0]; sa[r][l][1] = s2[1];
                        });
                        slot[r] = vload(&sorted[rs + r]);
                    });
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        gone[r] = uni(slot[r]) < 0;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            each<8>([&](auto Q) { constexpr int q = decltype(Q)::value; const uint32_t lo = raw[r][l][q >> 1][2 * (q & 1)], hi = raw[r][l][q >> 1][2 * (q & 1) + 1]; a[r][l][2 * q] = __builtin_amdgcn_perm(hi, lo, 0x06040200u); a[r][l][2 * q + 1] = __builtin_amdgcn_perm(hi, lo, 0x07050301u); });
                        });
                    });
                }
                for (int c0 = 0; c0 < cols; c0 += TURN) {
                    if constexpr (SHARE) if (c0 + TURN >= cols && share->own && rb - ra <= RM && u1 < units) {      /* the last turn: more units, before the next turn's weights are asked for */
                        int at;
                        const int got = share->take(min(kClaim, units - u1), at);
                        u1 += got; cols += TURN * got;
                    }
                    uint32_t qt[PR][BL][4]; float acc[PR][NR]; bool nan[PR];
                    if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; each<BL>([&](auto L) { constexpr int l = decltype(L)::value; tail<R4>(b[q ^ 1][l].r.v, qt[q][l]); }); });
                    each<PR>([&](auto Q) {
                        constexpr int q = decltype(Q)::value;
                        nan[q] = false;
                        each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            uint32_t w[16];
                            block_bytes<R4>(b[q][l].r.v, qt[q][l], w);
                            const uint32_t f = b[q][l].f >> fsh;
                            const int eb = (int)b[q][l].e - 127 + kByteShift, ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
                            nan[q] = nan[q] || b[q][l].e == 255u;
                            each<NR>([&](auto I) {
                                constexpr int r = decltype(I)::value;
                                each<2>([&](auto H) {
                                    constexpr int h = decltype(H)::value;
                                    float g = 0.0f;
                                    each<8>([&](auto K) { constexpr int k = decltype(K)::value; g = dot4(w[8 * h + k], a[r][l][8 * h + k], g); });
                                    acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), sa[r][l][h], acc[q][r]);
                                });
                            });
                        });
                        fetch(Once{}, b[q], c0 + q + TURN);
                        if constexpr (BL == 2 && R4 == 15) lds_fence();      /* K 3.75 at 4,096 columns spills otherwise */
                    });
                    /* the sums over a column's lanes, two columns and up to four rows at once: a lane keeps one of the 2 NR sums */
                    float v[4] = { 0, 0, 0, 0 }, z;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = merge<1>(lane & 1, acc[0][r], acc[1][r]); });
                    if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
                    else if constexpr (NR == 2) { z = merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
                    else { const float t = merge<2>(lane & 2, v[0], v[1]), u = merge<2>(lane & 2, v[2], v[3]); z = merge<4>(lane & 4, t, u); }
                    if constexpr (LANES > 8) z = r4d_dpp_xor_add<0x168>(z);
                    if constexpr (LANES > 16) z += swap16_fi(z);
                    if ((lane & 1) ? nan[1] : nan[0]) z = __uint_as_float(kNaN);
                    const int row = (lane >> 1) & 3;
                    uint32_t dead = 0;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; dead |= (uint32_t)gone[r] << r; });
                    const uint16_t o = (dead >> row & 1u) ? 0 : (uint16_t)(bf16_hi_rne_nan(z) >> 16);
                    if (block < 2 * NR) ((HEPH_GW(uint16_t))y)[(long)(rs + row) * m.yr + col0 + c0 + side + (lane & 1)] = o;
                }
            });
        });
        return u1;
    };
    if constexpr (SHARE) {
        Share share(s_p, tid >> 5, A.i * units + A.u, Z.i * units + Z.u);
        int at = 0, have = 0;      /* units claimed and not done: [at, at + have) */
        for (int n = live * units; n > 0; --n) {      /* a turn does one unit or more */
            if (have == 0 && share.own) have = share.take(kClaim, at);
            for (int k = 0; k < 2 && have == 0; ++k) have = share.help(at);      /* a second try where another wave was quicker */
            if (have == 0) break;
            const int i = quotient(at, units), u0 = at - i * units;
            int to = units, more;
            if (uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM) {      /* a block, claimed as a whole */
                to = min(u0 + kBlock, units);
                if (share.own && u0 + have < to) have += share.take(to - u0 - have, more);
            }
            const int u1 = part(i, u0, min(u0 + have, to), &share);
            have = max(have - (u1 - u0), 0); at += u1 - u0;
        }
    } else
        for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) part(i, u0, i == Z.i ? Z.u : units, nullptr);
    const int q8 = m.N >> 2;
    for (int j = wave * 32 + lane; j < (m.T - end) * q8; j += waves * 32) *(HEPH_GW(hu2))(y + (long)(end + j / q8) * m.yr + j % q8 * 4) = hu2{ 0, 0 };
    if constexpr (CH::on) r4d_chain_done();
}

template <class RATES> bool serves(const HephMeta& m) { for (int b = 0; b < m.runs; ++b) if (!RATES::has(m.r4[b])) return false; return RATES::B > 1 || m.runs == 1; }

/* ---- up, K 1536 (NemoChonk-Flash-422B): 8 waves, RM = 2 rows in LDS (24 KB + 3 KB <= 32 KB: 4 WGs/WGP), two 768-column halves piped through one UpSet<R4>. */
template <int MAXM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) HEPH_CODE_AT(256) void heph_up_1536_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint8_t* __restrict__ q_out, float* __restrict__ s_out, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int RM = 2, GROUPS = HEPH_UP_K_FLASH / 32, SETS = 3, PASSES_HALF = 6;
    constexpr bool LINES = MAXM > 8, SHARE = LINES && (MAXM > 32 ? !RATES::has(12) : !(RATES::has(8) || RATES::has(9) || RATES::has(10) || RATES::has(11) || RATES::has(12) || RATES::has(16)));
    __shared__ __align__(16) uint32_t s_a[8][RM][HEPH_UP_K_FLASH / 4];
    __shared__ __align__(8) float s_as[8][RM][GROUPS];
    constexpr int kGone = 255, SLOTS = MAXM * 32 / 256, TOKS = MAXM <= 32 ? MAXM * 32 : 1888;
    __shared__ uint8_t s_tok[TOKS];
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, sub8 = tid & 7;
    const Offs offs = load_offsets(off, m.experts);
    int sl[SLOTS];
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; sl[k] = 0; if (tid + 256 * k < m.T) sl[k] = vload(&sorted[tid + 256 * k]); });
    const float per = __builtin_amdgcn_rcpf((float)m.topk);
    auto row_of = [&](int s) { return s < 0 ? kGone : (int)(((float)s + 0.5f) * per); };
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; if (tid + 256 * k < min(m.T, TOKS)) s_tok[tid + 256 * k] = (uint8_t)row_of(sl[k]); });
    const uint32_t psel = (sub8 & 1) ? 0x07050301u : 0x02000604u;
    const int live = live_list(offs, s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N >> 5;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    const int sub4 = lane & 3, col8 = lane >> 2, outcol = 8 * sub4 + col8, wv8 = tid >> 5;
    auto part = [&](int i, int u0, int u1, Share* share) {
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk];
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (long)(u0 * 32) * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (long)(u0 * 32) * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            const uint32_t wv = (uint32_t)(col8 * wrow + Rate<R4>::at(sub4)), ev = (uint32_t)(col8 * m.erow);
            int ce = (u1 - u0) * 4;
            auto fetch_half = [&](UpSet<R4>& b, int cg, int half, int t) {
                cg = min(cg, ce - 1);
                load_block<R4>(wbase + (uint32_t)(cg * 8 * wrow) + Rate<R4>::at(12 * half + 4 * t) + wv, b.r[t], sub4 & 1);
            };
            auto fetch_exps_half = [&](uint32_t (&eh)[2], uint32_t& eb_out, int cg, int half) {
                typedef uint32_t a1 __attribute__((aligned(1)));
                const uint8_t* const p = ebase + (uint32_t)(min(cg, ce - 1) * 8 * m.erow) + ev;
                eb_out = *(HEPH_G(uint8_t))p;
                eh[0] = *(HEPH_G(a1))(p + 6 * half);
                eh[1] = *(HEPH_G(a1))(p + 3 + 6 * half);
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                const uint32_t* ap[NR]; const float* sp[NR]; float keep[NR]; bool gone[NR];
                for (int r = 0; r < NR; ++r) {
                    const int tok = (TOKS == MAXM * 32 || rs + r < TOKS) ? uni((int)s_tok[rs + r]) : uni(row_of(vload(&sorted[rs + r])));
                    gone[r] = tok == kGone; ap[r] = &s_a[wv8][r][16 * sub4]; sp[r] = &s_as[wv8][r][2 * sub4]; keep[r] = 0.0f;
                    const uint16_t* const xr = x + (long)(tok == kGone ? 0 : tok) * m.ar;
                    for (int half = 0; half < 2; ++half) {
                        hu2 xu[PASSES_HALF];
                        each<PASSES_HALF>([&](auto P) { constexpr int p = decltype(P)::value; xu[p] = *(HEPH_G(hu2))(xr + 768 * half + (uint32_t)(lane * 4) + 128 * p); });
#pragma clang loop unroll(disable)
                        for (int p = 0; p < PASSES_HALF; ++p) {
                            const int g = 24 * half + 4 * p + (lane >> 3);
                            const float v0 = bf16_to_f32((uint16_t)xu[0][0]), v1 = bf16_to_f32((uint16_t)(xu[0][0] >> 16)), v2 = bf16_to_f32((uint16_t)xu[0][1]), v3 = bf16_to_f32((uint16_t)(xu[0][1] >> 16));
                            const float mx = r4d_xor_max<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                            if (sub8 == 0) s_as[wv8][r][g] = sc;
                            const uint32_t pk = fp8_4(v0, v1, v2, v3, ue8m0_inv(sc)), ot = r4d_xor_lane_u32<1>(pk);
                            s_a[wv8][r][8 * g + sub8] = __builtin_amdgcn_perm(pk, ot, psel);
                            each<PASSES_HALF - 1>([&](auto P) { constexpr int k = decltype(P)::value; xu[k] = xu[k + 1]; });
                        }
                    }
                }
                lds_fence();
                UpSet<R4> S;
                uint32_t eh[2] = { 0, 0 }, eb = 0;
                each<SETS>([&](auto T) { fetch_half(S, 0, 0, decltype(T)::value); });
                fetch_exps_half(eh, eb, 0, 0);
                uint32_t hq[NR]; float hs[NR];
                if constexpr (LINES) each<NR>([&](auto I) { hq[decltype(I)::value] = 0; hs[decltype(I)::value] = 0.0f; });
                for (int cg = 0; cg < ce; ++cg) {
                    if constexpr (SHARE) if (cg + 1 == ce && share->own && rb - ra <= RM && u1 < units) {
                        int at;
                        if (share->take(1, at)) { ++u1; ce += 4; }
                    }
                    float acc[NR];
                    each<NR>([&](auto I) { acc[decltype(I)::value] = 0.0f; });
                    const uint32_t cur_eb = eb;
                    const bool nan = cur_eb == 255u;
                    each<2>([&](auto HF) {
                        constexpr int half = decltype(HF)::value;
                        const uint32_t f01 = __builtin_amdgcn_perm(eh[1], eh[0], 0x05030201u) >> (4 * sub4), f2 = (eh[1] >> 16) >> (4 * sub4);
                        const int next_cg = half ? cg + 1 : cg, next_half = half ^ 1;
                        each<SETS>([&](auto T) {
                            constexpr int t = decltype(T)::value;
                            uint32_t w[16], q[4];
                            tail_of_row_before<R4, HEPH_UP_RING, 4>(S.r[t], q);
                            block_bytes<R4>(S.r[t].v, q, w);
                            fetch_half(S, next_cg, next_half, t);
                            if constexpr (t == 0) fetch_exps_half(eh, eb, next_cg, next_half);
                            const uint32_t f = t == 2 ? f2 : f01 >> (16 * (t & 1));
                            const int ex[2] = { (int)cur_eb - 127 + kByteShift - (int)(f & 3u), (int)cur_eb - 127 + kByteShift - (int)(f >> 2 & 3u) };
                            each<NR>([&](auto I) {
                                constexpr int r = decltype(I)::value;
                                lds_fence();
                                const float2 as = *(const float2*)(sp[r] + 24 * half + 8 * t);
                                each<2>([&](auto H) {
                                    constexpr int h = decltype(H)::value;
                                    const uint4 a0 = *(const uint4*)(ap[r] + 192 * half + 64 * t + 8 * h), a1 = *(const uint4*)(ap[r] + 192 * half + 64 * t + 8 * h + 4);
                                    const uint32_t* const v = w + 8 * h;
                                    float g = dot4(v[0], a0.x, 0.0f);
                                    g = dot4(v[1], a0.y, g); g = dot4(v[2], a0.z, g); g = dot4(v[3], a0.w, g);
                                    g = dot4(v[4], a1.x, g); g = dot4(v[5], a1.y, g); g = dot4(v[6], a1.z, g); g = dot4(v[7], a1.w, g);
                                    acc[r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), h ? as.y : as.x, acc[r]);
                                });
                            });
                        });
                    });
                    const int cgl = cg & 3;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; float v = r4d_dpp_xor_add<0x161>(acc[r]); v = r4d_dpp_xor_add<0x162>(v); if (sub4 == cgl) keep[r] = nan ? __uint_as_float(kNaN) : v; });
                    if (cgl == 3) {
                        const int u = u0 + (cg >> 2), n0 = 32 * u;
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            const float fv = gone[r] ? 0.0f : bf16r(relu2_clamped(bf16r(keep[r]), m.limit, m.inv_limit, m.round)), mx = r4d_wave_max(fabsf(fv)), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                            const uint8_t o = fp8_1(fv, ue8m0_inv(sc));
                            if constexpr (LINES) { hq[r] = hq[r] >> 8 | (uint32_t)o << 24; if (lane == (u & 31)) hs[r] = sc; }
                            else {
                                ((HEPH_GW(uint8_t))q_out)[(long)(rs + r) * m.yr + n0 + outcol] = o;
                                if (lane == 0) ((HEPH_GW(float))s_out)[(long)(rs + r) * m.qsr + (n0 >> 5)] = sc;
                            }
                        });
                        if constexpr (LINES) {
                            const int lo = u0;
                            const bool last = cg + 1 == ce;
                            if ((u & 3) == 3 || last) {
#pragma clang loop unroll(disable)
                                for (int v = u; v >= max(lo, u & ~3); --v) each<NR>([&](auto I) { constexpr int r = decltype(I)::value; ((HEPH_GW(uint8_t))q_out)[(long)(rs + r) * m.yr + 32 * v + outcol] = (uint8_t)(hq[r] >> 24); hq[r] <<= 8; });
                            }
                            if ((u & 31) == 31 || last) {
                                const int v = (u & ~31) + lane;
                                if (v >= lo && v <= u) each<NR>([&](auto I) { constexpr int r = decltype(I)::value; ((HEPH_GW(float))s_out)[(long)(rs + r) * m.qsr + v] = hs[r]; });
                            }
                        }
                    }
                }
            });
        });
        return u1;
    };
    if constexpr (SHARE) {
        Share share(s_p, wv8, A.i * units + A.u, Z.i * units + Z.u);
        int at = 0, have = 0;
        for (int n = live * units; n > 0; --n) {
            if (have == 0 && share.own) have = share.take(1, at);
            for (int k = 0; k < 2 && have == 0; ++k) have = share.help(at);
            if (have == 0) break;
            const int i = quotient(at, units), u0 = at - i * units;
            int to = units, more;
            if (uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM) {
                to = (u0 | 3) + 1;
                if (share.own && u0 + have < to) have += share.take(to - u0 - have, more);
            }
            const int u1 = part(i, u0, min(u0 + have, to), &share);
            have = max(have - (u1 - u0), 0); at += u1 - u0;
        }
    } else
        for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
            const int u1 = i == Z.i ? Z.u : units; const bool blocks = LINES && uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM;
            for (int u = u0, to; u < u1; u = to) { to = blocks ? min((u | 3) + 1, u1) : u1; part(i, u, to, nullptr); }
        }
    const int q16 = m.N >> 4;
    for (int j = wave * 32 + lane; j < (m.T - end) * q16; j += waves * 32) *(HEPH_GW(hu4))(q_out + (long)(end + j / q16) * m.yr + j % q16 * 16) = hu4{ 0, 0, 0, 0 };
    for (int j = wave * 32 + lane; j < (m.T - end) * units; j += waves * 32) ((HEPH_GW(float))s_out)[(long)(end + j / units) * m.qsr + j % units] = 1.0f;
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- down, Flash-422B slices K in {896, 1792, 3584}: handles both e2s2048 and lossless sub-segment exps layouts. */
template <int K_COLS, int FORM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_flex_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ off, uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int SIDE = K_COLS == 896 ? 2 : 1, BL = K_COLS > 2048 ? 2 : 1, NBLK = K_COLS / 64;
    constexpr bool SHARE = FORM == 2, ONCE = SHARE || (FORM == 1 && once_from_9<RATES>());
    constexpr int RM = BL == 1 ? 4 : 2, PR = HEPH_DOWN_RING, TURN = PR * SIDE, LANES = 32 / SIDE, kClaim = 2, kBlock = 16;
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / TURN;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    const bool subseg = m.erow != (int)heph_exp_bytes(K_COLS);
    const int seg_sh = subseg ? ((K_COLS % 256 == 0) ? 2 : 1) : 5, seg_b = 1 + (1 << (seg_sh - 1)), seg_mask = (1 << seg_sh) - 1;
    const uint32_t side_m = SIDE == 1 ? 0xffffffffu : (lane < 16 ? 0x0000ffffu : 0xffff0000u);
    auto part = [&](int i, int u0, int u1, Share* share) {
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], col0 = TURN * u0, block = lane % LANES, side = lane / LANES * PR;
        int cols = TURN * (u1 - u0);
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (long)col0 * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (long)col0 * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            typedef Column<R4> Col;
            const uint32_t wv = (uint32_t)(side * wrow + Rate<R4>::at(block)), ev = (uint32_t)(side * m.erow), fsh = 4 * (lane & 1);
            auto fetch = [&](auto O, Col (&b)[BL], int c) {
                c = min(c, cols - 1 - (TURN - PR));
                each<BL>([&](auto L) {
                    constexpr int l = decltype(L)::value;
                    const int blk = 32 * l + block;
                    if (blk < NBLK) {
                        load_block<R4, decltype(O)::value != 0>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(32 * l) + wv, b[l].r, lane & 1);
                        const uint8_t* const p = ebase + (uint32_t)(c * m.erow + (blk >> seg_sh) * seg_b) + ev;
                        b[l].e = *(HEPH_G(uint8_t))p; b[l].f = *(HEPH_G(uint8_t))(p + 1 + ((blk & seg_mask) >> 1));
                    } else {
                        b[l] = Col{};
                    }
                });
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                typedef Int<(ONCE && NR < RM)> Once;
                Col b[PR][BL];
                each<PR>([&](auto Q) { fetch(Once{}, b[decltype(Q)::value], decltype(Q)::value); });
                uint32_t a[NR][BL][16]; float sa[NR][BL][2]; bool gone[NR];
                {
                    int slot[NR];
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        slot[r] = vload(&sorted[rs + r]);
                        gone[r] = uni(slot[r]) < 0;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            if (32 * l + block < NBLK) {
                                const uint8_t* const ar = aq + (long)(rs + r) * m.ar + 2048 * l + (uint32_t)(block * 64);
                                hu4 raw[4];
                                each<4>([&](auto G) { raw[decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                                const hf2 s2 = *(HEPH_G(hf2))(as + (long)(rs + r) * m.asr + 64 * l + (uint32_t)(block * 2));
                                sa[r][l][0] = s2[0]; sa[r][l][1] = s2[1];
                                each<8>([&](auto Q) { constexpr int q = decltype(Q)::value; const uint32_t lo = raw[q >> 1][2 * (q & 1)], hi = raw[q >> 1][2 * (q & 1) + 1]; a[r][l][2 * q] = __builtin_amdgcn_perm(hi, lo, 0x06040200u); a[r][l][2 * q + 1] = __builtin_amdgcn_perm(hi, lo, 0x07050301u); });
                            } else {
                                sa[r][l][0] = 0.0f; sa[r][l][1] = 0.0f;
                                each<16>([&](auto Q) { a[r][l][decltype(Q)::value] = 0u; });
                            }
                        });
                    });
                }
                for (int c0 = 0; c0 < cols; c0 += TURN) {
                    if constexpr (SHARE) if (c0 + TURN >= cols && share->own && rb - ra <= RM && u1 < units) {
                        int at;
                        const int got = share->take(min(kClaim, units - u1), at);
                        u1 += got; cols += TURN * got;
                    }
                    uint32_t qt[PR][BL][4]; float acc[PR][NR]; bool nan[PR];
                    if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; each<BL>([&](auto L) { constexpr int l = decltype(L)::value; tail<R4>(b[q ^ 1][l].r.v, qt[q][l]); }); });
                    each<PR>([&](auto Q) {
                        constexpr int q = decltype(Q)::value;
                        nan[q] = false;
                        each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            if (32 * l + block < NBLK) {
                                uint32_t w[16];
                                block_bytes<R4>(b[q][l].r.v, qt[q][l], w);
                                const uint32_t f = b[q][l].f >> fsh;
                                const int eb = (int)b[q][l].e - 127 + kByteShift, ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
                                nan[q] = nan[q] || b[q][l].e == 255u;
                                each<NR>([&](auto I) {
                                    constexpr int r = decltype(I)::value;
                                    each<2>([&](auto H) {
                                        constexpr int h = decltype(H)::value;
                                        float g = 0.0f;
                                        each<8>([&](auto K) { constexpr int k = decltype(K)::value; g = dot4(w[8 * h + k], a[r][l][8 * h + k], g); });
                                        acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), sa[r][l][h], acc[q][r]);
                                    });
                                });
                            }
                        });
                        fetch(Once{}, b[q], c0 + q + TURN);
                        if constexpr (BL == 2 && R4 == 15) lds_fence();
                    });
                    float v[4] = { 0, 0, 0, 0 }, z;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = merge<1>(lane & 1, acc[0][r], acc[1][r]); });
                    if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
                    else if constexpr (NR == 2) { z = merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
                    else { const float t = merge<2>(lane & 2, v[0], v[1]), u = merge<2>(lane & 2, v[2], v[3]); z = merge<4>(lane & 4, t, u); }
                    if constexpr (LANES > 8) z = r4d_dpp_xor_add<0x168>(z);
                    if constexpr (LANES > 16) z += swap16_fi(z);
                    const bool nan0 = (__ballot(nan[0]) & side_m) != 0u, nan1 = (__ballot(nan[1]) & side_m) != 0u;
                    if ((lane & 1) ? nan1 : nan0) z = __uint_as_float(kNaN);
                    const int row = (lane >> 1) & 3;
                    uint32_t dead = 0;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; dead |= (uint32_t)gone[r] << r; });
                    const uint16_t o = (dead >> row & 1u) ? 0 : (uint16_t)(bf16_hi_rne_nan(z) >> 16);
                    if (block < 2 * NR) ((HEPH_GW(uint16_t))y)[(long)(rs + row) * m.yr + col0 + c0 + side + (lane & 1)] = o;
                }
            });
        });
        return u1;
    };
    if constexpr (SHARE) {
        Share share(s_p, tid >> 5, A.i * units + A.u, Z.i * units + Z.u);
        int at = 0, have = 0;
        for (int n = live * units; n > 0; --n) {
            if (have == 0 && share.own) have = share.take(kClaim, at);
            for (int k = 0; k < 2 && have == 0; ++k) have = share.help(at);
            if (have == 0) break;
            const int i = quotient(at, units), u0 = at - i * units;
            int to = units, more;
            if (uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM) {
                to = min(u0 + kBlock, units);
                if (share.own && u0 + have < to) have += share.take(to - u0 - have, more);
            }
            const int u1 = part(i, u0, min(u0 + have, to), &share);
            have = max(have - (u1 - u0), 0); at += u1 - u0;
        }
    } else
        for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) part(i, u0, i == Z.i ? Z.u : units, nullptr);
    const int q8 = m.N >> 2;
    for (int j = wave * 32 + lane; j < (m.T - end) * q8; j += waves * 32) *(HEPH_GW(hu2))(y + (long)(end + j / q8) * m.yr + j % q8 * 4) = hu2{ 0, 0 };
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- down, Flash-422B whole-expert K = 7168: two 4096/3072 passes over 32-column output tiles, coalesced 32-lane stores. */
template <class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_7168_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ off, uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int BL = 2, NBLK = 7168 / 64, RM = 2, PR = HEPH_DOWN_RING;
    __shared__ Live s_l;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / PR;
    const int wave = uni((int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
        const int u1 = i == Z.i ? Z.u : units;
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], col0 = PR * u0, cols = PR * (u1 - u0);
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (long)col0 * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (long)col0 * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            typedef Column<R4> Col;
            const uint32_t fsh = 4 * (lane & 1);
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                bool gone[NR];
                each<NR>([&](auto I) { constexpr int r = decltype(I)::value; gone[r] = uni(vload(&sorted[rs + r])) < 0; });
                for (int c_tile = 0; c_tile < cols; c_tile += 32) {
                    const int tile_cols = min(32, cols - c_tile);
                    float tile_z[NR];
                    each<NR>([&](auto I) { tile_z[decltype(I)::value] = 0.0f; });
                    uint32_t tile_nan = 0u;
                    for (int pass = 0; pass < 2; ++pass) {
                        const int b_base = pass * 64;
                        auto fetch = [&](Col (&b)[BL], int c) {
                            c = min(c, c_tile + tile_cols - 1);
                            each<BL>([&](auto L) {
                                constexpr int l = decltype(L)::value;
                                const int blk = b_base + 32 * l + lane;
                                if (blk < NBLK) {
                                    load_block<R4, false>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(blk), b[l].r, lane & 1);
                                    const uint8_t* const p = ebase + (uint32_t)(c * m.erow + (2 * pass + l) * (1 + HEPH_SEG / 128));
                                    b[l].e = *(HEPH_G(uint8_t))p; b[l].f = *(HEPH_G(uint8_t))(p + 1 + (lane >> 1));
                                } else {
                                    b[l] = Col{};
                                }
                            });
                        };
                        Col b[PR][BL];
                        each<PR>([&](auto Q) { fetch(b[decltype(Q)::value], c_tile + decltype(Q)::value); });
                        uint32_t a[NR][BL][16]; float sa[NR][BL][2];
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            each<BL>([&](auto L) {
                                constexpr int l = decltype(L)::value;
                                const int blk = b_base + 32 * l + lane;
                                if (blk < NBLK) {
                                    const uint8_t* const ar = aq + (long)(rs + r) * m.ar + (uint32_t)(blk * 64);
                                    hu4 raw[4];
                                    each<4>([&](auto G) { raw[decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                                    const hf2 s2 = *(HEPH_G(hf2))(as + (long)(rs + r) * m.asr + (uint32_t)(blk * 2));
                                    sa[r][l][0] = s2[0]; sa[r][l][1] = s2[1];
                                    each<8>([&](auto Q) { constexpr int q = decltype(Q)::value; const uint32_t lo = raw[q >> 1][2 * (q & 1)], hi = raw[q >> 1][2 * (q & 1) + 1]; a[r][l][2 * q] = __builtin_amdgcn_perm(hi, lo, 0x06040200u); a[r][l][2 * q + 1] = __builtin_amdgcn_perm(hi, lo, 0x07050301u); });
                                } else {
                                    sa[r][l][0] = 0.0f; sa[r][l][1] = 0.0f;
                                    each<16>([&](auto Q) { a[r][l][decltype(Q)::value] = 0u; });
                                }
                            });
                        });
                        for (int t = 0; t < tile_cols; t += PR) {
                            uint32_t qt[PR][BL][4]; float acc[PR][NR]; bool nan[PR];
                            if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; each<BL>([&](auto L) { constexpr int l = decltype(L)::value; tail<R4>(b[q ^ 1][l].r.v, qt[q][l]); }); });
                            each<PR>([&](auto Q) {
                                constexpr int q = decltype(Q)::value;
                                nan[q] = false;
                                each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
                                each<BL>([&](auto L) {
                                    constexpr int l = decltype(L)::value;
                                    if (b_base + 32 * l + lane < NBLK) {
                                        uint32_t w[16];
                                        block_bytes<R4>(b[q][l].r.v, qt[q][l], w);
                                        const uint32_t f = b[q][l].f >> fsh;
                                        const int eb = (int)b[q][l].e - 127 + kByteShift, ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
                                        nan[q] = nan[q] || b[q][l].e == 255u;
                                        each<NR>([&](auto I) {
                                            constexpr int r = decltype(I)::value;
                                            each<2>([&](auto H) {
                                                constexpr int h = decltype(H)::value;
                                                float g = 0.0f;
                                                each<8>([&](auto K) { constexpr int k = decltype(K)::value; g = dot4(w[8 * h + k], a[r][l][8 * h + k], g); });
                                                acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), sa[r][l][h], acc[q][r]);
                                            });
                                        });
                                    }
                                });
                                fetch(b[q], c_tile + t + PR + q);
                                if constexpr (R4 == 15) lds_fence();
                            });
                            float v[2] = { 0, 0 }, z;
                            each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = merge<1>(lane & 1, acc[0][r], acc[1][r]); });
                            if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
                            else { z = merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
                            z = r4d_dpp_xor_add<0x168>(z);
                            z += swap16_fi(z);
                            if (__ballot(nan[0]) != 0u) tile_nan |= (1u << t);
                            if (__ballot(nan[1]) != 0u) tile_nan |= (1u << (t + 1));
                            const float z00 = __builtin_amdgcn_readlane(z, 0), z01 = __builtin_amdgcn_readlane(z, 1);
                            const float z10 = __builtin_amdgcn_readlane(z, 2), z11 = __builtin_amdgcn_readlane(z, 3);
                            if ((lane & ~1) == t) {
                                tile_z[0] += (lane & 1) ? z01 : z00;
                                if constexpr (NR > 1) tile_z[1] += (lane & 1) ? z11 : z10;
                            }
                        }
                    }
                    if (lane < tile_cols) {
                        const bool my_nan = (tile_nan >> lane) & 1u;
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            const float fv = my_nan ? __uint_as_float(kNaN) : tile_z[r];
                            const uint16_t o = gone[r] ? 0 : (uint16_t)(bf16_hi_rne_nan(fv) >> 16);
                            ((HEPH_GW(uint16_t))y)[(long)(rs + r) * m.yr + col0 + c_tile + lane] = o;
                        });
                    }
                }
            });
        });
    }
    const int q8 = m.N >> 2;
    for (int j = wave * 32 + lane; j < (m.T - end) * q8; j += waves * 32) *(HEPH_GW(hu2))(y + (long)(end + j / q8) * m.yr + j % q8 * 4) = hu2{ 0, 0 };
    if constexpr (CH::on) r4d_chain_done();
}

/* Persistent workgroups of 8 waves: 3 a WGP. A chained launch keeps to 384 waves where the engine's old limit is asked for. */
int env_int(const char* name, int dflt) { const char* e = getenv(name); return e && *e ? atoi(e) : dflt; }
int groups(int most, bool* chain) {
    static const int unbounded = env_int("RADIANCE_CHAIN_UNBOUNDED", 1);
    if (*chain && !unbounded) *chain = most <= 48;
    return most;
}
}  // namespace

int heph_launch_up(const uint16_t* x, const int32_t* sorted, const int32_t* offset, uint8_t* q, float* s, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)groups(96, &chain);      /* LDS: within 32 KB at every M */
    if (m.K == HEPH_UP_K_FLASH) {
#define HEPH_UP1536(MM, CH, ...) R4D_EMIT(st, (heph_up_1536_kernel<MM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, x, sorted, offset, q, s, m)
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { if (m.M <= 8) return chain ? HEPH_UP1536(8, r4dchain, __VA_ARGS__) : HEPH_UP1536(8, R4dUnchained, __VA_ARGS__); if (m.M <= 32) return chain ? HEPH_UP1536(32, r4dchain, __VA_ARGS__) : HEPH_UP1536(32, R4dUnchained, __VA_ARGS__); return chain ? HEPH_UP1536(64, r4dchain, __VA_ARGS__) : HEPH_UP1536(64, R4dUnchained, __VA_ARGS__); }
        HEPH_UP_SETS(X)
#undef X
#undef HEPH_UP1536
        return RAD_E_UNSUPPORTED;
    }
#define HEPH_UP(MM, CH, ...) R4D_EMIT(st, (heph_up_kernel<MM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, x, sorted, offset, q, s, m)
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { if (m.M <= 8) return chain ? HEPH_UP(8, r4dchain, __VA_ARGS__) : HEPH_UP(8, R4dUnchained, __VA_ARGS__); if (m.M <= 32) return chain ? HEPH_UP(32, r4dchain, __VA_ARGS__) : HEPH_UP(32, R4dUnchained, __VA_ARGS__); return chain ? HEPH_UP(64, r4dchain, __VA_ARGS__) : HEPH_UP(64, R4dUnchained, __VA_ARGS__); }
    HEPH_UP_SETS(X)
#undef X
    return RAD_E_UNSUPPORTED;
}

int heph_launch_down(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)groups(96, &chain);
#define HEPH_DOWN(BL, SIDE, FORM, CH, ...) R4D_EMIT(st, (heph_down_kernel<BL, SIDE, FORM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m)
#define HEPH_DOWN_CH(BL, SIDE, FORM, ...) (chain ? HEPH_DOWN(BL, SIDE, FORM, r4dchain, __VA_ARGS__) : HEPH_DOWN(BL, SIDE, FORM, R4dUnchained, __VA_ARGS__))
#define HEPH_DOWN_ROWS(SIDE, ...) { if (m.M > share_above<Rates<__VA_ARGS__>>()) return HEPH_DOWN_CH(1, SIDE, 2, __VA_ARGS__); return m.M > 8 && once_from_9<Rates<__VA_ARGS__>>() ? HEPH_DOWN_CH(1, SIDE, 1, __VA_ARGS__) : HEPH_DOWN_CH(1, SIDE, 0, __VA_ARGS__); }
#define HEPH_FLEX(KC, FORM, CH, ...) R4D_EMIT(st, (heph_down_flex_kernel<KC, FORM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m)
#define HEPH_FLEX_CH(KC, FORM, ...) (chain ? HEPH_FLEX(KC, FORM, r4dchain, __VA_ARGS__) : HEPH_FLEX(KC, FORM, R4dUnchained, __VA_ARGS__))
#define HEPH_FLEX_ROWS(KC, ...) { if ((KC) <= 2048 && m.M > share_above<Rates<__VA_ARGS__>>()) return HEPH_FLEX_CH(KC, 2, __VA_ARGS__); return (KC) <= 2048 && m.M > 8 && once_from_9<Rates<__VA_ARGS__>>() ? HEPH_FLEX_CH(KC, 1, __VA_ARGS__) : HEPH_FLEX_CH(KC, 0, __VA_ARGS__); }
#define HEPH_7168_CH(...) (chain ? R4D_EMIT(st, (heph_down_7168_kernel<Rates<__VA_ARGS__>, r4dchain>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m) : R4D_EMIT(st, (heph_down_7168_kernel<Rates<__VA_ARGS__>, R4dUnchained>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m))
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { \
    if (m.K == 4096) return HEPH_DOWN_CH(2, 1, 0, __VA_ARGS__); \
    if (m.K == 1024) HEPH_DOWN_ROWS(2, __VA_ARGS__) \
    if (m.K == 2048) HEPH_DOWN_ROWS(1, __VA_ARGS__) \
    if (m.K == 896)  HEPH_FLEX_ROWS(896, __VA_ARGS__) \
    if (m.K == 1792) HEPH_FLEX_ROWS(1792, __VA_ARGS__) \
    if (m.K == 3584) return HEPH_FLEX_CH(3584, 0, __VA_ARGS__); \
    if (m.K == 7168) return HEPH_7168_CH(__VA_ARGS__); \
}
    HEPH_DOWN_SETS(X)
#undef X
    return RAD_E_UNSUPPORTED;
}
