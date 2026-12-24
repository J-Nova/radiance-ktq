// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
/* ktqi_plan_tab_test.cpp -- ktqi_plan_tab.h (the compile-time lane plans RateFrac reads) against ktqi_plan() (the
 * run-time plan, itself checked against the oracle by ktqi_plan_test.c): every fractional / sub-1 rate (m even 2..126,
 * m % 16 != 0), every lane, both runs, every field the kernels read (woff, shift, off, xr), and zero rows at integer
 * m. The table is a constexpr object here, so this also proves it fits the compiler's constant-evaluation budget.
 * And RateFrac's JOIN (the byte-sum GEMV at KA 1..3, m 18..62): for every lane run 0's words are its first word and one of
 * run 1's two -- de1 - de0 is 0 or 1, and run 0's second word (de0) is run 1's first when they differ, its second when not. */
#include "ktqi_code.h"
#include "ktqi_plan.h"
#include "ktqi_plan_tab.h"
#include <stdio.h>

static constexpr ktqi_pt::Tab kTab = ktqi_pt::build();

int main() {
    long bad = 0, n = 0;
    for (int m = 2; m <= 126; m += 2) {
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t* e = kTab.e[m / 2][lane];
            if (m % 16 == 0) { bad += (e[0] | e[1] | e[2] | e[3]) != 0; continue; }
            KtqiPlan P;
            ktqi_plan(&P, lane, m / 16, ktqi_mask_n(m % 16));
            for (int r = 0; r < 2; ++r) {
                const uint32_t w = e[2 * r], o = e[2 * r + 1];
                bad += (w >> 24) != P.shift[r];
                for (int x = 0; x < 3; ++x) bad += (int)((w >> (8 * x)) & 0xFF) != P.woff[r][x];
                for (int i = 0; i < 4; ++i) {
                    bad += ((o >> (8 * i)) & 0xFF) != P.off[r][i];
                    const uint32_t xr = m < 16 ? (kTab.xr[m / 2][lane][2 * r + (i >> 1)] >> (16 * (i & 1))) & 0xFFFF : 0;
                    bad += xr != P.xr[r][i];
                    ++n;
                }
            }
        }
    }
    long jbad = 0, jn = 0;
    for (int m = 18; m < 64; m += 2) {
        if (m % 16 == 0) continue;
        for (int lane = 0; lane < 32; ++lane, ++jn) {
            const uint32_t* e = kTab.e[m / 2][lane];
            const int de0 = (int)((e[0] >> 16) & 0xFF), de1 = (int)((e[2] >> 16) & 0xFF);
            const int r1w0 = (int)((e[2] >> 8) & 0xFF), r1w1 = de1;   /* run 1's two words (de1 - 1 mod WORDS, de1) */
            jbad += !(de1 == de0 || de1 == de0 + 1);
            jbad += (de1 != de0 ? r1w0 : r1w1) != de0;
        }
    }
    /* NW=2 reach for m < 86 (covers K5.125/5.25 at m=82,84), MODE=2 off[1..2] <= 16, and JOIN3 (m=86..126). */
    long j3bad = 0, j3n = 0, m2bad = 0, nw2bad = 0, k5bad = 0;
    for (int m = 2; m <= 84; m += 2) {
        if (m % 16 == 0) continue;
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t* e = kTab.e[m / 2][lane];
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 4; ++i)
                    nw2bad += ((e[2 * r + 1] >> (8 * i)) & 0xFFu) > 16u;
        }
    }
    for (int m = 86; m <= 126; m += 2) {
        if (m % 16 == 0) continue;
        const int words = m / 2;
        for (int lane = 0; lane < 32; ++lane, ++j3n) {
            const uint32_t* e = kTab.e[m / 2][lane];
            const int de0 = (int)((e[0] >> 16) & 0xFF), de1 = (int)((e[2] >> 16) & 0xFF);
            const int r1w0 = (int)(e[2] & 0xFF), r1w1 = (int)((e[2] >> 8) & 0xFF);
            const int diff = de1 - de0;
            j3bad += !(diff == 1 || diff == 2) || de0 < 0 || de1 >= words;
            j3bad += (diff == 1 ? r1w1 : r1w0) != de0;
            for (int r = 0; r < 2; ++r) {
                const uint32_t o = e[2 * r + 1];
                m2bad += ((o >> 8) & 0xFFu) > 16u;
                m2bad += ((o >> 16) & 0xFFu) > 16u;
            }
        }
    }
    /* Integer K4/K5 3-load word sharing invariant (Plan<BITS>: woff[0][1] == woff[1][0] for all 32 lanes),
     * plus integer K3 JOIN (3 loads/tile: de1 - de0 in {0, 1}) and K7 JOIN3 (5 loads/tile: de1 - de0 in {1, 2}). */
    long k3bad = 0, k7bad = 0;
    for (int bits = 4; bits <= 5; ++bits) {
        const int words = 8 * bits;
        for (int lane = 0; lane < 32; ++lane) {
            const int nn = lane & 15, h = lane >> 4;
            const int base = 32 * (nn & 7) + 4 * (nn >> 3) + 16 * h;
            const int de0 = ((base + 4) * bits - 1) >> 5;
            const int de1 = ((base + 12) * bits - 1) >> 5;
            const int r1w0 = (de1 - 1) + (((de1 - 1) >> 31) & words);
            k5bad += (de0 != r1w0);
        }
    }
    {
        const int bits = 3, words = 8 * bits;
        for (int lane = 0; lane < 32; ++lane) {
            const int nn = lane & 15, h = lane >> 4;
            const int base = 32 * (nn & 7) + 4 * (nn >> 3) + 16 * h;
            const int de0 = ((base + 4) * bits - 1) >> 5;
            const int de1 = ((base + 12) * bits - 1) >> 5;
            const int r1w0 = (de1 - 1) + (((de1 - 1) >> 31) & words);
            const int r1w1 = de1;
            k3bad += !(de1 == de0 || de1 == de0 + 1);
            k3bad += ((de1 != de0 ? r1w0 : r1w1) != de0);
        }
    }
    {
        const int bits = 7, words = 8 * bits;
        for (int lane = 0; lane < 32; ++lane) {
            const int nn = lane & 15, h = lane >> 4;
            const int base = 32 * (nn & 7) + 4 * (nn >> 3) + 16 * h;
            const int de0 = ((base + 4) * bits - 1) >> 5;
            const int de1 = ((base + 12) * bits - 1) >> 5;
            const int r1w0 = (de1 - 2) + (((de1 - 2) >> 31) & words);
            const int r1w1 = (de1 - 1) + (((de1 - 1) >> 31) & words);
            const int diff = de1 - de0;
            k7bad += !(diff == 1 || diff == 2) || de0 < 0 || de1 >= words;
            k7bad += ((diff == 1 ? r1w1 : r1w0) != de0);
        }
    }
    /* KTQ-V2 draft: every code ktqi_code_unserved accepts is read by the V2 kernels from bits they hold (ktqi_code.hip.h): each state's window inside the 32 bits
     * that end with its run, or (ktqi_code_wide) the oldest one's inside the run's two words; and no 24-bit mad window that fits those two words, and no
     * 22-bit one (mad, pkb s=8,14) that fits the 32 bits, is refused. */
    long v2n = 0, v2bad = 0, v2wide = 0;
    for (int line = 0; ktqi_code_table(line); ++line)
        for (int L = 16; L <= 24; ++L)
            for (int m = 32; m <= 64; m += 2) {
                KtqiCode c;
                memset(&c, 0, sizeof c);
                if (ktqi_code_parse(ktqi_code_table(line), &c) || c.kind == KTQI_CB_CUB) continue;
                if ((c.kind == KTQI_CB_PKB || c.kind == KTQI_CB_N8) && ktqi_code_reach(&c, m) != L) continue;
                c.window = L; c.ring = 1; c.parts = 1;
                int S[513] = {0};
                for (int q = 0; q < 512; ++q) S[q + 1] = S[q] + ktqi_step_bits(m, q);
                const bool served = !ktqi_code_unserved(&c, m), wide = ktqi_code_wide(&c, m) && c.kind != KTQI_CB_CUB;
                bool one = true, two = true;   /* what the lane plans allow */
                for (int lane = 0; lane < 32; ++lane)
                    for (int r = 0; r < 2; ++r) {
                        const int nn = lane & 15, q0 = 32 * (nn & 7) + 4 * (nn >> 3) + 16 * (lane >> 4) + 8 * r, e3 = S[q0 + 4], sh = 32 * ((e3 - 1) / 32 + 1) - e3;
                        for (int i = 0; i < 4; ++i) {
                            const int need = c.kind == KTQI_CB_MADW || c.kind == KTQI_CB_N8 ? L : c.s1 != KTQI_PKB_PAIR ? (c.s1 + 8 > 16 ? c.s1 + 8 : 16) : i & 1 ? 24 : 16;
                            const int end = e3 - S[q0 + i + 1] + need;
                            one = one && end <= 32;
                            two = two && (i ? end <= 32 : end <= 64 - sh);
                        }
                    }
                ++v2n;
                v2wide += served && !one;
                if (served ? !(one || (wide && two)) : (L == 24 && c.kind == KTQI_CB_MADW && two) || (L == 22 && one && (c.kind == KTQI_CB_MADW || c.s1 == 14)) || (c.kind == KTQI_CB_N8 && one && (c.mask == 0xFF) == (m <= 48))) {
                    ++v2bad;
                    printf("V2 %s L%d K%g: %s\n", ktqi_code_table(line), L, m / 16.0, served ? "served past its words" : "fits, refused");
                }
            }
    /* n8 against reference vectors: window, byte sum */
    static const struct { int line; uint32_t u, s4; } vec[] = {
        { KTQI_LINE_N8, 0x00000, 278 }, { KTQI_LINE_N8, 0x00001, 245 }, { KTQI_LINE_N8, 0x12345, 344 }, { KTQI_LINE_N8, 0xabcde, 569 }, { KTQI_LINE_N8, 0x80000, 404 }, { KTQI_LINE_N8, 0xfffff, 397 },
        { KTQI_LINE_N8K4, 0x00000, 272 }, { KTQI_LINE_N8K4, 0x00001, 236 }, { KTQI_LINE_N8K4, 0x12345, 336 }, { KTQI_LINE_N8K4, 0xabcde, 560 }, { KTQI_LINE_N8K4, 0x80000, 396 }, { KTQI_LINE_N8K4, 0xfffff, 388 },
        { KTQI_LINE_N8K2, 0x00000, 308 }, { KTQI_LINE_N8K2, 0x00001, 509 }, { KTQI_LINE_N8K2, 0x12345, 335 }, { KTQI_LINE_N8K2, 0xabcde, 719 }, { KTQI_LINE_N8K2, 0x80000, 188 }, { KTQI_LINE_N8K2, 0xfffff, 353 },
        { KTQI_LINE_N8K25, 0x00000, 381 }, { KTQI_LINE_N8K25, 0x00001, 576 }, { KTQI_LINE_N8K25, 0x12345, 504 }, { KTQI_LINE_N8K25, 0xabcde, 894 }, { KTQI_LINE_N8K25, 0x80000, 505 }, { KTQI_LINE_N8K25, 0xfffff, 350 },
    };
    long vbad = 0;
    for (const auto& x : vec) {
        KtqiCode c;
        if (ktqi_code_parse(ktqi_code_table(x.line), &c) || ktqi_code_sum(&c, 48, 0, x.u) != x.s4) ++vbad;
    }
    /* the sign field: a signed line is read, decoded by the reference and refused by name; an unsigned one with an addend, or an odd bias, is no line */
    {
        static const char* const s[] = { "n8 c=0c49fe sg=su d=d1ec9c a=40b3e2 b=1ff76db6 mask=ff bias=570 step=1eee", "n8 c=09aef6 sg=us d=5dd32b a=690ffb b=7a880ff2 mask=ff bias=584 step=1eee" };
        KtqiCode c;
        for (int i = 0; i < 2; ++i) {
            if (ktqi_code_parse(s[i], &c)) { vbad += i == 0; continue; }   /* the second leaves the int8 grid (-525) */
            c.window = 20;
            const char* why = ktqi_code_unserved(&c, 40);
            vbad += i == 1 || c.sg != 1 || !why || !strstr(why, "sg=su");
        }
        vbad += !ktqi_code_parse("n8 c=02ec5c sg=uu d=81a2f1 a=4a138a b=556a70a1 mask=ff bias=564 step=1eee", &c);
        vbad += !ktqi_code_parse("n8 c=02ec5c sg=uu d=000000 a=4a138a b=540e298b mask=ff bias=563 step=1eee", &c);
    }
    printf("n8 vectors: %ld bad\n", vbad);
    v2bad += vbad;
    printf("KTQ-V2 windows: %ld (code, window, rate) triples, %ld from two words, %ld bad\n", v2n, v2wide, v2bad);
    const long tot_bad = v2bad + bad + jbad + j3bad + m2bad + nw2bad + k5bad + k3bad + k7bad;
    printf("ktqi plan table: %ld lane-positions over 56 rates vs ktqi_plan(), %ld diff; "
           "JOIN %ld/%ld bad; JOIN3 %ld/%ld bad; MODE2-ubfe %ld bad; NW2(<86) %ld bad; "
           "K4/K5-share %ld bad; K3-JOIN %ld bad; K7-JOIN3 %ld bad\n"
           "PLAN TAB %s\n",
           n, bad, jn, jbad, j3n, j3bad, m2bad, nw2bad, k5bad, k3bad, k7bad, tot_bad ? "FAIL" : "PASS");
    return tot_bad != 0;
}
