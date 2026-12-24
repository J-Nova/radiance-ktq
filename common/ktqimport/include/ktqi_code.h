/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* ktqi_code.h -- the KTQ-V2 DRAFT weight record (draft KTQ2_DRAFT; not a released format, any part may change). Header-only C.
 *
 * Planes, sizes and word order are ktqi_encoding.h's. What a V1 file fixes, a V2 weight states:
 *
 *   scheme     "ktq2.d<draft>/h128/<act>/<suh>[/r16]"   act: i8 (int8 activations, a8g128) or f16; suh: t (an input scale a tensor) or s (shared +-1
 *                                                        signs, stored all the same); r16: ktqi_encoding.h's row order
 *   transform  "<kind>.<tag>/<L>c<ring>p<parts>/k<rate>" "pkb.d1fa/21c8p4/k2.5"
 *
 * A released runtime knows neither scheme nor codebook and refuses the file; a reader of another draft refuses it by number.
 *
 *   kind, tag  the code. Its constants are one line of text (ktqi_code_text), the tag that line's checksum. Known lines are in ktqi_code_table; a file
 *              may bring others as metadata "ktq2.code.<kind>.<tag>" = the line, so new constants of a known kind need neither a new format nor a rebuild.
 *   L          the window: the most bits of the stream a value depends on, 16 .. 24
 *   ring       chained tail-biting: a tile's first windows continue from the tile 8 output tiles before it, in rings of at most `ring` blocks of 128 output
 *              rows, each ring inside one of `parts` equal parts of the rows (one part when the blocks do not divide). c1p1: every tile closes on itself.
 *   rate       m / 16, m even, to K10 (m 160): a reader's kernels may stop earlier
 *
 * To add a kind: its enum and name (ktqi_decode.h), text / parse / reach below, ktqi_code_sum in ktqi_decode.c, a device hash (ktqi_code.hip.h). */
#ifndef KTQI_CODE_H
#define KTQI_CODE_H

#if __has_include("rad_encoding.h")   /* the codes alone need no radiance */
#include "ktqi_encoding.h"
#elif __has_include("ktqi_decode.h")
#include "ktqi_decode.h"
#else
#include "../common/ktqi_decode.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQ2_DRAFT 1
#define KTQ2_SCHEME "ktq2.d"
#define KTQ2_CODE_KEY "ktq2.code."   /* metadata: KTQ2_CODE_KEY "<kind>.<tag>" = the code's line */
enum { KTQ2_M_MAX = 160, KTQ2_L_MIN = 16, KTQ2_L_MAX = 24, KTQ2_RING_MAX = 16, KTQ2_CODE_STR = 96 };
enum { KTQ2_ACT_I8 = 0, KTQ2_ACT_F16 = 1 };

/* The code's line, canonical (ktqi_code_parse takes no other spelling). buf >= KTQ2_CODE_STR. */
static inline const char* ktqi_code_text(const KtqiCode* c, char* buf) {
    buf[0] = 0;
    if (c->kind == KTQI_CB_MADW)
        snprintf(buf, KTQ2_CODE_STR, "mad a=%06x b=%08x mask=%02x step=%04x", c->a, c->b, c->mask, c->step);
    else if (c->kind == KTQI_CB_PKB) {
        char s[16];
        if (c->s1 == KTQI_PKB_PAIR) snprintf(s, sizeof s, "pair"); else snprintf(s, sizeof s, "8,%d", c->s1);
        snprintf(buf, KTQ2_CODE_STR, "pkb a=%08x s=%s mask=%02x step=%04x", c->a, s, c->mask, c->step);
    } else if (c->kind == KTQI_CB_CUB)
        snprintf(buf, KTQ2_CODE_STR, "cub a=%06x dot=%08x off=%d s1=%04x s=%04x", c->a, c->b, c->off, c->s1, c->step);
    else if (c->kind == KTQI_CB_N8)
        snprintf(buf, KTQ2_CODE_STR, "n8 c=%06x sg=%c%c d=%06x a=%06x b=%08x mask=%02x bias=%d step=%04x", (unsigned)c->s1, "us"[c->sg & 1], "us"[c->sg >> 1 & 1], c->d, c->a, c->b, c->mask, c->off, c->step);
    return buf;
}
/* n8: the bias is the even number nearest the byte sum's mean, with mask fc the multiple of 4 nearest it (even: ktqi_code_bias; 4: the index is exact), and
 * every byte sum the constants can give is on the int8 grid after it (the kernels keep the index's low eight bits). */
static inline int ktqi_n8_fits(const KtqiCode* c) {
    int j, t, lo = 0, hi = 0;   /* t less d */
    for (j = 0; j < 8; ++j) {
        const int w0 = (int)((uint32_t)c->s1 >> 4 * j & 15u), w = c->sg & 2 && w0 > 7 ? w0 - 16 : w0, x0 = c->sg & 1 ? -8 : 0, x1 = c->sg & 1 ? 7 : 15;
        lo += w < 0 ? x1 * w : x0 * w;
        hi += w < 0 ? x0 * w : x1 * w;
    }
    for (t = lo; t <= hi; ++t) {
        const uint32_t h = (((c->d + (uint32_t)t) & 0xFFFFFFu) * c->a + c->b) & c->mask * 0x01010101u;
        const int s = (int)((h & 255u) + (h >> 8 & 255u) + (h >> 16 & 255u) + (h >> 24)) - c->off;
        if (s < -513 || s > 510) return 0;
    }
    return 1;
}
static inline int ktqi_code_parse(const char* s, KtqiCode* c) {
    char want[KTQ2_CODE_STR], sh[16];
    unsigned a = 0, b = 0, m = 0, st = 0, s1 = 0, d = 0;
    int off = 0;
    memset(c, 0, sizeof *c);
    if (!s) return -1;
    if (sscanf(s, "mad a=%x b=%x mask=%x step=%x", &a, &b, &m, &st) == 4) {
        c->kind = KTQI_CB_MADW; c->a = a; c->b = b; c->mask = m; c->step = st;
        if (a >> 24) return -1;
    } else if (sscanf(s, "pkb a=%x s=%15s mask=%x step=%x", &a, sh, &m, &st) == 4) {
        c->kind = KTQI_CB_PKB; c->a = a; c->mask = m; c->step = st;
        c->s1 = !strcmp(sh, "pair") ? KTQI_PKB_PAIR : !strncmp(sh, "8,", 2) ? atoi(sh + 2) : -1;
        if (c->s1 != KTQI_PKB_PAIR && (c->s1 < 0 || c->s1 > 16)) return -1;
    } else if (sscanf(s, "cub a=%x dot=%x off=%d s1=%x s=%x", &a, &b, &off, &s1, &st) == 5) {
        c->kind = KTQI_CB_CUB; c->a = a; c->b = b; c->off = off; c->s1 = (int)s1; c->step = st;
    } else if (sscanf(s, "n8 c=%x sg=%15s d=%x a=%x b=%x mask=%x bias=%d step=%x", &s1, sh, &d, &a, &b, &m, &off, &st) == 8) {
        c->kind = KTQI_CB_N8; c->s1 = (int)s1; c->a = a; c->b = b; c->off = off; c->mask = m; c->step = st; c->d = d;
        c->sg = (sh[0] == 's') | (sh[1] == 's') << 1;
        if (d >> 24 || (!c->sg && d)) return -1;   /* unsigned: b + a d is the same code without d */
        if (a >> 24 || s1 >> 24 || !s1 || off < 0 || off > 1020 || off % (m == 0xFF ? 2 : 4) || !ktqi_n8_fits(c)) return -1;
    } else return -1;
    return c->mask > 255u || c->step > 0x7BFFu || strcmp(ktqi_code_text(c, want), s) ? -1 : 0;
}
/* The line's checksum: FNV-1a folded to 16 bits. */
static inline unsigned ktqi_code_tag(const KtqiCode* c) {
    char t[KTQ2_CODE_STR];
    const char* p;
    uint32_t h = 2166136261u;
    for (p = ktqi_code_text(c, t); *p; ++p) h = (h ^ (unsigned char)*p) * 16777619u;
    return (h >> 16 ^ h) & 0xFFFFu;
}
static inline const char* ktqi_code_kind(int cb) { return cb == KTQI_CB_MADW ? "mad" : cb == KTQI_CB_PKB ? "pkb" : cb == KTQI_CB_CUB ? "cub" : cb == KTQI_CB_N8 ? "n8" : 0; }

/* The known lines, by number (KTQI_LINE_*); 0 past the last. */
enum { KTQI_LINE_MAD = 0, KTQI_LINE_PKB = 1, KTQI_LINE_PKBM = 2, KTQI_LINE_PKB16 = 3, KTQI_LINE_PKB16M = 4, KTQI_LINE_CUB = 6, KTQI_LINE_PKB24 = 7, KTQI_LINE_PKB22 = 8, KTQI_LINE_N8 = 9, KTQI_LINE_N8K4 = 10, KTQI_LINE_N8K2 = 11, KTQI_LINE_N8K25 = 12 };
/* The known n8 line for rate m / 16. */
static inline int ktqi_n8_line(int m) { return m < 38 ? KTQI_LINE_N8K2 : m < 48 ? KTQI_LINE_N8K25 : m == 48 ? KTQI_LINE_N8 : KTQI_LINE_N8K4; }
static inline const char* ktqi_code_table(int i) {
    static const char* const t[] = {
        "mad a=d0474b b=2545f491 mask=3f step=26ee",      /* V1's code */
        "pkb a=cd521f53 s=pair mask=ff step=1eee",        /* K2 .. 3: no byte mask, so an int8 kernel rounds its quarter steps */
        "pkb a=9b267725 s=pair mask=fc step=1eee",        /* past K3: masked, exact in int8 */
        "pkb a=cd521f53 s=8,0 mask=ff step=1eee",         /* the 16-bit window's */
        "pkb a=39548c16 s=8,8 mask=fc step=1eee",
        "pkb a=cd521f53 s=8,12 mask=ff step=1eee",        /* L20: reference decoder only, no kernel */
        "cub a=8ce21d dot=0f101010 off=8031 s1=06e5 s=42fc",
        "pkb a=8a604b92 s=8,16 mask=ff step=1eee",         /* L24 */
        "pkb a=174b8149 s=8,14 mask=ff step=1eee",         /* L22, K2 .. 3.25 */
        "n8 c=02ec5c sg=uu d=000000 a=4a138a b=540e298b mask=ff bias=564 step=1eee",   /* L20: K3 */
        "n8 c=02ec5c sg=uu d=000000 a=4a138a b=540e298b mask=fc bias=556 step=1eee",   /* past K3, masked: exact in int8 */
        "n8 c=0a72b2 sg=uu d=000000 a=43aff1 b=091e48c5 mask=ff bias=454 step=1eee",   /* K2 .. 2.25 */
        "n8 c=0bccaf sg=uu d=000000 a=3635a1 b=603acc17 mask=ff bias=572 step=1eee",   /* K2.375 .. 2.875 */
    };
    return i >= 0 && i < (int)(sizeof t / sizeof t[0]) ? t[i] : 0;
}

/* Extra bits of ring position i at rate m / 16. */
static inline int ktqi_step_bits(int m, int i) { const int n = m % 16, j = i & 15; return m / 16 + ((j + 1) * n / 16 - j * n / 16); }
/* The window a code reads at rate m / 16: the bits of stream its value depends on, over all positions. mad: its window is free (c->window). */
static inline int ktqi_code_reach(const KtqiCode* c, int m) {
    int i, r = 16;
    if (c->kind == KTQI_CB_MADW) return c->window;
    if (c->kind == KTQI_CB_N8) {   /* its highest weighted piece */
        while (r < 24 && (uint32_t)c->s1 >> r) r += 4;
        return r;
    }
    if (c->kind == KTQI_CB_PKB && c->s1 != KTQI_PKB_PAIR) return c->s1 + 8 > 16 ? c->s1 + 8 : 16;
    if (c->kind == KTQI_CB_PKB)
        for (i = 0; i < 16; ++i) {   /* an even position's second byte is its successor's, an odd one's its predecessor's */
            const int k = ktqi_step_bits(m, i | 1), e = i & 1 ? 16 + k : 24 - k;
            if (e > r) r = e;
        }
    return r;
}
/* A 24-bit window at the rates whose oldest state of a run starts above the 32 bits but inside the two words the kernels load: K 2.75, 2.875, 3 and 4. */
static inline int ktqi_code_wide(const KtqiCode* c, int m) { return c->kind != KTQI_CB_N8 && c->window == 24 && (m == 44 || m == 46 || m == 48 || (m == 64 && c->kind == KTQI_CB_MADW)); }
/* NULL when this tree's kernels serve the code at rate m / 16, else why not. They read each run of four states from the 32 stream bits that end with it, or from two words (ktqi_code_wide). */
static inline const char* ktqi_code_unserved(const KtqiCode* c, int m) {
    int i, o0 = 0, o1 = 0;
    if (c->kind == KTQI_CB_CUB) {
        KtqiCode k;
        if (ktqi_code_parse(ktqi_code_table(KTQI_LINE_CUB), &k) || c->a != k.a || c->b != k.b || c->off != k.off || c->s1 != k.s1 || c->step != k.step)
            return "the cub kernels have their constants compiled in";
        if (c->ring != 1 || c->window != 16) return "the cub kernels take 16-bit windows and no ring";
        return m >= KTQI_CUB_M_MIN && m <= KTQI_M_MAX ? 0 : "the cub kernels serve K 5.5 to 8";
    }
    if (m < 32 || m > 64) return "the V2 kernels serve mad, pkb and n8 at K 2 to 4";
    for (i = 1; i < 16; i += 4) {
        const int d3 = ktqi_step_bits(m, i + 2), d2 = d3 + ktqi_step_bits(m, i + 1), d1 = d2 + ktqi_step_bits(m, i);
        if (d1 > o0) o0 = d1;
        if (d2 > o1) o1 = d2;
    }
    if (c->kind == KTQI_CB_MADW) {
        if (c->mask != 0x3F || c->step != 0x26EE) return "the mad kernels take byte mask 3f and step 26ee";
        return o0 + c->window <= 32 || ktqi_code_wide(c, m) ? 0 : "the window is longer than the rate's word reads";
    }
    if (c->kind == KTQI_CB_N8) {
        if (c->sg) return c->sg == 1 ? "no n8 kernel for signed pieces (sg=su)" : c->sg == 2 ? "no n8 kernel for signed weights (sg=us)" : "no n8 kernel for signed pieces and weights (sg=ss)";
        if (c->step != 0x1EEE) return "the n8 kernels take step 1eee";
        if ((c->mask != 0xFF && c->mask != 0xFC) || (c->mask == 0xFF) != (m <= 48)) return "the n8 kernels take byte mask ff to K 3 and fc above";
        if (c->window != ktqi_code_reach(c, m)) return "the window is not the one this n8 code's weights read";
        return o0 + c->window <= 32 ? 0 : "the window is longer than the rate's word reads";
    }
    if (c->kind != KTQI_CB_PKB || (c->mask != 0xFF && c->mask != 0xFC) || c->step != 0x1EEE) return "the pkb kernels take byte mask ff or fc and step 1eee";
    if (c->window != ktqi_code_reach(c, m)) return "the window is not the one this pkb code reads at this rate";
    if (c->s1 == 14) return c->mask != 0xFF ? "the pkb s=8,14 kernels take byte mask ff" : o0 + 22 <= 32 ? 0 : "the window is longer than the rate's word reads";
    if ((c->mask == 0xFF) != (m <= 48)) return "the pkb kernels take byte mask ff to K 3 and fc above";
    if (c->s1 == KTQI_PKB_PAIR) return o1 + 24 <= 32 && o0 + 16 <= 32 ? 0 : "the window is longer than the rate's word reads";
    if (c->s1 % 8) return "the pkb kernels take the addend's second byte at bit 0, 8, 14 or 16";
    return o0 + (c->s1 == 16 ? 24 : 16) <= 32 || ktqi_code_wide(c, m) ? 0 : "the window is longer than the rate's word reads";
}

/* ktqi_rate_parse to K10. */
static inline int ktq2_rate_parse(const char* s) {
    char want[16];
    const double x = s ? strtod(s, 0) : 0;
    const int m = x > 0 && x <= (double)KTQ2_M_MAX / 16.0 ? (int)(x * 16.0 + 0.5) : -1;
    return m >= KTQI_M_MIN && m % 2 == 0 && !strcmp(ktqi_rate_str(m, want), s) ? m : -1;
}

/* A code as one op parameter ("codebook"): its line, window, ring length and the ring's part in 128-row blocks of one matrix (the whole weight's, not the
 * rank's). V1's own code reads "mad", cub's compiled one "cub". */
enum { KTQ2_CB_STR = 128 };
static inline const char* ktqi_code_param(const KtqiCode* c, int64_t rows, int stacked, char* buf) {
    char t[KTQ2_CODE_STR];
    const int64_t blocks = rows / (stacked ? 256 : 128), q = blocks % c->parts ? blocks : blocks / c->parts;
    if (c->kind == KTQI_CB_CUB) snprintf(buf, KTQ2_CB_STR, "cub");
    else if (c->ring == 1 && c->window == 16 && !strcmp(ktqi_code_text(c, t), ktqi_code_table(KTQI_LINE_MAD))) snprintf(buf, KTQ2_CB_STR, "mad");
    else snprintf(buf, KTQ2_CB_STR, "%s l=%d c=%d q=%d", ktqi_code_text(c, t), c->window, c->ring, c->ring > 1 ? (int)q : 1);
    return buf;
}
/* ktqi_codebook_from_name for a "codebook" parameter: KTQI_CB_*, -1 unknown; *c the code (kind 0 for mad / cub), *q its ring part. */
static inline int ktqi_code_from_param(const char* s, KtqiCode* c, int* q) {
    char t[KTQ2_CB_STR];
    char* l;
    memset(c, 0, sizeof *c);
    *q = 1;
    if (!s || strlen(s) >= sizeof t) return -1;
    l = strcpy(t, s);
    l = strstr(t, " l=");
    if (!l) return ktqi_codebook_from_name(s);
    *l = 0;
    if (ktqi_code_parse(t, c) || sscanf(l + 1, "l=%d c=%d q=%d", &c->window, &c->ring, q) != 3 || *q < 1 || c->ring < 1) return -1;
    return c->kind;
}

/* The ring a new weight gets when nobody asks for one: 8 blocks to K 3, none above. There a tile's first words lie in another workgroup's cache lines: 20 to 35 % on a
 * one-row dense decode at K 4. Any other ring is as valid. */
static inline int ktqi_ring_default(int kind, int m) { return kind == KTQI_CB_CUB || m > 48 ? 1 : 8; }

/* The rms of a pkb's or n8's values over every window (L > 20: every 7th): an encoder's scale for it, given mad's (rms 1). 1 for the other kinds. */
static inline double ktqi_code_rms(const KtqiCode* c, int m) {
    const uint32_t n = 1u << c->window, by = c->window > 20 ? 7 : 1;
    double s2 = 0;
    uint32_t u, k = 0;
    if (c->kind != KTQI_CB_PKB && c->kind != KTQI_CB_N8) return 1.0;
    for (u = 0; u < n; u += by, ++k) {
        const double q = (double)ktqi_code_sum(c, m, (int)(k & 1), u) - (c->kind == KTQI_CB_N8 ? (double)c->off : 2.0 * c->mask);
        s2 += q * q;
    }
    return sqrt(s2 / k) * 0.00676727294921875;   /* step 1eee */
}

#if __has_include("rad_encoding.h")
/* A V2 weight: the code with its window and ring, and the record's other facts. */
typedef struct Ktq2Weight {
    KtqiCode code;
    int      m, stacked, r16, act, shared_suh;
    int64_t  rows, cols;
} Ktq2Weight;

static inline int ktq2_encoding_is(const RadEncoding* e) { return e && !strncmp(e->scheme, KTQ2_SCHEME, strlen(KTQ2_SCHEME)); }

/* RAD_OK, or RAD_E_INVAL (an unknown kind, a rate, window, ring or shape the record has no spelling for). */
static inline int ktq2_encoding_make(const Ktq2Weight* w, RadEncoding* out) {
    char t[64], r[16];
    const KtqiCode* c = &w->code;
    const char* kind = ktqi_code_kind(c->kind);
    if (!out || !kind || w->m < KTQI_M_MIN || w->m > KTQ2_M_MAX || w->m % 2 || w->rows <= 0 || w->cols <= 0 || w->rows % 16 || w->cols % 16) return RAD_E_INVAL;
    if (c->window < KTQ2_L_MIN || c->window > KTQ2_L_MAX || c->ring < 1 || c->ring > KTQ2_RING_MAX || (c->parts != 1 && c->parts != 2 && c->parts != 4)) return RAD_E_INVAL;
    if (ktqi_code_reach(c, w->m) != c->window || (w->m < 16 && (c->window != 16 || c->ring != 1))) return RAD_E_INVAL;
    if (c->ring > 1 && (w->rows % (w->stacked ? 256 : 128))) return RAD_E_INVAL;
    if (w->r16 && (w->stacked || w->rows % 128)) return RAD_E_INVAL;
    if (c->kind == KTQI_CB_CUB && w->act != KTQ2_ACT_F16) return RAD_E_INVAL;   /* its values are not on the int8 grid */
    if (w->cols / 16 > INT64_MAX / (w->m / 2)) return RAD_E_INVAL;
    rad_enc_clear(out);
    snprintf(t, sizeof t, KTQ2_SCHEME "%d/h128/%s/%s%s", KTQ2_DRAFT, w->act == KTQ2_ACT_F16 ? "f16" : "i8", w->shared_suh ? "s" : "t", w->r16 ? KTQI_ROWS_R16_SUFFIX : "");
    if (strlen(t) >= RAD_ENC_STR) return RAD_E_INVAL;
    rad_enc_copy_str(out->scheme, t);
    snprintf(t, sizeof t, "%s.%04x/%dc%dp%d/k%s", kind, ktqi_code_tag(c), c->window, c->ring, c->parts, ktqi_rate_str(w->m, r));
    if (strlen(t) >= RAD_ENC_STR) return RAD_E_INVAL;
    rad_enc_copy_str(out->transform, t);
    rad_enc_add_plane(out, "codes", RAD_U1, 1, w->cols);
    rad_enc_add_table(out, "record", RAD_U32, w->rows / 16, ktqi_row_words(w->cols, w->m));
    rad_enc_add_plane(out, "suh", RAD_F16, 0, 1);
    rad_enc_add_plane(out, "svh", RAD_F16, 1, 0);
    if (w->stacked) rad_enc_add_plane(out, "suh.1", RAD_F16, 0, 1);
    return RAD_OK;
}

/* Reads one back. line: the metadata's line for the code (ktq2_code_key), or null. RAD_E_UNSUPPORTED: not ktq2; RAD_E_FORMAT, *why set: another draft, an
 * unknown code, or not exactly what ktq2_encoding_make writes. */
static inline int ktq2_encoding_read(const RadEncoding* e, const char* line, Ktq2Weight* w, const char** why) {
    char kind[8], rate[8], act[8], suh[4], r16[8] = "";
    unsigned tag = 0;
    int draft = 0, i, n, L = 0, ring = 0, parts = 0;
    RadEncoding want;
    const char* dummy;
    if (!why) why = &dummy;
    *why = "not a ktq2 weight";
    if (!ktq2_encoding_is(e)) return RAD_E_UNSUPPORTED;
    memset(w, 0, sizeof *w);
    *why = "a KTQ-V2 file of another draft than this build reads";
    if (sscanf(e->scheme, KTQ2_SCHEME "%d", &draft) != 1 || draft != KTQ2_DRAFT) return RAD_E_FORMAT;
    *why = "a ktq2 encoding this build has no spelling for";
    n = sscanf(e->scheme, KTQ2_SCHEME "%*d/h128/%7[^/]/%3[^/]/%7s", act, suh, r16);
    if (n < 2 || sscanf(e->transform, "%7[^.].%x/%dc%dp%d/k%7s", kind, &tag, &L, &ring, &parts, rate) != 6) return RAD_E_FORMAT;
    if (e->n_planes < 4 || e->n_planes > 5 || e->plane[KTQI_PLANE_RECORD].extent[0] <= 0 || e->plane[KTQI_PLANE_RECORD].extent[0] > INT64_MAX / 16) return RAD_E_FORMAT;
    w->act = !strcmp(act, "f16"); w->shared_suh = suh[0] == 's'; w->r16 = r16[0] != 0;
    w->m = ktq2_rate_parse(rate);
    w->stacked = e->n_planes == 5;
    w->rows = e->plane[KTQI_PLANE_RECORD].extent[0] * 16;
    w->cols = e->plane[KTQI_PLANE_CODES].block[1];
    *why = "its code is neither known to this build nor described in the file's metadata (ktq2.code.<kind>.<tag>)";
    for (i = -1; ; ++i) {
        const char* s = i < 0 ? line : ktqi_code_table(i);
        if (i >= 0 && !s) return RAD_E_FORMAT;
        if (s && ktqi_code_parse(s, &w->code) == 0 && !strcmp(ktqi_code_kind(w->code.kind), kind) && ktqi_code_tag(&w->code) == tag) break;
    }
    w->code.window = L; w->code.ring = ring; w->code.parts = parts;
    *why = "a ktq2 encoding this build has no spelling for";
    if (w->m < 0 || ktq2_encoding_make(w, &want) != RAD_OK || !rad_enc_equal(e, &want)) return RAD_E_FORMAT;
    *why = 0;
    return RAD_OK;
}
/* The metadata key of a V2 encoding's code. buf >= 48. */
static inline const char* ktq2_code_key(const RadEncoding* e, char* buf) {
    const char* s = strchr(e->transform, '/');
    snprintf(buf, 48, KTQ2_CODE_KEY "%.*s", s ? (int)(s - e->transform) : 0, e->transform);
    return buf;
}
#endif  /* rad_encoding.h */

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif  /* KTQI_CODE_H */
