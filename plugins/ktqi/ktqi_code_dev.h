/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* ktqi_code_dev.h -- KTQ-V2 DRAFT (include/ktqi_code.h): a weight's code as the V2 kernels take it, at run time (ktqi_code.hip.h), and the launches' argument
 * blocks with it. V1's blocks and kernels do not change: a V2 translation unit defines KTQI_V2 and reads the extended block under the V1 name. */
#ifndef KTQI_CODE_DEV_H
#define KTQI_CODE_DEV_H
#include "ktqi_dev.h"
#include "ktqi_a8_dev.h"
#include "ktqi_moe_dev.h"
#include "ktqi_code.h"

/* A run's states from the 32 bits that end with it; the oldest from two words (ktqi_code_wide); pkb s=8,14; n8. */
enum { KTQI_UNIT_WORD = 0, KTQI_UNIT_WIDE = 1, KTQI_UNIT_PKB22 = 2, KTQI_UNIT_N8 = 3 };

typedef struct KtqiCodeArg {
    uint32_t a, b;          /* mad: multiplier, addend. pkb: its two 16-bit multipliers */
    uint32_t mask;          /* the byte mask, in every byte */
    uint32_t window;        /* mad: the state's bits */
    uint32_t sel;           /* pkb: the v_perm that makes a pair of states' addends. n8: its 4-bit weights */
    uint32_t one_bias;      /* fp16(1024 + bias) twice: takes 1024 and the bias off fp16(1024 + S4) */
    uint32_t q8;            /* pkb, n8: the int8 index's start: 1025 - bias (rounding), a masked pkb's 512 + 8 */
    uint32_t bias24;        /* the GEMV rows' 126 x sum -> bias x sum: a factor mod 2^24 */
    float    step;          /* the value of 1 in S4 */
    int32_t  ring_q, ring_n;   /* ktqi_ring.hip.h; ring_n 1: no ring */
    int32_t  unit;          /* the launches': which kernels, KTQI_UNIT_* */
} KtqiCodeArg;

typedef struct KtqiGemm2 { KtqiGemm q; KtqiCodeArg code; } KtqiGemm2;
typedef struct KtqiA8Args2 { KtqiA8Args q; KtqiCodeArg code; } KtqiA8Args2;

/* A routed-expert launch has no room for more arguments (KtqiMoe: 512 B): its code sits in the record of a class V2 does not serve (the _mod4 ops'). */
enum { KTQI_MOE_CODE_CLS = 3 };
#ifdef __cplusplus
static_assert(sizeof(KtqiCodeArg) <= sizeof(Ktqr4dCls), "a class record holds the code");
#endif

/* RAD_OK, or RAD_E_UNSUPPORTED when no kernel serves the code at rate m / 16. */
static inline int ktqi_code_arg(const KtqiCode* c, int ring_q, int m, KtqiCodeArg* o) {
    const uint32_t bias = c->kind == KTQI_CB_N8 ? (uint32_t)c->off : 2 * c->mask;
    memset(o, 0, sizeof *o);
    if (c->kind == KTQI_CB_CUB || ktqi_code_unserved(c, m)) return RAD_E_UNSUPPORTED;
    o->a = c->a;
    o->b = c->b;
    o->mask = c->mask * 0x01010101u;
    o->window = (uint32_t)c->window;
    /* perm(newer, older, sel): bytes 0, 1 the older state's addend, 2, 3 the newer's; source bytes 0 .. 3 the older's window, 4 .. 7 the newer's */
    o->sel = c->s1 == KTQI_PKB_PAIR ? 0x01050601u : (uint32_t)(4 + c->s1 / 8) << 24 | 5u << 16 | (uint32_t)(c->s1 / 8) << 8 | 1u;
    o->one_bias = (0x6400u + bias) * 0x10001u;
    o->q8 = (c->mask == 255u ? 512u + 3u : 512u + 8u) * 0x10001u;
    /* 126 f = bias mod 2^24 (126 = 2 x 63, bias even; 0xEFBEFBF 63 = 1 mod 2^28) */
    o->bias24 = (bias / 2 * 0x0EFBEFBFu) & 0xFFFFFFu;
    if (c->kind == KTQI_CB_N8) { o->sel = (uint32_t)c->s1; o->q8 = (1025u - bias) * 0x10001u; }
    o->step = (float)(c->step == 0x1EEEu ? 0.00676727294921875 : 0.027069091796875);   /* fp16 K_INV or 4 K_INV: ktqi_code_unserved takes no other */
    o->ring_q = ring_q;
    o->ring_n = c->ring;
    o->unit = ktqi_code_wide(c, m) ? KTQI_UNIT_WIDE : c->kind == KTQI_CB_PKB && c->s1 == 14 ? KTQI_UNIT_PKB22 : c->kind == KTQI_CB_N8 ? KTQI_UNIT_N8 : KTQI_UNIT_WORD;
    return RAD_OK;
}

#ifdef __cplusplus
extern "C" {
#endif
/* The V2 launches (ktqi_nt_v2_*.hip, ktqi_a8_v2.hip), as ktqi_launch_nt_mad, ktqi_launch_mad_gemv, ktqi_a8_gemmd and ktqi_a8_wdec8. */
int ktqi_launch_nt_v2(const KtqiGemm2* a, int npw, void* stream);
int ktqi_launch_gemv_v2(const KtqiGemm2* a, void* stream);
int ktqi_a8_gemmd_v2(const KtqiA8Args2* a, void* stream);
int ktqi_a8_wdec8_v2(const KtqiA8Args2* a, void* stream);
/* As ktqi_launch_moe_mad, a->q.g.cls[KTQI_MOE_CODE_CLS] the KtqiCodeArg (ktqi_moe_v2_*.hip). */
int ktqi_launch_moe_v2(const KtqiMoe* a, void* stream);
#ifdef __cplusplus
}
/* What a KTQI_V2 unit calls KtqiGemm and KtqiA8Args: the C blocks above, member for member. */
struct KtqiGemmV2 : KtqiGemm { KtqiCodeArg code; };
struct KtqiA8ArgsV2 : KtqiA8Args { KtqiCodeArg code; };
static_assert(sizeof(KtqiGemmV2) == sizeof(KtqiGemm2) && sizeof(KtqiA8ArgsV2) == sizeof(KtqiA8Args2), "one layout");
#endif
#endif  /* KTQI_CODE_DEV_H */
