/* ktqi_moe_dev.h -- what the routed-expert ops' host side (moe.c) hands their device side (ktqi_moe.hip.h): the GEMM's
 * argument block (ktqi_dev.h: the class records are the expert TABLES here) and the unit table. By value (< 512 B). */
#ifndef KTQI_MOE_DEV_H
#define KTQI_MOE_DEV_H

#include "ktqi_dev.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A UNIT is one workgroup row of the GEMM grid: up to `rw` consecutive sorted rows of one expert's run. The units kernel
 * writes the table from expert_offset at the start of every launch: units[0] the count, unit u at units[4 + 4 u] =
 * { expert, first row, end row, 0 }. */
#define KTQI_MOE_UNIT_HEAD 4
static inline int64_t ktqi_moe_max_units(int64_t T, int64_t n_expert, int64_t rw) {
    const int64_t u = (T + rw - 1) / rw + n_expert;
    return u < T ? u : T;
}
static inline int64_t ktqi_moe_unit_bytes(int64_t T, int64_t n_expert, int64_t rw) {
    return ((KTQI_MOE_UNIT_HEAD + 4 * ktqi_moe_max_units(T, n_expert, rw)) * 4 + 255) / 256 * 256;
}
/* rows a unit: the decode form (one 16-row tile a workgroup, direct LDS run resolution without a units launch) up to
 * KTQI_MOE_DEC_TOK tokens a pass -- a run is at most the pass's tokens --, the prefill form past it. gate_up uses
 * KTQI_MOE_GU_MT = 2 tiles to stay inside the gfx1201 VGPR budget with 0 spills and <= 64 KiB LDS; down keeps
 * KTQI_MOE_MT = 4. */
#define KTQI_MOE_DEC_TOK 16
#define KTQI_MOE_MT 4
#define KTQI_MOE_GU_MT 2
static inline int ktqi_moe_rw_for(int64_t T, int64_t top_k, int gate_up) {
    if ((T + top_k - 1) / top_k <= KTQI_MOE_DEC_TOK) return 16;
    return 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
}
static inline int ktqi_moe_rw(int64_t T, int64_t top_k) {
    return ktqi_moe_rw_for(T, top_k, 0);
}

#define KTQI_A8_ROW_BYTES(K) (((int64_t)(K) + 4 * ((int64_t)(K) / 128) + 255) / 256 * 256)

enum {
    KTQI_MOE_MODE_AUTO = 0,
    KTQI_MOE_MODE_F16  = 1,
    KTQI_MOE_MODE_DOT  = 2,
    KTQI_MOE_MODE_I8   = 3
};

typedef struct KtqiMoe {
    KtqiGemm q;         /* g.cls[c]: class c's tables (codes = the records, tiles k-major); g.xr the rotated rows */
    int32_t*  units;     /* the unit table (prefill scratch) */
    int32_t   gate_up;   /* 1 gate_up (two matrices a workgroup, h out), 0 otherwise */
    int32_t   up;        /* 1 moe_ktq_up (one matrix, relu2, f16 h out), 0 otherwise */
    int32_t   rw;        /* rows a unit: 16 (decode form) or 16 KTQI_MOE_MT (prefill form) */
    int32_t   max_units; /* grid.y */
    int32_t   rot;       /* the op rotates its input (0: down with h_rot = 1, xr is h itself) */
    int32_t   chain;     /* ABI 47 kernel chaining (1: emit r4dchain forms at decode/verify heights) */
    uint32_t  inv_k;     /* precomputed reciprocal for slot / top_k via __umulhi (0 when top_k == 1) */
    int32_t   moe_mode;  /* KTQI_MOE_MODE_* (from KTQI_MOE_MODE env var) */
    uint32_t  xr_stride; /* per-row byte stride in p.xr */
} KtqiMoe;

/* The launch (mad, the one codebook; ktqi_moe_mad_*.hip): decode runs prep (when rot != 0 or a8) + GEMM with
 * direct LDS run resolution; prefill runs units + prep + GEMM. RAD_OK or a negative RAD_E_*; never allocates or
 * synchronises. */
int ktqi_launch_moe_mad(const KtqiMoe* a, void* stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* KTQI_MOE_DEV_H */
