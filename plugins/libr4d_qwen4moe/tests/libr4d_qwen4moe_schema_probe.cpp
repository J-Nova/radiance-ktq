// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* libr4d_qwen4moe_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int     r4d_rad_qsa_score_h16(const RadArgs*, RadStream)              { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_hc_read_scratch(const RadArgs*)                       { return 0; }
int     r4d_rad_gather_hc_write(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_read(const RadArgs*, RadStream)       { return RAD_E_UNSUPPORTED; }
int     r4d_rad_q4_ar_init(const RadParam*, int, int, int, void**)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_q4_ar_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void    r4d_rad_q4_ar_fini(void*)                                     {}
int     r4d_rad_ar_hc_write_read(const RadArgs*, RadStream)           { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_gather_hc_write_read(const RadArgs*, RadStream)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_router_topk_f32(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
int     r4d_rad_router_topk_scatter_f32(const RadArgs*, RadStream)    { return RAD_E_UNSUPPORTED; }
int     r4d_rad_router_gemm_topk_scatter_f32_init(const RadParam*, int, int, int, void**) {
    return RAD_E_UNSUPPORTED;
}
void    r4d_rad_router_gemm_topk_scatter_f32_fini(void*)              {}
int     r4d_rad_router_gemm_topk_scatter_f32(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
int     r4d_rad_hc_enter_f32(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int     r4d_rad_hc_write_f32(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_hc_read_f32_scratch(const RadArgs*)                   { return 0; }
int     r4d_rad_hc_read_f32(const RadArgs*, RadStream)                { return RAD_E_UNSUPPORTED; }
int     r4d_rad_hc_write_read_f32(const RadArgs*, RadStream)          { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_f32(const RadArgs*, RadStream)        { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_hc_write_read_f32(const RadArgs*, RadStream)   { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_hc_write_read_f32(const RadArgs*, RadStream)       { return RAD_E_UNSUPPORTED; }
int     r4d_rad_ar_gather_hc_write_read_f32(const RadArgs*, RadStream){ return RAD_E_UNSUPPORTED; }
int     r4d_rad_ple_gate_f32(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int     r4d_rad_add_f32_bf16(const RadArgs*, RadStream)               { return RAD_E_UNSUPPORTED; }
int     r4d_rad_gather_rows_f32(const RadArgs*, RadStream)            { return RAD_E_UNSUPPORTED; }
}
