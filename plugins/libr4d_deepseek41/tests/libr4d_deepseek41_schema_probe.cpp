// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_deepseek41_schema_probe.cpp: Host launch stubs for the rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int  r4d_rad_ds41_ar8_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_ar8_host_init(const RadParam*, int, int, int, void**) { return RAD_E_UNSUPPORTED; }
void r4d_rad_ds41_ar8_fini(void*) {}
int  r4d_rad_ds41_ar8_exact(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_ag8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_ar8_mhc_pcn(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_ar8_gather_mhc_pcn(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_router_scored_topk_scatter(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_gemm_nt_ggml_pair(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_rmsnorm_rope_rt_kv_store(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_index_score_fp8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_index_topk_512(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs*) { return -1; }
int  r4d_rad_ds41_dspark_walk_step(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_moe_mxfp4_decode(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_ds41_layout_moe_mxfp4(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*) {
    return RAD_E_UNSUPPORTED;
}
int  r4d_rad_ds41_swiglu_clamped_quant_fp8(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int  r4d_rad_ds41_rope_rt_prefill(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
}
