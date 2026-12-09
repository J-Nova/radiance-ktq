// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_ricursive_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int     r4d_rad_attn_window_h128_gqa10_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int     r4d_rad_attn_window_h128_gqa10_i8(const RadArgs*, RadStream)   { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_attn_window_h128_gqa10_scratch(const RadArgs*)         { return 0; }
int r4d_rad_dflash_conv_t4(const RadArgs*, RadStream)              { return RAD_E_UNSUPPORTED; }
int r4d_rad_dflash_conv_had_quant_i8g(const RadArgs*, RadStream)   { return RAD_E_UNSUPPORTED; }
int r4d_rad_dflash_conv_add_rmsnorm(const RadArgs*, RadStream)     { return RAD_E_UNSUPPORTED; }
int r4d_rad_dflash_conv_quant_fp8(const RadArgs*, RadStream)       { return RAD_E_UNSUPPORTED; }
int r4d_rad_valres_lerp(const RadArgs*, RadStream)                 { return RAD_E_UNSUPPORTED; }
int r4d_rad_swiglu_clamped(const RadArgs*, RadStream)              { return RAD_E_UNSUPPORTED; }
}
