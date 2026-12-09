// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* libr4d_bailing_schema_probe.cpp -- host launch stubs for rad-schemas CI check (HIP=OFF). */
#include "r4d_plugin.h"

extern "C" {
int r4d_rad_mla_expand_paged_wmma(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int r4d_rad_mla_expand_rows_wmma(const RadArgs*, RadStream)  { return RAD_E_UNSUPPORTED; }
}
