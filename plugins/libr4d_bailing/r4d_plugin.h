// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_plugin.h -- host declarations shared by libr4d_bailing translation units (ABI 48).
 *
 * r4d_rows.cpp and r4d_shapes.cpp are pure host C++ and include only this header and the
 * Radiance ABI headers (no <hip/hip_runtime.h>), so host unit tests and schema checks compile
 * without ROCm.
 */
#ifndef RAD_R4D_BAILING_PLUGIN_H
#define RAD_R4D_BAILING_PLUGIN_H

#include "r4d_args.h"

enum {
    /* Outrank stock libr4d scalar mla_expand_paged / mla_expand_rows rows. */
    R4D_PRIO_BAILING_WMMA = 250,
};

extern "C" {

/* KFD gfx12 topology check (pure host, testable on synthetic topology dirs). */
int r4d_bailing_check_kfd_topology(const char* root);

/* BF16 WMMA MLA prefill expansion kernels (r4d_mla_expand_wmma.hip). */
int r4d_rad_mla_expand_paged_wmma(const RadArgs*, RadStream);
int r4d_rad_mla_expand_rows_wmma(const RadArgs*, RadStream);

/* Shape hooks (r4d_shapes.cpp). */
int r4d_shape_mla_expand_paged(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_mla_expand_rows(const RadParam*, int, int, RadOpdDesc*);

} /* extern "C" */

#endif /* RAD_R4D_BAILING_PLUGIN_H */
