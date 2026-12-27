// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// Internal cross-TU device declarations for libr4d_hy4flash (2-rank AR iHC junction).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Block capacity of the 2-rank all-reduce sequence and flag arrays (r4d_ar_entry.hip).
int r4d_ar_max_blocks(void);

// 2-rank exact all-reduce fused with rmsnorm_ihc_junction (r4d_ar_ihc_junction.hip).
// `jv` points to a validated r4d_ihc::R4dIhcJunction. Returns 0 on success or a negative code.
int r4d_ar_ihc_junction_2rank(long peer_scratch, long my_scratch, long peer_flags,
                              long my_flags, long seq_ctrs, long slot_stride16,
                              long jparts, const void* jv, long stream, int nblocks,
                              int drain, int acq, long stage, int chain, int coded);

// 4-rank exact one-shot all-reduce fused with rmsnorm_ihc_junction (r4d_ar_ihc_junction.hip).
int r4d_ar_ihc_junction_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                              long peer_flags0, long peer_flags1, long peer_flags2,
                              long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                              const void* jv, int rank, long stream, int nblocks, int drain,
                              int acq, int pub, int chain, long gate, long gate_ctr, int host);

#ifdef __cplusplus
}
#endif
