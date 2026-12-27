// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_quant.h -- the `heph` importer: a HEPH encode of routed MXFP4 experts (heph_record.h) into the container. Nothing is quantised here.
 *
 *   blk.*.ffn_*_exps.*.weight  heph src=DIR
 *
 * DIR is a checkpoint directory (ktq_src.h) of the encoder's output, under the release's own names: layers.<L>.experts.<E>.w1 (up) and .w2 (down), `.weight` U8 [rows, cols / 2] MXFP4
 * codes that lie on the code's trellis, `.weight_scale` U8 [rows, cols / 32] E8M0. heph.json there says how they were coded:
 *
 *   { "ring": [4, 2], "layers": { "9": [12, 12], "18": [[15, 13], [12, 10], ...] } }
 *
 * ring: rows a ring, up and down. A layer has [r4 up, r4 down] for all its experts or a pair an expert; r4 = 4 x rate, 16 = the codes as they are. A layer that is not listed is declined, so
 * the next recipe rule decides it.
 *
 * Each weight is decoded again from the planes and compared with DIR's: a difference in any value or scale fails the conversion. */
#pragma once

#include "heph_record.h"
#include "ktq_src.h"
#include "rad_quant.h"

namespace ktq {
extern const RadQuantOption kHephOptions[1];
int heph_encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out);
int64_t heph_row_block(const RadParam*, int, const RadQuantWeight*);
int heph_quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float*, int64_t row0, int64_t rows, void* const* planes);
int heph_decode_rows(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes, int64_t row0, int64_t rows, float* out);
}  // namespace ktq
