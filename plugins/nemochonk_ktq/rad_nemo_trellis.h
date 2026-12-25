// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_nemo_trellis.h: W8hForm::Trellis (IQR gemm_nt_q) alignment helpers for nemochonk_ktq.
 *
 * libr4d IQR gemm_nt_q requires:
 *   - K divisible by 256 (narrow tile K step)
 *   - N divisible by lcm(128, tcq_run) (tiled prefill N tile and trellis run alignment)
 *   - scale group == 128
 * Unaligned projections (for example Flash TP4 gdp_out K=640 or sharded fc2 K=384) stay on
 * standard rotated int8 group=128. */
#ifndef RAD_NEMO_TRELLIS_H
#define RAD_NEMO_TRELLIS_H

#include <arch/rad_linear.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace rad {
namespace arch {

inline bool linear_is_trellis(const RadEncoding& enc) {
    return linear_w8h_form(enc) == W8hForm::Trellis;
}

inline int64_t linear_trellis_run(const RadEncoding& enc) {
    if (!linear_is_trellis(enc)) return 1;
    const RadEncPlane* tp = rad_enc_plane(&enc, "trellis");
    return (tp && tp->block[0] > 0) ? tp->block[0] : 1;
}

inline int64_t linear_w8h_row_align(const RadEncoding& enc) {
    if (!linear_is_trellis(enc)) return 16;
    const int64_t run = linear_trellis_run(enc);
    int64_t a = RAD_SCALE_GROUP;
    if (run > 1) {
        int64_t x = a, y = run;
        while (y != 0) {
            const int64_t t = x % y;
            x = y;
            y = t;
        }
        a = (a / x) * run;
    }
    return a;
}

inline int64_t linear_w8h_col_align(const RadEncoding& enc) {
    if (linear_is_trellis(enc)) return 256;
    if (linear_is_w8(enc) || linear_is_w8h(enc) || linear_is_wnh(enc))
        return linear_w8h_group(enc);
    return 1;
}

inline int check_trellis_align(RadBuilder* b, const char* wn, int64_t N, int64_t K,
                               std::initializer_list<int64_t> row_parts = {}) {
    RadEncoding enc{};
    if (!weight_enc(b, wn, &enc) || !linear_is_trellis(enc)) return RAD_OK;
    const int64_t ra = linear_w8h_row_align(enc);
    const int64_t ca = linear_w8h_col_align(enc);
    if ((N % ra) != 0 || (K % ca) != 0) {
        fprintf(stderr,
                "radiance: nemochonk_ktq: trellis weight '%s' is %lldx%lld per rank; "
                "requires N %% %lld == 0 and K %% %lld == 0 (keep unaligned projections on "
                "i8 g=128)\n",
                wn, (long long)N, (long long)K, (long long)ra, (long long)ca);
        return RAD_E_UNSUPPORTED;
    }
    for (int64_t p : row_parts) {
        if ((p % ra) != 0) {
            fprintf(stderr,
                    "radiance: nemochonk_ktq: trellis weight '%s' row part %lld is not a "
                    "multiple of %lld\n",
                    wn, (long long)p, (long long)ra);
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

}  // namespace arch
}  // namespace rad

#endif  /* RAD_NEMO_TRELLIS_H */
