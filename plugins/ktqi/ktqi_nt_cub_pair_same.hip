/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Bernard
 * Same-rate cub ktqi_dense_pair instantiations + top-level dispatcher. */
#include "ktqi_nt_cub_pair.hip.h"

static int cub_pair_cls(int m) {
  if (m == 80) return 1;
  if (m == 96) return 2;
  if (m == 112) return 3;
  if (m == 128) return 4;
  return m < 86 ? 5 : 6;
}

extern "C" int ktqi_launch_nt_cub_pair(const KtqiGemmPair* pair, int npw, void* stream) {
  constexpr int CB = KTQI_DEV_CB_CUB;
  if (!ktqi_cb_rate_ok(KTQI_CB_CUB, pair->q0.m) || !ktqi_cb_rate_ok(KTQI_CB_CUB, pair->q1.m))
    return RAD_E_DTYPE;
  const int c0 = cub_pair_cls(pair->q0.m), c1 = cub_pair_cls(pair->q1.m);
  if (npw == 2 && pair->q0.xr_ext && pair->q1.xr_ext &&
      pair->q0.g.T >= 1 && pair->q0.g.T <= 128 && pair->q0.g.T == pair->q1.g.T) {
    int rc = RAD_E_UNSUPPORTED;
    if (c0 == c1) {
      switch (c0) {
        case 2: rc = ktqi_launch_pair_impl<RateInt<6, CB>>(pair, npw, stream); break;
        case 3: rc = ktqi_launch_pair_impl<RateInt<7, CB>>(pair, npw, stream); break;
        case 4: rc = ktqi_launch_pair_impl<RateInt<8, CB>>(pair, npw, stream); break;
        case 6: rc = ktqi_launch_pair_impl<RateFrac<CB, 2, true>>(pair, npw, stream); break;
        default: break;
      }
    } else if ((c0 == 3 && c1 == 6) || (c0 == 6 && c1 == 3)) {
      rc = ktqi_launch_nt_cub_pair_mix0(pair, c0, c1, npw, stream);
    } else if ((c0 == 2 && c1 == 6) || (c0 == 6 && c1 == 2)) {
      rc = ktqi_launch_nt_cub_pair_mix1(pair, c0, c1, npw, stream);
    }
    if (rc != RAD_E_UNSUPPORTED) return rc;
  }
  int rc = ktqi_launch_nt_cub(&pair->q0, npw, stream);
  if (rc != RAD_OK) return rc;
  return ktqi_launch_nt_cub(&pair->q1, npw, stream);
}
