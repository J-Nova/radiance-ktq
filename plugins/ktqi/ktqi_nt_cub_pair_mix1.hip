/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Bernard
 * Mixed-rate cub ktqi_dense_pair instantiations (K6 <-> Frac). */
#include "ktqi_nt_cub_pair.hip.h"

int ktqi_launch_nt_cub_pair_mix1(const KtqiGemmPair* pair, int c0, int c1, int npw, void* stream) {
  constexpr int CB = KTQI_DEV_CB_CUB;
  if (c0 == 2 && c1 == 6)
    return ktqi_launch_pair_impl<RateInt<6, CB>, RateFrac<CB, 2, true>>(pair, npw, stream);
  if (c0 == 6 && c1 == 2)
    return ktqi_launch_pair_impl<RateFrac<CB, 2, true>, RateInt<6, CB>>(pair, npw, stream);
  return RAD_E_UNSUPPORTED;
}
