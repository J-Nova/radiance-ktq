// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_moe_v2_wide.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the routed-expert kernels of ktqi_nt_v2_wide.hip's codes and rates.
#define KTQI_V2 1
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_v2_wide(const KtqiMoe* a, void* stream) {
  if (a->q.cb == KTQI_CB_PKB)
    return a->q.m == 48 ? ktqi_moe_launch_t<RateInt<3, KTQI_DEV_CB_PKBL>>(a, stream) : ktqi_moe_launch_t<RateFrac<KTQI_DEV_CB_PKBL, 0, true>>(a, stream);
  switch (a->q.m) {
    case 48: return ktqi_moe_launch_t<RateInt<3, KTQI_DEV_CB_MADL>>(a, stream);
    case 64: return ktqi_moe_launch_t<RateInt<4, KTQI_DEV_CB_MADL>>(a, stream);
    default: return ktqi_moe_launch_t<RateFrac<KTQI_DEV_CB_MADL, 0, true>>(a, stream);
  }
}
