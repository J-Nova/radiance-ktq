// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_moe_v2_n8.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the routed-expert kernels of ktqi_nt_v2_n8.hip's code and rates.
#define KTQI_V2 1
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_v2_n8(const KtqiMoe* a, void* stream) {
  switch (a->q.m) {
    case 32: return ktqi_moe_launch_t<RateInt<2, KTQI_DEV_CB_N8>>(a, stream);
    case 48: return ktqi_moe_launch_t<RateInt<3, KTQI_DEV_CB_N8>>(a, stream);
    case 64: return ktqi_moe_launch_t<RateInt<4, KTQI_DEV_CB_N8M>>(a, stream);
    default: return a->q.m > 48 ? ktqi_moe_launch_t<RateFrac<KTQI_DEV_CB_N8M, 0, true>>(a, stream) : ktqi_moe_launch_t<RateFrac<KTQI_DEV_CB_N8, 0, true>>(a, stream);
  }
}
