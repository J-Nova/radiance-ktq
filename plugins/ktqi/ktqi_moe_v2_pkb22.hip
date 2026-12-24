// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_moe_v2_pkb22.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the routed-expert kernels of ktqi_nt_v2_pkb22.hip's code and rates.
#define KTQI_V2 1
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_v2_pkb22(const KtqiMoe* a, void* stream) {
  switch (a->q.m) {
    case 32: return ktqi_moe_launch_t<RateInt<2, KTQI_DEV_CB_PKB22>>(a, stream);
    case 48: return ktqi_moe_launch_t<RateInt<3, KTQI_DEV_CB_PKB22>>(a, stream);
    default: return ktqi_moe_launch_t<RateFrac<KTQI_DEV_CB_PKB22, 0, true>>(a, stream);
  }
}
