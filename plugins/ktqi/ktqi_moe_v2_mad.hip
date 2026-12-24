// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_moe_v2_mad.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the routed-expert kernels of the mad hash with a launch's constants, window and ring, K 2 .. 4.
// The units, prep and finalize kernels read no code: V1's serve both.
#define KTQI_V2 1
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_v2_pkb(const KtqiMoe* a, void* stream);
extern "C" int ktqi_launch_moe_v2_wide(const KtqiMoe* a, void* stream);
extern "C" int ktqi_launch_moe_v2_pkb22(const KtqiMoe* a, void* stream);
extern "C" int ktqi_launch_moe_v2_n8(const KtqiMoe* a, void* stream);
extern "C" int ktqi_launch_moe_v2(const KtqiMoe* a, void* stream) {
  const int unit = ((const KtqiCodeArg*)&a->q.g.cls[KTQI_MOE_CODE_CLS])->unit;
  if (unit == KTQI_UNIT_WIDE) return ktqi_launch_moe_v2_wide(a, stream);
  if (unit == KTQI_UNIT_PKB22) return ktqi_launch_moe_v2_pkb22(a, stream);
  if (unit == KTQI_UNIT_N8) return ktqi_launch_moe_v2_n8(a, stream);
  if (a->q.cb == KTQI_CB_PKB) return ktqi_launch_moe_v2_pkb(a, stream);
  switch (a->q.m) {
    case 32: return ktqi_moe_launch_t<RateInt<2, KTQI_DEV_CB_MADW>>(a, stream);
    case 48: return ktqi_moe_launch_t<RateInt<3, KTQI_DEV_CB_MADW>>(a, stream);
    case 64: return ktqi_moe_launch_t<RateInt<4, KTQI_DEV_CB_MADW>>(a, stream);
    default: return ktqi_moe_launch_t<RateFrac<KTQI_DEV_CB_MADW, 0, true>>(a, stream);
  }
}
