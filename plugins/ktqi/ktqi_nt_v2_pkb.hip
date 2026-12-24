// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_nt_v2_pkb.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the dense kernels and the byte-sum GEMV of the pkb hash, without (K <= 3) and with the byte mask, K 2 .. 4.
#define KTQI_V2 1
#include "ktqi_mad.hip.h"

// Without the mask at K 2 .. 3, with it above: what include/ktqi_code.h's table uses (ktqi_code_unserved refuses the rest).
template <bool GEMV, class R>
static int go(const KtqiGemm* a, int npw, void* stream) {
  if constexpr (GEMV) return ktqi_mad_launch_t<R>(a, npw, stream);
  else return ktqi_launch_t<R>(a, npw, stream);
}
template <bool GEMV>
static int go_m(const KtqiGemm* a, int npw, void* stream) {
  const bool masked = a->code.mask != 0xFFFFFFFFu;
  if (masked != (a->m > 48)) return RAD_E_UNSUPPORTED;
  switch (a->m) {
    case 32: return go<GEMV, RateInt<2, KTQI_DEV_CB_PKB>>(a, npw, stream);
    case 48: return go<GEMV, RateInt<3, KTQI_DEV_CB_PKB>>(a, npw, stream);
    case 64: return go<GEMV, RateInt<4, KTQI_DEV_CB_PKBM>>(a, npw, stream);
    default: return masked ? go<GEMV, RateFrac<KTQI_DEV_CB_PKBM, 0, true>>(a, npw, stream) : go<GEMV, RateFrac<KTQI_DEV_CB_PKB, 0, true>>(a, npw, stream);
  }
}
extern "C" int ktqi_launch_nt_v2_pkb(const KtqiGemm* a, int npw, void* stream) { return go_m<false>(a, npw, stream); }
extern "C" int ktqi_launch_gemv_v2_pkb(const KtqiGemm* a, void* stream) { return go_m<true>(a, KTQI_MAD_NPW, stream); }
