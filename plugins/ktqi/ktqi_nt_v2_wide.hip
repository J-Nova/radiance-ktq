// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_nt_v2_wide.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the dense kernels and the byte-sum GEMV of the 24-bit windows that need both words a run loads
// (ktqi_code_wide): mad at K 2.75, 2.875, 3, 4, pkb without a mask at K 2.75, 2.875, 3.
#define KTQI_V2 1
#include "ktqi_mad.hip.h"

template <bool GEMV, class R>
static int go(const KtqiGemm* a, int npw, void* stream) {
  if constexpr (GEMV) return ktqi_mad_launch_t<R>(a, npw, stream);
  else return ktqi_launch_t<R>(a, npw, stream);
}
template <bool GEMV>
static int go_m(const KtqiGemm* a, int npw, void* stream) {
  if (a->cb == KTQI_CB_PKB) {
    if (a->code.mask != 0xFFFFFFFFu) return RAD_E_UNSUPPORTED;
    return a->m == 48 ? go<GEMV, RateInt<3, KTQI_DEV_CB_PKBL>>(a, npw, stream) : go<GEMV, RateFrac<KTQI_DEV_CB_PKBL, 0, true>>(a, npw, stream);
  }
  switch (a->m) {
    case 48: return go<GEMV, RateInt<3, KTQI_DEV_CB_MADL>>(a, npw, stream);
    case 64: return go<GEMV, RateInt<4, KTQI_DEV_CB_MADL>>(a, npw, stream);
    default: return go<GEMV, RateFrac<KTQI_DEV_CB_MADL, 0, true>>(a, npw, stream);
  }
}
extern "C" int ktqi_launch_nt_v2_wide(const KtqiGemm* a, int npw, void* stream) { return go_m<false>(a, npw, stream); }
extern "C" int ktqi_launch_gemv_v2_wide(const KtqiGemm* a, void* stream) { return go_m<true>(a, KTQI_MAD_NPW, stream); }
