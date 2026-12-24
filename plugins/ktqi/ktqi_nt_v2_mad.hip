// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_nt_v2_mad.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the dense kernels and the byte-sum GEMV of the mad hash with a launch's constants, window and ring, K 2 .. 4.
#define KTQI_V2 1
#include "ktqi_mad.hip.h"

// The rates' policies: integer K 2, 3, 4 and one instance for the eighths between (its plan is a table).
template <int CB, bool GEMV>
static int go(const KtqiGemm* a, int npw, void* stream) {
  if constexpr (GEMV) {
    switch (a->m) {
      case 32: return ktqi_mad_launch_t<RateInt<2, CB>>(a, npw, stream);
      case 48: return ktqi_mad_launch_t<RateInt<3, CB>>(a, npw, stream);
      case 64: return ktqi_mad_launch_t<RateInt<4, CB>>(a, npw, stream);
      default: return ktqi_mad_launch_t<RateFrac<CB, 0, true>>(a, npw, stream);
    }
  } else {
    switch (a->m) {
      case 32: return ktqi_launch_t<RateInt<2, CB>>(a, npw, stream);
      case 48: return ktqi_launch_t<RateInt<3, CB>>(a, npw, stream);
      case 64: return ktqi_launch_t<RateInt<4, CB>>(a, npw, stream);
      default: return ktqi_launch_t<RateFrac<CB, 0, true>>(a, npw, stream);
    }
  }
}
extern "C" int ktqi_launch_nt_v2_mad(const KtqiGemm* a, int npw, void* stream) { return go<KTQI_DEV_CB_MADW, false>(a, npw, stream); }
extern "C" int ktqi_launch_gemv_v2_mad(const KtqiGemm* a, void* stream) { return go<KTQI_DEV_CB_MADW, true>(a, KTQI_MAD_NPW, stream); }

// The V2 launches: nt.c checked the code against the rate (ktqi_code_arg).
extern "C" int ktqi_launch_nt_v2_pkb(const KtqiGemm* a, int npw, void* stream);
extern "C" int ktqi_launch_gemv_v2_pkb(const KtqiGemm* a, void* stream);
extern "C" int ktqi_launch_nt_v2_wide(const KtqiGemm* a, int npw, void* stream);
extern "C" int ktqi_launch_gemv_v2_wide(const KtqiGemm* a, void* stream);
extern "C" int ktqi_launch_nt_v2_pkb22(const KtqiGemm* a, int npw, void* stream);
extern "C" int ktqi_launch_gemv_v2_pkb22(const KtqiGemm* a, void* stream);
extern "C" int ktqi_launch_nt_v2_n8(const KtqiGemm* a, int npw, void* stream);
extern "C" int ktqi_launch_gemv_v2_n8(const KtqiGemm* a, void* stream);
#undef KtqiGemm
extern "C" int ktqi_launch_nt_v2(const KtqiGemm2* a, int npw, void* stream) {
  const KtqiGemmV2* const q = (const KtqiGemmV2*)a;
  if (a->q.m < 32 || a->q.m > 64 || a->q.m % 2 || a->q.cnt) return RAD_E_DTYPE;
  if (a->code.unit == KTQI_UNIT_WIDE) return ktqi_launch_nt_v2_wide(q, npw, stream);
  if (a->code.unit == KTQI_UNIT_PKB22) return ktqi_launch_nt_v2_pkb22(q, npw, stream);
  if (a->code.unit == KTQI_UNIT_N8) return ktqi_launch_nt_v2_n8(q, npw, stream);
  return a->q.cb == KTQI_CB_PKB ? ktqi_launch_nt_v2_pkb(q, npw, stream) : ktqi_launch_nt_v2_mad(q, npw, stream);
}
extern "C" int ktqi_launch_gemv_v2(const KtqiGemm2* a, void* stream) {
  const KtqiGemmV2* const q = (const KtqiGemmV2*)a;
  if (a->q.m < 32 || a->q.m > 64 || a->q.m % 2 || a->q.cnt) return RAD_E_DTYPE;
  if (a->code.unit == KTQI_UNIT_WIDE) return ktqi_launch_gemv_v2_wide(q, stream);
  if (a->code.unit == KTQI_UNIT_PKB22) return ktqi_launch_gemv_v2_pkb22(q, stream);
  if (a->code.unit == KTQI_UNIT_N8) return ktqi_launch_gemv_v2_n8(q, stream);
  return a->q.cb == KTQI_CB_PKB ? ktqi_launch_gemv_v2_pkb(q, stream) : ktqi_launch_gemv_v2_mad(q, stream);
}
