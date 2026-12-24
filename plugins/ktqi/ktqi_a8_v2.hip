// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// ktqi_a8_v2.hip -- KTQ-V2 DRAFT (include/ktqi_code.h): the int8 prefill path's weight decode (wdec8) and fused GEMM of the V2 codes, K 2 .. 4: ktqi_a8_prep.hip's
// kernels at the V2 policies. The row quantiser and the unfused GEMM read no code: V1's serve both.
#define KTQI_V2 1
#include "ktqi_a8_prep.hip"

extern "C" unsigned* ktqi_a8d_ctl_shared(void* stream, const void* key);

template <class R>
static int a8_go(const KtqiA8Args* a, unsigned* ctl, void* stream) { return ctl ? gemmd_go<R>(a, ctl, stream) : wdec8_go<R>(a, stream); }
template <int CB, int CBF>   // CB the integer rates' code by rate, CBF the eighths'
static int a8_rate(const KtqiA8Args* a, unsigned* ctl, void* stream) {
  switch (a->m) {
    case 32: return a8_go<RateInt<2, CB>>(a, ctl, stream);
    case 48: return a8_go<RateInt<3, CB>>(a, ctl, stream);
    default: return a8_go<RateFrac<CBF, 0, true>>(a, ctl, stream);
  }
}
static int a8_v2(const KtqiA8Args* a, unsigned* ctl, void* stream) {
  if (a->m < 32 || a->m > 64 || a->m % 2) return RAD_E_DTYPE;
  if (a->code.unit == KTQI_UNIT_PKB22) return a8_rate<KTQI_DEV_CB_PKB22, KTQI_DEV_CB_PKB22>(a, ctl, stream);
  if (a->code.unit == KTQI_UNIT_N8) return a->m == 64 ? a8_go<RateInt<4, KTQI_DEV_CB_N8M>>(a, ctl, stream) : a->m > 48 ? a8_go<RateFrac<KTQI_DEV_CB_N8M, 0, true>>(a, ctl, stream)
                                                    : a8_rate<KTQI_DEV_CB_N8, KTQI_DEV_CB_N8>(a, ctl, stream);
  if (a->code.unit == KTQI_UNIT_WIDE) {
    if (a->cb == KTQI_CB_PKB) return a->m == 48 ? a8_go<RateInt<3, KTQI_DEV_CB_PKBL>>(a, ctl, stream) : a8_go<RateFrac<KTQI_DEV_CB_PKBL, 0, true>>(a, ctl, stream);
    return a->m == 64 ? a8_go<RateInt<4, KTQI_DEV_CB_MADL>>(a, ctl, stream) : a->m == 48 ? a8_go<RateInt<3, KTQI_DEV_CB_MADL>>(a, ctl, stream)
                      : a8_go<RateFrac<KTQI_DEV_CB_MADL, 0, true>>(a, ctl, stream);
  }
  if (a->cb == KTQI_CB_MADW)
    return a->m == 64 ? a8_go<RateInt<4, KTQI_DEV_CB_MADW>>(a, ctl, stream) : a8_rate<KTQI_DEV_CB_MADW, KTQI_DEV_CB_MADW>(a, ctl, stream);
  if (a->cb != KTQI_CB_PKB || (a->code.mask != 0xFFFFFFFFu) != (a->m > 48)) return RAD_E_UNSUPPORTED;
  if (a->m == 64) return a8_go<RateInt<4, KTQI_DEV_CB_PKBM>>(a, ctl, stream);
  return a->m > 48 ? a8_go<RateFrac<KTQI_DEV_CB_PKBM, 0, true>>(a, ctl, stream) : a8_rate<KTQI_DEV_CB_PKB, KTQI_DEV_CB_PKB>(a, ctl, stream);
}

#undef KtqiA8Args
// ktqi_a8_gemmd's and ktqi_a8_wdec8's checks.
extern "C" int ktqi_a8_gemmd_v2(const KtqiA8Args2* v, void* stream) {
  const KtqiA8ArgsV2* const a = (const KtqiA8ArgsV2*)v;
  if (ktqi_pins[KTQI_PIN_A8_FUSE_OFF]) return RAD_E_UNSUPPORTED;
  if (a->M < 1 || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 || a->c0 + a->nc > a->N || (a->mats == 2 && a->N % 256) ||
      (a->y_pitch * (a->y_dt == 1 ? 4 : 2)) % 16 || a->y_dt < 0 || a->y_dt > 2 || a->a_ld % 16)
    return RAD_E_SHAPE;
  if (a->nc / 128 > 4096 || (a->K > 8192 && a->M <= 4 * (int)ktqi_8a8::kPBM)) return RAD_E_UNSUPPORTED;
  unsigned* const ctl = ktqi_a8d_ctl_shared(stream, a->y);
  return ctl ? a8_v2(a, ctl, stream) : RAD_E_UNSUPPORTED;
}
extern "C" int ktqi_a8_wdec8_v2(const KtqiA8Args2* v, void* stream) {
  const KtqiA8ArgsV2* const a = (const KtqiA8ArgsV2*)v;
  if (a->K % 64 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 || a->c0 + a->nc > a->N) return RAD_E_SHAPE;
  if ((size_t)(a->nc / 16) * (a->K / 64) / 8 + 1 > 0x7FFFFFFFu) return RAD_E_SHAPE;
  return a8_v2(a, nullptr, stream);
}
