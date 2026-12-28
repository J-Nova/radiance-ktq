// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_a8_gemm.hip -- the A8 path's GEMM (ktqi_a8.h): radiance's i8a8 prefill tile with KTQ's store
// (ktqi_8a8.hip.h) over one column chunk's int8 plane. Its own translation unit: the tile's helpers must not meet the
// helpers of ktqr4d_common.hip.h of the same names.
#include <cstring>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "rad_types.h"
#include "ktqi_8a8.hip.h"
#include "ktqi_a8.h"
#include "ktqi_a8_dev.h"
#include "ktqi_chain.hip.h"
#include "ktqi_decode.h"

static_assert(sizeof(ktqi_8a8::Tile) <= RAD_CHAIN_KARG_OFF, "ktqi_8a8::Tile must fit before RAD_CHAIN_KARG_OFF");

// radiance's prefill kernel's register budget (r4d_gemm_i8a8.hip: R4D_WAVES(6) on the prefill tile)
template <class CH = R4dUnchained>
__global__ __launch_bounds__(ktqi_8a8::kPWaves * ktqi_8a8::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void ktqi_a8_gemm_kernel(ktqi_8a8::Tile p) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_8a8::ktq_8a8_body<2>(p);
  if constexpr (CH::on) r4d_chain_done();
}

// 64x128 (4-wave) tile for narrow N at small/medium M where 128x128 under-fills the 64 CUs.
template <class CH = R4dUnchained>
__global__ __launch_bounds__(ktqi_8a8::kPWW * ktqi_8a8::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void ktqi_a8_gemm_64_kernel(ktqi_8a8::Tile p) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_8a8::ktq_8a8_body<1>(p);
  if constexpr (CH::on) r4d_chain_done();
}

extern "C" int ktqi_a8_gemm(const KtqiA8Args* a, void* stream) {
  using namespace ktqi_8a8;
  // aq's row pitch a_ld: the tile reads the rows 16 bytes at a time (ktqi_8a8.hip.h stage8_load), so a pitch
  // outside 16 is refused here and in ktqi_a8_gemmd
  if (!a || a->M < 1 || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 ||
      a->c0 + a->nc > a->N || (a->mats == 2 && a->N % 256) || (a->y_pitch * (a->y_dt == 1 ? 4 : 2)) % 16 || a->a_ld % 16)
    return RAD_E_SHAPE;
  if (a->y_dt < 0 || a->y_dt > 2) return RAD_E_DTYPE;
  Tile p;
  std::memset(&p, 0, sizeof p);
  p.A = (const uint8_t*)a->aq;
  p.Sa = a->sa;
  p.W = (const uint8_t*)a->wq;
  p.svh = (const uint16_t*)a->svh;
  p.y = a->y;
  p.M = (uint32_t)a->M;
  p.K = (uint32_t)a->K;
  p.N = (uint32_t)a->N;
  p.c0 = (uint32_t)a->c0;
  p.mats = (uint32_t)a->mats;
  p.y_pitch = (uint32_t)a->y_pitch;
  p.y_dt = (uint32_t)a->y_dt;
  p.softcap = a->softcap;
  p.group_m = a8_group_m(p.K, p.mats);
  // the int8 grid's step / sqrt(128): mad (KTQI_A8_WS) or cub fixed-grid (KTQI_CUB_A8_WS)
  const float ws = (a->cb == KTQI_CB_CUB) ? KTQI_CUB_A8_WS : KTQI_A8_WS;
  p.C = ws * 0.08838834764831845f;
  // the activation planes: the arena's [mats][M][K] / [mats][M][K / 128], or AQ's packed rows (a_ld set)
  p.a_ld = a->a_ld ? (uint64_t)a->a_ld : (uint64_t)a->K;
  p.a_ms = a->a_ld ? (uint64_t)a->a_ms : (uint64_t)a->M * a->K;
  p.sa_ld = a->a_ld ? (uint64_t)a->sa_ld : (uint64_t)(a->K / 128);
  p.sa_ms = a->a_ld ? (uint64_t)a->sa_ms : (uint64_t)a->M * (a->K / 128);
  const unsigned gm128 = (unsigned)((a->M + kPBM - 1) / kPBM);
  const unsigned gn = (unsigned)(a->nc / kPBN);
  if (gn > 65535u) return RAD_E_SHAPE;
  p.gn = gn;
  const bool ch = a->chain != 0 && a->M <= KTQI_CHAIN_MAX_M;
  void* args[] = {&p};
  /* At M <= 192, 64x128 (gm64 <= 3 -> 192 padded rows) eliminates 25% wasted WMMAs and balances
   * CU waves over 128x128 (gm128 = 2 -> 256 padded rows, -5.4..6.3% on gfx1201). */
  if (gm128 * gn < 64u || a->M <= 192) {
    const unsigned gm64 = (unsigned)((a->M + 63) / 64);
    unsigned gn_pad = cliff_rows(gn, gm64, kPWW);
    if (gn_pad > 65535u) gn_pad = gn;
    const dim3 grid64(gm64, gn_pad);
    const void* fn64 = ch ? (const void*)ktqi_a8_gemm_64_kernel<r4dchain>
                          : (const void*)ktqi_a8_gemm_64_kernel<R4dUnchained>;
    return hipLaunchKernel(fn64, grid64, dim3(kPWW * kWave), args, 0,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
  }
  unsigned gn_pad = cliff_rows(gn, gm128, kPWaves);
  if (gn_pad > 65535u) gn_pad = gn;
  const dim3 grid(gm128, gn_pad);
  const void* fn128 = ch ? (const void*)ktqi_a8_gemm_kernel<r4dchain>
                         : (const void*)ktqi_a8_gemm_kernel<R4dUnchained>;
  return hipLaunchKernel(fn128, grid, dim3(kPWaves * kWave), args, 0, (hipStream_t)stream) ==
                 hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
