// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// ktqi_fp8_gemm.hip -- RDNA 4 FP8 two-pass prefill GEMM over one column chunk's fp8_e4m3 plane and
// per-(row, 128-K) scales (ktqi_fp8_tile.hip.h). Separate TU from ktqr4d_common.hip.h.
#include <cstring>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "rad_types.h"
#include "ktqi_fp8_tile.hip.h"
#include "ktqi_fp8.h"
#include "ktqi_fp8_dev.h"

template <bool I8 = false>
__global__ __launch_bounds__(ktqi_fp8_tile::kPWaves * ktqi_fp8_tile::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void ktqi_fp8_gemm_kernel(ktqi_fp8_tile::Tile p) {
  ktqi_fp8_tile::ktq_fp8_body<2, I8>(p);
}

template <bool I8 = false>
__global__ __launch_bounds__(ktqi_fp8_tile::kPWW * ktqi_fp8_tile::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void ktqi_fp8_gemm_64_kernel(ktqi_fp8_tile::Tile p) {
  ktqi_fp8_tile::ktq_fp8_body<1, I8>(p);
}

extern "C" int ktqi_fp8_gemm(const KtqiFp8Args* a, void* stream) {
  using namespace ktqi_fp8_tile;
  if (!a || a->M < 1 || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 ||
      a->c0 + a->nc > a->N || (a->mats == 2 && a->N % 256) || (a->y_pitch * (a->y_dt == 1 ? 4 : 2)) % 16)
    return RAD_E_SHAPE;
  if (a->y_dt < 0 || a->y_dt > 2) return RAD_E_DTYPE;
  Tile p;
  std::memset(&p, 0, sizeof p);
  p.A = a->aq;
  p.Sa = a->sa;
  p.W = a->wq;
  p.Ws = a->ws;
  p.svh = (const uint16_t*)a->svh;
  p.y = a->y;
  p.M = (uint32_t)a->M;
  p.K = (uint32_t)a->K;
  p.N = (uint32_t)a->N;
  p.c0 = (uint32_t)a->c0;
  p.nc = (uint32_t)a->nc;
  p.mats = (uint32_t)a->mats;
  p.y_pitch = (uint32_t)a->y_pitch;
  p.y_dt = (uint32_t)a->y_dt;
  p.C = 0.08838834764831845f;   // 1 / sqrt(128)
  const unsigned gm128 = (unsigned)((a->M + kPBM - 1) / kPBM);
  const unsigned gn = (unsigned)(a->nc / kPBN);
  if (gn > 65535u) return RAD_E_SHAPE;
  p.gn = gn;
  void* args[] = {&p};
  if (gm128 * gn < 64u) {
    const unsigned gm64 = (unsigned)((a->M + 63) / 64);
    unsigned gn_pad = cliff_rows(gn, gm64, kPWW);
    if (gn_pad > 65535u) gn_pad = gn;
    const dim3 grid64(gm64, gn_pad);
    const void* fn64 = a->i8 ? (const void*)ktqi_fp8_gemm_64_kernel<true>
                             : (const void*)ktqi_fp8_gemm_64_kernel<false>;
    return hipLaunchKernel(fn64, grid64, dim3(kPWW * kWave), args, 0,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
  }
  unsigned gn_pad = cliff_rows(gn, gm128, kPWaves);
  if (gn_pad > 65535u) gn_pad = gn;
  const dim3 grid(gm128, gn_pad);
  const void* fn128 = a->i8 ? (const void*)ktqi_fp8_gemm_kernel<true>
                            : (const void*)ktqi_fp8_gemm_kernel<false>;
  return hipLaunchKernel(fn128, grid, dim3(kPWaves * kWave), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
