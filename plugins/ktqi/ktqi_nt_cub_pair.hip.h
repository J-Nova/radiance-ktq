/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 Bernard
 * Fused 2-weight cub dense linear (ktqi_dense_pair) shared kernel & launcher templates.
 * Split across ktqi_nt_cub_pair_{same,mix0,mix1}.hip to keep parallel TU compile/link fast. */
#pragma once

#define KTQR4D_NT_MT 4
#define KTQR4D_NT_RG 1
#define KTQI_NT_HELPERS 0
#include "ktqi_nt.hip.h"

static_assert(sizeof(KtqiCubPairArgs) <= 512,
              "KtqiCubPairArgs + 256 B COv5 implicit kernargs must fit in 768 B stock Radiance AQL slot");
static_assert(sizeof(KtqiCubPairArgs) <= RAD_CHAIN_KARG_OFF,
              "KtqiCubPairArgs must sit below RAD_CHAIN_KARG_OFF");

template <class R0, class R1, int MT, bool KS, class CH, bool PL, bool ALDS1 = false>
__device__ __forceinline__ void ktqi_gemm_nt_pair_body(const __attribute__((address_space(4))) KtqiCubPairArgs* ka,
                                                    uint32_t lin) {
  extern __shared__ float lds[];
  const uint32_t gx = ka->gx;
  // lin/gx arrive in VGPRs (noinline body, kernarg-derived gx), so unlike the
  // single-weight kernels these indices cannot be SGPR-pinned with "+s".
  const uint32_t cb = lin % gx;
  const uint32_t q  = lin / gx;
  const uint32_t gy = ka->gy;
  const uint32_t by = KS ? (q % gy) : q;
  const uint32_t bz = KS ? (q / gy) : 0u;
  const uint32_t ncb0 = ka->ncb0;
  const uint32_t ncb1 = ka->ncb1;
  if (cb >= ncb0 + ncb1) return;

  const uint32_t T  = (uint32_t)ka->T;
  const uint32_t rc = by * (uint32_t)(KTQ_BLOCK * MT);
  if (rc >= T) return;

  const bool is1 = cb >= ncb0;
  const uint32_t lcb = is1 ? (cb - ncb0) : cb;
  const __attribute__((address_space(4))) KtqiCubPairLeg& leg = ka->leg[is1 ? 1 : 0];

  Ktqr4dDenseGemm p{};
  p.cls[0].codes    = leg.codes;
  p.cls[0].suh      = leg.suh;
  p.cls[0].svh      = leg.svh;
  p.cls[0].codes_s0 = 1u;
  p.cls[0].suh_s0   = 1u;
  p.cls[0].svh_s0   = 1u;
  p.cls[0].rows     = leg.N;
  p.cls[0].cols     = ka->K;
  p.x               = ka->x;
  p.y               = leg.y;
  p.xr              = leg.xr;
  p.x_pitch         = ka->x_pitch;
  p.y_pitch         = leg.y_pitch;
  p.xr_pitch        = ka->xr_pitch;
  p.T               = (int32_t)T;
  p.n_tok           = (int32_t)T;
  p.n_expert        = 1;
  p.top_k           = 1;
  p.n_class         = 1;
  p.y_cols          = leg.N;
  p.x_bf16          = ka->x_bf16;
  p.y_dt            = leg.y_dt;
  p.sk              = 1;
  p.chunk           = 16;
  p.nslot           = 1;

  Planes w{};
  w.codes  = (const unsigned*)ktqi_uniform_ptr(leg.codes);
  w.suh    = (const _Float16*)ktqi_uniform_ptr(leg.suh);
  w.suh1   = w.suh;
  w.svh    = (const _Float16*)ktqi_uniform_ptr(leg.svh);
  w.dn_suh = nullptr;
  w.rows   = leg.N;
  w.cols   = ka->K;

  const int r1_end = min((int)rc + KTQ_BLOCK * MT, (int)T);
  const int m_rate = leg.m;
  const int ksn    = ka->ksn;
  float* const part = leg.part;
  unsigned* const kctr = leg.kctr;
  const int r16    = leg.r16;
  if (!is1) {
    nt_pass<R0, 2, MT, true, 1, KS, false, PL, ALDS1>(
        p, w, (int)lcb, (int)by, (int)bz, (int)rc, r1_end, lds, m_rate,
        ksn, part, kctr, r16, 0);
  } else {
    nt_pass<R1, 2, MT, true, 1, KS, false, PL, ALDS1>(
        p, w, (int)lcb, (int)by, (int)bz, (int)rc, r1_end, lds, m_rate,
        ksn, part, kctr, r16, 0);
  }
}

template <class R0, class R1, int MT, bool KS, class CH, bool PL, bool ALDS1 = false>
__global__ void __launch_bounds__(KTQR4D_NT_LB)
__attribute__((amdgpu_waves_per_eu(8, 8)))
ktqi_gemm_nt_pair_kernel(KtqiCubPairArgs karg_unused) {
  (void)karg_unused;
  if constexpr (CH::on) r4d_chain_wait();
  const char* kptr = (const char*)__builtin_amdgcn_kernarg_segment_ptr();
  uint32_t lin = (uint32_t)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(kptr), "+s"(lin) :: "memory");
#endif
  typedef const __attribute__((address_space(4))) KtqiCubPairArgs* KargPairPtr;
  ktqi_gemm_nt_pair_body<R0, R1, MT, KS, CH, PL, ALDS1>((KargPairPtr)kptr, lin);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R0, class R1, class CH, bool PL>
static inline const void* nt_pair_fn_pl(int mt, bool ks, bool alds1) {
  if (mt == 1) {
    if (alds1)
      return ks ? (const void*)ktqi_gemm_nt_pair_kernel<R0, R1, 1, true, CH, PL, true>
                : (const void*)ktqi_gemm_nt_pair_kernel<R0, R1, 1, false, CH, PL, true>;
    return ks ? (const void*)ktqi_gemm_nt_pair_kernel<R0, R1, 1, true, CH, PL, false>
              : (const void*)ktqi_gemm_nt_pair_kernel<R0, R1, 1, false, CH, PL, false>;
  }
  if (mt == 2)
    return ks ? (const void*)ktqi_gemm_nt_pair_kernel<R0, R1, 2, true, CH, PL, false>
              : (const void*)ktqi_gemm_nt_pair_kernel<R0, R1, 2, false, CH, PL, false>;
  return nullptr;
}

template <class R0, class R1 = R0>
static int ktqi_launch_pair_impl(const KtqiGemmPair* pa, int npw, void* stream) {
  if (npw != 2 || !pa->q0.xr_ext || !pa->q1.xr_ext || pa->q0.g.T != pa->q1.g.T ||
      pa->q0.g.T < 1 || pa->q0.g.T > 128)
    return RAD_E_UNSUPPORTED;
  const int T = pa->q0.g.T;
  const int mt = T > 16 ? 2 : 1;
  const int rows_wg = 16 * mt;
  const unsigned gy = (unsigned)((T + rows_wg - 1) / rows_wg);
  const unsigned ncb0 = (unsigned)(pa->q0.g.y_cols / 128);
  const unsigned ncb1 = (unsigned)(pa->q1.g.y_cols / 128);
  bool ks = pa->q0.ksn > 1 && pa->q0.ksn == pa->q1.ksn && pa->q0.part && pa->q1.part &&
            (int64_t)ncb0 * gy <= KTQI_KCTR_N && (int64_t)ncb1 * gy <= KTQI_KCTR_N;
  unsigned* kctr0 = nullptr;
  unsigned* kctr1 = nullptr;
  if (ks) {
    kctr0 = ktqi_kctr_for(stream, pa->q0.g.y);
    kctr1 = ktqi_kctr_for(stream, pa->q1.g.y);
    if (!kctr0 || !kctr1) ks = false;
  }
  const bool use_chain = pa->q0.chain != 0 && T <= KTQI_PAIR_CHAIN_MAX_M;
  const bool pl = ktqi_plain_loads<R0>(pa->q0.m, T) && ktqi_plain_loads<R1>(pa->q1.m, T);
  const bool alds1 = mt == 1 && T >= ktqi_alds_min_rows();
  const void* fn = use_chain
      ? (pl ? nt_pair_fn_pl<R0, R1, r4dchain, true>(mt, ks, alds1)
            : nt_pair_fn_pl<R0, R1, r4dchain, false>(mt, ks, alds1))
      : (pl ? nt_pair_fn_pl<R0, R1, R4dUnchained, true>(mt, ks, alds1)
            : nt_pair_fn_pl<R0, R1, R4dUnchained, false>(mt, ks, alds1));
  if (!fn) return RAD_E_UNSUPPORTED;

  const unsigned gz = ks ? (unsigned)pa->q0.ksn : 1u;
  const unsigned gx = ktqi_cliff_rows(ncb0 + ncb1, gy * gz, 4u);

  KtqiCubPairArgs args{};
  const KtqiGemm* src[2] = { &pa->q0, &pa->q1 };
  unsigned* kctrs[2] = { kctr0, kctr1 };
  for (int i = 0; i < 2; ++i) {
    args.leg[i].codes   = src[i]->g.cls[0].codes;
    args.leg[i].suh     = src[i]->g.cls[0].suh;
    args.leg[i].svh     = src[i]->g.cls[0].svh;
    args.leg[i].y       = src[i]->g.y;
    args.leg[i].xr      = src[i]->g.xr;
    args.leg[i].part    = ks ? src[i]->part : nullptr;
    args.leg[i].kctr    = ks ? kctrs[i] : nullptr;
    args.leg[i].N       = src[i]->g.y_cols;
    args.leg[i].y_pitch = src[i]->g.y_pitch;
    args.leg[i].m       = src[i]->m;
    args.leg[i].r16     = src[i]->r16;
    args.leg[i].y_dt    = src[i]->g.y_dt;
  }
  args.x        = pa->q0.g.x;
  args.T        = T;
  args.K        = pa->q0.g.cls[0].cols;
  args.x_pitch  = pa->q0.g.x_pitch;
  args.xr_pitch = pa->q0.g.xr_pitch;
  args.x_bf16   = pa->q0.g.x_bf16;
  args.ksn      = ks ? pa->q0.ksn : 1;
  args.gx       = gx;
  args.gy       = gy;
  args.ncb0     = ncb0;
  args.ncb1     = ncb1;

  const int64_t smem = ktqi_nt_lds_bytes(mt, 1) + 16;
  void* kargs[] = { &args };
  if (hipLaunchKernel(fn, dim3(gx * gy * gz, 1u, 1u), dim3(4u * WAVE32), kargs, (size_t)smem, (hipStream_t)stream) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}

int ktqi_launch_nt_cub_pair_mix0(const KtqiGemmPair* pair, int c0, int c1, int npw, void* stream);
int ktqi_launch_nt_cub_pair_mix1(const KtqiGemmPair* pair, int c0, int c1, int npw, void* stream);
