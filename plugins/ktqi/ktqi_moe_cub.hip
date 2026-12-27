// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
/* ktqi_moe_cub.hip -- routed-expert KTQ kernels for codebook cub (K4.5 .. K8.0).
 *
 * Instantiates only the FP16 WMMA register-trellis forms (`moe_fn<R>`), sharing the
 * codebook-independent unit-table and F16 rotation prep kernels from ktqi_moe_mad_int.hip. */
#define KTQI_MOE_CUB_TU 1
#include "ktqi_moe.hip.h"

namespace {

template <class R>
int ktqi_moe_launch_cub_f16(const KtqiMoe* a, void* stream) {
  const Ktqr4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16;
  const bool acc_gather = ktqi_moe_acc_gather(a);
  if (a->moe_mode != KTQI_MOE_MODE_F16 || (acc_gather && (gate_up || up))) return RAD_E_UNSUPPORTED;
  const int64_t m_est = ((int64_t)g.T + g.top_k - 1) / g.top_k;
  const bool use_chain = a->chain != 0 && m_est <= KTQI_MOE_CHAIN_MAX_M;
  if (gate_up && up) return RAD_E_INVAL;
  if ((gate_up || up) && !a->rot) return RAD_E_INVAL;
  const int mats = gate_up ? 2 : 1;
  const int pre_rw = 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
  if (a->rw != 16 && a->rw != pre_rw) return RAD_E_INVAL;
  if (g.T < 1 || a->max_units < 1 || a->max_units > 65535) return RAD_E_UNSUPPORTED;
  if (g.y_cols % 128 || (!decode && !a->units) || !g.xr) return RAD_E_SHAPE;
  const bool is_rk = g.n_class < 0;
  const int nc = is_rk ? 0 : (g.n_class > 0 && g.n_class <= 4 ? g.n_class : 1);
  int min_cols = 0;
  if (is_rk) {
    if (g.rk.n_chunks < 1 || g.rk.n_chunks > 8 || g.rk.chunk_exp < 1 ||
        g.rk.fixed_dim < 128 || (g.rk.fixed_dim % 128) != 0 ||
        g.rk.max_W < 128 || (g.rk.max_W % 128) != 0)
      return RAD_E_SHAPE;
    min_cols = (g.n_class == -1) ? g.rk.fixed_dim : 128;
  } else {
    min_cols = g.cls[0].cols;
    for (int c = 0; c < nc; ++c) {
      if (g.cls[c].cols < 128 || g.cls[c].cols % 128) return RAD_E_SHAPE;
      if (g.cls[c].cols < min_cols) min_cols = g.cls[c].cols;
    }
  }
  const int ncb = g.y_cols / 128;
  const bool rk_compact = is_rk && (a->units != nullptr) && decode;
  KtqiMoe q;
  std::memcpy(&q, a, sizeof q);
  if (rk_compact) q.q.g.rk.cb_step = 1;
  if (!acc_gather) {
    q.ew_pitch = 0;
    if (!q.ew) q.ew_f32 = 0;
  }
  const int prc = ktqi_moe_units_prep_go_ssuh(&q, stream);
  if (prc != RAD_OK) return prc;

  const int nkb = is_rk ? (((g.n_class == -1) ? g.rk.fixed_dim : g.rk.max_W) / 128)
                        : (min_cols / 128);
  int dng = 1;
  if (!gate_up && !up && decode && !acc_gather && !rk_compact && ncb >= 16) {
    const int64_t total_wgs = (int64_t)ncb * q.max_units;
    if (total_wgs >= 1024) dng = 4;
    else if (total_wgs >= 512) dng = 2;
  }
  bool ks = decode && !acc_gather && (gate_up || up || dng == 1) &&
            q.q.ksn > 1 && q.q.ksn <= nkb && q.q.part &&
            (int64_t)ncb * q.max_units <= KTQI_MOE_KCTR_N;
  if (ks && !(q.q.kctr = ktqi_kctr_for_shared(stream, g.y))) ks = false;
  if (!ks) q.q.ksn = 1;

  void* args[] = { &q };
  const hipStream_t st = (hipStream_t)stream;
  const size_t smem = gate_up ? (size_t)kHrotStage : (size_t)KTQI_MOE_DOT_LDS;
  const uint32_t waves = (uint32_t)(8 * mats / KTQI_MOE_NPW);
  const dim3 block(waves * WAVE32);
  auto pad_gy = [&](uint32_t per_unit) -> uint32_t {
    const uint32_t gy = ktqi_cliff_rows((uint32_t)q.max_units, per_unit, waves);
    return gy <= 65535u ? gy : (uint32_t)q.max_units;
  };
  const uint32_t gx1 = (uint32_t)ncb;
  const uint32_t gxdn = (uint32_t)((ncb + dng - 1) / dng);
  const uint32_t gzks = ks ? (uint32_t)q.q.ksn : 1u;
  const dim3 grid1(gx1, pad_gy(gx1), 1u);
  const dim3 grid_dn(gxdn, pad_gy(gxdn), 1u);
  const dim3 grid_ks(gx1, pad_gy(gx1 * gzks), gzks);
  const bool chain_unbounded = use_chain && ktqi_chain_unbounded();
  auto chain_fits = [&](const dim3& gr) -> bool {
    if (!use_chain) return false;
    if (chain_unbounded) return true;
    const uint64_t blks = (uint64_t)gr.x * gr.y * gr.z;
    const uint64_t max_b = smem > 32768u ? 64ull : 128ull;
    return blks <= max_b && blks * (uint64_t)waves <= 384ull;
  };
  auto rk_grid = [&](uint64_t max_tiles) -> dim3 {
    uint32_t n_wg = (max_tiles > 0ull && max_tiles <= 0x7FFFFFFFull) ? (uint32_t)max_tiles : 1u;
    n_wg = ktqi_cliff_rows(n_wg, 1u, waves);
    return dim3(n_wg, 1u, 1u);
  };

  if (acc_gather) {
    const dim3 gr_acc = rk_compact ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1) : grid1;
    return hipLaunchKernel(moe_f16_acc_fn<R>(decode), gr_acc, block, args, smem, st) == hipSuccess
               ? RAD_OK
               : RAD_E_DEVICE;
  }
  const dim3 gr_f16 = rk_compact
      ? rk_grid((uint64_t)(uint32_t)q.max_units * gx1 * (ks ? gzks : 1u))
      : (ks ? grid_ks : (dng > 1 ? grid_dn : grid1));
  const bool ch_f16 = chain_fits(gr_f16);
  return hipLaunchKernel(moe_fn<R>(gate_up, up, decode, ch_f16, ks, dng),
                         gr_f16, block, args, smem, st) == hipSuccess
             ? RAD_OK
             : RAD_E_DEVICE;
}

}  /* namespace */

extern "C" int ktqi_launch_moe_cub(const KtqiMoe* a, void* stream) {
  constexpr int CB = KTQI_DEV_CB_CUB;
  if (!a || !ktqi_cb_rate_ok(KTQI_CB_CUB, a->q.m)) return RAD_E_DTYPE;
  switch (a->q.m) {
    case 80:  return ktqi_moe_launch_cub_f16<RateInt<5, CB>>(a, stream);
    case 96:  return ktqi_moe_launch_cub_f16<RateInt<6, CB>>(a, stream);
    case 112: return ktqi_moe_launch_cub_f16<RateInt<7, CB>>(a, stream);
    case 128: return ktqi_moe_launch_cub_f16<RateInt<8, CB>>(a, stream);
    default:
      if (a->q.m < 86) return ktqi_moe_launch_cub_f16<RateFrac<CB, 0, false>>(a, stream);
      return ktqi_moe_launch_cub_f16<RateFrac<CB, 2, true>>(a, stream);
  }
}
