/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
// ktqi_ring.hip.h -- KTQ-V2 DRAFT: chained tail-biting (include/ktqi_code.h: ring, parts; ktquant long_run). A tile's windows that reach before its own bit 0
// read the last bits of the tile before it in a ring of several tiles, instead of its own last bits. Record, word order and every other window are unchanged.
// Tile c (16 output rows) continues from tile c - 8 of the same k step, the ring's first block from its last. The distance is one constant for a workgroup, so
// the lane's word offsets take it once, before the K loop. A V1 unit compiles none of this.
#pragma once
#if KTQI_V2
#define KTQI_PLAN_CONST   // the ring moves the plan's word offsets
// The 16-row tiles to take off the launch's tile base for output tile c (of its matrix); moves plan's word offsets: every word up by those tiles, a wrapped
// word (before the tile's bit 0) to the previous tile's.
template <class R>
static __device__ __forceinline__ int ktqi_ring_start(R& plan, int c, int m) {
  if (plan.code.ring_n <= 1) return 0;
  const unsigned q = (unsigned)plan.code.ring_q, n = (unsigned)plan.code.ring_n, h = ((unsigned)c >> 3) % q, nr = (q + n - 1) / n, len = q / nr, big = q % nr;
  const unsigned hb = big * (len + 1), L = h < hb ? len + 1 : len, at = (h < hb ? h : h - hb) % L;
  const int back = at ? 8 : 0, fwd = at ? 0 : 8 * (int)(L - 1), W = R::words(m);
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int de = plan.woff[r][R::NW - 1];
#pragma unroll
    for (int x = 0; x < R::NW; x++) plan.woff[r][x] += (plan.woff[r][x] > de ? fwd : back) * W;
  }
  return back;
}
#define KTQI_RING_START(plan, c, m) - ktqi_ring_start(plan, c, m)
#define KTQI_RING_MOVE(nt0, plan, c, m) nt0 -= ktqi_ring_start(plan, c, m)
#else
#define KTQI_PLAN_CONST const
#define KTQI_RING_START(plan, c, m)
#define KTQI_RING_MOVE(nt0, plan, c, m)
#endif
