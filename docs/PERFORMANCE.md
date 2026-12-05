# Historical: ktqi Dense Kernel Performance Notes (PR #53, Radiance 2.4.1)

> **Historical note (2026-12-04, Radiance `v2.4.1` / ABI 46):** This document records the dense-kernel optimizations merged in [PR #53](https://codeberg.org/keptn42/radiance-exl3-oot/pulls/53) (`exl3-2.4.1-r0.5.0`) against `main` (`6e3f284`). Starting in `ktq-2.5.0-r0.6.0`, the kernel plugin was renamed from `exl3i` to `ktqi` and the opt-in verify switch from `EXL3I_INT8_VERIFY` to `KTQI_INT8_VERIFY` (`EXL3I_INT8_VERIFY` remains accepted as a fallback through `r0.8.x`). Historical benchmark labels below reflect the original Radiance `v2.4.1` measurement run.

This report summarizes what [PR #53](https://codeberg.org/keptn42/radiance-exl3-oot/pulls/53) changed for dense KTQ / EXL3-V3 linears, which path each launch takes, measured speed and quality, and the `KTQI_INT8_VERIFY` tuning switch.
The RX 9070 XT section below measures Qwen3.8-27B EXL3-V3 (host-embed files) on one RX 9070 XT (`gfx1201`, 16 GB) at 2.00 and 3.00 bpw (`radiance 2.4.1`, medians of two interleaved passes vs `main` `6e3f284`).
The R9700 section below extends coverage to Radeon AI PRO R9700 (32 GB) at TP1 and TP2 across 2.00 to 6.00 bpw up to 128k context; TP4 dense sweeps remain unmeasured here.

## Which kernel a launch uses (mad `a8g128`, by the launch's rows)

| rows | path | typical caller |
|---|---|---|
| 1..16 | decode form (f16 rows) | batch-1..16 decode, DFlash2 verify at 1..2 sequences |
| 17..128 | staged-slab form, K-split (f16 rows; one workgroup row to 64 rows, two above; 2 / 3 tiles a row at 17..48) | DFlash2 verify at 3+ sequences, short prompts |
| 129+ | A8 path (int8 activations, fused two-pass GEMM) | prefill (was 512+ on main) |

`KTQI_INT8_VERIFY=1` (legacy fallback: `EXL3I_INT8_VERIFY=1`) moves the 17..128-row launches onto int8 rows (below). Nothing else is configurable.

## Speed on the RX 9070 XT (V3 2.00 unless noted; step time ratio, lower = faster)

| case | head / main |
|---|---|
| decode b1, DFlash2 off, ctx 0 / 4k / 8k / 14k | x0.755 / 0.765 / 0.767 / 0.773 (3.00: x0.759) |
| decode b1, DFlash2 on, ctx 0 / 14k | x0.877 / 0.884 |
| decode b4 / b8, DFlash2 off | x0.938 / 0.876 |
| decode b4 / b8 / b12, DFlash2 on | x0.590 / 0.825 / 0.795 |
| same, `EXL3I_INT8_VERIFY=1` | x0.540 / 0.717 / 0.691 |
| prefill tok/s 2k / 8k / 16k | x1.057 / 1.043 / 1.034 (3.00: x1.067 / 1.045 / 1.036) |
| time to first token, ~180 / ~320-token prompt | x0.76 / 0.56 |

The decode gain is a fixed ~5.8 ms (DFlash2 off) / ~3.7 ms (on) per step; attention's cost grows with context the same in
both builds, so the ratio shrinks slowly with context. Prefill's ratio shrinks with length as attention's share grows.

## Speed on the R9700 (radiance's target card)

Qwen3.8-27B EXL3-V3 (host-embed files), Radeon AI PRO R9700 32 GB at the 210 W cap, radiance 2.4.1; [PR #53](https://codeberg.org/keptn42/radiance-exl3-oot/pulls/53) vs `main`
`6e3f284`; medians of 2-3 timed runs, one pass (a reversed second pass is pending). Ratios are PR #53 / main: below 1 = faster for
step time and TTFT, above 1 = faster for prefill tok/s. "DF" = DFlash2 speculative decoding.

Decode step (batch 1), DF off, by bpw and context:

| bpw | TP | ctx 0 | 8k | 32k | 128k |
|---|---|---|---|---|---|
| 2.00 | 1 | 0.804 | 0.811 | 0.822 | 0.860 |
| 3.00 | 1 | 0.774 | 0.781 | 0.792 | - |
| 4.00 | 1 | 0.810 | 0.815 | 0.824 | - |
| 5.00 | 1 | 0.834 | 0.838 | 0.848 | - |
| 6.00 | 1 | 0.866 | 0.867 | 0.873 | 0.895 |
| 2.00 | 2 | 0.893 | 0.895 | 0.904 | 0.924 |
| 6.00 | 2 | 0.899 | 0.903 | 0.912 | 0.944 |

DFlash2 on, step time at batch 1 / 4 / 8 / 16 (context 0):

| bpw | TP | b1 | b4 | b8 | b16 |
|---|---|---|---|---|---|
| 2.00 | 1 | 0.869 | 0.605 | 0.821 | 0.913 |
| 3.00 | 1 | 0.885 | 0.623 | 0.827 | 0.945 |
| 4.00 | 1 | 0.924 | 0.650 | 0.870 | 0.946 |
| 6.00 | 1 | 0.968 | 0.667 | 0.869 | 0.965 |
| 2.00 | 2 | 0.910 | 0.607 | 0.802 | 0.895 |
| 6.00 | 2 | 0.962 | 0.598 | 0.889 | 0.966 |

Prefill and time to first token:

| bpw | TP | prefill 2k / 8k / 32k / 128k (tok/s ratio, DF off) | TTFT ~180 / ~320-token prompt |
|---|---|---|---|
| 2.00 | 1 | 1.002 / 0.993 / 1.000 / 1.004 | 0.850 / 0.570 |
| 3.00 | 1 | 1.031 / 1.011 / 1.008 / - | 0.865 / 0.561 |
| 4.00 | 1 | 1.030 / 1.012 / 1.008 / - | 0.894 / 0.564 |
| 5.00 | 1 | 1.033 / 1.014 / 1.009 / - | 0.906 / 0.556 |
| 6.00 | 1 | 0.990 / 0.992 / 1.000 / 1.004 | 0.916 / 0.567 |
| 2.00 | 2 | 1.062 / 1.035 / 1.029 / 1.020 | 0.844 / 0.636 |
| 6.00 | 2 | 1.054 / 1.032 / 1.026 / 1.017 | 0.942 / 0.654 |

Absolute examples (ms per decode step, TP1, DF off, ctx 0, main -> branch): 2.00 26.10 -> 20.99, 4.00 32.65 -> 26.44,
6.00 41.30 -> 35.77. The MoE path (Gemma-4-26B-A4B, m475) is unchanged by this branch (ratios 0.994-1.003).

## Quality

Measured as whole-model KL vs bf16 on 642 documents (737,597 scored positions), paired per document, vs `main`:
- **prefill (A8, 129+ rows) and 65..128-row verify:** equivalent / rounding-level (<= 0.1 %).
- **17..64-row verify:** +0.18 % (2.00) / +0.23 % (3.00) pooled. Almost all of it is one erratic document per size: without
  the top 3 documents +0.05 % / -0.07 %, and `main` itself moves +0.10 % between verify heights. Accepted as is.
- Regression probes (image prompt, 8k / 14k needle, DFlash2 fixed probe, greedy decode) pass; greedy texts diverge only at
  near-ties (top-2 logprob gap <= 0.09), as `main` does between DFlash2 on and off.

## `KTQI_INT8_VERIFY` (opt-in, default off; legacy alias `EXL3I_INT8_VERIFY`)

Runs the 17..128-row launches (speculative verify at 3+ sequences) on int8 activations, folded exactly per 128-feature block.
Unset, outputs are byte-identical to the default path (`test_ks` checks both).

| bpw | KL vs the default (f16-row) verify | verdict |
|---|---|---|
| 2.00 (T 64) | -0.23 % (~ 0 without the top 3 documents) | free: turn it on |
| 3.00 (T 128) | +0.44 % | a quality-for-speed trade; off by default |

Speed with it on: DFlash2 b4 / b8 / b12 step x0.92 / 0.87 / 0.87 vs the default path (+12-14 % aggregate tok/s);
no gain at 1..2 sequences (int8 is not used below 17 rows). Between 2.00 and 3.00 and above 3.00 it is unmeasured; the cost
grows with bpw because the int8 activations' error stops hiding under the weight error.

## Tried and dropped
Exact fold in the A8 prefill GEMM (7-10 % slower, no quality gain), int8 at 2..16 rows (not faster), K-split retune for the
int8 kernel, b128 row loads, the 3-tile form at 25..32 rows, dual accumulator chains in the f16 decode form, zero-padding
missing rows. Patches and data: [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix) (`v3/bench/w256/`, `data/w256/`).

## Open
- rerank: full head + gather beats the per-candidate kernel above ~20 rows (~1-1.5 % of a DFlash2 b8 step) but breaks the
  bit-exact host reference.
- the prep launch before 2..16-row launches (2-4 % of those steps) needs a new producer form in `ktqi_abi.h` (ABI change).
- TP4 dense sweeps and a separate `ktqi_moe` benchmark report remain open (R9700 TP1/TP2 across 2.00 to 6.00 bpw up to 128k context are measured in the R9700 section above).
