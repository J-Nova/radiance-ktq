# Historical: ktqi Dense Kernel Performance Notes (PR #53, Radiance 2.4.1)

> **Historical note (2026-12-04, Radiance `v2.4.1` / ABI 46):** This document records the dense-kernel optimizations merged in [PR #53](https://codeberg.org/keptn42/radiance-ktq/pulls/53) (`exl3-2.4.1-r0.5.0`) against `main` (`6e3f284`). Starting in `ktq-2.6.0-r0.6.0`, the kernel plugin was renamed from `exl3i` to `ktqi` and the opt-in verify switch from `EXL3I_INT8_VERIFY` to `KTQI_INT8_VERIFY` (`EXL3I_INT8_VERIFY` accepted as a fallback); since `KTQI_IFACE_VERSION` 8 neither variable is read: the architecture plugin chooses INT8 VERIFY per model (kernel options, below). Historical benchmark labels below reflect the original Radiance `v2.4.1` measurement run.

This report summarizes what [PR #53](https://codeberg.org/keptn42/radiance-ktq/pulls/53) changed for dense KTQ / EXL3-V3 linears, which path each launch takes, measured speed and quality, and the INT8 VERIFY tuning switch.
The RX 9070 XT section below measures Qwen3.8-27B EXL3-V3 (host-embed files) on one RX 9070 XT (`gfx1201`, 16 GB) at 2.00 and 3.00 bpw (`radiance 2.4.1`, medians of two interleaved passes vs `main` `6e3f284`).
The R9700 section below extends coverage to Radeon AI PRO R9700 (32 GB) at TP1 and TP2 across 2.00 to 6.00 bpw up to 128k context; TP4 dense sweeps remain unmeasured here.

## Which kernel a launch uses (mad `a8g128`, by the launch's rows)

| rows | path | typical caller |
|---|---|---|
| 1..16 | decode form (f16 rows) | batch-1..16 decode, DFlash2 verify at 1..2 sequences |
| 17..128 | staged-slab form, K-split (f16 rows; one workgroup row to 64 rows, two above; 2 / 3 tiles a row at 17..48) | DFlash2 verify at 3+ sequences, short prompts |
| 129+ | A8 path (int8 activations, fused two-pass GEMM) | prefill (was 512+ on main) |

INT8 VERIFY moves the 17..128-row launches onto int8 rows; the architecture plugin chooses it per model (below). Nothing
is configurable from the environment.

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

Qwen3.8-27B EXL3-V3 (host-embed files), Radeon AI PRO R9700 32 GB at the 210 W cap, radiance 2.4.1; [PR #53](https://codeberg.org/keptn42/radiance-ktq/pulls/53) vs `main`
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

## INT8 VERIFY (chosen per model: kernel options)

Runs the 17..128-row launches (speculative verify at 3+ sequences) on int8 activations, folded exactly per 128-feature block.
Off, outputs are byte-identical to the f16 verify rows (`test_ks` checks both).

It is a kernel option of the model (`common/ktq_arch/ktq_kernel_opts.h`), one row a plugin in its defaults table:

| plugin | INT8 VERIFY |
|---|---|
| `qwen35_ktq` (Qwen3.5 / 3.6 / 3.8 dense) | automatic: on when the mean rate of the container's dense trunk weights is at most 5.1 bpw (the measurements below) |
| `qwen4_ktq` (qwen4exp / qwen4moe / qwen4) | on (the DFlash2 serving configuration of Qwen4-35B-A3B) |
| every other plugin | off |

At load the plugin surveys the rates from the entries' own encodings (nothing is stored in the file) and notes the outcome
on stderr (`radiance: qwen35_ktq: note: kernel options: 4.xxx bpw over N surveyed weight(s); int8_verify on (automatic; on to
5.10 bpw)`). The
choice reaches `ktqi_dense` as the `int8_verify` parameter of every declaration and sets the row count the AQ producers
issue from, so producer and consumers agree (`KTQI_IFACE_VERSION` 8). **`KTQI_INT8_VERIFY` / `EXL3I_INT8_VERIFY` are gone:**
no environment variable moves it; per-model values will come from radiance's plugin options (`plugin-options:` in
radiance.yaml) once radiance has them. The same struct is where later per-model kernel settings (K split, slab tiles,
routed-expert scheduling) get their value and defaults row.

Quality: whole-model KL vs bf16 on 642 documents (737,597 scored positions), switch on vs the default f16 verify rows, every
row pushed through the 17..64-row (T 64) or 65..128-row (T 128) verify kernels. Qwen3.8-27B EXL3-V3, host-embed files.

| bpw | KL, f16 rows | T 64: on vs off (95 % CI) | T 128: on vs off | the default prefill path (int8 rows from 129 rows) vs f16 rows |
|---|---|---|---|---|
| 2.00 | 0.0945 | -0.23 % (~ 0 without the top 3 documents) | +0.11 % (biased fold) | +0.24 % |
| 3.00 | 0.0219 | +0.35 % (biased fold) | +0.44 % | +0.41 % |
| 4.00 | 0.00607 | +0.88 % [0.997, 1.020] | +1.45 % [1.008, 1.022] | +1.41 % |
| 5.00 | 0.00185 | +4.95 % [1.038, 1.062] | +4.19 % [1.026, 1.056] | +5.34 % |
| 6.00 | 0.00066 | +14.9 % [1.123, 1.180] | +15.4 % [1.109, 1.202] | +12.6 % |

The int8 rows cost a roughly constant 5e-5 .. 1e-4 of absolute KL, so the relative cost climbs as the file's own KL falls.
The last column is the reference: prefill already runs on the same int8 rows and pays the same; the switch gives the verify
rows the prefill's numerics.

Speed, R9700 (210 W cap), TP1, DFlash2 on, step time with the switch on / off (two interleaved passes; acceptance moves
within its run-to-run spread at every size):

| bpw | 4 sequences | 8 | 16 |
|---|---|---|---|
| 2.00 | x0.88 | x0.86 | x0.85 |
| 3.00 | x0.88 | x0.86 | x0.86 |
| 4.00 | x0.91 | x0.88 | x0.87 |
| 5.00 | x0.94 | x0.92 | x0.89 |
| 6.00 | x0.99 | x0.96 | x0.92 |

No gain at 1..2 sequences (int8 is not used below 17 rows). Kernel bench (`bench_twopass --cold`, the layer's dense ops,
switch on / off) by the tensor's rate K: the higher the rate, the more the weight read bounds the launch and the later int8
pays.

| K | 17 rows | 32 | 48 | 64 | 128 | pays from |
|---|---|---|---|---|---|---|
| 2 | 0.86 | 0.88 | 0.85 | 0.84 | 0.79 | 17 rows |
| 3 | 0.86 | 0.87 | 0.86 | 0.85 | 0.80 | 17 rows |
| 4 | 0.93 | 0.95 | 0.87 | 0.85 | 0.81 | 17 rows |
| 5 | 1.01 | 0.98 | 0.95 | 0.87 | 0.81 | 32 rows (worth it from 64) |
| 6 | 1.00 | 0.99 | 0.99 | 0.93 | 0.88 | 32 rows (worth it from 64) |

Guidance, and qwen35_ktq's automatic rule: **on for files up to 5.00 bpw, off at 6.00.** At 2.00 .. 3.00 the switch is free or nearly (<= +0.4 %
KL for x0.85-0.88 steps); at 4.00 it trades ~+1 % KL for x0.87-0.91; at 5.00 +4-5 % relative KL, which is ~1e-4 absolute, for
x0.85-0.94; at 6.00 it costs +13-15 % relative KL for x0.92-0.99.

A start row by the tensor's rate (int8 rows from 17 rows to K4, 33 to K5, 49 to K6, 65 above; a producer site issuing AQ
from the largest of its consumers' rows) was built and measured, and is not adopted. Consumers quantising their own rows
do pay later at higher rates (R9700 layer bench, int8 / f16 rows at 17..32 / 33..48 / 49..64 / 65..128 rows: K2-K3.5
x0.87-0.92 / 0.86 / 0.84 / 0.81, K4 x0.95 / 0.86 / 0.84 / 0.80, K4.5 x1.04 / 0.89 / 0.84 / 0.81, K5 x1.01 / 0.94 / 0.86 /
0.84, K6 x1.01 / 0.99 / 0.93 / 0.90, K6.5-K8 x1.02-1.06 / 1.00 / 0.99-1.01 / 0.93), but in serving the producer writes one
form for all its consumers, and e2e the rule is slower than the plain switch at every size (DFlash2 step / switch off at
4 / 8 / 16 sequences, rule against switch: 4.00 x0.96 / 0.92 / 0.89 against x0.92 / 0.90 / 0.89; 5.00 x1.00 / 0.88 / 0.88
against x0.94 / 0.85 / 0.85; 6.00 x1.00 / 0.94 against x0.96 / 0.92). It removes KL cost only where it removes the gain: with
int8 rows on the rates up to K4 alone (the rule's launches of 17..32 rows) the cost is -0.3 % at 5.00 and +0.8 % at 6.00
(both CIs cover 1; with the rates up to K5 +1.4 % [0.997, 1.030] at 5.00 and +0.1 % at 6.00) against +5 % / +15 %, while launches from 49 rows are the plain
switch's bytes. The cost at 5.00 / 6.00
sits in the tensors above K4, which is also where the 8- and 16-sequence gain comes from: choose the switch by the file's
bpw. Patch and data: rad-exl3-mix `experiments/271-oot-perf-pass-3/`, `data/w271/`.

## Fractional K in the decode GEMV

The byte-sum GEMV (mad `a8g128`; in serving the 1-row launches reading the producer's xb rows, and 2 rows by itself at
K <= 2) ran slower at fractional K than the linear mix of its integer neighbours: 5-11 % at 1 row from K1.25 to K2.25 (+3 %
at K2.5), 12-21 % at 4 rows at every fractional K. The decode VALU is the same; the weight loads were not: four b32 loads a tile a k step at
fractional K, two at integer K1 / K2. A lane decodes two runs of four positions 8 positions apart; at integer K the compiler
folds their shared words from `Plan<BITS>`'s lane arithmetic, at fractional K the word indices come from the plan table and it
cannot (a test build where run 1 reuses run 0's offsets ran fractional K at integer speed).

- **`RateFrac` JOIN** (KA 1..3, m 18..62): run 1's window ends at most 32 bits after run 0's, so the two runs touch three words,
  run 1's pair and run 0's first; `madh` takes run 0's second word from run 1's pair (one `v_cndmask` a tile a k step, at use).
  Same words, same bits. `ktqi_plan_tab_test` checks the invariant for every lane (it fails at KA 4, where the runs can be 40
  bits apart).
- **A scheduling fence** (`__builtin_amdgcn_sched_barrier(0)`) after each k step's loads in every fractional GEMV instance:
  without it the scheduler sank the loads toward their use and at 2+ rows the two-stage prefetch drained every k step (JOIN
  alone ran 4 rows 15 % slower; at KA 4..7 the fence alone removes most of the 2..8-row penalty). Integer K keeps its schedule
  (same ISA).

R9700, `bench_twopass --cold`, ms a token over the trunk GEMVs (64 layers, 48 GDN : 16 attention), median of 4 interleaved
rounds; 1 row = producer rows (`a8q`), 2 rows = the GEMV's own rows (`a8`, K <= 2), 4 rows = producer rows through the
`MAD_GEMV_T` pin (not a serving path):

| K | 1 row before -> after | 2 rows | 4 rows (pin) |
|---|---|---|---|
| 1.25 / 1.5 / 1.875 | 17.46 -> 16.64 / 17.63 -> 16.82 / 17.78 -> 16.90 (x0.95) | 22.10 -> 21.93 / 22.17 -> 21.96 / 22.52 -> 22.14 | 34.5 -> 30.7 (x0.89) |
| 2 (integer) | 16.05 / 16.12 | 20.91 / 20.85 | 30.9 / 30.8 |
| 2.125 / 2.25 / 2.5 / 2.75 | 18.14 -> 17.03 / 18.25 -> 17.33 / 19.10 -> 18.35 / 20.01 -> 19.35 (x0.94-0.97) | - | 34.9-35.7 -> 31.2-31.6 |
| 3.25 / 3.5 | 21.97 -> 21.49 / 22.86 -> 22.48 (x0.98) | - | 36.5-36.8 -> 32.2 |
| 4.25 / 4.5 / 5.5 / 6.5 | x0.989 / 0.988 / 0.989 / 0.994 | - | 37.2-45.2 -> 33.0-39.6 (x0.84-0.89) |

Left over at 1 row: ~6 % below K2 against the K1 / K2 mix (three loads and a select against two), within +-2 % from K2.125
up. Outputs byte-identical: `bench_twopass` digests at every rate from K1 to K7.875 (incl. integers) x 9 shapes x 1 / 2 / 4
/ 8 / 16 rows; jc228 KL at 2.00 / 4.00 identical rows (KL reads run prefill / verify batches: radiance needs >= 64 tokens a
chunk on this model); greedy texts identical at 2.00 / 2.50 / 4.00 with DFlash2 off and on.

E2e, batch-1 decode step (server ms a step; R9700 at 210 W, TP1, two interleaved passes, radiance 2.5.0):

| file | DFlash2 off, ctx 0 | ctx 8k | decode tok/s, ctx 0 | DFlash2 on, ctx 0 |
|---|---|---|---|---|
| 2.00 | 21.31 -> 20.54 (x0.964) | 22.51 -> 21.68 (x0.963) | 46.9 -> 48.7 (+3.7 %) | 31.96 -> 32.00 (x1.001) |
| 2.50 | 22.33 -> 21.49 (x0.962) | 23.46 -> 22.59 (x0.963) | 44.8 -> 46.5 (+3.9 %) | 32.76 -> 32.75 (x1.000) |
| 4.00 | 26.76 -> 26.39 (x0.986) | 27.84 -> 27.47 (x0.987) | 37.4 -> 37.9 (+1.4 %) | 36.12 -> 36.10 (x1.000) |

With DFlash2 on the verify launches are 8 rows (nt_pass's decode form, unchanged), so the step does not move.

Tried and dropped: the same JOIN (with or without the fence) in nt_pass's decode form at 3..16 rows (x0.99-1.02: its WMMA
decode does more work a load); selecting run 0's word at load time, or loading the rows before the weights (neither stops the
loads sinking). Not attempted: one b64 load a run (two loads a tile, the integer count) -- a gfx12 raw buffer load with a
negative offset returns 0 for every dword, so the lanes whose window wraps the tile's ring would need 2-3 more selects a run,
in a range (below K2) where the GEMV is VALU-bound. nt_pass's decode form keeps a smaller fractional
penalty at 9..16 rows (DFlash2 verify at 2+ sequences): +2 % at K2.125, +4-5 % at K3.25-3.5, +6-9 % at K4.25-4.5 at 16 rows;
<= 2.5 % at 8 rows. Patch and data: rad-exl3-mix `experiments/286-frac-decode/`.

## Fractional K across the kernels (pass 5)

A survey of every kernel that reads fractional-K weights against the linear mix of its integer neighbours (RX 9070 XT,
`bench_twopass --cold`, the 48 : 16 layer; MoE `test_moe --bench --rate`), then the fixes. Measured in a process's steady
state: the first launches of a process run in another memory state (at 16 rows gate_up K3 156 -> 147 us and K3.25
160 -> 168 us over the first ~100 launches), so every bench row is taken after a warm-up.

| kernel (rows) | fractional penalty before | cause | fix |
|---|---|---|---|
| decode form, 16 rows (DFlash2 at two sequences) | +5-10 % at K3.25-4.75, +5 % K7.5 | nontemporal weight loads | plain loads (below): K3.25 +4.9 -> +0.7 %, K4.25 +8.5 -> +4.5 %, K4.5 +5.8 -> +3.0 % |
| decode form, 2..8 rows | <= 1.7 % above K3; K1.5-2.5 +0.5-2.6 % | (NT) | plain loads below K3.5: x0.97-0.99 |
| GEMV, 1 row (producer rows) | +4.5-6 % below K2, sub-1 +19-28 % vs K1 | open (w286's three loads + a select below K2) | JOIN at sub-1: no gain (below) |
| slab / INT8 VERIFY, 17..128 rows | K5.5 +4 % / +13 %, K6.5 i8 +6 %, K7.5 +3.6 / 7.6 % | INT8 VERIFY's 4-tile form spills at K7 and K5.125-7.875 | open (below) |
| prefill (A8), 512 / 2048 rows | <= 1.6 % | - | - |
| TP2 / TP4 slices | TP2 16 rows +2.4-4.3 % at K3.25-4.5; TP4 <= 2 % but K5.5 / 6.5 +2-4 % at 1-4 rows | as TP1 | as TP1 |
| MoE experts | 64 tokens +4-13 % at K3.25-5.5; 2048 +1-4 % (K5.5 +7 %) | open | open |
| sub-1 rates in nt_pass | K0.5 +12-21 % over K1 itself (fewer bytes, slower) | the salted decode | open |
| rerank, embed | none by construction: one rate-generic code path (run-time m) | - | - |

**Plain loads where NT loses** (`ktqi_plain_loads`, nt_pass's PL flag): the decode form's K loop at K3 and K3.25 is the same
instructions and schedule (24 b32 + 6 b64 loads, 234 VALU, 7 waits a 3-step iteration, occupancy 8); under rocprofv3 the two
take the same cycles. Without the nontemporal hint (`-DKTQR4D_NT=0`) gate_up at 16 rows went K3.25 168.9 -> 155.3 us,
K4.25 206 -> 191, while integer K4 lost (173 -> 181) and fractional K >= 3.5 lost 0.5-2 % at 1..8 and 17..32 rows. So
the loads are plain for fractional K below 3.5 at every row count and, from K3.5, at 9..16 rows (KA 3..4) and past 32 rows.
Same bits (digests below). The whole-layer effect per cell (no-NT / NT where the policy loads plainly, s2):

| K | 4 rows | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| 1.5 | x0.991 | x0.985 | x0.975 | x0.976 | x0.987 | x0.987 |
| 2.25 | x0.982 | x0.975 | x0.964 | x0.970 | x0.974 | x0.984 |
| 2.5 | x0.980 | x0.972 | x0.966 | x0.978 | x0.983 | x0.980 |
| 3.25 | x1.003 | x0.998 | x0.960 | x0.987 | x0.987 | x0.990 |
| 4.25 / 4.5 | NT | NT | x0.963 / 0.974 | NT | x0.988 / 0.987 | x0.986 / 0.980 |

E2e (9070 XT, TP1, radiance 2.5.0, server ms a decode step, two interleaved passes; every load plain at fractional K in
nt_pass, which is the committed policy for these files' rates below K3.5): 2.50 bpw DFlash2 on, one sequence x0.979, two
sequences x0.970; 3.00 bpw DFlash2 off x0.996. Greedy texts identical.

Tried and dropped: JOIN at sub-1 in the byte-sum GEMV (at KA 0 a lane's runs end at most 8 bits apart, so the KA 1..3 JOIN's
invariant holds at m 2..14 too; three loads a tile: K0.25 / K0.5 at 1 row x1.024 / 1.013, 2 rows x1.003 / 0.996); the plan computed in registers instead of the table (`ktqi_plan.h` arithmetic: no change at 16 rows);
the scratch's placement (offsets 0..32 MB: no change); INT8 VERIFY's spilling rates on two tiles a workgroup row
instead of four (no spill, but the weight decoded twice as often: K5.5 at 49 / 128 rows x1.18 / 1.34 slower); plain loads
in the GEMV (fractional K >= 3.5 x1.005-1.009). Open: INT8 VERIFY's four-tile instance at the three-word rates spills
(240 VGPRs, 44-96 B of scratch in the K loop; `amdgpu_waves_per_eu(5, 5)` for those instances removes it, not measured
yet); MoE without NT ran x0.93-0.98 at 2048 tokens and x0.78-0.96 at 1..64 tokens, but `test_moe --bench` re-reads hot
weights, so it wants a cold-weight bench first; the sub-1 decode in nt_pass; integer K3 / K5 MoE at 16 tokens run 20-30 %
slower than K2 / K4. Data and scripts: rad-exl3-mix `experiments/291-frac-allk/`.

## Two R9700s (TP2)

Qwen3.8-27B EXL3-V3 (host-embed files) at TP2 on two R9700s at the 210 W cap (box2: PCIe 4.0 x16 upstream links, the two cards
on different root complexes of an EPYC 7443, peer to peer, chained launches on), radiance 2.5.0. Before this pass TP2's step was
x0.65-0.71 of TP1's at batch 1 and 4 (2.00 batch 1: 20.16 -> 14.32 ms), prefill tok/s x1.60-1.70.

After this pass (`b6048be` vs `d7ae507`; bench61 rows, medians of 3 timed runs, mean of two interleaved passes; step = server ms a
decode step, prefill tok/s = prompt / ttft):

| file | TP | DFlash2 | step b1 ms | b1 tok/s | step b4 ms | b4 aggregate tok/s | prefill 2k / 8k tok/s |
|---|---|---|---|---|---|---|---|
| 2.00 | 2 | off | 14.21 -> 12.73 (x0.896) | 70.4 -> 78.5 | 18.82 -> 17.37 (x0.923) | 209 -> 226 | 4242 / 4174 -> 4201 / 4164 |
| 2.00 | 2 | on | 22.02 -> 20.01 (x0.909) | (acceptance-bound) | 28.54 -> 27.06 (x0.948) | | |
| 2.50 | 2 | off | 14.91 -> 13.31 (x0.893) | 67.0 -> 75.1 | 19.31 -> 17.72 (x0.918) | 203 -> 222 | 4199 / 4122 -> 4202 / 4122 |
| 2.50 | 2 | on | 22.48 -> 20.25 (x0.901) | | 28.70 -> 27.11 (x0.945) | | |
| 4.00 | 2 | off | 17.18 -> 16.08 (x0.936) | 58.2 -> 62.2 | 20.47 -> 18.58 (x0.908) | 192 -> 211 | 4157 / 4111 -> 4159 / 4112 |
| 4.00 | 2 | on | 23.93 -> 21.51 (x0.899) | | 31.13 -> 28.84 (x0.926) | | |
| 2.00 | 1 | off | 20.40 -> 19.87 (x0.974) | 49.0 -> 50.3 | 28.73 -> 28.27 (x0.984) | 136 -> 139 | 2573 / 2464 -> 2561 / 2457 |
| 2.00 | 1 | on | 31.91 -> 31.27 (x0.980) | | 41.78 -> 40.66 (x0.973) | | |
| 4.00 | 1 | off | 26.46 -> 26.07 (x0.985) | 37.8 -> 38.3 | 31.42 -> 31.14 (x0.991) | 125 -> 126 | 2545 / 2446 -> 2529 / 2446 |
| 4.00 | 1 | on | 36.20 -> 35.67 (x0.985) | | 45.08 -> 44.89 (x0.996) | | |

TP2 / TP1 step at 2.00, batch 1 / 4: x0.696 / 0.655 -> x0.641 / 0.614 (DFlash2 off), x0.690 / 0.683 -> x0.640 / 0.666 (on); at 4.00
x0.649 / 0.652 -> x0.617 / 0.597. Prefill moves within its run-to-run spread (+-1 %): nothing here touches the A8 path.

Where a TP2 step went (profile-ops, 2.00; rank 0 and rank 1 alike -- one rate a tensor and even splits give every rank the same
bytes): at batch-1 decode the GEMVs (ktqi_dense 9.7 ms of a profiled step, TP1 16.5), the weight reads beside the collectives
(153 a step), 128 all-reduces of a 10 KB row (~16 us each, latency), the replicated norm + quant sites (actq, not halved); at a
2048-row prefill chunk the all-reduce is ~120 of ~490 ms (21 MB a reduction at ~23 GB/s). After the pass a profiled TP2 batch-1
step is the GEMVs 69 %, the all-reduces 12 % (128 of ~16 us), the replicated norm + quant sites 12 %.

The changes, each measured on its own (TP2, 2.00, step time):

| change | DFlash2 off b1 / b4 | DFlash2 on b1 / b4 | numerics |
|---|---|---|---|
| no weight reads beside the collectives in the dense build (trunk, GDN out projection, drafter) | 14.31 -> 13.01 / 18.81 -> 17.43 ms | 21.77 -> 19.76 / 28.43 -> 26.90 ms | exact |
| decode K split: at least six 128-blocks a slice (first form, every shape; measured with the reads still on) | x0.966 / x0.964 | x0.950 / ~1 | rounding-level |
| all-reduce + add + next norm as one `ar_rmsnorm` where the AQ site does not take the rows | x1.000 / x0.991 | x0.988 / x0.978 | exact |

- **The weight reads beside the collectives** (radiance's `prefetch_beside`, 12 MB of the next GEMM's weight beside each decode
  all-reduce, the delta net's out projection's 8 MB beside its recurrent update, the drafter's beside its own) cost the trunk's
  GEMVs time and bought none back: by bytes, 0 / 1 / 4 / 12 / 24 MB beside each all-reduce gave 13.37 / 13.36 / 13.56 / 14.31 / 14.35
  ms (so the reads, not the second lane, cost); the out projection's read +0.36 ms at TP2 and +0.43 at TP1 (20.37 -> 19.94 ms, the
  one read declared at one rank); the drafter's +0.12 ms at DFlash2 b1. The dense build declares none (`weight-prefetch: off`
  gave the same step). The trunk's decode GEMVs load their weights nontemporally (`KTQR4D_NT`), which may be why a line read ahead
  does not help them; the routed build keeps its reads (not measured).
- **K split:** at TP2's rank extents most trunk shapes are narrow in K (out / o 3072) or N (z 3072, qkv 5120, qg 6144), and the rule's
  ~512 workgroups gave 11-20 slices of 2-4 blocks; slices of at least six blocks are 5-8 % faster on those (bench_twopass --cold,
  K2 / K4, 1 and 8 rows; ms a token over the trunk GEMVs: TP2 x0.979 / 0.972 at K2, x0.985 / 0.967 at K4; TP1 x0.995 / 0.978,
  x0.999 / 0.998). attn_k / v (N 512 / 1024) want the slices (x1.03-1.14 slower with six) and keep two. The partial sums add in
  another grouping, so the decode rows move by rounding: radiance cannot read a KL there (it needs 64-row chunks on this model), so
  the 1-row steps' own top-20 distributions were compared over 150 prompts x 24 tokens (`lp293.py`, up to the first differing
  token): against the old rule KL median 4.6e-5, p90 4.7e-4, p99 1.9e-3 (TP2, 3119 positions; TP1 alike), below what TP2 itself
  does to TP1's (1.1e-4 / 1.0e-3 / 6.6e-3); the other changes are bit-equal there. test_ks holds the split to the unsplit form.
  jc228 KL of the whole pass, which reaches the rule only in a read's short chunk tails: TP2 2.00 0.094530 -> 0.094530 (+0.0002 %),
  TP1 0.094569 -> 0.094570 (+0.0008 %), identical rows 0.9999 both.
- **ar_rmsnorm:** libr4d's fused all-reduce + residual add + RMS norm (byte-identical to the three) takes the block before's
  reduction at 2..16 rows (DFlash2's verify, small batches) and at the final norm; the 1-row band keeps the AQ site's fused norm +
  quant (xb) and the A8 rows theirs, each after a separate all-reduce. jc228 KL rows identical at 2.00 and 4.00, greedy texts
  identical (2.00 / 4.00, DFlash2 on / off).
- TP2 vs TP1, jc228 (scored rows, paired per document): 2.00 -0.04 % [0.994, 1.005]; 4.00 -1.05 % [0.978, 0.999], -0.19 % [0.994,
  1.002] without the top 3 documents.

Tried and dropped at TP2: a pipelined prefill (each per-row op -- AQ sites, projections -- in two row pieces, each piece's
all-reduce on lane 1 beside the next piece's projections; the delta net's and the attention's cores whole; bit-exact by
construction): x0.98 prefill tok/s (2.00 / 4.00, 2k / 8k), x0.96 with the plain all-reduce instead of the `overlap` 1 form. With
an all-reduce running beside them on lane 1 the GEMMs ran 22 % slower and the AQ sites 2.3x per row. Patch and data: rad-exl3-mix
`experiments/293-tp2-perf/`.

## General pass (pass 5c): where a step goes on the R9700

w291's and w293's branches merged (digests and jc228 KL at TP1 / TP2 identical to w293's final), then a step profile at 2.00 / 2.50 / 4.00,
TP1 / TP2, batch 1 / 4, DFlash2 off / on and an 8k prefill: radiance's per-op profiler (`profile-ops`; a sync an op, so small ops read long;
rocprofv3 cannot trace the server: traced from launch the load fails, attached after load the first decode step fails), kernel-only times from
`bench_twopass` under rocprofv3. Share of the profiled step (rank 0, %):

| file, TP | unit | trunk ktqi_dense | head | ktqi_actq | all-reduce | delta net | attention | DFlash2 drafter | other | idle before launches |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.00, 1 | decode b1 | 73.8 | 2.9 | 8.1 | - | 3.3 | 1.7 | - | 0.5 | 9.6 |
| 2.00, 1 | b4 | 74.3 | 2.9 | - | - | 7.6 | 1.9 | - | 6.1 | 7.3 |
| 2.00, 1 | DFlash2 b1 | 63.8 | 2.5 | - | - | 5.3 | 2.3 | 11.4 | 6.3 | 8.4 |
| 2.00, 1 | prefill 8k | 80.4 | - | 7.4 | - | 4.7 | 6.2 | - | 0.9 | 0.4 |
| 2.00, 2 | decode b1 | 55.3 | 3.5 | 10.1 | 10.5 | 3.2 | 1.9 | - | 0.6 | 14.8 |
| 2.00, 2 | b4 | 62.3 | 3.8 | - | 11.8 | 6.4 | 2.2 | - | 2.6 | 10.9 |
| 2.00, 2 | prefill 8k | 57.7 | - | 7.8 | 25.0 | 3.5 | 4.6 | - | 0.7 | 0.8 |
| 4.00, 1 | decode b1 | 79.1 | 3.2 | 6.1 | - | 2.5 | 1.3 | - | 0.4 | 7.4 |
| 4.00, 2 | decode b1 | 62.0 | 4.2 | 8.0 | 9.3 | 2.5 | 1.5 | - | 0.5 | 12.0 |

- **The 1-row GEMV** reaches 35-65 % of the 644.6 GB/s weight roofline at 2.00 (gate_up 418 GB/s, down 345, gdn_qkv 319, gdn_z 260, the
  5120 x 6144 outputs 225) and 57-87 % at 4.00. Kernel-only, gdn_z (6144 x 5120, K2) runs 21.7 us (362 GB/s) in 288 workgroups: too few weight
  bytes in flight for the memory latency. A launch alone adds ~9 us, back to back ~3-5 us (attn_k / v 17.0 -> 12.3 us in bursts of 16).
- **ktqi_actq**: 8 % of a 1-row step (10-11 us a site), 7.4 % of prefill at 54-65 % of the bandwidth roofline (the rmsnorm site keeps
  rmsnorm_body's summation order, so its loads stay as they are).
- **Prefill A8 GEMM** 151-161 int8 TOPS in a TP1 chunk, 174-181 in TP2's slices; alone, full and half N run 184-192: a TP1 prefill holds the
  card at the 210 W cap at sclk ~1.87 GHz (TP2 ~2.2-2.3 GHz), so it is power-bound.
- **TP2**: the head is computed whole on both ranks (3.5-4.4 % of a step); the all-reduce is 10-12 % of decode (latency) and 25 % of prefill.
- The idle time before launches (7-15 %), the delta net's recurrent update (3-9 %), the drafter and the 2..16-row norms are radiance core's.

Changes (each with digests identical to its base; R9700, `bench_twopass --cold`, steady state, two interleaved rounds):

| change | effect |
|---|---|
| w291's plain loads at fractional K (`5f19a8b`), measured on the R9700 | decode form 16 rows K3.25 x0.959, K3.5 x0.969, K4.25 x0.954, K4.5 x0.970; K1.5-2.5 at 4..32 rows x0.98-0.99. E2e TP1 DFlash2 on: 4.00 two sequences x0.960, one x0.999; 2.00 / 2.50 x0.996-0.999. The slab at 33..64 rows K6.5 / K7.5 is x1.02-1.03 slower plain here (x0.94-0.99 at 65..128): left as is |
| INT8 VERIFY: five waves for the four-tile instance at the three-word rates (`d697066`, the spill) | 49..64 rows x0.89-0.90 at K5.125 / 5.5, x0.94-0.97 at K6.5-7.875; 128 rows x0.90-0.98 (K7 x1.015); 96 rows unchanged |
| MoE int8 tile: plain weight loads (`ad171aa`) | cold experts (`test_moe --bench --cold 32`): gate_up + down x0.88-0.97 at 64 tokens and x0.94-0.99 at 2048 (K4: x1.01 / x0.97-0.99); integer K at 16 tokens x1.00-1.02. Gemma-4-26B-A4B TP1 prefill 2k / 8k +3.3 / +3.1 %, decode x0.998. With hot experts the f16 / dot forms also looked faster without NT at 1..4 tokens (x0.89-0.96); cold they do not move (x0.97-1.015), so they keep NT |
| byte-sum GEMV: four load stages at the two-word fractional rates (`0de0d0d`, `KTQI_MAD_PF_FRAC`) | 1 row x0.96-0.99 at K0.5-4.75 (K2.5 x0.961, K2.25 x0.971, K1.5 x0.968, K3.25 x0.972), the same in bursts of 16; the 2-row GEMV at K <= 2 x0.97-0.99. Integer K3 / K5 / K6 lost at four (x1.04-1.18) and K5.5+ (x0.99-1.02, x1.08 at 2 rows): they keep two |

E2e, this pass's tree against w293's final (`b6048be`), TP1, server ms a decode step (prefill: tok/s), two interleaved passes:

| file | decode b1 | b4 | DFlash2 b1 | DFlash2 b2 | DFlash2 b4 | prefill 2k / 8k tok/s |
|---|---|---|---|---|---|---|
| 2.00 | 19.91 -> 19.74 (x0.992) | x1.007 | x0.998 | x1.002 | x0.976 | x0.993 / 0.993 |
| 2.50 | 20.90 -> 20.57 (x0.984) | x1.005 | x0.996 | x1.003 | x0.994 | x1.001 / 1.004 |
| 4.00 | 26.13 -> 25.87 (x0.990) | x1.003 | x0.998 | x0.959 | x0.991 | x0.995 / 0.990 |
| 2.00, TP2 | 12.79 -> 12.56 (x0.982) | x1.006 | - | - | - | x1.001 / 0.998 |

Greedy texts identical (the three files, DFlash2 off and on; TP2 2.00). Batch 4 without DFlash2 reads x1.003-1.007 in every pass (the 2..8-row decode
form: w291's plain loads below K3.5; alone the kernel is faster plain, x0.98-0.99). NT kept at 2..8 rows (`pl9`) gave batch 4 x0.997-0.998
(2.00 / 2.50, two passes) while the 8-row DFlash2 verify gained x0.996-0.997 from plain loads: a wash, left as w291 set it. Prefill moves
within its +-1 % spread.

The routed build's weight reads beside the collectives (Gemma-4-26B-A4B m475, TP2, `weight-prefetch: off` against on, two passes): decode
step 6.50 -> 6.01 ms (x0.926), batch 4 x0.915, prefill 2k x0.998 / 8k x1.011 tok/s -- the same story as the dense build's (w293); gemma4_ktq and
qwen35moe_ktq still declare them (a plugin change for keptn's routed builds; not made here).

Not done (proposals): FV-A3, the last layer on every prefill row (~1.5 % of a serving prefill: layer 63's q half, attention, o, MLP and two
AQ sites run for rows whose logits nobody reads; needs a mid-layer gather in qwen35_ktq); sharding the TP2 head (~0.3 ms a TP2 step);
fusing AQ sites into GEMV / GEMM epilogues (an ABI change); HIP graphs (core); TP4 (no four cards free).
Patch and data: rad-exl3-mix `experiments/292-general-perf/`.

## Pass 6 (w295): what the small launches cost; the TP2 head split over the ranks

Qwen3.8-27B EXL3-V3 (host-embed files), R9700s at the 210 W cap (box2), radiance 2.5.0, server ms a decode step, interleaved pairs.

**Where a 1-row step's time is not.** Two timing builds (outputs garbage, time only; rad-exl3-mix `experiments/295-perf6/patches/`):
- *The host is not on the critical path:* a busy-wait of 1 / 3 / 10 us on the host in every ktqi_dense / ktqi_actq launch function
  (~550 a step, up to +5.5 ms of host time a step) moved the TP1 2.00 step by -0.2..+0.3 ms (noise). The engine queues far enough
  ahead; host-side launch cost (parameter parsing, hipLaunchKernel) is hidden, and profile-ops' "idle wait before launches" (7-15 %) is
  its per-op sync, not idle time of a serving step. Only kernel time and the GPU's gap between kernels count.
- *The 1-row AQ sites:* skipping every rmsnorm site (111 a step: the norm + residual add + 2-3 planes before each trunk input group)
  saved 0.86-1.22 ms of a 19.3 ms step (~8-10 us a site); skipping the 56 silu_mul sites saved nothing measurable (+0.10 / -0.08 ms);
  skipping the 128-row ssm_ab GEMV or attn k / v did not save time (inconclusive: the garbage they leave changes other work). Kernel
  times (`test_aq --bench`, rocprofv3, 1 row, K 5120): rmsnorm + res, 3 planes 5.63 us, 2 planes 5.26; silu_mul (K 17408) 2.29;
  an empty launch 0.9 (back to back 2.5 us a launch). At 2048 rows the sites run at 78-94 % of the 644.6 GB/s roofline alone
  (rmsnorm + res 3 planes 190 us = 503 GB/s, 2 planes 604 GB/s, silu_mul 544 GB/s): the prefill profile's slower sites are the
  power-capped chunk, not the kernels.

**The rmsnorm site, decode band: a wave a (block, plane)** (`f8ca103`). Up to 8 rows each wave takes one (128-block, consumer plane)
instead of a block's every plane in turn (15 workgroups a row for 3 planes; plane 0's task writes xo / h; one workgroup a row with res
keeps the old form, which writes xo block by block). Same bytes (test_aq: res / split / one-workgroup, 1 / 3 / 8 rows, int8 and xb,
against libgeneric's add_rmsnorm + actq). Kernel at 1 row: res + 3 planes 5.63 -> 4.99 us, res + 2 planes 5.26 -> 4.99, 3 planes
without res 4.33 -> 3.66. E2e it is below the resolution (~0.05 ms expected): TP1 batch 1 DFlash2 off 2.00 / 2.50 / 4.00 x1.000 /
1.001 / 0.999, TP2 2.00 / 4.00 x1.002 / 0.998 (4 / 2 interleaved pairs); greedy texts identical. Tried and dropped: keeping the row
(x + res) in LDS from the sum of squares on, for the blocks and the residual's late write (same bytes, but res + 3 planes 4.99 ->
7.86 us).

**TP2+: the replicated R16 head split over the ranks** (`6d28b8e`). The release heads are R16, so at world > 1 the head served whole
on every rank. R16 stores vocabulary row ((s >> 4) & 7) V / 8 + (s >> 7) 16 + (s & 15) at stored row s, so a span of whole 128-row
column blocks [r V / w, (r + 1) V / w) is an R16 weight of V / w rows of its own: one run of V / 8 / w vocabulary rows in each eighth.
`ktqi_dense` takes such a span (KTQI_IFACE_VERSION 9: params `row0`, `rec_rows`; the record and svh operands stay the whole weight's,
the launch reads from tile row0 / 16 at the whole weight's tile stride; decode band only, <= 16 rows), and qwen35_ktq, at world > 1
with a replicated R16 head and up to 16 output rows, has rank r compute its span and a row-interleaved `all_gather` (f32, row =
V / 8 / w) lay the spans out as the whole-vocab logits on every rank. The same column blocks and sums, so the same logits: TP2
decode-band top-20 logprobs bit-equal at 3600 positions (lp293: 150 prompts x 24 tokens, prefill and decode rows), greedy texts
identical (DFlash2 off / on), bench_twopass digests of every unsplit launch identical (2064 cells), jc228 KL TP2 2.00 rows identical
(1.0000; a read's chunk tails of <= 16 rows take the split). TP2 on two R9700s, two
interleaved pairs:

| file | decode b1, DFlash2 off | batch 4 | DFlash2 on, b1 | DFlash2 on, b2 |
|---|---|---|---|---|
| 2.00 | 12.49 -> 12.13 ms (x0.971; 80.1 -> 82.4 tok/s) | 17.49 -> 17.07 (x0.976) | 20.04 -> 19.66 (x0.981) | 21.75 -> 21.29 (x0.979) |
| 4.00 | 16.00 -> 15.53 (x0.970) | 18.65 -> 18.15 (x0.973) | - | - |

TP1 is untouched (world 1 declares nothing new); TP4 not measured (no four cards free).

**Decode K split, narrow shapes: four blocks a slice -- committed (`29c49db`), measured e2e, reverted (`4bf21f4`).** Below 16 column
blocks (attn_k / v, ssm_ab) the rule gives two blocks a slice (20 slices at K 5120). A forced sweep (`bench_twopass --ksplit N`, a8q 1
row and a8 2..16 rows, K2 / K2.25 / K4, 3 rounds) has 1024 x 5120 (TP1 attn_k / v) fastest at 8-10 slices at every rate and row count
(x0.93-0.96 at 1..12 rows, x0.98-0.99 at 16), 512 x 5120 (TP2's slice) x0.96-0.99 to 12 rows but x1.02-1.04 at 16, 128 x 5120 even to
12 rows and x1.03-1.06 at 16. Rounding-level (jc228 KL TP1 2.00 -0.0002 %, rows 0.9999 identical; the 1-row distributions against the
old rule KL median 4.1e-5 / p90 4.5e-4 / p99 1.7e-3, below TP2 against TP1's 9.5e-5 / 1.1e-3 / 5.6e-3). But e2e it does not pay: TP1
DFlash2 on b1 x0.997 (4 pairs) and x1.004 (2 more, with 13..16 rows of the narrowest shapes back at two blocks), b2 x1.001-1.006, TP2
DFlash2 on b1 / b2 x1.003 / 1.013, DFlash2 off x0.998-1.000 -- so it was reverted (exact commits only on the branch).
The wide shapes' rule stays: forced values beat it in single cells only (down K4 at 4 slices x0.96, ssm_out K2 at 8 x0.97, gdn_z
K2.25 / K4 at 4 x0.97), none at every rate. Tried and dropped: one column tile a wave in the byte-sum GEMV (`KTQI_MAD_NPW` 1: 1 row
x0.98-1.08 by rate, K3 x1.08; 2 rows x1.02-1.15; other sums).

**This pass's tree against `ed1935f`** (head split + AQ planes; the K split was in this run and is reverted since -- it moved TP1 by
x0.997-1.006), R9700, two interleaved passes, server ms a decode step / prefill tok/s:

| file | TP | decode b1 | batch 4 | DFlash2 b1 | DFlash2 b2 | prefill 2k |
|---|---|---|---|---|---|---|
| 2.00 | 1 | 19.86 -> 19.86 (x1.000) | x0.997 | x0.999 | x1.006 | x0.989 (ttft quantised) |
| 4.00 | 1 | 25.71 -> 25.69 (x0.999) | x0.999 | - | - | x0.999 |
| 2.00 | 2 | 12.56 -> 12.15 (x0.967) | x0.974 | x0.973 | x0.985 | x1.000 |
| 4.00 | 2 | 16.02 -> 15.49 (x0.967) | x0.971 | - | - | x1.000 |

## Pass 6b (w296): the last layer on a step's output rows (FV-A3); the head split on radiance 2.6.0

Qwen3.8-27B EXL3-V3 (host-embed files), R9700s at the 210 W cap (box2, cards 2-3), stock radiance v2.6.0, this branch rebased onto
PR #150 (`afe284d`). Server ms a decode step / prefill tok/s, interleaved pairs.

**The head split on 2.6.0** (w295's `6d28b8e` replayed, `423e238` against `afe284d`): TP2 2.00 decode b1 x0.971, batch 4 x0.977,
DFlash2 b1 / b2 x0.979 / 0.989, 4.00 b1 / b4 x0.967 / 0.974 (two pairs; prefill x1.000), TP2 top-20 logprobs bit-equal at all 3600
lp293 positions, greedy texts identical: as on 2.5.0.

**FV-A3: the last layer runs past its K / V on the output rows only** (qwen35_ktq, dense build). A prefill step computes layer 63
(full attention) for every row, though only its K / V are needed for rows whose logits nobody reads:
- a step without output rows (every chunk of a long prompt but its last) now stores layer 63's K / V and stops: no q projection,
  attention, o, feed-forward, final norm or head (`AttnGatedKTQ::store_kv`, which now takes the previous block's pending add /
  all-reduce). At the fused qk_kv rows (<= 64) the whole layer runs as before (store_kv takes the unfused rotary path).
- a step with fewer output rows than rows (the prompt's last chunk; a mixed step) computes every row's K / V and attention, then moves
  the output rows of the residual and of the gated attention to the front of their buffers (`gather_rows` by the batch's out_ids into
  two small buffers, `cast` back) and runs o, the feed-forward and the final norm on those rows; the head reads a copy of them.
  `AttnGatedKTQ::step` is split into `step_front` / `step_back` for it (the same issues). Every issue past the move names its rows:
  `RAD_ISSUE` takes the step's band (n_tok), which is out of an op declared for the output rows' range.
- Off with an MTP or DFlash1 drafter (both read the trunk's final rows), a tapped (DFlash2 taps 5 / 19 / 33 / 47 / 61 here) or
  steered last layer. The routed build (qwen35moe_ktq) is unchanged.

Numerics: every K / V byte is the same, so every decode row is; the output rows run o / MLP in the decode band instead of the
prefill GEMM, so the prompt's first sampled distribution moves by rounding. lp293 (150 prompts x 24 tokens, TP1 2.00): position 0
top-20 KL mean 3.9e-5, median 3.2e-5, p99 1.8e-4, max 2.2e-4 (TP1 against TP2 at the same positions: mean 3.1e-3); the 3450 decode
positions bit-equal and every greedy token identical, at 2048-row chunks and at 128 (a 218-token prompt as 128 + 90 rows: the
store_kv path, then the output-row path). KL reads are not touched (every row an output row).

E2e, TP1 (one R9700) unless noted, DFlash2 off, prefill tok/s (bench61: a fresh 8k / 32k prompt, median of 5) and the batch-1 decode step, `423e238`
-> FV-A3, interleaved pairs (`fv / h6` > 1 = faster prefill):

| file | prefill 8k | prefill 32k | decode b1 |
|---|---|---|---|
| 2.00 (6 pairs) | 2414 -> 2458 tok/s, **x1.018** [1.012, 1.021] | 2134 -> 2185, **x1.024** [1.020, 1.030] | 19.86 -> 19.84 ms, x0.999 |
| 4.00 (1 pair) | 2417 -> 2432, x1.006 | 2132 -> 2176, x1.020 | 25.68 -> 25.69, x1.000 |
| 2.00, DFlash2 on (1 pair; its taps are layers 5 / 19 / 33 / 47 / 61) | 2416 -> 2446, x1.012 | - | 31.46 -> 31.47 (batch 2 34.31 -> 34.11) |
| 2.00, TP2 (two R9700s, 2 pairs) | 4183 -> 4229, **x1.011** [1.011, 1.011] | 3777 -> 3847, **x1.019** [1.018, 1.020] | 12.16 -> 12.18, x1.002 |

As expected from the step profile (layer 63's q projection, attention, o, MLP and two AQ sites are ~1.7 % of a 2048-row chunk, and the
attention's share grows with the context): 8k is four chunks, three without output rows. Decode is untouched (every row an output row).
Pairs of the same tree (an A/A queue that ran with the change off by mistake, 3 runs a row) read x0.997-1.015 at 8k and x1.003 /
1.012 / 1.014 / 1.061 at 32k: five of the six TP1 8k pairs above (x1.018-1.021; the sixth x1.012) are outside that spread, the 32k
ones (x1.020-1.030) against three of its four. TP2 gains less (not analysed).

## Routed experts (MoE)

The int8 prefill form of `moe_ktq_gate_up` takes 4 tiles (64 rows) a unit instead of 2 once a pass routes 32 rows to an
expert on average: a unit decodes the expert's weight once for all its tiles. Same bits (`test_moe` W). R9700:
`test_moe --bench` gate_up at 2048 tokens x0.77-0.85 (Gemma-4-26B-A4B, Hy4-flash expert-parallel, Ling shapes), x0.87-0.93
(Qwen3.5-MoE, width-sharded Hy4); e2e Gemma-4-26B-A4B prefill 8k +6 %, 32k +5 %; decode unchanged.
The int8 prefill tile is double-buffered: the next 128-K block's activation rows are loaded under the current block's decode
and WMMAs and stored into a second LDS tile, one barrier a block instead of two; the code words are loaded two k-steps ahead
across column tiles and blocks; the epilogue's svh is read once a unit. Same bits (`test_moe` B, W). R9700 `test_moe --bench`
at 2048 tokens: gate_up x0.93-0.95, down x0.96-1.00; e2e Gemma-4-26B-A4B prefill 8k +2 %, 32k +1.6 %; decode unchanged.
Parts of the tile compiled out (R9700, Gemma shapes, 2048 tokens): the weight decode is 30-33 % of gate_up and 42-47 % of
down, the WMMAs 10 % / 17-20 %, the epilogue 10 % / 25-30 %. A decode-once int8 plane an expert (the dense A8 path's scheme)
ran x1.10-1.13 slower at ~128 rows an expert (the plane is more bytes than the codes it replaces) and x0.91-0.95 at ~256:
it would pay only for experts a pass routes 250+ rows to. Open: the cross-tile code prefetch in the decode forms -- at 8-16
tokens it ran x0.80-0.86 at K3 and x0.92-0.96 at K5 but x1.01-1.02 at K4 (9070 XT), so it wants a per-rate choice.
Where a Gemma-4-26B-A4B step goes (m475, TP1): decode b1 is launch-bound (~780 launches a 12 ms step; the experts' gate_up +
down 2.3 ms); a 2048-token prefill chunk is experts' gate_up 32 %, attention 24 %, the dense trunk 22 %, experts' down 10 %.

## Tried and dropped
Exact fold in the A8 prefill GEMM (7-10 % slower, no quality gain), int8 at 2..16 rows (not faster), K-split retune for the
int8 kernel, b128 row loads, the 3-tile form at 25..32 rows, dual accumulator chains in the f16 decode form, zero-padding
missing rows. Patches and data: [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix) (`v3/bench/w256/`, `data/w256/`).
Pass 2 (R9700): the slab form at 65..128 rows as one workgroup row of 8 tiles (same bits; x0.90-0.95 at 72-80 rows but
x1.09-1.18 slower at 128: twice the LDS fragment loads a WMMA); the fused A8 GEMM's decode hook fetching code words a
supertile ahead, as IQR-V4's does (x1.00); 8-tile units for the MoE int8 forms (spills, slower); (5,5) waves per EU for the
fused A8 GEMM (below).

The fused A8 GEMM (`ktqi_a8_gemmd_kernel`) at `amdgpu_waves_per_eu(6, 6)` without spills against (5,5), R9700 at the 210 W
cap, same bits (every `bench_twopass` digest equal):

| | (5,5) | (6,6) |
|---|---|---|
| compiler resource usage, 11 instances (`-Rpass-analysis=kernel-resource-usage`) | 247 VGPRs, 0 spills, occupancy 5 | 238 VGPRs, 0 VGPR / SGPR spills, 0 B scratch, occupancy 6 |
| `bench_twopass --modes a8 --cold`, layer mean, (6,6) / (5,5) at 129 / 256 / 512 / 1024 / 2048 / 4096 rows | | K2 x0.940 / 0.941 / 0.933 / 0.926 / 0.939 / 0.953, K4 x0.976 / 0.976 / 0.936 / 0.930 / 0.940 / 0.948, K6 x0.950 / 0.955 / 0.948 / 0.936 / 0.941 / 0.952 |
| e2e prefill tok/s at 2k / 8k / 32k, TP1, DFlash2 off, two interleaved passes, 2.00 | 2467 / 2386 / 2112 | 2536 / 2446 / 2144 (+2.8 / +2.5 / +1.5 %) |
| same, 6.00 | 2415 / 2343 / 2082 | 2455 / 2374 / 2102 (+1.7 / +1.3 / +1.0 %) |

## Open
- FV-A3 for the routed build (qwen35moe_ktq) and for the output-row chunk's q projection / attention (a prompt's last chunk still
  computes them over every row: ~0.15 % of an 8k prefill, more of a one-chunk prompt).
- rerank: full head + gather beats the per-candidate kernel above ~20 rows (~1-1.5 % of a DFlash2 b8 step) but breaks the
  bit-exact host reference.
- the prep launch before 2..16-row launches (2-4 % of those steps) needs a new producer form in `ktqi_abi.h` (ABI change).
- TP4 dense sweeps (incl. the head split) and a separate `ktqi_moe` benchmark report remain open (R9700 TP1/TP2 across 2.00 to 6.00 bpw up to 128k context are measured in the R9700 section above).
- TP2: 4.00-6.00 bpw past the K-split rows above, contexts past 14k, the routed build's weight reads beside its collectives (kept;
  the dense build's cost time on R9700s): to measure. TP2's prefill all-reduce (~a fifth of a 2048-row chunk) has nothing beside it.
