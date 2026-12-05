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
- rerank: full head + gather beats the per-candidate kernel above ~20 rows (~1-1.5 % of a DFlash2 b8 step) but breaks the
  bit-exact host reference.
- the prep launch before 2..16-row launches (2-4 % of those steps) needs a new producer form in `ktqi_abi.h` (ABI change).
- TP4 dense sweeps and a separate `ktqi_moe` benchmark report remain open (R9700 TP1/TP2 across 2.00 to 6.00 bpw up to 128k context are measured in the R9700 section above).
