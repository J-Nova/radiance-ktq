# exl3i performance notes and tuning

What the `hero/performance-optimizations` branch changed, which path a launch takes, the measured speed / quality, and the
one tuning switch. Numbers: Qwen3.8-27B EXL3-V3 (host-embed files), one RX 9070 XT (gfx1201, 16 GB), radiance 2.4.1,
medians of two interleaved passes; ratios vs keptn's `main` (6e3f284). R9700, TP2 / TP4 and 4.00+ bpw are not measured yet.

## Which kernel a launch uses (mad `a8g128`, by the launch's rows)

| rows | path | typical caller |
|---|---|---|
| 1..16 | decode form (f16 rows) | batch-1..16 decode, DFlash2 verify at 1..2 sequences |
| 17..128 | staged-slab form, K-split (f16 rows; one workgroup row to 64 rows, two above; 2 / 3 tiles a row at 17..48) | DFlash2 verify at 3+ sequences, short prompts |
| 129+ | A8 path (int8 activations, fused two-pass GEMM) | prefill (was 512+ on main) |

`EXL3I_INT8_VERIFY=1` moves the 17..128-row launches onto int8 rows (below). Nothing else is configurable.

## Speed (V3 2.00 unless noted; step time ratio, lower = faster)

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

## Quality

Measured as whole-model KL vs bf16 on 642 documents (737,597 scored positions), paired per document, vs `main`:
- **prefill (A8, 129+ rows) and 65..128-row verify:** equivalent / rounding-level (<= 0.1 %).
- **17..64-row verify:** +0.18 % (2.00) / +0.23 % (3.00) pooled. Almost all of it is one erratic document per size: without
  the top 3 documents +0.05 % / -0.07 %, and `main` itself moves +0.10 % between verify heights. Accepted as is.
- Regression probes (image prompt, 8k / 14k needle, DFlash2 fixed probe, greedy decode) pass; greedy texts diverge only at
  near-ties (top-2 logprob gap <= 0.09), as `main` does between DFlash2 on and off.

## `EXL3I_INT8_VERIFY` (opt-in, default off)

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
missing rows. Patches and data: rad-exl3-mix `v3/bench/w256/`, `data/w256/`.

## Open
- rerank: full head + gather beats the per-candidate kernel above ~20 rows (~1-1.5 % of a DFlash2 b8 step) but breaks the
  bit-exact host reference.
- the prep launch before 2..16-row launches (2-4 % of those steps) needs a new producer form in `exl3i_abi.h` (ABI change).
- R9700 / TP2 / TP4 / 4.00-6.00 bpw / contexts past 14k / the MoE path: to measure.
