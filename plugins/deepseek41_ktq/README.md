# `deepseek41_ktq`

Out-of-tree DeepSeek-V4.1-Flash KTQ architecture plugin (`deepseek41_ktq.so`) for Radiance v2.11.0 (ABI 52).

Claims `("deepseek41", "ktq")` and legacy `("deepseek41", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS` so stock `deepseek41.so` is never shadowed under `RADIANCE_HOME=/plugins:/opt/radiance/share/radiance`.

## Highlights

- **KTQ 4-class `_mod4` ETP (`RADIANCE_DS41_ETP=1`)**: wires DeepSeek-V4.1-Flash's 512 routed experts (`ff_exp = 512` at TP8) through `MoeQKTQ` / `KtqiMoeBank` using `moe_ktq_gate_up_mod4` / `moe_ktq_down_mod4` across 4 expert classes (`e % 4`), avoiding the 2-class rounding imbalance at TP8.
- **Mixed GGUF, MXFP4, and KTQ containers**: ships minimal MIT-attributed GGML plane recognition (`RAD_ARCH_HAVE_GGML=1`, see `NOTICE` and `LICENSES/MIT-ggml.txt`) and per-layer trunk MXFP4 support so mixed containers (`q8_0` trunk, `iq4_nl` Engram table, KTQ or MXFP4 routed experts, BF16 vision tower) run directly on stock Radiance.
- **Native `mxfp4a8` DSpark drafter (`blk.40`)**: sets `allow_mxfp4 = 1`, allocates FP8 activation planes (`d.act.q/s`, `mw.eff.q/s`), and issues `quant_act_fp8` ahead of DSpark MoE so stock Radiance's native `mxfp4a8` kernel serves the MXFP4 drafter cleanly on BF16-trunk containers.
- **Activation-arena lending fix**: declares `L.e_gather` with `RAD_RANGE("numel", ...)` so Radiance's 256-token (`~808 MiB/card`) and 1024-token (`~514 MiB/card`) arena lending levels declare cleanly without `RAD_E_INVAL`.
- **Radiance v2.11.0 parity**: includes per-row compressor op bounds (`PinRows`, `ceil(T / r) + S` work items), schedules fused window-key norm (`kv_f`) after `q_b` so it overlaps instead of stalling, and uses `f32` indexer `all_gather` at TP8.
- **Optional fusion probing**: all optional fusions (`fused()`, `router_scored_topk_scatter`, `dspark_walk_step`, `dflash_markov_greedy_f32`) use `rad_decl_op_optional` so unsupported backends fall back cleanly without recording unresolved device bands.

## Measured on 8x Radeon AI PRO R9700 (TP8, Radiance v2.8.0 + `ktq-2.8.0-r0.6.5`)

Container: DeepSeek-V4.1-Flash KTQ 3.15 bpw (KLD 0.0222) + `iq4_nl` Engram + `mxfp4` DSpark, 240 W cap, `gpu-headroom-mib: 96`, `checkpoint-draft-window: true`, `KTQI_MOE_H_A8=1`.

| Metric | Stock `libr4d` + `deepseek41_ktq` |
| :--- | :---: |
| Single-stream prose (thinking on) | 148-154 tok/s |
| Single-stream code (thinking off) | 203.0 tok/s |
| 4 concurrent streams (thinking on) | 301.5 tok/s |
| 8 concurrent streams (thinking on) | 394-401 tok/s |
| Cold prefill (4K / 30K, `cached=0`) | 3413 / 3265 tok/s |
| KV cache (`headroom=96 MiB`) | 2.55 GiB (1.50M tok) |
| Functional suite (chat, thinking, tools, vision) | 4/4 PASS |

## Build and Test

Host-only build (`HIP=OFF`):

```bash
cmake -S . -B build-ds41 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-ds41 --target deepseek41_ktq deepseek41_ktq_test deepseek41_ktq_claim_test -j
ctest --test-dir build-ds41 -R '^deepseek41_ktq' -L host --output-on-failure
```

## See Also

- [Build Guide](../../docs/BUILD.md)
- [Environment Variables](../../docs/ENVIRONMENT.md)
- [Feature Parity Matrix](../../docs/FEATURE_PARITY.md)
- [`ktqi` Kernel Plugin](../ktqi/README.md)
