# `deepseek41_ktq`

Architecture plugin (`deepseek41_ktq.so`) for DeepSeek-V4.1-Flash KTQ on Radiance v2.13.0 (ABI 53).

The plugin claims `("deepseek41", "ktq")` and legacy `("deepseek41", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`. This avoids shadowing stock `deepseek41.so` under `RADIANCE_HOME`.

## Highlights

- **KTQ 4-class `_mod4` ETP (`RADIANCE_DS41_ETP=1`):** Shards 512 routed experts (`ff_exp = 2304`) by width at TP8. Each expert uses `moe_ktq_gate_up_mod4` or `moe_ktq_down_mod4` across four classes (`e % 4`). Serving with `RADIANCE_DS41_ETP=1` requires `--placement all_vram` and no `--expert-split`.
- **Mixed GGUF, MXFP4, and KTQ containers:** Bundles MIT-attributed GGML plane detection (`RAD_ARCH_HAVE_GGML=1`, see `NOTICE` and `LICENSES/MIT-ggml.txt`). Mixed checkpoints (`q8_0` trunk, `iq4_nl` Engram, KTQ or MXFP4 routed experts, BF16 vision) run on stock Radiance.
- **Native `mxfp4a8` DSpark drafter (`blk.40`):** Sets `allow_mxfp4 = 1` and allocates FP8 activation planes (`d.act.q/s`, `mw.eff.q/s`). The graph issues `quant_act_fp8` before DSpark MoE so stock `mxfp4a8` runs MXFP4 drafter experts.
- **Activation-arena lending:** Declares `L.e_gather` with `RAD_RANGE("numel", ...)` for clean 256-token and 1024-token arena lending.
- **Optional fusion probing:** Declares optional fusions (`fused()`, `router_scored_topk_scatter`, `dspark_walk_step`, `dflash_markov_greedy_f32`) with `rad_decl_op_optional`. Unsupported backends fall back cleanly without unresolved device bands.

## Build and Test

Follow the [Build Guide](../../docs/BUILD.md) with a Radiance v2.13.0 (ABI 53) SDK prefix (`<radiance-v2.13.0-sdk>`). Build and run targets `deepseek41_ktq`, `deepseek41_ktq_test`, and `deepseek41_ktq_claim_test`.

## See Also

- [Build Guide](../../docs/BUILD.md)
- [Environment Variables](../../docs/ENVIRONMENT.md)
- [Feature Parity Matrix](../../docs/FEATURE_PARITY.md)
- [`ktqi` Kernel Plugin](../ktqi/README.md)
