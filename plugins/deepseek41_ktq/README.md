# `deepseek41_ktq`

Architecture plugin (`deepseek41_ktq.so`) for DeepSeek-V4.1-Flash KTQ on Radiance v2.13.0 (ABI 53).

The plugin claims `("deepseek41", "ktq")` and legacy `("deepseek41", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`. This avoids shadowing stock `deepseek41.so` under `RADIANCE_HOME`.

## Highlights

- **KTQ dense linears and `lm_head` (`ktqi`):** Supports `cub` and `mad` dense `ktqi` tensors (`KtqDenseWeight`, `KtqAq`, and `KtqNtPrep`), including R16 and 128-row-aligned `output.weight` vocabulary shards and cross-layer `MoeQKTQ::xp_next` prefetch chaining.
- **KTQ 4-class `_mod4` ETP (`RADIANCE_DS41_ETP=1`) and cohort ordering:** Shards 512 routed experts (`ff_exp = 2304`) by width at TP8 (`moe_ktq_gate_up_mod4` / `moe_ktq_down_mod4`), requiring `--placement all_vram` and no `--expert-split`. For non-ETP multi-rate expert splits, `RADIANCE_DS41_EXPERT_RATES` and `RADIANCE_DS41_EXPERT_ORDER` align router row order to grouped expert cohorts.
- **Engram host/VRAM tables (`KtqHostTable`):** Supports `ktq_eblock`, `ktq_hpack`, and `planes` for `per_layer_token_embd.weight`. Exports plugin option `engram-placement` (`auto`, `disk`, `ram`, `vram`, default `auto`).
- **GLP fold-site control vectors:** Probes `control_vector_ok = 1` with `control_vector_glp = "dsv41"`, wiring `HcProject` at attention output and `hc_project` at the fold site on trunk passes (DSpark disabled when a control vector is loaded).
- **Mixed GGUF, MXFP4, and KTQ containers:** Bundles MIT-attributed GGML plane detection (`RAD_ARCH_HAVE_GGML=1`, see `NOTICE` and `LICENSES/MIT-ggml.txt`). Mixed checkpoints (`ktqi` or `q8_0` trunk, `ktq_eblock` / `ktq_hpack` / `iq4_nl` Engram, KTQ or MXFP4 routed experts, BF16 vision) run on stock Radiance.
- **Native `mxfp4a8` DSpark drafter (`blk.40`):** Sets `allow_mxfp4 = 1` and allocates FP8 activation planes (`d.act.q/s`, `mw.eff.q/s`) for MXFP4 drafter experts, with both candidate walk and DFlash coupling (`dflash_couple_propose`, `RADIANCE_DS41_DSPARK_CAND`, `RADIANCE_DS41_COUPLE_QTEMP`).
- **Query norm deduplication and arena lending:** Supports `RADIANCE_DS41_Q_NORM_PAIR` / `RADIANCE_DS41_DEDUP_Q` reuse planning and `RAD_RANGE("numel", ...)` arena lending on `L.e_gather` and indexer all-gathers.
- **Optional fusion probing:** Declares optional fusions (`fused()`, `router_scored_topk_scatter`, `dspark_walk_step`, `dflash_markov_greedy_f32`) with `rad_decl_op_optional`. Unsupported backends fall back cleanly without unresolved device bands.

## Build and Test

Follow the [Build Guide](../../docs/BUILD.md) with a Radiance v2.13.0 (ABI 53) SDK prefix (`<radiance-v2.13.0-sdk>`). Build and run targets `deepseek41_ktq`, `deepseek41_ktq_test`, and `deepseek41_ktq_claim_test`.

## See Also

- [Build Guide](../../docs/BUILD.md)
- [Environment Variables](../../docs/ENVIRONMENT.md)
- [Feature Parity Matrix](../../docs/FEATURE_PARITY.md)
- [`ktqi` Kernel Plugin](../ktqi/README.md)
