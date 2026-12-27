# nemotronh_ktq

Output plugin: `architectures/nemotronh_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

KTQ architecture plugin (`mad` and `cub` codebooks) for Nemotron-H (`nemotron_h_omni` / `nemotron_h_puzzle`). Registers `("nemotronh", "ktq")` and legacy `("nemotronh", "exl3")`.

## Architecture

- **Heterogeneous 88-layer Puzzle trunk (`layers_block_type`, per-layer `block_configs`):**
  - 40 Mamba-2 layers: KTQ `ssm_in_z` and `ssm_in_xbc` sharing a 2-plane `ktqi_actq` (including `form="f16"`) or `ktqi_nt_prep` (`h_buf` kept for BF16 `ssm_dt`), `ple_conv_bias`, `ssd_update`, grouped `RMSNormGated`, and KTQ `ssm_out`.
  - 40 Latent MoE layers (`E in {240, 304, 368, 432, 496}`, `F in {1536, 2048, 2304, 2560}`, `top_k = 9`): runs `ffn_latent_in`, `MoeQKTQ` (`moe_ktq_up` `relu2` and `moe_ktq_down`, TP4 4-class `ff_lo4`/`ff_hi4` when `F / 128 % 4 != 0`, `xp_next` next-layer expert prefetch, `--weights-disk-tier` EP fallback), and `ffn_latent_out`. Serves the `5376`-wide shared expert in BF16, rotated INT8/IQ8R (`sg`-aligned span), or KTQ across TP1/TP2/TP4 with 3-stage `SideOps` overlap.
  - 8 NoPE Attention layers: runs `attn_q`, `attn_k`, and `attn_v` with a shared 3-plane `ktqi_actq` or `ktqi_nt_prep` and KTQ `attn_output`. Supports TP4 KV replication via `decl_ktq_weight_span` and `bf16` or `i8` KV cache.
- **Precision rules:** Keeps `token_embd.weight` and `ssm_dt.weight` in BF16. Supports per-tensor stock rotated INT8 (`i8a8h`, IQ8R, and trellis) trunk projections alongside `ktqi` (`f16`, `a8g128`, `fp8g128`, `i8g128`) and BF16.
- **Multimodal and speculation:** Supports an optional BF16 C-RADIO v4-H vision/video tower (`radio.h`) with text-only fallback. Supports an optional LiLiCorr drafter (`Dflash2` + `LiliCorrKTQ`) with BF16 or KTQ `output.weight` (uses `decl_ktq_proj_span` + `all_gather` for replicated R16 heads when `srows <= KTQI_SPAN_MAX_ROWS`; keep `draft-coupling` off).
- **Engine contracts:** `RAD_ARCH_MULTI_INSTANCE`, `shape_probe_ok = 1`, `ckpt_snap_ok = 1` (`--prefill-tail-snapshot`), `ar_slots_bounded = 1`, `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1` (`HcProject`), `rad_arch_serves_imports == 0`, and TP1 / TP2 / TP4.

## Conversion and Serving

- Recipe: [`plugins/ktquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe`](../ktquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe)
- Serving example: [`examples/nemotronh-tp2.yaml`](../../examples/nemotronh-tp2.yaml)

## Build and Test

See the [Build Guide](../../docs/BUILD.md) for SDK setup and CMake commands.

- Targets: `nemotronh_ktq`, `nemotronh_ktq_test`, `nemotronh_ktq_claim_test`
- CTest filter: `-R '^nemotronh_ktq' -L host`

## See Also

- [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
