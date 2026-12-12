# nemotronh_ktq

Output plugin: `architectures/nemotronh_ktq.so` (Plugin ABI 50, stock Radiance `v2.9.0`).

KTQ architecture plugin (`mad` codebook) for Nemotron-H (`nemotron_h_omni` / `nemotron_h_puzzle`, Tier 4 WIP -> Tier 3). Registers `("nemotronh", "ktq")` and legacy `("nemotronh", "exl3")`.

## Architecture

- **Heterogeneous 88-layer Puzzle trunk (`layers_block_type`, per-layer `block_configs`):**
  - 40 Mamba-2 layers: KTQ `ssm_in_z` and `ssm_in_xbc` sharing a 2-plane `ktqi_actq` (`h_buf` kept for BF16 `ssm_dt`), `ple_conv_bias`, `ssd_update`, grouped `RMSNormGated`, and KTQ `ssm_out`.
  - 40 Latent MoE layers (`E in {240, 304, 368, 432, 496}`, `F in {1536, 2048, 2304, 2560}`, `top_k = 9`): `ffn_latent_in`, `MoeQKTQ` (`moe_ktq_up` `relu2` + `moe_ktq_down`, `router_sigmoid_topk_scatter`, `moe_scatter_inv` / `moe_gather_inv`), `ffn_latent_out`, and shared expert (`ffn_up_shexp` / `ffn_down_shexp`, `5376`) supporting BF16 or KTQ across TP1/TP2/TP4 with 3-stage `SideOps` overlap.
  - 8 NoPE Attention layers: separate `attn_q`, `attn_k`, and `attn_v` sharing a 3-plane `ktqi_actq`, TP4 KV replication via `decl_ktq_weight_span`, `bf16` or `i8` KV cache, and KTQ `attn_output`.
- **Precision rules:** Keeps `token_embd.weight` and `ssm_dt.weight` in BF16.
- **Multimodal and speculation:** Optional BF16 C-RADIO v4-H vision/video tower (`radio.h`) with clean text-only fallback, and optional LiLiCorr drafter (`Dflash2` + `LiliCorrKTQ`) supporting BF16 and KTQ (natural or R16 replicated) `output.weight`. Keep `draft-coupling` off (stock Radiance has no coupled walk for LiLiCorr).
- **Engine contracts:** `RAD_ARCH_MULTI_INSTANCE`, `shape_probe_ok = 1`, `ckpt_snap_ok = 1` (`--prefill-tail-snapshot`), `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1` (`HcProject`), `rad_arch_serves_imports == 0`, and TP1 / TP2 / TP4.

## Variant Coverage (`keptn` Nemotron 74B-A9B Series)

1. `keptn/nemotron-3.5-bolt-74b-a9b-iq8r`: `.rad` v1.1 (`i8` `fwht128` `g128` experts, IQ8R trunk, `i8` DFlash2, BF16 LiLiCorr; non-KTQ, served by stock Radiance).
2. `keptn/nemotron-3.5-bolt-74b-a9b-w4a8`: `.rad` v1.1 (`w4nl` `g64` experts, `i8` `g128` trunk, `i8` DFlash2, BF16 LiLiCorr; non-KTQ, served by stock Radiance).
3. `keptn/nemotron-3.5-bolt-74b-iq2-nvidia`: `.rad` v1.0 (legacy ModelOpt `IQ2_XXS`/`Q8_0`/`NVFP4` + BF16 LiLiCorr; non-KTQ, excluded).

`nemotronh_ktq` serves KTQ containers converted from BF16 checkpoints using [`plugins/ktqquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe`](../ktqquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe).

## Serving Example

See [`examples/nemotronh-tp2.yaml`](../../examples/nemotronh-tp2.yaml) for a ready-to-use TP2 serving configuration.

## Build and Test

```bash
cmake -S . -B build-nemotronh -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=OFF -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN4_PREFILL_KERNELS=OFF -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF \
  -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_BAILING_KERNELS=OFF -DKTQ_BUILD_NEMOTRONH=ON \
  -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF -DKTQ_BUILD_DEEPSEEK41=OFF
cmake --build build-nemotronh -j
ctest --test-dir build-nemotronh -L host --output-on-failure
```

The host suite runs `nemotronh_ktq_test` and `nemotronh_ktq_claim_test`.

## See Also

- [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
