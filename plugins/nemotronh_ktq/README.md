# nemotronh_ktq

Output plugin: `architectures/nemotronh_ktq.so` (Plugin ABI 48, registers `(nemotronh, ktq)`).

Out-of-tree Radiance architecture plugin for Nemotron-H (`nemotron_h_omni` / `nemotron_h_puzzle`) KTQ containers.

## Architecture

- Heterogeneous 88-layer Puzzle trunk (`layers_block_type`, per-layer `block_configs`):
  - 40 Mamba-2 layers: KTQ `ssm_in_z` and `ssm_in_xbc` sharing a 2-plane `ktqi_actq` (`h_buf` kept for BF16 `ssm_dt`), `ple_conv_bias`, `ssd_update`, grouped `RMSNormGated`, and KTQ `ssm_out`.
  - 40 Latent MoE layers (`E in {240, 304, 368, 432, 496}`, `F in {1536, 2048, 2304, 2560}`, `top_k=9`): `ffn_latent_in`, `MoeQKTQ` (`moe_ktq_up` `relu2` + `moe_ktq_down`, `router_sigmoid_topk_scatter`, `moe_scatter_inv` / `moe_gather_inv`), `ffn_latent_out`, and shared expert (`ffn_up_shexp` / `ffn_down_shexp`, `5376`) supporting both BF16 and KTQ across TP 1/2/4 with 3-stage `SideOps` overlap.
  - 8 NoPE Attention layers: separate `attn_q`, `attn_k`, and `attn_v` sharing a 3-plane `ktqi_actq`, TP4 KV replication via `decl_ktq_weight_span`, and KTQ `attn_output`.
- Keeps `token_embd.weight` and `ssm_dt.weight` in BF16.
- Optional BF16 C-RADIO v4-H vision/video tower (`radio.h`), with clean text-only fallback when vision weights are absent.
- Optional LiLiCorr drafter (`Dflash2` + `LiliCorrKTQ`) supporting BF16 and `ktqi` (natural or R16 replicated) `output.weight`.
- Supports multi-instance (`rad_arch_multi_instance == 1`), `shape_probe_ok == 1`, `chain_pays == RAD_CHAIN_ALWAYS`, `control_vector_ok == 1` (`HcProject`), `rad_arch_serves_imports == 0`, and TP 1/2/4.

## Variant Coverage (`keptn` Nemotron 74B-A9B Series)

Three `keptn` Nemotron 74B-A9B repositories exist on Hugging Face:

1. `keptn/nemotron-3.5-bolt-74b-a9b-iq8r`: `.rad` v1.1 (`i8` `fwht128` `g128` experts, IQ8R trunk, `i8` DFlash2, BF16 LiLiCorr; built from `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` + `24GB-LiLiCorr`).
2. `keptn/nemotron-3.5-bolt-74b-a9b-w4a8`: `.rad` v1.1 (`w4nl` `g64` experts, `i8` `g128` trunk, `i8` DFlash2, BF16 LiLiCorr; built from `BF16` + `24GB-LiLiCorr`).
3. `keptn/nemotron-3.5-bolt-74b-iq2-nvidia`: `.rad` v1.0 (legacy ModelOpt `IQ2_XXS`/`Q8_0`/`NVFP4` + BF16 LiLiCorr; built from `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` + `24GB-LiLiCorr`).

Coverage rules:

- `nemotronh_ktq` serves `nemotron_h_omni` and `nemotron_h_puzzle` KTQ containers with `rad_arch_serves_imports == 0`.
- `ktqquant` imports KTQ levels quantized from `BF16` checkpoints via `plugins/ktqquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe`.
- The legacy ModelOpt `IQ2_XXS`/`Q8_0`/`NVFP4` container (`keptn/nemotron-3.5-bolt-74b-iq2-nvidia`) is non-KTQ and stays excluded.

## Building

Build from the monorepo root against an installed Radiance ABI 48 SDK prefix:

```bash
cmake -S . -B build-nemotronh -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF \
  -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_NEMOTRONH=ON \
  -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF
cmake --build build-nemotronh
ctest --test-dir build-nemotronh -L host --output-on-failure
```

## Serving Example

See [`examples/nemotronh-tp2.yaml`](../../examples/nemotronh-tp2.yaml) for a ready-to-use TP2 serving configuration, and [`plugins/ktqquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe`](../ktqquant/recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe) for conversion.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
