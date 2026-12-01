# nemotronh_exl3

Out-of-tree Radiance architecture plugin (`nemotronh_exl3.so`, Plugin ABI 46) for Nemotron-H (`nemotron_h_omni` / `nemotron_h_puzzle`) EXL3-V3 containers.

## Architecture

- Heterogeneous 88-layer Puzzle trunk (`layers_block_type`, per-layer `block_configs`):
  - 40 Mamba-2 layers: EXL3-V3 `ssm_in_z` and `ssm_in_xbc` sharing a 2-plane `exl3i_actq` (`h_buf` kept for BF16 `ssm_dt`), `ple_conv_bias`, `ssd_update`, grouped `RMSNormGated`, and EXL3-V3 `ssm_out`.
  - 40 Latent MoE layers (`E in {240, 304, 368, 432, 496}`, `F in {1536, 2048, 2304, 2560}`, `top_k=9`): `ffn_latent_in`, `MoeQEXL3` (`moe_exl3_up` `relu2` + `moe_exl3_down`), `ffn_latent_out`, and shared expert (`ffn_up_shexp` / `ffn_down_shexp`, `5376`) supporting both BF16 and EXL3-V3 across TP 1/2/4.
  - 8 NoPE Attention layers: separate `attn_q`, `attn_k`, and `attn_v` sharing a 3-plane `exl3i_actq`, TP4 KV replication via `decl_exl3_weight_span`, and EXL3-V3 `attn_output`.
- Keeps `token_embd.weight` and `ssm_dt.weight` in BF16.
- Optional BF16 C-RADIO v4-H vision/video tower (`radio.h`), with clean text-only fallback when vision weights are absent.
- Optional LiLiCorr drafter (`Dflash2` + `LiliCorrEXL3`) supporting BF16 and `exl3i` (natural or R16 replicated) `output.weight`.
- Supports multi-instance (`rad_arch_multi_instance == 1`), `shape_probe_ok == 1`, `rad_arch_serves_imports == 0`, and TP 1/2/4.

## Building

Build from the monorepo root against an installed Radiance ABI 46 SDK prefix:

```bash
cmake -S . -B build-nemotronh -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DEXL3_BUILD_KERNELS=OFF -DEXL3_BUILD_QUANT=OFF \
  -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_GEMMA4=OFF \
  -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=ON
cmake --build build-nemotronh
ctest --test-dir build-nemotronh -L host --output-on-failure
```
