# bailing_ktq

Output plugin: `architectures/bailing_ktq.so` (Plugin ABI 48, registers `(bailinghybrid, ktq)` and legacy `(bailinghybrid, exl3)`).

Out-of-tree Radiance architecture plugin for inclusionAI Bailing / Ling hybrid MoE models (`BailingMoeV3` / `bailinghybrid`):

| Model | Context | Vision / Video Tower | Native 1-Layer MTP (`blk.42`) |
|---|---|---|---|
| `inclusionAI/Ling-3.0-flash-Sante` | 262,144 | No (text-only) | Yes |
| `inclusionAI/LingSante-3.1-air-VL` | 131,072 | Yes (27-layer `qwen3_moe_vit` + `linear_proj.{0,2}`) | No (use `--spec-ngram`) |
| `inclusionAI/Ling-3.2-air` | 262,144 | Yes (27-layer `qwen3_moe_vit` + `linear_proj.{0,2}`) | Yes |

## Architecture

- **Hybrid 42-layer trunk (`layer_group_size = 6`):** 35 Kimi Delta Attention (KDA) linear-attention layers (`L0..L4, L6..L10, ..., L36..L40`) and 7 Multi-Head Latent Attention (MLA) layers (`L5, L11, L17, L23, L29, L35, L41`), with `hidden_size = 2560`, `num_attention_heads = 32`, `head_dim = 128`, `kv_lora_rank = 512`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`, and `vocab_size = 157184`.
- **Dense + 512-expert MoE FFN:** The first `first_k_dense_replace` layers (`L0..L1`) run dense SwiGLU `MlpKTQ` (`intermediate_size = 6144`). Layers `L2..L41` run `MoeQKTQ` with 512 routed KTQ experts (`top_k = 8`, `moe_intermediate_size = 768`, 8-group `topk_group = 4` sigmoid router with F32 correction bias) and 1 ungated shared expert (`moe_shared_expert_intermediate_size = 768`, BF16 or KTQ), plus per-layer SwiGLU clamps (`L35..L41` routed limit `4.0`; `L34..L39` shared limit `5.0`, `L40..L41` shared limit `7.0`).
- **Serial MTP draft head (`BailingMtpKtq`):** Virtual layer `blk.42` (MLA + 512-expert MoE) when `num_nextn_predict_layers = 1`, with R16-safe `lm_head`, `--draft-coupling` (`row_topk`, `all_gather`, `row_topk_merge`, `mtp_couple_propose`), and KL-mode `max_out_rows > max_tok` support. `final_hidden` is omitted when MTP is disabled.
- **Vision and video tower (`rad_block_bailing_vit.h`):** Complete BF16 `qwen3_moe_vit` (27 blocks) plus `linear_proj.{0,2}` when `vision_config.disable_merger_proj` is true, or standard `VisionTower` when `out_hidden_size == hidden_size`. Falls back cleanly to text-only serving if vision weights are absent.
- **Engine contracts:** `rad_arch_multi_instance = 1`, `shape_probe_ok = 1`, `control_vector_ok = 1` (per-layer `HcProject`), `chain_pays = RAD_CHAIN_ALWAYS`, and TP 1 / 2 / 4.

## Tensor Parallelism: TP2 Width-Sharded vs TP4 EP

- **TP2 (`2x RDNA 4`):** `moe_intermediate_size = 768` divides `2 * 128 = 256`, so `bailing_ktq` automatically width-shards every routed expert across both ranks (`ff_exp = 384/rank`, `n_expert = 512/rank`). Both ranks compute every active expert with zero routing imbalance.
- **TP4 (`4x RDNA 4`):** `768` does not divide `4 * 128 = 512`, so `bailing_ktq` switches to Expert Parallelism (`128` whole experts per rank, `ff_exp = 768`) with uneven shared-expert column slices (`256 / 256 / 128 / 128`).
- **Override:** Set `RADIANCE_EXPERTS_WHOLE=1` to force EP (`256` whole experts per rank) on TP2.

## Prefill and Decode Optimizations

### 1. `a8g128` Dense Trunk Stamping and `int8_verify`

Stamp `--set ktq.act.<weight>=a8g128` on all KTQ dense trunk projections during conversion (keeping shared-input groups consistent: `attn_qkvfg`, or `attn_qkv` + `attn_fg`, or `attn_qkv` + `attn_forget` + `attn_gate`; plus `attn_output`, `attn_q`, dense `L0..L1` `ffn_gate_up` / `ffn_down`, `mtp.eh_proj`, and optional KTQ `ffn_*_shexp`).

- Without `a8g128`, ~160 KTQ dense GEMMs per prefill chunk fall back to two-pass F16 `nt_pass` (25-45% slower short/medium prefill).
- `bailing_ktq` registers `int8_verify = 1` in `common/ktq_arch/ktq_kernel_opts.h`, so `ktqi_dense` and `ktqi_actq` use the int8 `nt_pass_i8` path from `M = 17` rows upward (multi-sequence MTP verify and prefill) and the packed `form=xb` GEMV path at `M = 1`.
- Wiring `mow.aq = &m.aq` enables `aq_sh_dn` (`silu_mul` + `a8g128` packing) on unclamped KTQ shared experts (`L2..L33` and MTP `L42`), while clamped layers (`L34..L41`) keep `swiglu_step`.

### 2. TP2 `ar_rmsnorm` and `a8g128` Coexistence

On TP2 with `tp-wire: exact` and P2P enabled, `bailing_ktq` declares `ar_rmsnorm` across all 85 trunk collective boundaries (1 embedding + 2 dense `L0..L1` MLP + 40 `MoeNorm` + 41 next-layer KDA/MLA + 1 final norm) and 2 MTP boundaries.

- `LingKdaKtq`, `LingMlaKtq`, and dense `MlpKTQ` declare `op_arn` alongside `aq_in` and switch per step using `arn_at(T) = op_arn && ar_wire_is_exact(g, T) && !aq_in.takes(T)`.
- Producer blocks (`MoeQKTQ::ar_out_min_rows` / `ar_out_max_rows`, `MlpKTQ`, and `step()`) match the exact consumer band:
  - `T = 1` (with `a8g128` `form=xb`): producer issues `all_reduce`; consumer runs `ktqi_actq(form=xb, res=1)`. Non-AQ boundaries (`MoeNorm`, `final_norm`) still fuse via `ar_rmsnorm`.
  - `T = 2..16` (MTP verify and small batched decode): all 85 trunk collectives fuse into `ar_rmsnorm`.
  - `T >= 17` (`int8_verify = 1` verify and prefill): AQ-active boundaries run `all_reduce` + `ktqi_actq(form=int8, res=1)`, while non-AQ boundaries stay on `ar_rmsnorm`.
- Non-P2P links, lossy `tp-wire: wht6` steps above `min_bytes`, and steered `HcProject` layers fall back cleanly to standalone `all_reduce` + `add_rmsnorm` (or `add` + `rmsnorm`).

### 3. KDA Projection Fusion (`attn_qkvfg`) and Prefetch Overlap

- `LingKdaKtq` auto-detects per-layer KDA layout: 3-way `attn_qkvfg` (`5 * W`, single `suh`), 2-way `attn_qkv` + stacked `attn_fg` (`2 * W`), or unfused `attn_qkv` + `attn_forget` + `attn_gate`, feeding `KdaStateKtq` zero-copy via column views. Using `attn_qkvfg` eliminates 70 extra dense GEMMs per step across 35 KDA layers.
- On TP > 1 decode/verify steps (`D <= 4`, `T <= 32`), `LingKdaKtq` prefetches `wt_output` into L2 (`op_pf_out`, clamped to `min(8 MiB, weight_bytes)`) before `ple_conv` + `kda_update`, alongside pre-AR `prefetch_beside` on unfused collectives and TP2/TP4 `sh_down_first` (`T = 2..32`).

### 4. Decompressed MLA Prefill and `libr4d_bailing`

- When a loaded kernel library provides the 7 decompressed MLA prefill ops (`mla_q_pack`, `mla_expand_rows`, `attn_partial`, `mla_expand_paged`, `attn_partial_merge`, `attn_combine`, `mla_gate_slice`), `LingMlaKtq` declares them conditionally (capped at 4 slots and 8192 rows for a `shape_probe`-invariant op graph) and routes non-speculative prefill batches (`T >= 64`, `S <= 4`) through decompressed MLA attention.
- Load the OOT delta library `libr4d_bailing` ahead of stock `libr4d` (`kernels: "libr4d_bailing,libr4d,libavx,ktqi,spechub"`) to replace stock scalar `mla_expand_paged` and `mla_expand_rows` with RDNA 4 WMMA BF16 kernels.

## Serving and Tuning Guide

See [`examples/ling-air-vl-tp2.yaml`](../../examples/ling-air-vl-tp2.yaml) for a ready-to-use TP2 configuration.

- **Use `max-num-batched-tokens: 2048` (not `4096`):** On Bailing TP2 MLA prefill, `2048` outperforms `4096` by +6% to +27% across 6k to 116k context because `mla_run` + `mla_blk` stay inside R9700's 64 MiB L2/Infinity Cache and `MoeQKTQ` already slices MoE passes at `2048` tokens.
- **Set `max-num-seqs: 8`:** Keeps VRAM headroom for KV cache and avoids oversizing scratch buffers.
- **Set `tp-wire: exact` and `p2p: on` on TP2:** Activates fused `ar_rmsnorm` across trunk and MTP boundaries.
- **Set `kv-cache-dtype: bf16`:** Required on stock Radiance v2.6.0 for MLA latent and KDA caches.
- **Speculation:** Enable native serial MTP on Ling-3.0 and Ling-3.2 (`num-speculative-tokens: 3`, `draft-window: adaptive`, `draft-coupling: on`). On LingSante-3.1-air-VL (no MTP), use `--spec-ngram`.

## Known Limitations

- Batches with more than 4 concurrent prefill sequences (`S > kMaxPrefillSeq = 4`) fall back from decompressed MLA prefill to absorbed `mla_attn_paged`.
- Vision models served at TP > 1 require BF16 `token_embd.weight` so the embedding `all_reduce` broadcasts scattered vision rows across ranks.
- MLA RoPE currently uses 1-D `gptj` positions (exact for text; 3-D `mrope_section = [8, 12, 12]` video/image RoPE is not yet in core/`libr4d`).
- 8-group sigmoid routing (`n_group = 8, topk_group = 4`) runs separate `glm_router`, `router_sigmoid_group_topk`, and `moe_scatter_inv` ops rather than single-group `router_sigmoid_topk_scatter`.

## Building and Testing

Build from the monorepo root against an installed Radiance ABI 48 SDK prefix:

```bash
cmake -S . -B build-bailing -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF \
  -DKTQ_BUILD_RICURSIVE=OFF -DKTQ_BUILD_BAILING=ON
cmake --build build-bailing
ctest --test-dir build-bailing -L host --output-on-failure
```

## See Also

- [Serving Example (`examples/ling-air-vl-tp2.yaml`)](../../examples/ling-air-vl-tp2.yaml)
- [Conversion Recipes (`plugins/ktqquant/recipes/README.md`)](../ktqquant/recipes/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
