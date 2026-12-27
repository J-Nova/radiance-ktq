# Stock Radiance v2.13.0 (ABI 53) Feature Parity Matrix

This matrix compares unmodified stock Radiance `v2.13.0` (Plugin ABI 53) against the out-of-tree plugins in `radiance-ktq`.

Legend:
- `YES`: Supported and verified on stock Radiance `v2.13.0` (ABI 53).
- `CORE`: Requires upstream Radiance core support (no ABI 53 hook in stock `v2.13.0`).
- `N/A`: Does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.13.0` Feature | ABI 53 Hook / CLI Flag | `qwen35` | `qwen35moe` | `qwen4_ktq` | `gemma4_ktq` | `bailing_ktq` | `nemotronh_ktq` | `hyv4flash` | `ricursive_ktq` | `deepseek41_ktq` | `museglimmer_ktq` | `nemochonk_ktq` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism | `--tp 1\|2\|4\|8` | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1..8) | YES (1/2/4) | YES (1/2/4/8) |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | NO (stock) | YES | YES | YES | YES | YES | YES | YES |
| ABI 53 Kernel Chaining | `chain_pays` | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization | `--kv-cache-dtype` | `bf16/i8/i4r/i6r` | `bf16/i8/i4r/i6r` | `bf16/i8/i4r/i6r` | `bf16/i8` | `bf16` | `bf16/i8` | `bf16/i8` | `bf16/i8` | `bf16/fp8` | `bf16/i8` | `bf16/fp8` |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | N/A | N/A | YES | N/A | N/A | N/A | YES | N/A | N/A | N/A | YES |
| Mid-Chunk State Checkpoint | `ckpt_snap_ok` | YES | YES | YES | N/A | YES | YES | N/A | N/A | N/A | N/A | NO |
| Lossy TP Wire (`wht6`) | `--tp-wire wht6` | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors | `control_vector_ok` | YES | YES | YES | YES | YES | YES | YES | YES | YES (GLP) | NO | NO |
| GDN / SSM F16 State | `state_f16_ok` | YES | YES | YES | N/A | YES | N/A | N/A | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` | YES | YES | YES | YES | YES | YES | YES | YES | N/A | DFlash2 | NO |
| Native Speculation | `draft_depth` | YES | YES | MTP / DFlash2 | YES | YES | YES | DFly2 | DFlash2 | DSpark (`mxfp4a8`) | DFlash2 / DFlash1 | MTP / DFlash2 |
| Coupled Draft Sampling | `--draft-coupling on` | MTP/DF2 | MTP/DF2 | MTP/DF2 | DF2 | YES | N/A | YES | YES (<=15) | YES (DSpark) | DF2 | MTP / DF2 |
| Short-Block Drafting | `--draft-short-from` | YES | YES | DFlash2 | YES | N/A | N/A | YES | YES | N/A | DFlash2 | N/A |
| Tree Verification | `tree_pays`, `--draft-tree` | YES | Opt-in (`0`) | N/A | YES | N/A | N/A | N/A | N/A | N/A | Opt-in (`0`) | N/A |
| KTQ Rerank (TP2/TP4) | `ktqi_rerank` (`vocab_off`) | YES | YES | DFlash2 | DFlash2 | N/A | N/A | N/A | YES | N/A | DFlash2 | YES |
| Disk N-gram / Engram | `--ngram-placement disk` | N/A | N/A | YES (PLE) | N/A | N/A | N/A | YES | N/A | YES (Engram) | N/A | N/A |
| Multimodal Towers | `max_enc_patches` / audio | ViT BF16 | ViT BF16 | ViT BF16 | ViT + Audio | ViT BF16 | RADIO | ViT BF16 | N/A | ViT BF16 | ViT + Video | Pixtral BF16 |
| Runtime LoRA on `ktqi` | `--lora` (`core/lora`) | CORE | CORE | CORE | CORE | CORE | CORE | CORE | CORE | CORE | CORE | CORE |

Notes:
- All 12 shipped architecture plugins register canonical `("<arch>", "ktq")` and legacy `("<arch>", "exl3")` claims (`hyv4flash.so` dual-claims alongside legacy unquantized). Existing EXL3-V3 containers load unchanged.
- Non-autoregressive TP1 encoder plugins: [`nemotron35_embed_ktq`](../plugins/nemotron35_embed_ktq/README.md) serves `/v1/embeddings` and `/v1/rerank` with Pixtral vision (`RAD_CHAIN_ALWAYS`); [`nemotron35_decision_ktq`](../plugins/nemotron35_decision_ktq/README.md) serves single-pass decision logits over `/v1/completions`, `--kld`, and `tools/decision_proxy.py`.
- Model-specific architecture and kernel details live in each plugin README: [`nemochonk_ktq`](../plugins/nemochonk_ktq/README.md), [`museglimmer_ktq`](../plugins/museglimmer_ktq/README.md), and [`deepseek41_ktq`](../plugins/deepseek41_ktq/README.md).
- `kv_stream_ok` applies only to sparse or block-addressed attention (`qwen4_ktq`, `hyv4flash`, `nemochonk_ktq`).
- `ckpt_snap_ok` applies only to recurrent linear-state models that advertise it (`qwen35_ktq`, `qwen4_ktq`, `bailing_ktq`, `nemotronh_ktq`).
- On `--draft-coupling on`, DFlash1 (`qwen35_ktq`, `gemma4_ktq`, `museglimmer_ktq`), Gemma 4 assistant heads, and LiLiCorr (`nemotronh_ktq`) have no coupled walk in stock Radiance.

## 2. Kernel Plugin Parity

| Kernel Capability | Status | Summary |
|---|---|---|
| `ktqi` Dense (`cub` + `mad`, 1/8 steps) | YES | AQ v10 (`KTQI_IFACE_VERSION = 10`), `cub` (`K4.5..K8.0`) and `mad` (`K0.125..K8.0`), `i8g128` / `fp8g128` two-pass WMMA prefill, `KtqNtPrep`, `wcache=1`, `psplit`, `JOIN`/`JOIN3` fractional loads, 8 KiB LDS MAD GEMV, KS slab, per-model INT8 verify, 0-spill `gemmd`. See [`plugins/ktqi/README.md`](../plugins/ktqi/README.md). |
| `ktqi` MoE (`gate_up`/`up`/`down`/`down_gather`/`_mod4`/`_ragged`) | YES | Width-sharded TP and EP, Ragged-KTQ-v1 (`KTQI_MOE_IFACE_VERSION = 8`), latent MoE dims, `relu2` ungated up, fused `h_a8` (`KTQI_MOE_H_A8=1`), shared `suh` prefill, `BM=128` down, `_mod4` ETP, ABI 53 `plugin-options:`, `SideOps`, and protected BF16 outlier experts. |
| ABI 53 Kernel Chaining (`rad_kernel_chain`) | YES | Unbounded GPU kernel chaining enabled by default (`RADIANCE_CHAIN_UNBOUNDED=1`); `tools/chain_scalar_audit_oot.py --check` (`0` bad) covers all `11` packaged HIP kernel plugins (`ktqi.so`, `ktqi_heph.so` + `9` `libr4d_*` libraries). |
| KTQ Embeddings & Rerank | YES | `embed_ktqi`, `embed_tq`, `embed_lookup_packed` (`ktq_hpack`), `embed_lookup_eblock` (`ktq_eblock`), and `ktqi_rerank` with `vocab_off` and legacy `exl3i` compatibility. |
| Delta Kernel Plugins (`libr4d_*`) | YES | See each plugin README for exact ops and kernel counts: [`libr4d_bailing`](../plugins/libr4d_bailing/README.md), [`libr4d_deepseek41`](../plugins/libr4d_deepseek41/README.md), [`libr4d_gemma4`](../plugins/libr4d_gemma4/README.md), [`libr4d_hy4flash`](../plugins/libr4d_hy4flash/README.md), [`libr4d_museglimmer`](../plugins/libr4d_museglimmer/README.md), [`libr4d_nemochonk`](../plugins/libr4d_nemochonk/README.md), [`libr4d_qwen4moe`](../plugins/libr4d_qwen4moe/README.md), [`libr4d_qwen4_prefill`](../plugins/libr4d_qwen4_prefill/README.md), [`libr4d_ricursive`](../plugins/libr4d_ricursive/README.md). |

## 3. Known Upstream Core Boundaries (Stock `v2.13.0`)

1. **Runtime LoRA on `ktqi_dense`:** Stock `core/lora/lora.cpp` binds LoRA only to `gemm_nt*` ops. Plain BF16 projections remain LoRA-compatible, while LoRA on `ktqi_dense` requires an upstream `core/lora` update.
2. **Hermes JSON-in-XML Tool Calls (`ricursive_ktq` / Ripple-65B):** Stock `v2.13.0` `core/text/chatfmt.cpp` lacks Hermes `TAG_WITH_JSON` tool parsing. `<think>` reasoning works; OpenAI `tools=[...]` awaits upstream `chatfmt.cpp` support.
